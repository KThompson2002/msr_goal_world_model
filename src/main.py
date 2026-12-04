"""
Main training entry point for data4wm.

Usage:
    python -m src.main --config configs_final/button_eig_0

The ``--config`` argument is the stem (without ``.yaml``) of a file under
``config/``. Naming convention is load-bearing: the second underscore-separated
token (``eig`` / ``maxdyn`` / ``random`` / ``hardware``) selects the closed-loop
policy, and the seed suffix is appended to the run directory name. See
:func:`src.utils.build_run_path`.

Authors: Jared Berry, Ayush Gaggar
"""
import argparse
import copy
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch
import yaml

from src.dataset import E2CDataset, SequenceDataset
from src.model.multiview import MultiViewRSSME2C, warm_start
from src.model.rssm import RSSME2C
from src.multiview_dataset import MultiViewSequenceDataset, check_views, config_views
from src.trainer import (
    ClosedLoopHardwareTrainer,
    ClosedLoopInformativeTrainer,
    ClosedLoopRandomTrainer,
    HardwareOfflineTrainer,
    RSSMPretrainer,
)
from src.utils import build_run_path, cond_fields, format_time, set_seed


def posixpath_constructor(loader, node):
    seq = loader.construct_sequence(node)
    return Path(*seq)


# Teach PyYAML how to rehydrate the PosixPath objects we write out in configs.
yaml.SafeLoader.add_constructor(
    "tag:yaml.org,2002:python/object/apply:pathlib.PosixPath",
    posixpath_constructor,
)


PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "data"
CONFIG_PATH = PROJECT_ROOT / "config"
RUNS_PATH = PROJECT_ROOT / "runs"


def _load_config(config_name):
    """Load the yaml at ``config/<config_name>.yaml`` and stash the stem."""
    config_file = config_name if config_name.endswith('.yaml') else f"{config_name}.yaml"
    with open(CONFIG_PATH / config_file, "r") as f:
        config = yaml.safe_load(f)
    config['config_name'] = config_name
    return config


def _check_conditional(config):
    """The CVAE needs measured EE positions: episode libraries and the hardware trainers."""
    if not cond_fields(config):
        return
    policy = config.get('closed_loop', {}).get('policy')
    if 'data' not in config or policy not in ('hardware', 'hardware_offline'):
        raise ValueError("vae.conditional needs a data: block (episode libraries record ee_pos) "
                         f"and closed_loop.policy hardware | hardware_offline, got {policy!r}")
    if config['vae'].get('cond_normalize', False):
        n = len(cond_fields(config))
        if len(config['vae'].get('cond_low') or []) != n or len(config['vae'].get('cond_high') or []) != n:
            raise ValueError(f'vae.cond_normalize needs cond_low and cond_high with {n} values (one per cond_fields)')


def is_dreamer_config(config):
    """``trans.model: dreamer``: the filtering RSSM of src/model/dreamer_rssm.py (default ``rssm``, the window model)."""
    model = config['trans'].get('model', 'rssm')
    if model not in ('rssm', 'dreamer'):
        raise ValueError(f"trans.model must be rssm | dreamer, got '{model}'")
    return model == 'dreamer'


def _check_dreamer(config):
    """What the Dreamer model supports (src/model/dreamer_rssm.py, src/dreamer_trainer.py)."""
    dreamer = is_dreamer_config(config)
    if dreamer != (config['loss'].get('loss_type') == 'dreamer'):
        raise ValueError('trans.model: dreamer and loss.loss_type: dreamer go together')
    if not dreamer:
        return
    if cond_fields(config):
        raise ValueError('the Dreamer model takes the robot state as an observation (trans.proprio_obs_fields), '
                         'not as a CVAE condition: set vae.conditional False')
    if len(config_views(config)) > 1:
        raise ValueError('the Dreamer model is single-camera (no vae.views)')
    policy = config.get('closed_loop', {}).get('policy')
    if 'data' not in config or policy not in ('hardware', 'hardware_offline'):
        raise ValueError("the Dreamer model trains on episode libraries (a data: block) with "
                         f"closed_loop.policy hardware | hardware_offline, got {policy!r}")
    if config['trans']['past_length'] != 1 or config['trans']['pred_length'] != 1:
        raise ValueError('the Dreamer model has no windows: set trans.past_length 1 and pred_length 1 '
                         '(sequence length is train.seq_len)')


def _build_model(config, device):
    """Instantiate the world model from config: the Dreamer-style filtering RSSM with ``trans.model: dreamer``,
    otherwise the window model."""
    if is_dreamer_config(config):
        from src.model.dreamer_rssm import DreamerRSSM
        trans = config['trans']
        return DreamerRSSM(
            enc_latent_size=config['vae']['enc_latent_size'],
            stochastic_size=trans['stochastic_size'],
            deterministic_size=trans['deterministic_size'],
            hidden_size=trans.get('hidden_size', 200),
            control_size=trans['control_size'],
            conv_params=config['vae'],
            device=device,
            min_std=config['vae'].get('min_std', 0.1),
            proprio_fields=trans.get('proprio_obs_fields'),
            proprio_low=trans.get('proprio_low'),
            proprio_high=trans.get('proprio_high'),
        )
    vae = config['vae']
    views = config_views(config)
    # Extra cameras (vae.views): same model with a per-view encoder/decoder
    multiview = ({'views': views, 'cond_per_head': vae.get('cond_per_head', False),
                  'view_latent_sizes': vae.get('view_latent_sizes')} if len(views) > 1 else {})
    return (MultiViewRSSME2C if multiview else RSSME2C)(
        enc_latent_size=config['vae']['enc_latent_size'],
        stochastic_size=config['trans']['stochastic_size'],
        deterministic_size=config['trans']['deterministic_size'],
        control_size=config['trans']['control_size'],
        past_length=config['trans']['past_length'],
        pred_length=config['trans']['pred_length'],
        conv_params=config['vae'],
        device=device,
        output_uncertainty=(
            config['loss']['loss_type'] == 'uncertainty'
            or 'rssm' in config['loss']['loss_type']
        ),
        cond_size=len(cond_fields(config)),
        cond_normalize=vae.get('cond_normalize', False),
        cond_low=vae.get('cond_low'),
        cond_high=vae.get('cond_high'),
        **multiview,
    )


def _build_trainer(dataset, model, config, device):
    """Pick the right trainer based on ``config['closed_loop']['policy']``."""
    if config.get('closed_loop', {}).get('closed_loop', False):
        policy_type = config['closed_loop'].get('policy', None)
        if is_dreamer_config(config):
            from src.dreamer_trainer import DreamerHardwareOfflineTrainer, DreamerHardwareTrainer
            if policy_type == 'hardware_offline':
                return DreamerHardwareOfflineTrainer(dataset, model, config, device)
            if policy_type == 'hardware':
                return DreamerHardwareTrainer(dataset, model, config, device)   # robot eval (train.eval_only)
            raise NotImplementedError(f'Dreamer model: closed_loop.policy {policy_type!r} is not ported '
                                      f'(hardware_offline | hardware)')
        if policy_type == 'random':
            return ClosedLoopRandomTrainer(dataset, model, config, device)
        if policy_type in ('informative', 'maxdyn', 'pixel', 'eig', 'goal'):
            return ClosedLoopInformativeTrainer(dataset, model, config, device)
        if policy_type == 'hardware':
            return ClosedLoopHardwareTrainer(dataset, model, config, device)
        if policy_type == 'hardware_offline':
            return HardwareOfflineTrainer(dataset, model, config, device)
        raise NotImplementedError(f'Policy type "{policy_type}" not supported!')
    return RSSMPretrainer(dataset, model, config, device)


def _has_env(trainer):
    """Planner rollouts need an env; the offline RSSMPretrainer has none."""
    return getattr(trainer, 'env', None) is not None


def _save_checkpoint(trainer, config):
    """Resumable checkpoint (train.resume), for the trainers that support it."""
    if config['train']['save'] and trainer.supports_resume:
        trainer.save_checkpoint(config['run_path'])


def _save_on_exit(trainer, config_save, config, start_time, reason):
    """Shared save-and-maybe-eval path used by all exit branches of ``main``."""
    if not config['train']['save']:
        print(f'{reason}, ending training (save=False)')
        return
    config_save['runtime'] = format_time(time.perf_counter() - start_time)
    trainer.save(config_save, config['run_path'])
    _save_checkpoint(trainer, config)
    if config['train']['eval'] and _has_env(trainer) and not trainer.interrupted:
        trainer.evaluate(config['run_path'])
    print(f'\n{reason}, saving current checkpoint')


def main():
    start_time = time.perf_counter()
    print('*** STARTING ***\n')

    parser = argparse.ArgumentParser(description='data4wm training entry point')
    parser.add_argument(
        '--config',
        type=str,
        default='configs_final/button_eig_0',
        help='Name of the config file under config/ (with or without .yaml).',
    )
    args = parser.parse_args()

    config_name = args.config
    config = _load_config(config_name)
    _check_conditional(config)
    check_views(config)
    _check_dreamer(config)
    set_seed(config.get('seed', 0))
    config_save = copy.deepcopy(config)

    # Run path
    run_path = build_run_path(config, config_name, RUNS_PATH)
    config['run_path'] = run_path

    # Device
    if 'cuda' in config['train']['device']:
        assert torch.cuda.is_available(), (
            f"{config['train']['device']} selected in {config_name}, but is unavailable!"
        )
    device = torch.device(config['train']['device'])

    # Hardware scan dataset: generate it on the robot if missing (or forced),
    # otherwise reuse the saved one like any other dataset. Not with a data:
    # block -- episode libraries are recorded separately with src.collect.
    scan_cfg = config.get('scan')
    if scan_cfg is not None and 'data' not in config:
        dataset_file = (DATA_PATH / config['train']['dataset'].split('_')[0]
                        / f"{config['train']['dataset']}.pt")
        if scan_cfg.get('force_new', False) or not dataset_file.exists():
            from src.data_gen.gen_scan import generate_scan_dataset
            reason = 'force_new set' if scan_cfg.get('force_new', False) else 'no saved scan found'
            print(f"Generating scan dataset ({reason}): {dataset_file}\n")
            generate_scan_dataset(
                scan_cfg, config['train']['dataset'],
                past_length=config['trans']['past_length'],
                pred_length=config['trans']['pred_length'],
                hw_cfg=config.get('hardware'),
            )
        else:
            print(f"Reusing saved scan dataset: {dataset_file}\n")

    # Dataset (also fills in derived image/control shapes): episode libraries
    # with a data: block, otherwise the pre-windowed train.dataset file
    if 'data' in config:
        print(f"Loading episode libraries: {[l if isinstance(l, str) else l['name'] for l in config['data']['libraries']]}\n")
        dataset_cls = MultiViewSequenceDataset if len(config_views(config)) > 1 else SequenceDataset
        dataset = dataset_cls(config)
    else:
        print(f"Loading dataset: {config['train']['dataset']}\n")
        dataset = E2CDataset(config)
    config['vae']['in_image_shape'] = dataset.in_img_shape
    num_out_channels = config['vae']['in_image_shape'][0] // config['trans']['past_length']
    config['vae']['out_image_shape'] = (num_out_channels, *config['vae']['in_image_shape'][1:])
    if 'control_size' not in config['trans']:
        config['trans']['control_size'] = dataset.control_size

    # Model (from scratch or checkpoint)
    model = _build_model(config, device)
    load_path = config['train'].get('load_path', None)
    # train.resume: continue load_path's run from its checkpoint.pt (model, optimizer,
    # loss history, epoch, replay buffer); plain load_path only starts from its weights
    resume = config['train'].get('resume', False)
    if resume and load_path is None:
        raise ValueError('train.resume needs train.load_path (the run directory to continue)')
    warm_start_path = config['train'].get('warm_start_path')
    if load_path is None and warm_start_path:
        # Extra cameras on a trained single-camera model (src.model.multiview.warm_start)
        warm_start(model, warm_start_path, config)
    elif warm_start_path:
        print(f'train.warm_start_path ignored: the weights come from train.load_path\n')
    if load_path is None:
        print('Training model from scratch\n' if not warm_start_path else
              f'Training model from the warm start ({warm_start_path})\n')
        config['run_path'].mkdir(parents=True, exist_ok=True)
        config_save['load_path'] = config['run_path']
        curr_epoch = 0
    else:
        load_path = load_path.split("model.pt")[0] if load_path.endswith('model.pt') else load_path
        config['run_path'] = PROJECT_ROOT / Path(load_path)
        config_save['load_path'] = config['run_path']
        curr_epoch = 0
        if resume:
            checkpoint_path = config['run_path'] / 'checkpoint.pt'
            if not checkpoint_path.exists():
                raise FileNotFoundError(f'train.resume: no {checkpoint_path} (written every train.checkpoint_freq '
                                        f'epochs and on exit when train.save is True)')
        else:
            model_path = load_path + '/model.pt'
            model.load_state_dict(torch.load(model_path))
            with open(config['run_path'] / 'config.yaml', "r") as f:
                loaded_config = yaml.safe_load(f)
            curr_epoch = loaded_config['train']['num_epochs']
            print(f'Loading model from checkpoint: {model_path} at epoch {curr_epoch}\n')

    # Trainer
    trainer = _build_trainer(dataset, model, config, device)
    if config.get('closed_loop', {}).get('closed_loop', False):
        config_save['env_interactions'] = trainer.num_env_inters
        config_save['train_interactions'] = trainer.num_train_inters
    trainer.curr_epoch = curr_epoch
    if resume:
        if not trainer.supports_resume:
            raise ValueError(f'train.resume is only supported by the hardware trainers, '
                             f'not {type(trainer).__name__}')
        trainer.load_checkpoint(checkpoint_path)

    if config['train'].get('eval_only', False):
        print('*** EVAL ONLY ***')
        eval_steps = getattr(trainer, 'eval_num_rollout_steps', 100)
        saved_state = trainer.evaluator.visualize_planner(
            trainer, config['run_path'], max_steps=eval_steps, closed_loop=True
        )
        torch.save(saved_state, config['run_path'] / 'eval_saved_state.pt')
        print('\n*** DONE ***')
        return

    # Train, save, and evaluate
    try:
        trainer.learn()
        config_save['runtime'] = format_time(time.perf_counter() - start_time)
        if config['train']['save']:
            trainer.save(config_save, config['run_path'])
        _save_checkpoint(trainer, config)
        if not _has_env(trainer):
            # Offline training: evaluate on the robot afterwards with a closed-loop
            # config that sets train.load_path to this run and eval_only: True
            print(f"\nOffline training done; no env to evaluate in. Model: {config['run_path']}")
        elif trainer.interrupted:
            # Paused with Ctrl-C: continue later with train.resume: True
            print(f"\nTraining paused after {trainer.epochs_done}/{trainer.num_epochs} epochs; "
                  f"skipping the robot eval. Resume with train.load_path: {config['run_path']} and train.resume: True")
        else:
            if config['train']['eval']:
                trainer.evaluate(config['run_path'])
            saved_state = trainer.evaluator.visualize_planner(
                trainer, config['run_path'], max_steps=150, closed_loop=True
            )
            torch.save(saved_state, config['run_path'] / 'eval_saved_state.pt')
    except KeyboardInterrupt:
        _save_on_exit(trainer, config_save, config, start_time, 'Manual interrupt occured')
    except Exception:
        print('\n\n'); traceback.print_exc(); print('\n\n')
        _save_on_exit(trainer, config_save, config, start_time, 'Exception occured')

    print('\n*** DONE ***')


if __name__ == '__main__':
    main()
