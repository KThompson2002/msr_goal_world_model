"""
Trainers for data4wm world models.

This module contains:

- :class:`BaseTrainer` -- shared optimizer/plotter/evaluator wiring.
- :class:`RSSMPretrainer` -- offline (open-loop) pretraining of the RSSM on a
  fixed dataset produced by ``src/data_gen/gen_fetch.py``.
- :class:`ClosedLoopRandomTrainer` -- online closed-loop baseline that collects
  rollouts with uniform random actions.
- :class:`ClosedLoopInformativeTrainer` -- online closed-loop trainer that
  picks actions via CEM over the learned latent belief model. Implements the
  two objectives from the paper (see :meth:`rollout_info_gain_decoded_batch`):
  pixel information gain (``policy='informative'``, equiv. ``eig``) and
  dynamics information gain (``policy='maxdyn'``).
- :class:`ClosedLoopHardwareTrainer` -- stub preserved so ``main.py`` can route
  ``policy='hardware'``; the actual hardware implementation lives outside this
  repo.

Authors: Jared Berry
"""
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
import yaml
from tqdm import tqdm

gym.register_envs(gymnasium_robotics)
os.environ.setdefault('MUJOCO_GL', 'egl')

from src.data_gen.gen_fetch import (
    env_to_aspace,
    meta_world_envs,
    name_to_env,
    process_image,
)
from src.eval import Evaluator, Plotter
from src.model.loss import RSSMLoss
from src.preprocess import data_cfg_with_defaults, preprocess, preprocess_np, to_tensor
from src.replay_buffer import ReplayBuffer
from src.utils import cond_fields, set_seed, cond_state


PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "data"
CONFIG_PATH = PROJECT_ROOT / "config"
RUNS_PATH = PROJECT_ROOT / "runs"


class BaseTrainer():
    """
    Base trainer wiring common to all training loops.

    Args:
        dataset: Torch dataset object that can be split into train/test sets.
        model: World model instance (currently :class:`RSSME2C`).
        config: Loaded yaml config dict with ``train`` / ``vae`` / ``trans`` /
            ``loss`` / ``closed_loop`` sections.
        device: Torch device object.
        prints: Whether to print the closed-loop training stats banner.
    """
    def __init__(self, dataset, model, config, device, prints=True):
        # Split into training and test sets: by episode for episode libraries
        # (overlapping windows of one episode would leak across a random split)
        if hasattr(dataset, 'episode_split'):
            self.dataset, test_dataset = dataset.episode_split()
            train_size, test_size = len(self.dataset), len(test_dataset)
        else:
            train_size = int(len(dataset) * config['train']['train_ratio'])
            test_size = len(dataset) - train_size
            self.dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

        self.num_epochs = config['train']['num_epochs']
        self.batch_size = config['train']['batch_size']
        self.in_image_shape = config['vae']['in_image_shape']
        self.out_image_shape = config['vae']['out_image_shape']
        self.device = device
        self.config = config
        if config['closed_loop']['closed_loop']:
            # Derived training-volume stats -- kept as attributes so they can
            # be logged back into the saved config at the end of training.
            self.num_updates = self.num_epochs * config['closed_loop']['num_batches']
            self.num_train_inters = self.batch_size * self.num_updates
            self.num_env_inters = self.num_epochs * config['closed_loop']['num_rollout_steps']
            # num_batches * num_epochs * batch_size        -- gradient-step training interactions
            # num_rollout_steps * num_epochs               -- real environment interactions
            # num_rollout_steps * num_epochs * cem_iters * num_action_samples -- total (real+imagined)
            if prints:
                print(
                    f"Closed-loop training: \n"
                    f"- Total final training interactions: {self.num_train_inters}\n"
                    f"- Total environment interactions collected: {self.num_env_inters}\n"
                    f"- Gradient updates (training iters / batch size): {self.num_updates}\n"
                    f"- Replay buffer capacity: {config['closed_loop']['buffer_capacity']}\n"
                    f"- Rollout steps per epoch: {config['closed_loop']['num_rollout_steps']}\n"
                )
        else:
            print(f"Train size: {train_size}        Test size: {test_size}\n")

        set_seed(config.get('seed', 0))
        self.model = model
        model.to(device)
        self.model_optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config['trans']['alpha'],
            weight_decay=config['trans']['weight_decay'],
            eps=float(config['trans'].get('adam_eps', 1e-8)),   # Dreamer configs: 1e-5 (DreamerV2)
        )
        self.policy = None  # kept for forward-compat with hardware trainer

        # Loss criterion. Only RSSMLoss survives after the legacy E2C cleanup;
        # the ``rssm`` and ``uncertainty`` tags are both routed here because
        # their distinction is baked into the RSSM decoder, not the loss.
        loss_type = config['loss'].get('loss_type', None)
        if loss_type in ('rssm', 'uncertainty'):
            self.model_criterion = RSSMLoss(config['train']['num_epochs'], config['loss'])
        elif loss_type == 'dreamer':   # trans.model: dreamer (src/model/dreamer_rssm.py)
            from src.model.dreamer_rssm import DreamerLoss
            self.model_criterion = DreamerLoss(config['train']['num_epochs'], config['loss'])
        else:
            raise NotImplementedError(f'Loss type "{loss_type}" not supported!')

        # Live plotting + optional test-set evaluator
        self.plotter = Plotter(config['train']['render'], config['train']['plot_freq'])
        if config['train']['eval']:
            self.evaluator = Evaluator(
                self.model,
                test_dataset,
                batch_size=config['train']['batch_size'],
                device=config['train']['device'],
                dataset_name=config['train']['dataset'],
            )
        self.curr_epoch = 0
        # Checkpoints (train.checkpoint_freq / train.resume; hardware trainers)
        self.start_epoch = 0        # first epoch learn() runs (set by load_checkpoint)
        self.epochs_done = 0        # epochs finished; what a checkpoint resumes from
        self.interrupted = False    # learn() ended on Ctrl-C (main skips the final eval)
        self.checkpoint_freq = int(config['train'].get('checkpoint_freq', 0))

    supports_resume = False         # trainers whose learn() continues from start_epoch
    CHECKPOINT_NAME = 'checkpoint.pt'

    def save_checkpoint(self, run_path=None):
        """
        Write everything needed to continue training to ``run_path/checkpoint.pt``:
        model, optimizer, loss history, RNG states and the epochs finished, plus
        the trainer's own state (:meth:`_checkpoint_extra`). No AMP loss scaler:
        the hardware train() starts a fresh one every epoch anyway.
        """
        run_path = Path(run_path or self.config['run_path'])
        run_path.mkdir(parents=True, exist_ok=True)
        state = {
            'epoch': self.epochs_done,
            'num_epochs': self.num_epochs,
            'model': self.model.state_dict(),
            'optimizer': self.model_optimizer.state_dict(),
            'plotter': self.plotter.state_dict(),
            'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                    'torch': torch.get_rng_state(),
                    'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
            **self._checkpoint_extra(),
        }
        path = run_path / self.CHECKPOINT_NAME
        tmp = path.with_name(path.name + '.tmp')
        torch.save(state, tmp)
        os.replace(tmp, path)   # a kill mid-save leaves the previous checkpoint intact
        print(f'Saved checkpoint to {path} ({self.epochs_done}/{self.num_epochs} epochs done)')

    def load_checkpoint(self, path):
        """Restore a :meth:`save_checkpoint` file; learn() then continues from its epoch."""
        state = torch.load(path, map_location='cpu', weights_only=False)
        self.model.load_state_dict(state['model'])
        self.model_optimizer.load_state_dict(state['optimizer'])
        self.plotter.load_state_dict(state['plotter'])
        self._restore_extra(state)
        rng = state['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        if rng['cuda'] is not None and torch.cuda.is_available() and len(rng['cuda']) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(rng['cuda'])
        self.start_epoch = self.epochs_done = self.curr_epoch = state['epoch']
        print(f"Resuming from {path}: {state['epoch']}/{self.num_epochs} epochs done")
        if state['num_epochs'] != self.num_epochs and self.config['loss'].get('kld_anneal_mode') == 'linear':
            print(f"Warning: train.num_epochs changed from {state['num_epochs']} to {self.num_epochs}; "
                  f"the linear KL anneal (beta * (epoch+1) / num_epochs) is rescaled from here on")
        if state['epoch'] >= self.num_epochs:
            print(f'Warning: all {self.num_epochs} epochs are done; raise train.num_epochs to train further')

    def _checkpoint_extra(self):
        """Trainer-specific checkpoint entries (merged into the checkpoint dict)."""
        return {}

    def _restore_extra(self, state):
        """Restore what :meth:`_checkpoint_extra` saved."""
        pass

    def _end_epoch(self, epoch):
        """Mark ``epoch`` finished and write the periodic checkpoint (train.checkpoint_freq)."""
        self.epochs_done = epoch + 1
        if (self.checkpoint_freq > 0 and self.config['train']['save']
                and self.epochs_done % self.checkpoint_freq == 0):
            self.save_checkpoint()

    def collect_rollouts(self, *args, **kwargs):
        pass

    def train(self, *args, **kwargs):
        pass

    def learn(self, *args, **kwargs):
        pass

    def evaluate(self, run_path):
        """Evaluate model and output figures to run directory."""
        print('\n*** EVAL ***\n')
        self.model.eval()
        self.evaluator.visualize_planner(self, run_path, max_steps=50, closed_loop=True)

    def save(self, config_save, run_path, model_name='model.pt'):
        """Save model + config (and policy, if any) to ``run_path``."""
        self.plotter.save(run_path)

        try:
            filepath = run_path / model_name
            print(f'Saved model to {filepath}')
            torch.save(self.model.state_dict(), filepath)
        except Exception as e:
            print(e)
            print('Exception occured, saved model to current directory')
            torch.save(self.model.state_dict(), model_name)

        if self.policy is not None:
            policy_name = 'policy.pt'
            try:
                filepath = run_path / policy_name
                print(f'Saved policy to {filepath}')
                torch.save(self.policy.state_dict(), filepath)
            except Exception as e:
                print(e)
                print('Exception occured, saved policy to current directory')
                torch.save(self.policy.state_dict(), policy_name)

        try:
            yaml_name = 'config.yaml'
            yaml_path = run_path / yaml_name
            print(f'Saved config to {yaml_path}')
            with open(yaml_path, 'w') as f:
                yaml.dump(config_save, f, sort_keys=False, default_flow_style=False)
        except Exception as e:
            print(e)
            print('Exception occurred, saved config to current directory')
            with open(yaml_name, 'w') as f:
                yaml.dump(config_save, f, sort_keys=False, default_flow_style=False)


class RSSMPretrainer(BaseTrainer):
    """
    Offline pretraining of the RSSM on a fixed ``E2CDataset`` (no environment
    interaction, no replay buffer). Intended as a warm start before closed-loop
    training; see the ``closed_loop: False`` configs in ``config/configs_*``.
    """
    def __init__(self, dataset, model, config, device):
        super().__init__(dataset, model, config, device)

    def train(self):
        train_loader = torch.utils.data.DataLoader(
            self.dataset, batch_size=self.batch_size, shuffle=True
        )

        print('\nBeginning Training:')
        epoch_loss = 0.0
        pbar = tqdm(range(self.num_epochs), desc="Training")
        for epoch in pbar:
            total_loss = 0.0

            for x, x_next, u in train_loader:
                x, x_next, u = x.to(self.device), x_next.to(self.device), u.to(self.device)
                x = x.reshape(x.shape[0], -1, *self.in_image_shape[1:])    # Stack obs history in channel dim

                # Forward pass
                train_return = self.model(x, x_next, u)
                train_return['x'] = x[:, -self.out_image_shape[0]:] # Only compute loss with current frame, not history
                train_return['x_next'] = x_next

                # Compute loss and backprop
                loss, loss_return = self.model_criterion(train_return, epoch)
                self.plotter.log(loss_return)
                self.model_optimizer.zero_grad()
                loss.backward()
                self.model_optimizer.step()

                if torch.isnan(loss):
                    print("NaN loss encountered, stopping training.")
                    break

                total_loss += loss.item() * x.size(0)

            epoch_loss = total_loss / len(train_loader.dataset)
            pbar.set_postfix({
                'Epoch': epoch+1,
                'Epoch Loss': f"{epoch_loss:.4f}"})

        pbar.close()

    def learn(self):
        self.train()


class ClosedLoopRandomTrainer(BaseTrainer):
    """
    Online closed-loop trainer that collects rollouts with uniform random
    actions. Serves as the random-policy baseline and as the base class for
    the CEM-based informative trainer below.
    """
    def __init__(self, dataset, model, config, device, prints=True):
        super().__init__(dataset, model, config, device, prints=prints)
        self.num_rollout_steps = config['closed_loop']['num_rollout_steps']
        self.num_batches = config['closed_loop']['num_batches']
        self.pred_length = config['trans'].get('pred_length', 3)   # How long to predict ahead in network
        self.plan_horizon = config['closed_loop'].get('plan_horizon', self.pred_length)   # How long to imagine rollouts
        self.hardware = config['closed_loop'].get('hardware', False)
        self.meta_ts = 1
        assert self.batch_size < config['closed_loop']['buffer_capacity'], \
            'Batch size must be < buffer capacity!'
        if self.num_rollout_steps <= self.num_batches * self.batch_size:
            print(
                f"Warning: num_rollout_steps ({self.num_rollout_steps}) <= "
                f"num_batches * batch_size ({self.num_batches * self.batch_size}).\n"
                f"This may lead to inefficient training, as the probability of "
                f"'double counting' samples in a single epoch is high."
            )

        # Initialize environment
        env_name = config['train']['dataset'].split('_')[0]
        self.env_name = env_name
        if env_name in meta_world_envs:
            # Camera name is baked into the dataset filename: "<env>_gripper_*"
            # uses gripperPOV, "<env>_isom_*" uses corner3. Default to corner3
            # so the original legacy ``<env>_<N>k`` datasets remain loadable.
            camera_name = 'corner3'
            if 'isom' in config['train']['dataset']: camera_name = 'corner3'
            if 'gripper' in config['train']['dataset']: camera_name = 'gripperPOV'
            # NOTE: Set line 153 of metaworld/sawyer_xyz_env.py max_path_length to 5000
            # to run the long horizons we use during data collection.
            self.env = gym.make(
                'Meta-World/MT1', max_episode_steps=5000,
                env_name=name_to_env[env_name], render_mode='rgb_array',
                camera_name=camera_name,
            )
            if config['train']['dataset'].split('_')[-1][:-1] == '2':
                self.meta_ts = 4
        else:
            self.env = gym.make(name_to_env[env_name], render_mode="rgb_array") if not self.hardware else None
            self.meta_ts = 1
        self.env_continuous = (env_to_aspace.get(env_name, 'continuous') == 'continuous')
        self.past_length = config['trans']['past_length']
        self.obj_fun = config['closed_loop'].get('policy', None)

        # Initialize replay buffer
        self.replay_buffer = ReplayBuffer(
            self.in_image_shape,
            model.control_size,
            config['closed_loop']['buffer_capacity'],
            device,
            config,
        )
        assert self.num_rollout_steps <= self.replay_buffer.capacity, \
            'Steps per rollout should be <= buffer_capacity!'

        # [x, y, z, gripper, x_obj, y_obj, z_obj, reward, xdot, ydot, zdot, gripper_vel]
        num_states_to_save = 12
        self.saved_state = torch.zeros(
            (self.num_epochs * self.num_rollout_steps, num_states_to_save), device='cpu'
        )

    def save(self, config_save, run_path):
        """Save model + config and any extra state tensors collected online."""
        super().save(config_save, run_path)
        if hasattr(self, 'saved_state'):
            try:
                filepath = run_path / 'training_states.pt'
                print(f'Saved state tensor to {filepath}')
                torch.save(self.saved_state, filepath)
            except Exception as e:
                print(e)
                print('Exception occured, saved state tensor to current directory')
                torch.save(self.saved_state, 'training_states.pt')
        if hasattr(self, 'costs_rollout'):
            try:
                filepath = run_path / 'costs_rollout_500.pt'
                print(f'Saved costs rollout tensor to {filepath}')
                torch.save(self.costs_rollout, filepath)
            except Exception as e:
                print(e)
                print('Exception occured, saved costs rollout tensor to current directory')
                torch.save(self.costs_rollout, 'costs_rollout.pt')

    def collect_rollouts(self, epoch):
        """Collect ``num_rollout_steps`` (image, action, next_image) transitions
        with random actions and push them into ``self.replay_buffer``.
        """
        self.model.eval()
        obs, _ = self.env.reset()
        frame_buffer = []
        act_buffer = []
        idx = 0

        while idx < self.num_rollout_steps:
            # Render current frame
            curr_img = process_image(self.env.render(), self.evaluator.dataset_name).permute(2, 0, 1)
            if len(frame_buffer) == 0:
                frame_buffer.append(curr_img)

            # Sample and take action
            if self.env_name in meta_world_envs:
                act = np.random.uniform(
                    low=5.0 * self.env.action_space.low,
                    high=5.0 * self.env.action_space.high,
                    size=self.env.action_space.shape,
                ).astype(self.env.action_space.dtype)
            else:
                act = self.env.action_space.sample()
            env_act = act
            if not self.env_continuous:
                env_act = int(env_act.item())
            act_buffer.append(torch.from_numpy(act).to(self.device))
            for _ in range(self.meta_ts):
                next_obs, rew, done, _, _ = self.env.step(env_act)
            self.saved_state[epoch*self.num_rollout_steps + idx] = torch.as_tensor(
                [*next_obs[0:7], rew, *env_act], device='cpu'
            )

            # Slide frame history forward by one
            if len(frame_buffer) == self.past_length + self.pred_length:
                frame_buffer.pop(0)
                act_buffer.pop(0)
            next_image = process_image(self.env.render(), self.evaluator.dataset_name).permute(2, 0, 1)
            frame_buffer.append(next_image)

            # Add sample to replay buffer once we have enough context
            if len(frame_buffer) == self.past_length + self.pred_length:
                if self.env_continuous:
                    act_add = torch.stack(
                        [a for a in act_buffer[self.past_length-1:self.past_length-1+self.pred_length]]
                    )
                else:
                    act_add = act_buffer[self.past_length-1:self.past_length-1+self.pred_length].unsqueeze(-1)

                self.replay_buffer.add(
                    img=torch.stack(frame_buffer[0:self.past_length], dim=0),
                    action=act_add,
                    reward=rew,
                    next_img=torch.stack(frame_buffer[self.past_length:(self.past_length+self.pred_length)], dim=0),
                    done=done,
                )
                idx += 1
        self.model.train()

    def train(self, epoch):
        """One epoch worth of gradient updates over samples from the replay buffer."""
        total_model_loss = 0.0
        for i in range(self.num_batches):
            x, u, r, x_next, done, _ = self.replay_buffer.sample(self.batch_size)
            x, x_next, u = x.to(self.device), x_next.to(self.device), u.to(self.device)

            train_return = self.model(x, x_next, u)
            train_return['x'] = x
            train_return['x_next'] = x_next

            model_loss, loss_return = self.model_criterion(train_return, epoch)
            self.plotter.log(loss_return)
            self.model_optimizer.zero_grad()
            model_loss.backward()
            self.model_optimizer.step()

            # TODO: Raise exception
            if torch.isnan(model_loss):
                print("NaN loss encountered, stopping training.")
                break

            total_model_loss += model_loss.item() * x.size(0)

        avg_model_loss = total_model_loss / (self.batch_size*self.num_batches)
        return avg_model_loss

    def learn(self):
        model_loss = 0.0
        pbar = tqdm(range(self.curr_epoch, self.num_epochs), desc="Training")
        print("Initializing buffer with random rollouts...")
        warmup_rollouts = max(
            self.num_batches // self.num_rollout_steps,
            self.config['closed_loop']['buffer_capacity'] // self.num_rollout_steps,
        )
        for _ in range(warmup_rollouts):
            self.collect_rollouts(-1)
        start_epoch = self.curr_epoch
        for epoch in range(start_epoch, self.num_epochs):
            self.curr_epoch = epoch
            model_loss = self.train(epoch)

            pbar.set_postfix({
                'Epoch': epoch+1,
                'Model Loss': f"{model_loss:.4f}"})
            pbar.update(1)

            self.collect_rollouts(epoch)
            if hasattr(self, 'costs_rollout'):
                self.plotter.log({
                    'obj': self.costs_rollout[:(epoch+1)*self.num_rollout_steps]})
            if (epoch + 1) % 50 == 0:
                self.model.eval()
                if self.config['train']['eval']:
                    self.evaluate(self.config['run_path'])
                self.model.train()
            if (epoch + 1) % 100 == 0:
                if self.config['train']['save']:
                    super().save(self.config, self.config['run_path'], model_name=f'model_epoch{epoch+1}.pt')

        pbar.close()


class ClosedLoopInformativeTrainer(ClosedLoopRandomTrainer):
    """
    Closed-loop trainer that selects actions by maximizing an information-gain
    objective over CEM-sampled action sequences. See
    :meth:`rollout_info_gain_decoded_batch` for the two objective variants.
    """
    def __init__(self, dataset, model, config, device, prints=True):
        super().__init__(dataset, model, config, device, prints=prints)
        self.closed_cfg = config.get('closed_loop', {})
        self.uses_rssm = hasattr(self.model, 'rssm_step') and hasattr(self.model, 'post')
        self.epochs_warmup = config['closed_loop'].get('epochs_warmup', 3)

        # CEM params
        self.num_action_samples = self.closed_cfg.get('samples', 100)
        self.elite_frac = self.closed_cfg.get('elite_frac', 0.1)
        self.cem_iters = self.closed_cfg.get('iters', 3)
        self._init_cem_mu_sig()
        self.alpha = self.closed_cfg.get('alpha', 0.7)
        self.plan_horizon = self.closed_cfg.get('plan_horizon', self.pred_length)
        self.costs_rollout = torch.zeros(
            (self.num_epochs * self.num_rollout_steps, self.num_action_samples),
            device=self.device,
        )
        self.goal_image = None

        goal_path = self.closed_cfg.get('goal_image_path', None)
        if self.obj_fun == 'goal':
            self._load_goal_image(goal_path)

        # self.eval_num_rollout_steps = config['closed_loop'].get('eval_num_rollout_steps',
                                                                # self.num_rollout_steps)

    def _load_goal_image(self, goal_path):
        """Encode a single goal image into a cached posterior (mu_g, log_var_g).

        Uses the same ``process_image`` pipeline as ``collect_rollouts`` so the
        goal lands in the same distribution as the frames it will be compared
        against (the single biggest silent-bug risk here).
        """
        import imageio.v3 as iio
        if self.model.cond_size:
            raise NotImplementedError('goal objective with vae.conditional needs a goal EE position too')
        # Resolve relative paths against the project root for ergonomics.
        goal_file = Path(goal_path)
        if not goal_file.is_absolute():
            goal_file = PROJECT_ROOT / goal_file
        if not goal_file.exists():
            raise FileNotFoundError(f"goal_image_path not found: {goal_file}")

        raw = iio.imread(str(goal_file))                                    # H x W x 3 (uint8)
        if raw.ndim == 3 and raw.shape[2] == 4:
            raw = raw[..., :3]                                              # drop alpha if present
        g = process_image(raw, self.evaluator.dataset_name).permute(2, 0, 1)  # [3, H, W]
        with torch.no_grad():
            mu_g, log_var_g, _ = self.model.encode_posterior(
                g[None, None].to(self.device)                               # [1, 1, 3, H, W]
            )
        self.mu_goal = mu_g[:, -1].detach()                                 # [1, Z]
        self.log_var_goal = log_var_g[:, -1].detach()                       # [1, Z]
        print(f"[goal] loaded {goal_file.name}; encoded to latent of shape {tuple(self.mu_goal.shape)}")
        self.goal_image = g.detach().cpu()                                  # [3, H, W] for visualization
        print(f"[goal] loaded {goal_file.name}; encoded to latent of shape {tuple(self.mu_goal.shape)} ")

    def _init_cem_mu_sig(self):
        """
        Initialize a Gaussian distribution over action sequences
        """
        # Initialize mean
        cfg_val = self.closed_cfg.get('init_control', 'zero')
        if cfg_val == 'from_txt':
            print("Only 'zero' and 'random' init_control methods are currently supported. Defaulting to 'random'.")
            self.init_control = torch.stack([torch.from_numpy(self.env.action_space.sample()).to(self.device) for _ in range(self.plan_horizon)], dim=0)
        elif cfg_val == 'random':
            self.init_control = torch.stack([torch.from_numpy(self.env.action_space.sample()).to(self.device, torch.float32) for _ in range(self.plan_horizon)], dim=0)
            # self.init_control = torch.stack([torch.from_numpy(np.array([0.04, 0.04, 0.0, 0.0])).to(self.device, torch.float32) for _ in range(self.plan_horizon)], dim=0)
            # if self.env_name in meta_world_envs:
            #     # Scale to reasonable range for Meta-World envs
            #     self.init_control *= 2.0
        else:
            self.init_control = torch.zeros(self.plan_horizon, len(self.env.action_space.sample()), device=self.device)

        # Initialize variance
        self.sigma_init = self.closed_cfg.get('sigma_init', 0.5)
        self.sigma_min = self.closed_cfg.get('sigma_min', 0.05)     # Min value for clamping variance
        self.sigma = torch.ones_like(self.init_control, device=self.device) * self.sigma_init
        # self.sigma[:, -2] = self.sigma_init * 0.5   # Less variance on z-axis actions
        # self.sigma[:, -1] = self.sigma_init * 0.5   # No variance on gripper actions

    @staticmethod
    def _kl_diag_gaussian(mu_q, log_var_q, mu_p, log_var_p):
        """Analytic KL(q || p) for independent diagonal Gaussians.

        Intentionally duplicated with :meth:`src.model.loss.RSSMLoss.kl_divergence`
        so the two callers (training loss vs. online planning objective) stay
        decoupled; the user has explicitly asked that both implementations be
        preserved as-is.
        """
        return 0.5 * (
            log_var_p - log_var_q
            + (torch.exp(log_var_q) + (mu_q - mu_p) ** 2) / torch.exp(log_var_p)
            - 1
        ).sum(dim=-1)

    # Goal + exploration splits: objective -> its exploration term (scored by
    # goal_weight * z(-goal KL) + (1 - goal_weight) * z(exploration))
    MIXED_OBJECTIVES = {'goal_pixel': 'pixel', 'goal_informative': 'informative'}

    @staticmethod
    def _zscore(x, eps=1e-6):
        """Standardize across the CEM candidates (CEM only uses their ranking)."""
        x = x.float()
        return (x - x.mean()) / (x.std() + eps)

    def rollout_info_gain_decoded_batch(self, window, action_samples, t0_dist, cond_window=None):
        """Evaluate the per-trajectory information-gain objective under each
        candidate action sequence in ``action_samples``.

        ``cond_window`` ``[B, past_length, cond_size]`` is the measured
        condition of ``window`` (conditional model only); its last entry is
        held for every imagined step.

        Two variants (selected by ``self.obj_fun``):

        - ``'maxdyn'`` -- dynamics information gain; objective J_D is the KL
          between successive predictive priors under the RSSM transition
          model. Paper Eq. for J_D:
          ``KL( p(z_{t+1} | g(h_t, z_t, u_t))  ||  q(z_t | o_t) )``.
        - otherwise (``'informative' / 'eig'``) -- pixel information gain
          objective J_P, KL between the posterior on the next *decoded*
          observation and the predictive prior:
          ``KL( q(z_{t+1} | o_hat_{t+1})  ||  p(z_{t+1} | g(h_t, z_t, u_t)) )``.
        - ``'goal'`` -- minus the KL from the decoded posterior to the goal's.
        - ``'goal_mse'`` -- minus the pixel MSE between the one-step prediction
          ``decode(mu_p(h_0, z_t, u_0), c_t)`` and the decoded goal
          ``decode(mu_goal, c_goal)``; only the first action is scored.
        - ``'goal_pixel'`` / ``'goal_informative'`` -- both terms from the same
          rollout, each standardized across the candidates (so ``goal_weight``
          is its share of the ranking at any state):
          ``goal_weight * z(-goal KL) + (1 - goal_weight) * z(pixel | informative)``.
        """
        explore = self.MIXED_OBJECTIVES.get(self.obj_fun)   # None unless mixed
        next_step = getattr(self, 'goal_next_step', False)  # set by the hardware trainer only
        with torch.no_grad(), torch.cuda.amp.autocast():
            # TODO: Compare how learning architecture has changed, since mcar performace has decreased.
            B, T, A = action_samples.shape
            if t0_dist is None:
                mu_q, log_var_q, zs = self.model.encode_posterior(window, cond=cond_window)
            else:
                mu_q, log_var_q, zs = t0_dist
            c_t = cond_window[:, -1] if self.model.cond_size else None
            total_kl = torch.zeros(B, device=self.device)
            total_goal = torch.zeros(B, device=self.device)   # mixed objectives' goal KL

            h = torch.zeros(self.model.num_layers, B, self.model.deterministic_size, device=self.device)
            z = zs[:, -1] # take last timestep
            mu_q = mu_q[:, -1] # take last timestep
            log_var_q = log_var_q[:, -1] # take last timestep

            if self.obj_fun == 'goal_mse':
                # One step: decode the predicted prior mean after the first action and
                # compare it with the decoded goal (decoder vs decoder, so its blur cancels)
                _, _, mu_p, _ = self.model.rssm_step(h, z.unsqueeze(1), action_samples[:, 0], c_t)
                x_pred = self.model.decode(mu_p, c_t)
                x_pred = x_pred[0] if isinstance(x_pred, tuple) else x_pred   # uncertainty decoder
                return -((x_pred.float() - self.goal_recon.float()) ** 2).mean(dim=(1, 2, 3))
            # old way, preserves past_length of zs?
            # z = zs.repeat(B, 1, 1)
            # mu_q = mu_q.repeat(B, 1, 1)
            # log_var_q = log_var_q.repeat(B, 1, 1)
            # mu_t0 = mu_q[:, -1] # take last timestep
            # log_var_t0 = log_var_q[:, -1] # take last timestep

            for t in range(T):
                action = action_samples[:, t]
                # Prior from dynamics
                h, z_prior, mu_p, log_var_p = self.model.rssm_step(
                    h, z.unsqueeze(1), action, c_t
                    # h, zs, action
                )
                if self.obj_fun == 'maxdyn':
                    # Encourage dynamics change
                    # total_kl += self._kl_diag_gaussian(mu_p, log_var_p, mu_t0, log_var_t0).mean().item()
                    total_kl += self._kl_diag_gaussian(mu_p, log_var_p, mu_q, log_var_q) # .mean().item()
                    # if goal_active:
                    #     gkl = self._kl_diag_gaussian(
                    #         mu_p, log_var_p,
                    #         self.mu_goal.expand_as(mu_p),
                    #         self.log_var_goal.expand_as(log_var_p),
                    #     )-
                    #     if self.goal_kl_clamp is not None:
                    #         gkl = gkl.clamp(max=self.goal_kl_clamp)
                    #     total_goal += gkl
                    # compare with t0
                    mu_q = mu_p
                    log_var_q = log_var_p
                    z = self.model.reparameterize(mu_q, log_var_q)
                else:
                    # Decode prior to observation space
                    if self.model.output_uncertainty:
                        x_pred, x_pred_uncertainty = self.model.decode(z_prior, c_t)
                    else:
                        x_pred = self.model.decode(z_prior, c_t)

                    if self.past_length > 1:
                        window_frames = window[:, 1:]   # drop first frame
                        window = torch.cat([window_frames, x_pred.unsqueeze(1).detach()], dim=1)
                    else:
                        window = x_pred.detach()  # past_length==1, just use pred image
                    if self.model.cond_size:
                        # Imagined frame carries the held c_t
                        cond_window = torch.cat([cond_window[:, 1:], c_t.unsqueeze(1)], dim=1)
                    mu_post, log_var_post, zs = self.model.encode_posterior(window, cond=cond_window)
                    z = zs[:, -1]
                    mu_post = mu_post[:, -1]
                    log_var_post = log_var_post[:, -1]

                    # expected information gain - KL(q || p)
                    term = explore or self.obj_fun
                    if term == 'pixel':
                        total_kl += self._kl_diag_gaussian(mu_post, log_var_post, mu_q, log_var_q) # .mean(dim=-1)
                    elif term == 'informative':
                        total_kl += self._kl_diag_gaussian(mu_post, log_var_post, mu_p, log_var_p) # .mean(dim=-1)
                    elif term == 'goal':
                        total_kl += self._kl_diag_gaussian(mu_post, log_var_post, self.mu_goal.expand_as(mu_post), self.log_var_goal.expand_as(log_var_post))
                        # print(f"total_Kl is: {total_kl}")
                    else:
                        raise NotImplementedError(f"Objective function {self.obj_fun} not supported!")
                    if explore and (t == 0 or not next_step):
                        total_goal += self._kl_diag_gaussian(mu_post, log_var_post, self.mu_goal.expand_as(mu_post), self.log_var_goal.expand_as(log_var_post))
                    # Goal term: KL(re-encoded post || goal). post is the freshest belief in this branch.
                    log_var_q = log_var_post
                    if self.obj_fun == 'goal' and next_step:
                        break   # only the first step's goal KL is scored; the rest of the horizon can't change it

            goal_steps = 1 if next_step else T   # steps the goal KL was summed over
            if explore:
                info = total_kl / T  # Average info gain per step (per-candidate, shape [B])
                # Raw per-candidate terms for the eval plots; the standardized mix only ranks
                self.last_obj_terms = {'goal': total_goal / goal_steps, explore: info}
                w = self.goal_weight
                return w * self._zscore(-total_goal / goal_steps) + (1 - w) * self._zscore(info)
            if self.obj_fun == 'goal':
                # print(f"Info is: {info}")
                return -total_kl / goal_steps
            info = total_kl / T  # Average info gain per step (per-candidate, shape [B])

            return info

    def _sample_cem(self, frame_buffer, mu=None, sigma=None, cond_buffer=None):
        """``cond_buffer``: measured condition per frame of ``frame_buffer``
        (list of ``[cond_size]`` tensors; conditional model only)."""
        # Initialize CEM distribution
        if mu is None:
            mu = self.init_control.clone() # (plan_horizon, action_size)
        if sigma is None:
            sigma = self.sigma.clone() # (plan_horizon, action_size)
        act_low = torch.as_tensor(self.env.action_space.low, device=self.device, dtype=torch.float32)
        act_high = torch.as_tensor(self.env.action_space.high, device=self.device, dtype=torch.float32)
        if self.evaluator.dataset_name == 'pointmaze':
            # scale action bounds for pointmaze
            act_low *= 2.5
            act_high *= 2.5
        elif self.evaluator.dataset_name == 'mountaincar':
            act_low *= 1.5
            act_high *= 1.5
        elif self.env_name in meta_world_envs:
            act_low *= 5.0
            act_high *= 5.0
        cond_window = None
        if self.model.cond_size:
            cond_window = torch.stack(cond_buffer[-self.past_length:], dim=0).unsqueeze(0).to(self.device)
            cond_window = cond_window.repeat(self.num_action_samples, 1, 1)
        for _ in range(self.cem_iters):
            costs = torch.zeros(self.num_action_samples, device=self.device)
            # Sample action sequences from current distribution
            action_samples = torch.normal(
                mu.unsqueeze(0).repeat(self.num_action_samples, 1, 1),
                sigma.unsqueeze(0).repeat(self.num_action_samples, 1, 1)
            )
            # Clip to action space bounds
            action_samples = torch.clamp(action_samples, act_low, act_high)

            # Evaluate information gain for each sequence
            # window = torch.stack(frame_buffer[-self.past_length:], dim=0).unsqueeze(0).to(self.device)
            window = torch.stack(frame_buffer[-self.past_length:], dim=0).unsqueeze(0).to(self.device).repeat(self.num_action_samples, 1, 1, 1, 1)
            mu_prior, log_var_prior, z_prior = self.model.encode_posterior(window, cond=cond_window)
            costs = self.rollout_info_gain_decoded_batch(window, action_samples, t0_dist=(mu_prior, log_var_prior, z_prior),
                                                         cond_window=cond_window)

            # Select elite sequences
            num_elites = max(1, int(self.elite_frac * self.num_action_samples))
            elite_idxs = costs.argsort()[-num_elites:]      # TODO: Is sorting afterwards the most optimal way?
            elite_seqs = action_samples[elite_idxs]

            new_mu = elite_seqs.mean(dim=0)
            new_sigma = elite_seqs.std(dim=0, unbiased=False)
            # Update CEM distribution parameters
            # take mean and stddev across elite sequences at each time step
            # new_mu = torch.stack([torch.mean(torch.stack([seq[t] for seq in elite_seqs], dim=0), dim=0) for t in range(self.plan_horizon)], dim=0)
            # new_sigma = torch.stack([torch.std(torch.stack([seq[t] for seq in elite_seqs], dim=0), dim=0) for t in range(self.plan_horizon)], dim=0)
            # new_sigma = 1 / len(new_mu - 1) * torch.stack([torch.sum(torch.stack([torch.sqrt((seq[t] - new_mu[t])**2) for seq in elite_seqs], dim=0), dim=0) for t in range(self.plan_horizon)], dim=0)
            mu = self.alpha * mu + (1 - self.alpha) * new_mu
            mu = torch.clamp(mu, act_low, act_high)
            sigma = torch.nan_to_num(self.alpha * sigma + (1 - self.alpha) * new_sigma, nan=self.sigma_min)
            sigma = torch.clamp(sigma, min=self.sigma_min)

        # mu[:-1] = mu[1:].clone()  # shift mean sequence left
        # mu[-1] = self.init_control[0]   # last action reverts to initial mean
        # sigma[:-1] = sigma[1:].clone()
        # sigma[-1] = self.sigma_init     # last action reverts to initial std

        return mu, costs, sigma

    def _select_information_action(self, frame_buffer, mu=None, sigma=None, cond_buffer=None):
        mu, costs, sigma = self._sample_cem(frame_buffer, mu=mu, sigma=sigma, cond_buffer=cond_buffer)
        return mu, costs, sigma

    def collect_rollouts(self, epoch):
        """
        Collect observations using an information-gain MPC objective and save them to replay buffer.
        """
        self.model.eval()
        obs, _ = self.env.reset()
        frame_buffer = []
        act_buffer = []
        idx = 0
        # self.current_epoch = epoch  # read by beta_goal() inside rollout_info_gain_decoded_batch

        self._init_cem_mu_sig()
        mu = self.init_control.clone()
        sigma = self.sigma.clone()
        while idx < self.num_rollout_steps:
            if self.hardware:
                curr_image = self.env.process_image(self.env.render()).permute(2, 0, 1)
            else:
                curr_img = process_image(self.env.render(), self.evaluator.dataset_name).permute(2, 0, 1)
            if len(frame_buffer) == 0:
                frame_buffer.append(curr_img)

            # Select action using random or informative policy based on epoch and buffer length
            if epoch >= self.epochs_warmup and len(frame_buffer) >= self.past_length:
                if epoch == self.epochs_warmup and len(frame_buffer) == self.past_length:
                    print(f'Switching to informative action selection using CEM over {self.num_action_samples} samples and {self.cem_iters} iterations. \n')
                tic = time.time()
                mu, costs, sigma = self._select_information_action(frame_buffer=frame_buffer, mu=mu, sigma=sigma)
                self.costs_rollout[epoch*self.num_rollout_steps + idx] = costs
                act = mu[0].clone()   # a copy: the shift below writes into mu
                mu[:-1] = mu[1:].clone()  # shift mean sequence left
                mu[-1] = self.init_control[0]   # last action reverts to initial mean
                sigma[:-1] = sigma[1:].clone()
                sigma[-1] = self.sigma_init
                toc = time.time()
                if idx == 0 and epoch == self.epochs_warmup:
                    print(f"CEM planning will take ~{((toc - tic)*self.num_rollout_steps/60):.3f} minutes.")
            else:
                if epoch == 0 and len(frame_buffer) == 1:
                    print('Initializing data from random actions. \n')
                act = torch.from_numpy(self.env.action_space.sample()).to(self.device)
            env_act = act.cpu().detach().numpy()
            if not self.env_continuous:
                # TODO: round to closest valid discrete action?
                env_act = torch.round(act)
                env_act = env_act.item()
            act_buffer.append(act)
            for _ in range(self.meta_ts):
                next_obs, rew, done, _, _ = self.env.step(env_act)
            self.saved_state[epoch*self.num_rollout_steps + idx] = torch.as_tensor(
                [*next_obs[0:7], rew, *env_act], device='cpu'
            )

            # Slide frame history forward by one
            if len(frame_buffer) == self.past_length + self.pred_length:
                frame_buffer.pop(0)
                act_buffer.pop(0)
            next_image = process_image(self.env.render(), self.evaluator.dataset_name).permute(2, 0, 1)
            frame_buffer.append(next_image)

            # Add sample to replay buffer once we have enough context
            if len(frame_buffer) == self.past_length + self.pred_length:
                if self.env_continuous:
                    act_add = torch.stack(
                        [a for a in act_buffer[self.past_length-1:self.past_length-1+self.pred_length]]
                    )
                else:
                    act_add = act_buffer[self.past_length-1:self.past_length-1+self.pred_length].unsqueeze(-1)

                self.replay_buffer.add(
                    img=torch.stack(frame_buffer[0:self.past_length], dim=0),
                    action=act_add,
                    reward=rew,
                    next_img=torch.stack(frame_buffer[self.past_length:(self.past_length+self.pred_length)], dim=0),
                    done=done,
                )
                idx += 1
        self.model.train()

import matplotlib.pyplot as plt
import cv2
# ROS-free: rclpy is imported only when the configured env runs ROS in-process
from src.remote_env import control_period, make_hardware_env, move_to_random_start, start_z_range, uses_ros
from src.state_log import StateLog, log_states_enabled, split_segments
from src.multiview_dataset import config_views, stack_views, view_data_cfgs
class ClosedLoopHardwareTrainer(ClosedLoopInformativeTrainer):
    """
    Closed-loop trainer for real-world hardware experiments that selects actions
    by maximizing expected information gain over candidate action sequences.
    """
    def __init__(self, dataset, model, config, device):
        # super().__init__(dataset, model, config, device)
        ClosedLoopRandomTrainer.__init__(self, dataset, model, config, device)
        # Override environment with real hardware
        # rospy.Subscriber("/bobcat/reset", ros_string, self.test_reset_cb) # Needs ROS 2 Update
        # self.env = HardwareEnv(
        #     frame_width=config['vae']['in_image_shape'][1],
        #     frame_height=config['vae']['in_image_shape'][2]
        # )
        self.stop_requested = False
        hw_cfg = config.get('hardware')
        self.uses_ros = uses_ros(hw_cfg)
        self.control_period = control_period(hw_cfg)
        # Per-frame image + EE position log, saved to run_path/state_log.pt
        self.state_log = StateLog() if log_states_enabled(hw_cfg) else None
        self.num_logged_rollouts = 0
        # CVAE condition: these fields of the env's obs (measured EE [x, y, z])
        self.cond_fields = cond_fields(config)
        if self.cond_fields and (hw_cfg or {}).get('robot', 'wx200') == 'wx200':
            raise ValueError('vae.conditional needs the Stretch (or remote) env, whose obs is the EE position')
        if self.uses_ros:
            import rclpy
            # gen_scan.py may have initialized rclpy already when generating the
            # scan dataset at startup; init only if it hasn't.
            if not rclpy.ok():
                rclpy.init()
        self.env = make_hardware_env(hw_cfg)
        # hardware.start_z_range: rollouts start at a random EE height (None: off)
        self.start_z_range = start_z_range(hw_cfg, self.env)
        # Stretch and remote envs are ready once constructed; the legacy WX200
        # env needs the /wx200/reset handshake spun from here.
        if (hw_cfg or {}).get('robot', 'wx200') == 'wx200':
            import rclpy
            from std_msgs.msg import String
            self.env.create_subscription(String, '/wx200/reset', self.test_reset_cb, 10)
            self.start_now = False
            tic = time.time()
            while not self.start_now and rclpy.ok():
                rclpy.spin_once(self.env, timeout_sec=1.0)
                self.env.get_logger().info("Waiting for hardware environment to be ready...")
                time.sleep(1.0)
                toc = time.time()
                if toc - tic > 5:
                    print("I'm guessing we're at reset already...")
                    self.start_now = True
        self.action_dim = self.env.action_space.low.shape[0]
        if self.model.control_size != self.action_dim:
            raise ValueError(f'trans.control_size is {self.model.control_size} but the hardware env '
                             f'has {self.action_dim}D actions (hardware.gripper adds one)')
        # The gripper action must mean what the config (and so the data check) says
        if self.action_dim > getattr(self.env, 'n_axes', 2):
            env_mode = getattr(self.env, 'gripper_mode', 'latch')
            cfg_mode = (hw_cfg or {}).get('gripper_mode', 'latch')
            if env_mode != cfg_mode:
                raise ValueError(f"hardware.gripper_mode is '{cfg_mode}' but the env runs '{env_mode}' "
                                 f"(remote: check the env server's config)")

        # Re-env is set
        self.closed_cfg = config.get('closed_loop', {})
        # Teleop schedule: teleop_epochs of every teleop_cycle epochs are driven
        # by the keyboard teleop instead of CEM (the last ones of each cycle, or
        # the first ones with teleop_at_start)
        self.teleop_epochs = int(self.closed_cfg.get('teleop_epochs', 0))
        self.teleop_cycle = int(self.closed_cfg.get('teleop_cycle', 10))
        self.teleop_at_start = bool(self.closed_cfg.get('teleop_at_start', False))
        # closed_loop.teleop_goal_every: each teleop epoch also saves a goal every that many
        # seconds, as the goal sequence data/goals/<run name>/teleop_eNNN/ (0: off)
        self.teleop_goal_every = float(self.closed_cfg.get('teleop_goal_every', 0) or 0)
        self.uses_rssm = hasattr(self.model, 'rssm_step') and hasattr(self.model, 'post')
        self.epochs_warmup = config['closed_loop'].get('epochs_warmup', 3)
        self.num_action_samples = self.closed_cfg.get('samples', 100)
        self.elite_frac = self.closed_cfg.get('elite_frac', 0.1)
        self.cem_iters = self.closed_cfg.get('iters', 3)
        self._init_cem_mu_sig()
        self.alpha = self.closed_cfg.get('alpha', 0.7)
        self.plan_horizon = self.closed_cfg.get('plan_horizon', self.pred_length)

        self.eval_num_rollout_steps = config['closed_loop'].get('eval_num_rollout_steps', self.num_rollout_steps)
        # CEM objective (closed_loop.policy is 'hardware' here, so it has its own key);
        # 'goal' plans toward closed_loop.goal_path (see src/make_goal.py); the mixed
        # ones split the ranking between the goal and an exploration term by goal_weight
        self.obj_fun = self.closed_cfg.get('objective', 'pixel')
        objectives = ('pixel', 'informative', 'maxdyn', 'goal', 'goal_mse', *self.MIXED_OBJECTIVES)
        if self.obj_fun not in objectives:
            raise ValueError(f"closed_loop.objective must be {' | '.join(objectives)}, got '{self.obj_fun}'")
        self.goal_weight = None
        if self.obj_fun in self.MIXED_OBJECTIVES:
            self.goal_weight = self.closed_cfg.get('goal_weight')
            if self.goal_weight is None or not 0.0 <= float(self.goal_weight) <= 1.0:
                raise ValueError(f"closed_loop.objective '{self.obj_fun}' needs closed_loop.goal_weight "
                                 f"in [0, 1], got {self.goal_weight!r}")
            self.goal_weight = float(self.goal_weight)
        # closed_loop.goal_next_step: score the goal KL only after the first planned action
        # (t+1) instead of averaging it over the plan horizon (exploration terms keep the horizon)
        self.goal_next_step = bool(self.closed_cfg.get('goal_next_step', False))
        self.goal_image = None
        self.goal_ee_pos = None
        self.goal_sequence = []   # goal_path's goal(s), in order (_load_goal)
        self.goal_log = []
        self.goal_events = []
        # closed_loop.eval_teleop: the keyboard drives the eval rollout, scored by measured
        # pixel KL and (with a goal_path) goal KL whatever the objective
        self.eval_teleop = bool(self.closed_cfg.get('eval_teleop', False))
        if (self.obj_fun in ('goal', 'goal_mse') or self.obj_fun in self.MIXED_OBJECTIVES
                or (self.eval_teleop and self.closed_cfg.get('goal_path'))):
            self._load_goal(self.closed_cfg.get('goal_path'))
        # closed_loop.eval_goal_path: the eval rollouts plan toward this goal / goal sequence
        # with closed_loop.eval_objective (default goal), whatever training uses (see eval_goals)
        self.eval_goal_path = self.closed_cfg.get('eval_goal_path')
        self.eval_objective = self.closed_cfg.get('eval_objective', 'goal')
        if self.eval_goal_path:
            # action_replay: replay the selected goal sequence's demo actions (actions.json) open-loop
            goal_objectives = ('goal', 'goal_mse', *self.MIXED_OBJECTIVES, 'action_replay')
            if self.eval_objective == 'action_replay' and not getattr(self, 'supports_action_replay', False):
                raise NotImplementedError('closed_loop.eval_objective action_replay is implemented for the Dreamer '
                                          'model only (DreamerHardwareTrainer)')
            if self.eval_objective not in goal_objectives:
                raise ValueError(f"closed_loop.eval_objective must be {' | '.join(goal_objectives)}, "
                                 f"got '{self.eval_objective}'")
            if self.eval_objective in self.MIXED_OBJECTIVES and self.goal_weight is None:
                w = self.closed_cfg.get('goal_weight')
                if w is None or not 0.0 <= float(w) <= 1.0:
                    raise ValueError(f"closed_loop.eval_objective '{self.eval_objective}' needs "
                                     f"closed_loop.goal_weight in [0, 1], got {w!r}")
                self.goal_weight = float(w)   # only read by the mixed objectives
            with self.eval_goals():   # load them once now: a bad path fails here, not after training
                pass

        # Pre-populate replay buffer with hardware dataset
        # Buffers for saving dataset from pre-populate
        # predefine buffer size for computational efficiency
        # out_image_shape[0]: 3 per camera view (vae.views)
        self.data_prev = torch.zeros((self.num_rollout_steps * self.num_epochs, self.past_length, self.out_image_shape[0], *self.in_image_shape[1:]), dtype=torch.float32)
        self.data_act = torch.zeros((self.num_rollout_steps * self.num_epochs, self.pred_length, self.action_dim), dtype=torch.float32)
        self.data_next = torch.zeros((self.num_rollout_steps * self.num_epochs, self.pred_length, self.out_image_shape[0], *self.in_image_shape[1:]), dtype=torch.float32)
        self._prepop_prev, self._prepop_next, self._prepop_act = [], [], []
        # print(f"Pre-loading replay buffer with {len(self.dataset)} samples from hardware dataset...")
        # (not on a resume: the checkpoint brings its own buffer)
        if (config['train'].get('eval_only', False) == False and config['closed_loop']['epochs_warmup'] < 0
                and not config['train'].get('resume', False)):
            print("Initializing buffer with random rollouts...")
            loop_steps = self.batch_size # self.config['closed_loop']['buffer_capacity'] // 40
            self.num_rollout_steps = loop_steps
            self.collect_rollouts(-1)
            self.num_rollout_steps = config['closed_loop']['num_rollout_steps']

            """ if you want to fill up buffer with buffer_capacity images
            for reset_at_idx in tqdm(range(self.config['closed_loop']['buffer_capacity'] // loop_steps), desc="Initializing Replay Buffer"):
                if (reset_at_idx + 1) % 1 == 0:
                    obs, _ = self.env.reset()
                if self.stop_requested or rospy.is_shutdown():
                    print("Stop requested, ending training loop.")
                    break
                self.collect_rollouts(-1)"""
            if len(self._prepop_prev) > 0 or not self._ros_ok() or self.stop_requested:
                run_path = self.config['run_path']
                run_path = Path(run_path) if not isinstance(run_path, Path) else run_path
                out_dir = run_path
                out_dir.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                # out_path = out_dir / f"prepop_{self.replay_buffer.size}_{ts}.pt"
                out_path = out_dir / f"prepop_{self.replay_buffer.size}_{ts}.pt"
                torch.save({
                    "prev_images": torch.stack(self._prepop_prev, dim=0),  # (N, past_length, H, W, C)
                    "actions": torch.stack(self._prepop_act, dim=0),       # (N, pred_length, action_dim)
                    "next_images": torch.stack(self._prepop_next, dim=0),  # (N, pred_length, H, W, C)
                }, out_path)
                print(f"Saved pre-populated dataset: {out_path}")
        else:
            print("Load dataset into buffer")
            self.num_rollout_steps = config['closed_loop']['num_rollout_steps']
            for i in range(len(self.dataset)):
                x, x_next, u, *c = self.dataset[i]  # Get sample from dataset (+ condition if conditional)

                # Add to replay buffer (assuming reward=0, done=False for hardware data)
                self.replay_buffer.add(
                    img = x,                    # (past_length, H, W, C)
                    action = u,                 # (pred_length, action_dim)
                    reward = 0.0,               # Placeholder reward
                    next_img = x_next,          # (pred_length, H, W, C)
                    done = False,               # Placeholder done flag
                    cond = c[0] if c else None  # (past_length, cond_size)
                )

            print(f"Replay buffer initialized with {self.replay_buffer.size} samples")
        self.library_in_buffer = not self._prepop_prev and self.replay_buffer.size > 0
        self._init_demos()

    def _init_demos(self):
        """
        ``closed_loop.demo_every``: every that many epochs (0: never), one
        recorded demo episode's windows are added to the replay buffer, so
        rollouts never push the last expert data out of it. Demos are the
        training episodes of ``data.libraries`` whose source is in
        ``closed_loop.demo_sources`` (default ``[teleop]``), cycled in order.
        """
        self.demo_every = int(self.closed_cfg.get('demo_every', 0))
        self.demo_episodes = []   # per demo episode: its window indices in the training split
        self._demo_next = 0       # position in demo_episodes of the next demo to add
        if self.demo_every <= 0:
            return
        sources = self.closed_cfg.get('demo_sources', ['teleop'])
        base = getattr(self.dataset, 'dataset', None)
        if not hasattr(base, 'episodes'):
            raise ValueError('closed_loop.demo_every needs a data: block (episode libraries record each source)')
        by_episode = {}
        for i, idx in enumerate(self.dataset.indices):
            e = base.index[idx][0]
            if base.episodes[e]['source'] in sources:
                by_episode.setdefault(e, []).append(i)
        self.demo_episodes = [by_episode[e] for e in sorted(by_episode)]
        if not self.demo_episodes:
            raise ValueError(f'closed_loop.demo_every is {self.demo_every} but data.libraries has no '
                             f'training episodes with source in {sources}')
        print(f"Demos: one of {len(self.demo_episodes)} {'/'.join(sources)} episodes "
              f"({min(map(len, self.demo_episodes))}-{max(map(len, self.demo_episodes))} windows) "
              f"added to the buffer every {self.demo_every} epochs")

    def _add_demo(self, epoch):
        """Add the next demo episode's windows to the replay buffer (see :meth:`_init_demos`)."""
        windows = self.demo_episodes[self._demo_next % len(self.demo_episodes)]
        for i in windows:
            x, x_next, u, *c = self.dataset[i]
            self.replay_buffer.add(img=x, action=u, reward=0.0, next_img=x_next, done=False,
                                   cond=c[0] if c else None)
        print(f"Epoch {epoch}: added demo {self._demo_next % len(self.demo_episodes) + 1}/"
              f"{len(self.demo_episodes)} ({len(windows)} windows) to the replay buffer")
        self._demo_next += 1

    def _model_frame(self, img, info):
        """
        Model input ``[3 * n_views, h, w]`` for a captured frame: the processed
        ``env.render()`` image, followed with extra cameras (``vae.views``) by
        each one's frame from the same render, which the next ``env.step``
        returns in ``info['extra_frames']``. None when an extra camera had no frame.
        """
        frame = process_image(img, self.evaluator.dataset_name).permute(2, 0, 1)
        extra = config_views(self.config)[1:]
        if not extra:
            return frame
        frames = (info or {}).get('extra_frames') or {}
        if any(frames.get(v) is None for v in extra):
            return None
        return torch.cat([frame] + [process_image(frames[v], self.evaluator.dataset_name).permute(2, 0, 1)
                                    for v in extra], dim=0)

    GOAL_SUFFIXES = ('.npz', '.png', '.jpg', '.jpeg')
    PLANE_FIELDS = {'yz': [1, 2], 'xy': [0, 1], 'y': [1], 'z': [2]}   # EE [x, y, z] indices the arm moves in
    GOAL_REACHED_UNITS = {'ee': 'm (in-plane EE distance)', 'kl': 'KL',
                          'mu_ratio': "x the current frame's latent-mean distance to the next goal",
                          'mu_progress': "x the latent-mean distance to the goal when it was set",
                          'half_gap': "x the latent-mean gap from the previous goal"}
    LATENT_RATIO_MODES = ('mu_ratio', 'mu_progress', 'half_gap')   # threshold defaults to 0.5

    def _load_goal(self, goal_path):
        """
        Load the goal(s) at ``closed_loop.goal_path``: one goal made by
        ``src/make_goal.py`` (``data/goals/<name>.npz``: native image + measured
        EE position) or a plain image file (unconditional model only), or a
        directory of them, visited in filename order (name them 01_..., 02_...).
        Each image goes through the same ``preprocess`` as the library frames; a
        conditional model encodes it with the goal's own EE position.

        With a sequence the planner targets one goal at a time and moves to the
        next once the robot has been within ``goal_reached_threshold`` of it
        for ``goal_reached_steps`` frames in a row (see :meth:`_goal_progress`),
        measured by ``goal_reached_by``: ``ee`` (in-plane EE distance, m),
        ``kl`` (KL from the current frame's posterior to the goal's), or
        ``mu_ratio`` (``|mu_goal - mu_t| / |mu_next_goal - mu_t|``, L2 over the
        posterior means: reached once the current frame is enough closer to this
        goal than to the next one; the last goal compares against the previous
        goal), or ``mu_progress`` (``|mu_goal - mu_t| / |mu_goal - mu_set|``,
        where ``mu_set`` is the frame's latent mean when this goal became the
        target: reached once that distance has shrunk to the threshold's
        fraction of where it started), or ``half_gap`` (``|mu_goal - mu_t| /
        |mu_prev_goal - mu_goal|``, the subgoal rule of the claude branch's
        goal_mpc: reached within the threshold's fraction of the gap between
        consecutive goals; the first goal, which has no previous one, uses
        ``mu_set`` as ``mu_progress`` does). All three ratios default to 0.5.

        A *collection* (a directory of goal sequences, e.g. ``teleop_goal_every``
        / ``collect --goal-every`` demos) needs ``closed_loop.goal_select: mu |
        kl``: each rollout then targets the sequence whose first goal is closest
        to the rollout's first frame (:meth:`select_closest_goal`). Until that
        first frame, the collection's first sequence stands in.
        """
        if not goal_path:
            raise ValueError(f"closed_loop.objective '{self.obj_fun}' needs closed_loop.goal_path")
        root = self._resolve_goal_path(goal_path)
        self.goal_collection = None
        self._goal_select_pending = False
        if self._is_goal_collection(root):
            self.goal_select = self.closed_cfg.get('goal_select')
            if self.goal_select not in ('mu', 'kl'):
                raise ValueError(f'{root} is a collection of goal sequences; set closed_loop.goal_select: mu | kl '
                                 f'to pick the closest one each rollout (got {self.goal_select!r}), '
                                 f'or point the goal path at one sequence in it')
            self.goal_collection = root
            self._goal_initials = {}   # candidate path -> its first goal (_read_goal), read once
            candidates = self._goal_candidates(root)
            print(f"[goal] collection {root.name}: {len(candidates)} candidates; each rollout targets the one "
                  f"whose first goal is closest to its first frame (by {self.goal_select})")
            root = candidates[0]   # stand-in until the first rollout frame picks one
        self._load_goal_sequence(root)

    @staticmethod
    def _is_goal_collection(path):
        """A directory with goal sequence subdirectories (a plain sequence directory holds goal files only)."""
        return path.is_dir() and any(p.is_dir() for p in path.iterdir())

    def _load_goal_sequence(self, goal_file):
        """Load one goal or goal sequence (an existing path) as the planner's target; see :meth:`_load_goal`."""
        self.goal_sequence = [self._read_goal(f) for f in self._goal_files(goal_file)]
        self.goal_sequence_path = Path(goal_file)   # its actions.json, if any, is what action_replay sends

        # When a goal counts as reached (only used with more than one goal)
        self.goal_reached_by = self.closed_cfg.get('goal_reached_by', 'ee')
        self.goal_reached_threshold = self.closed_cfg.get('goal_reached_threshold')
        self.goal_reached_steps = int(self.closed_cfg.get('goal_reached_steps', 2))
        if len(self.goal_sequence) > 1:
            if self.goal_reached_by not in self.GOAL_REACHED_UNITS:
                raise ValueError(f"closed_loop.goal_reached_by must be {' | '.join(self.GOAL_REACHED_UNITS)}, "
                                 f"got '{self.goal_reached_by}'")
            if self.goal_reached_threshold is None and self.goal_reached_by in self.LATENT_RATIO_MODES:
                self.goal_reached_threshold = 0.5
            if self.goal_reached_threshold is None:
                raise ValueError('a goal sequence needs closed_loop.goal_reached_threshold '
                                 '(m for goal_reached_by: ee, KL for kl)')
            if self.goal_reached_by in ('mu_progress', 'half_gap') and not 0.0 < float(self.goal_reached_threshold) < 1.0:
                raise ValueError(f'goal_reached_by: {self.goal_reached_by} needs goal_reached_threshold in (0, 1) '
                                 f'(a fraction of a latent distance), got {self.goal_reached_threshold}')
            self.goal_reached_threshold = float(self.goal_reached_threshold)
            if self.goal_reached_by == 'ee':
                missing = [g['name'] for g in self.goal_sequence if g['ee_pos'] is None]
                if missing:
                    raise ValueError(f'goal_reached_by: ee needs .npz goals with their EE position; no position in {missing}')
                plane = (self.config.get('hardware') or {}).get('plane', 'yz')
                self.goal_ee_fields = self.PLANE_FIELDS[plane]
            print(f"[goal] sequence of {len(self.goal_sequence)}: {' -> '.join(g['name'] for g in self.goal_sequence)}; "
                  f"next once within {self.goal_reached_threshold:g} "
                  f"{self.GOAL_REACHED_UNITS[self.goal_reached_by]} "
                  f"for {self.goal_reached_steps} frames")
        self.goal_log = []   # per frame: (goal index, reached metric); filled by _goal_progress
        self.goal_events = []   # (goal_log index, goal index) each time a goal is reached
        self._set_goal(0)

    def _resolve_goal_path(self, goal_path):
        """``goal_path`` (a path, relative to the project, or a bare name under data/goals/) -> existing Path."""
        goal_file = Path(goal_path)
        if not goal_file.is_absolute():
            goal_file = PROJECT_ROOT / goal_file
        if not goal_file.exists() and goal_file.suffix == '':
            named = DATA_PATH / 'goals' / goal_path   # bare name: a goal directory, or <name>.npz
            goal_file = named if named.is_dir() else named.with_name(f'{named.name}.npz')
        if not goal_file.exists():
            raise FileNotFoundError(f"goal path not found: {goal_file}")
        return goal_file

    def _goal_files(self, goal_file):
        """A goal file -> ``[it]``; a goal sequence directory -> its goals in visit (filename) order."""
        if goal_file.is_file():
            files = [goal_file]
        else:
            files = sorted(f for f in goal_file.iterdir() if f.suffix.lower() in self.GOAL_SUFFIXES)
            if any(f.suffix == '.npz' for f in files):
                files = [f for f in files if f.suffix == '.npz']   # skip make_goal's .png previews
        if not files:
            raise FileNotFoundError(f'no goals ({" | ".join(self.GOAL_SUFFIXES)}) in {goal_file}')
        return files

    def select_closest_goal(self, collection, frame, cond=None, by='mu', load=False):
        """
        Pick the goal (or goal sequence) in ``collection`` whose initial state is
        closest to the current one, in the model's latent space.

        ``collection`` is a directory (path or name under data/goals/, as
        ``goal_path``) of candidates: each subdirectory is a goal sequence whose
        initial state is its first goal (e.g. the ``teleop_goal_every``
        snapshots of a demo), and each goal file directly in it is a single
        goal. ``frame`` ``[3 * n_views, h, w]`` is the current processed frame
        and ``cond`` its CVAE condition ``[cond]`` (``cond_state``; a
        conditional model needs it), as for :meth:`_goal_progress`.

        ``by``: ``'mu'`` -- L2 distance between the posterior means; ``'kl'`` --
        ``KL(q(z | frame) || q(z | initial goal))``, the direction
        ``goal_reached_by: kl`` and the goal objective use.

        Returns ``(path, scores)``: the chosen candidate's path and
        ``{path: distance}`` for every candidate, closest first. ``load=True``
        also makes it the planner's goal (as ``_load_goal(path)``).
        """
        if by not in ('mu', 'kl'):
            raise ValueError(f"select_closest_goal: by must be 'mu' or 'kl', got '{by}'")
        root = self._resolve_goal_path(collection)
        candidates = self._goal_candidates(root)
        if self.model.cond_size and cond is None:
            raise ValueError('select_closest_goal: a conditional model needs the current frame\'s cond')
        mu, log_var = self._frame_posterior(frame, cond)
        cache = getattr(self, '_goal_initials', None)
        if cache is None:
            cache = self._goal_initials = {}
        scores = {}
        for cand in candidates:
            if cand not in cache:   # read from disk once; encoded every time (the encoder trains)
                cache[cand] = self._read_goal(self._goal_files(cand)[0])
            mu_g, log_var_g = self._goal_posterior(cache[cand])
            if by == 'mu':
                scores[cand] = torch.linalg.norm(mu_g - mu).item()
            else:
                scores[cand] = self._kl_diag_gaussian(mu, log_var, mu_g, log_var_g).item()
        scores = dict(sorted(scores.items(), key=lambda kv: kv[1]))
        best = next(iter(scores))
        print(f"[goal] closest initial state in {root.name} by {by}: '{best.name}' ({scores[best]:.3g}; "
              f"{len(scores)} candidates, farthest {max(scores.values()):.3g})")
        if load:
            self._load_goal_sequence(best)   # keeps goal_collection: the next rollout selects again
        return best, scores

    def _goal_candidates(self, root):
        """A collection's candidates: its goal sequence subdirectories, then the goal files directly in it."""
        if not root.is_dir():
            raise ValueError(f'a goal collection must be a directory of goals / goal sequences, got {root}')
        candidates = sorted(p for p in root.iterdir() if p.is_dir() and any(
            f.suffix.lower() in self.GOAL_SUFFIXES for f in p.iterdir()))
        singles = [f for f in root.iterdir() if f.is_file() and f.suffix.lower() in self.GOAL_SUFFIXES]
        if any(f.suffix == '.npz' for f in singles):
            singles = [f for f in singles if f.suffix == '.npz']   # skip make_goal's .png previews
        candidates += sorted(singles)
        if not candidates:
            raise FileNotFoundError(f'no goals or goal sequences in {root}')
        return candidates

    def select_rollout_goal(self, frame, obs, cond=None):
        """
        With a goal collection (``goal_select``): on the rollout's first good
        frame (after :meth:`reset_goal_sequence`), target the sequence whose
        first goal is closest to it. Call before planning on that frame; a
        no-op otherwise. Frames with a failed EE read (all-zero ``obs``) wait.
        """
        if not getattr(self, '_goal_select_pending', False):
            return
        if not np.any(np.asarray(obs, dtype=np.float32)):
            return
        self._goal_select_pending = False
        self.select_closest_goal(self.goal_collection, frame, cond, by=self.goal_select, load=True)

    def _read_goal(self, goal_file):
        """One goal file -> ``{'name', 'image' [3 * n_views, h, w], 'ee_pos' (3,) or None}``.

        With extra cameras (``vae.views``) the goal needs each one's ``image_<view>``
        (``src/make_goal.py``), stacked after the main image like a model frame.
        """
        ee_pos, finger, effort = None, None, np.nan
        extra_cfgs = view_data_cfgs(self.config)   # empty for a single camera
        extras = {}
        if goal_file.suffix == '.npz':
            with np.load(goal_file) as goal:
                raw, ee_pos = goal['image'], goal['ee_pos'].astype(np.float32)
                finger = float(goal['finger']) if 'finger' in goal.files else None
                effort = float(goal['finger_effort']) if 'finger_effort' in goal.files else np.nan
                missing = [v for v in extra_cfgs if f'image_{v}' not in goal.files]
                if missing:
                    raise ValueError(f'goal {goal_file.name} has no {missing} image, but the model uses '
                                     f'those cameras (vae.views); re-make it with src/make_goal.py')
                extras = {v: goal[f'image_{v}'] for v in extra_cfgs}
        elif extra_cfgs:
            raise ValueError(f'a multi-camera model needs .npz goals with every camera\'s image; '
                             f'{goal_file.name} is an image (make goals with src/make_goal.py)')
        else:
            import imageio.v3 as iio
            raw = iio.imread(str(goal_file))[..., :3]   # drop alpha if present
            if self.model.cond_size:
                raise ValueError(f'a conditional model needs .npz goals with their EE position; {goal_file.name} '
                                 'is an image (make goals with src/make_goal.py)')
        g = preprocess(raw, data_cfg_with_defaults(self.config.get('data')))   # [3, h, w]
        if extra_cfgs:
            g = stack_views(g, extras, extra_cfgs)                             # [3 * n_views, h, w]
        if tuple(g.shape[1:]) != tuple(self.in_image_shape[1:]):   # in_image_shape stacks the past in channels
            raise ValueError(f'goal {goal_file.name} preprocesses to {tuple(g.shape[1:])}, '
                             f'model expects {tuple(self.in_image_shape[1:])}')
        pos = '' if ee_pos is None else f", EE [{', '.join(f'{v:.3f}' for v in ee_pos)}]"
        # if 3 in self.cond_fields and finger is None:
        #     raise ValueError(f'goal {goal_file.name} has no finger reading, but vae.cond_fields uses the '
        #                     f'finger; re-make it with src/make_goal.py')
        if 3 in self.cond_fields and (finger is None or not np.isfinite(finger)):
            raise ValueError(f'goal {goal_file.name} has no finger reading, but vae.cond_fields uses the '
                            f'finger; re-make it with src/make_goal.py')
        if 4 in self.cond_fields and not np.isfinite(effort):
            raise ValueError(f'goal {goal_file.name} has no finger effort reading, but vae.cond_fields uses '
                             f'the effort; re-make it with src/make_goal.py')

        print(f"[goal] loaded {goal_file.name}{pos}")
        return {'name': goal_file.stem, 'image': g, 'ee_pos': ee_pos, 'finger': finger, 'effort': effort}

    def _set_goal(self, i):
        """Make goal ``i`` of the sequence the planner's target."""
        goal = self.goal_sequence[i]
        finger = np.nan if goal['finger'] is None else goal['finger']
        self.goal_idx = i
        self._goal_hits = 0                                                     # consecutive frames within the threshold
        self._goal_d0 = None                                                    # mu_progress / half_gap: ratio denominator
        self.goal_image = goal['image']                                         # for the eval video
        self.goal_ee_pos = goal['ee_pos']
        self._goal_x = goal['image'][None, None].to(self.device)                # [1, 1, 3, h, w]
        self._goal_c = None
        if self.model.cond_size:
            # The goal's own measured position: (image, position) as captured together
            # self._goal_c = torch.as_tensor(self.goal_ee_pos[self.cond_fields], dtype=torch.float32,
            #                                device=self.device)[None]            # [1, cond]
            self._goal_c = cond_state(self.cond_fields, goal['ee_pos'], finger, goal['effort']).to(self.device)[None]
        self._encode_goal(self._goal_c)

    def reset_goal_sequence(self):
        """Start a rollout at the first goal (with a goal collection: pick one on the first frame)."""
        if self.goal_image is not None:
            self._set_goal(0)
            self.goal_log = []
            self.goal_events = []
            self._goal_select_pending = getattr(self, 'goal_collection', None) is not None

    # Everything _load_goal / _set_goal set, swapped out for an eval_goal_path eval
    GOAL_STATE = ('obj_fun', 'goal_sequence', 'goal_reached_by', 'goal_reached_threshold',
                  'goal_reached_steps', 'goal_ee_fields', 'goal_log', 'goal_events', 'goal_idx',
                  '_goal_hits', '_goal_d0', 'goal_image', 'goal_ee_pos', '_goal_x', '_goal_c',
                  'mu_goal', 'log_var_goal', 'goal_recon',
                  'goal_collection', 'goal_select', '_goal_select_pending', '_goal_initials',
                  'goal_sequence_path')

    @contextmanager
    def eval_goals(self):
        """
        Inside: the trainer plans toward ``closed_loop.eval_goal_path`` (one goal
        or a goal sequence, as ``goal_path``) with ``closed_loop.eval_objective``;
        on exit the training objective and goals come back. A no-op without
        ``eval_goal_path``. The evaluator runs every eval rollout inside it.
        """
        if not getattr(self, 'eval_goal_path', None):
            yield
            return
        missing = object()
        saved = {k: getattr(self, k, missing) for k in self.GOAL_STATE}
        try:
            self.obj_fun = self.eval_objective   # first: _set_goal encodes for the objective
            self._load_goal(self.eval_goal_path)
            yield
        finally:
            for k, v in saved.items():
                if v is missing:
                    if hasattr(self, k):
                        delattr(self, k)
                else:
                    setattr(self, k, v)

    def _goal_progress(self, frame, obs, cond=None):
        """
        After each captured frame: how close the robot is to the current goal,
        and move on to the next goal once it has stayed within the threshold for
        ``goal_reached_steps`` frames. ``frame`` ``[3, h, w]`` is the processed
        frame just captured, ``obs`` the EE position where it was taken, ``cond``
        its CVAE condition ``[cond]`` (``cond_state``; needed by a conditional
        model with ``goal_reached_by: kl | mu_ratio | mu_progress | half_gap``). Logs
        ``(goal index, metric)`` to ``goal_log`` (metric NaN for a single goal
        or a failed EE read). ``mu_progress`` takes a goal's starting distance
        from the first good frame it is the target for (the frame that
        reached the previous goal, or the rollout's first frame).
        """
        if self.goal_image is None:
            return
        n = len(self.goal_sequence)
        obs = np.asarray(obs, dtype=np.float32)
        metric = float('nan')
        mu = None   # this frame's posterior mean, once encoded
        if n > 1 and (obs != 0).any():   # all zeros: failed TF read
            if self.goal_reached_by == 'ee':
                f = self.goal_ee_fields
                metric = float(np.linalg.norm(obs[f] - self.goal_ee_pos[f]))
            else:
                mu, log_var = self._frame_posterior(frame, cond)
                with torch.no_grad():
                    if self.goal_reached_by == 'kl':
                        metric = self._kl_diag_gaussian(mu, log_var, self.mu_goal.float(),
                                                        self.log_var_goal.float()).item()
                    elif self.goal_reached_by == 'mu_progress':
                        # |mu_goal - mu_t| / |mu_goal - mu_set|: fraction of the starting distance left
                        dist = torch.linalg.norm(self.mu_goal.float() - mu).item()
                        if self._goal_d0 is None:
                            self._goal_d0 = dist
                        # Set while already on it (e.g. two identical snapshots in a row): reached
                        metric = 0.0 if self._goal_d0 < 1e-6 else dist / self._goal_d0
                    elif self.goal_reached_by == 'half_gap':
                        # |mu_goal - mu_t| / |mu_prev_goal - mu_goal|: within a fraction of the gap between
                        # consecutive goals. The first goal has no previous one: use mu_set (as mu_progress)
                        dist = torch.linalg.norm(self.mu_goal.float() - mu).item()
                        if self._goal_d0 is None:
                            self._goal_d0 = (torch.linalg.norm(self._goal_mu(self.goal_idx - 1) - self.mu_goal.float()).item()
                                             if self.goal_idx > 0 else dist)
                        # Two identical goals in a row (zero gap): reached
                        metric = 0.0 if self._goal_d0 < 1e-6 else dist / self._goal_d0
                    else:   # mu_ratio: |mu_goal - mu_t| / |mu_next - mu_t|
                        # The last goal has no next one: compare against the previous goal
                        other = self.goal_idx + 1 if self.goal_idx + 1 < n else self.goal_idx - 1
                        to_other = torch.linalg.norm(self._goal_mu(other) - mu)
                        metric = (torch.linalg.norm(self.mu_goal.float() - mu) / to_other.clamp_min(1e-12)).item()
        self.goal_log.append((self.goal_idx, metric))
        if n == 1 or not metric <= self.goal_reached_threshold:   # NaN never counts
            self._goal_hits = 0
            return
        self._goal_hits += 1
        if self._goal_hits < self.goal_reached_steps:
            return
        name = self.goal_sequence[self.goal_idx]['name']
        if self.goal_idx + 1 < n:
            print(f"[goal] reached {self.goal_idx + 1}/{n} '{name}' ({metric:.3g}); "
                  f"next: '{self.goal_sequence[self.goal_idx + 1]['name']}'")
            self.goal_events.append((len(self.goal_log) - 1, self.goal_idx))
            self._set_goal(self.goal_idx + 1)
            if self.goal_reached_by == 'mu_progress' and mu is not None:
                # The new goal's starting distance is from this frame, where the switch happened
                self._goal_d0 = torch.linalg.norm(self.mu_goal.float() - mu).item()
        elif self._goal_hits == self.goal_reached_steps:
            print(f"[goal] reached the last goal {n}/{n} '{name}' ({metric:.3g}); holding it")
            self.goal_events.append((len(self.goal_log) - 1, self.goal_idx))

    def _goal_mu(self, i):
        """Posterior mean ``[1, Z]`` of goal ``i`` of the sequence, with its own condition."""
        return self._goal_posterior(self.goal_sequence[i])[0]

    def _frame_posterior(self, frame, cond=None):
        """
        The current frame's latent for the goal tests (reached tests, goal selection, the eval's goal distance):
        frame ``[3 * n_views, h, w]`` with its condition ``cond`` ``[cond]`` (conditional model) -> ``(mu, log_var)``
        ``[1, Z]`` fp32, the posterior of a one-frame window. The Dreamer trainer embeds it in its goal space instead.
        """
        c = None
        if self.model.cond_size:
            c = torch.as_tensor(cond, dtype=torch.float32, device=self.device)[None, None]
        with torch.no_grad():
            mu, log_var, _ = self.model.encode_posterior(frame[None, None].to(self.device), cond=c)
        return mu[:, -1].float(), log_var[:, -1].float()

    def _goal_posterior(self, goal):
        """A :meth:`_read_goal` goal -> its posterior ``(mu, log_var)`` ``[1, Z]``, with its own condition."""
        x = goal['image'][None, None].to(self.device)
        c = None
        if self.model.cond_size:
            finger = np.nan if goal['finger'] is None else goal['finger']
            c = cond_state(self.cond_fields, goal['ee_pos'], finger, goal['effort']).to(self.device)[None, None]
        with torch.no_grad():
            mu, log_var, _ = self.model.encode_posterior(x, cond=c)
        return mu[:, -1].float(), log_var[:, -1].float()

    def _encode_goal(self, c_t):
        """Goal posterior ``(mu_goal, log_var_goal)`` ``[1, Z]``, with condition ``c_t`` ``[1, cond]``."""
        with torch.no_grad():
            mu_g, log_var_g, _ = self.model.encode_posterior(
                self._goal_x, cond=None if c_t is None else c_t[:, None])
            self.mu_goal = mu_g[:, -1]
            self.log_var_goal = log_var_g[:, -1]
            if self.obj_fun == 'goal_mse':
                # The goal as the decoder draws it: goal_mse's target [1, 3, h, w]
                recon = self.model.decode(self.mu_goal, c_t)
                self.goal_recon = recon[0] if isinstance(recon, tuple) else recon

    def _select_information_action(self, frame_buffer, mu=None, sigma=None, cond_buffer=None):
        if self.goal_image is not None:
            # The encoder changes every epoch in training; keep the goal latent in step with it
            self._encode_goal(self._goal_c)
        return super()._select_information_action(frame_buffer, mu=mu, sigma=sigma, cond_buffer=cond_buffer)

    def _ros_ok(self):
        """False once ROS has shut down; always True when the env doesn't use ROS here."""
        if not self.uses_ros:
            return True
        import rclpy
        return rclpy.ok()

    supports_resume = True

    def _checkpoint_extra(self):
        # The replay buffer holds the robot rollouts collected so far; the state
        # log is already on disk (run_path/state_log.pt), reloaded on resume
        return {'replay_buffer': self.replay_buffer.state_dict(),
                'num_logged_rollouts': self.num_logged_rollouts,
                'demo_next': self._demo_next}

    def _restore_extra(self, state):
        self.replay_buffer.load_state_dict(state['replay_buffer'])
        # A hardware_offline (replay_log) checkpoint logged no rollouts
        self.num_logged_rollouts = state.get('num_logged_rollouts', 0)
        self._demo_next = state.get('demo_next', 0)   # checkpoints from before demo_every have none
        log_path = Path(self.config['run_path']) / "state_log.pt"
        if self.state_log is not None and log_path.exists():
            # Keep appending to it; the next save would otherwise overwrite it with only the new records
            self.state_log = StateLog.load(log_path)
            print(f"Continuing the state log ({len(self.state_log)} records) in {log_path}")

    def test_reset_cb(self, msg):
        """
        make sure can reset env before starting training
        """
        if msg.data == "":
            self.start_now = True

    def save_dataset(self):
        run_path = self.config['run_path']
        run_path = Path(run_path) if not isinstance(run_path, Path) else run_path
        run_path.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = run_path / f"train_data_{len(self.data_prev)}.pt"
        torch.save({
            "prev_images": self.data_prev,  # (N, past_length, C, H, W)
            "actions": self.data_act,       # (N, pred_length, action_dim)
            "next_images": self.data_next  # (N, pred_length, C, H, W)
        }, out_path)
        print(f"Saved training dataset: {out_path}")

    def _action_mode(self, epoch):
        """'random' (warmup epoch), 'teleop' (scheduled teleop epochs) or 'cem'."""
        if epoch == self.epochs_warmup:
            return 'random'
        if self.teleop_epochs > 0:
            pos = epoch % self.teleop_cycle
            in_block = (pos < self.teleop_epochs if self.teleop_at_start
                        else pos >= self.teleop_cycle - self.teleop_epochs)
            if in_block:
                return 'teleop'
        return 'cem'

    def _start_teleop(self, epoch):
        """Hand the arm to the keyboard teleop; returns once the operator starts driving."""
        self.env.set_mode('teleop')
        print(f"\n*** TELEOP epoch {epoch}: drive with the keyboard teleop on the robot laptop; "
              f"the rollout starts at the first key press ***")
        while not self.stop_requested and self._ros_ok():
            if self.env.wait_for_teleop(10.0):
                break
            print(f"Waiting for teleop input (epoch {epoch})...")
        self.env.take_applied()   # start the action average at the first frame

    def collect_rollouts(self, epoch):
        """
        Collect observations and save them to replay buffer.

        The action source depends on the epoch (:meth:`_action_mode`): random,
        CEM, or the keyboard teleop. Recorded actions are the env's
        ``info['action']`` (gripper as the binarized target in effect). In
        teleop the action for frame k is the command averaged over its period,
        known only at frame k+1, so it's filled in one step late; windows never
        use the newest action, so every stored window is complete.
        """
        self.model.eval()
        frame_buffer = []
        act_buffer = []
        cond_buffer = []   # measured CVAE condition of each frame in frame_buffer
        idx = 0
        missing_extra = 0  # frames with an extra camera's frame missing (vae.views) this rollout
        ctrl_freq = []
        # self.current_epoch = epoch  # read by beta_goal() inside rollout_info_gain_decoded_batch
        mode = self._action_mode(epoch)
        print(f"Epoch {epoch} rollout: {mode} actions")
        teleop = mode == 'teleop'
        if self.start_z_range is not None:
            # Home first: after an eval or the warmup epoch the arm is wherever it stopped
            self.env.reset()
            move_to_random_start(self.env, self.config.get('hardware'))
        goal_snaps = None
        if teleop:
            self._start_teleop(epoch)
            if self.teleop_goal_every > 0:
                from src.make_goal import GoalSnapshotter
                goal_snaps = GoalSnapshotter(self.teleop_goal_every, {
                    'source': 'trainer_teleop', 'run': str(self.config['run_path']), 'epoch': epoch,
                    'camera': (self.config.get('hardware') or {}).get('camera'),
                    'plane': getattr(self.env, 'plane', None)})
        self.reset_goal_sequence()   # each rollout starts from home at the first goal

        self._init_cem_mu_sig()
        mu = self.init_control.clone()
        sigma = self.sigma.clone()
        last_send = None
        tick = None    # start of the current control period
        num_sent = 0   # actions sent this rollout (state log step index)
        log_pending = False   # teleop: last state log record still needs its action
        cem_times = []
        # No hold: each action runs until the next one is sent, so the arm keeps
        # executing the previous action while the next is planned. frame_buffer[k]
        # is captured right before act_buffer[k] starts, making frame k+1 its result.
        # Each action lasts max(control_period, planning time); keep control_period
        # above the CEM time so every action (random, CEM, scan) has the same length.
        while idx < self.num_rollout_steps and not self.stop_requested and self._ros_ok():

            # Select action: random for the warmup epoch and the very first CEM
            # action, CEM after that. The planner sees the latest frames, padded
            # with the oldest one while the rollout is shorter than past_length.
            # Teleop actions are measured below instead.
            tic = time.time()
            act = None
            if mode == 'random' or (mode == 'cem' and len(frame_buffer) == 0):
                act = torch.from_numpy(self.env.action_space.sample()).to(self.device)
            elif mode == 'cem':
                plan_frames = frame_buffer[-self.past_length:]
                plan_frames = [plan_frames[0]] * (self.past_length - len(plan_frames)) + plan_frames
                plan_conds = None
                if self.cond_fields:
                    plan_conds = cond_buffer[-self.past_length:]
                    plan_conds = [plan_conds[0]] * (self.past_length - len(plan_conds)) + plan_conds
                # Warm-start CEM from the previous step's shifted plan
                mu, cost, sigma = self._select_information_action(plan_frames, mu=mu, sigma=sigma,
                                                                  cond_buffer=plan_conds)
                act = mu[0].clone()
                # Shift the plan for the next step's warm start
                mu[:-1] = mu[1:].clone()
                mu[-1] = self.init_control[0]   # last action reverts to initial mean
                sigma[:-1] = sigma[1:].clone()
                sigma[-1] = self.sigma_init     # last action reverts to initial std
                cem_times.append(time.time() - tic)

            # Wait out the rest of the control period (start to start, so render/step
            # time doesn't add to it), then capture the frame for this action right
            # before it starts
            if tick is not None:
                time.sleep(max(0.0, tick + self.control_period - time.time()))
            tick = time.time()
            img = self.env.render()
            if teleop:
                # Command averaged over the period that just ended = previous frame's action
                applied = torch.from_numpy(self.env.take_applied()).to(self.device)
                if act_buffer:
                    act_buffer[-1] = applied
                if log_pending:
                    self.state_log.set_last_action(applied)
                    log_pending = False
            if img is None:
                self.env.get_logger().warn("Failed to get image from robot; stopping and restarting the window")
                if not teleop:
                    self.env.step(np.zeros(self.action_dim))
                frame_buffer, act_buffer, cond_buffer = [], [], []
                continue

            # Send action to robot (teleop: just read the state)
            obs, _, _, _, info = self.env.step(None if teleop else act.cpu().detach().numpy())
            now = time.time()
            if last_send is not None:
                ctrl_freq.append(now - last_send)
            last_send = now
            # Record the command in effect (gripper binarized). Teleop: placeholder
            # until the next frame.
            if 'action' in (info or {}):   # legacy WX200 env: keep the sampled action
                act = torch.as_tensor(info['action'], dtype=torch.float32, device=self.device)
            if goal_snaps is not None:
                # The frame the model sees (env.render()), so the goal preprocesses like it
                goal_snaps.offer(img, obs, info, t=tick)
            if self.state_log is not None:
                # obs is the EE position as the action starts, i.e. where img was taken
                self.state_log.add(img, obs, act, epoch=epoch, rollout=self.num_logged_rollouts,
                                   step=num_sent, t=now, phase='teleop' if teleop else 'rollout',
                                   info=info)
                log_pending = teleop
            num_sent += 1

            # Model frame: img, plus with extra cameras their frames from the same render
            frame = self._model_frame(img, info)
            if frame is None:
                # Known only after the step, so the action is already running: restart the window
                missing_extra += 1
                frame_buffer, act_buffer, cond_buffer = [], [], []
                if missing_extra > self.num_rollout_steps // 2:
                    # Windows need past + pred frames in a row; a camera that keeps dropping
                    # frames would keep the rollout (and the arm) going without filling any
                    self.env.get_logger().error(
                        f"Extra camera frames missing {missing_extra} times this rollout; ending it "
                        f"after {idx} windows. Check hardware.extra_cameras")
                    break
                self.env.get_logger().warn("Missing extra camera frame; restarting the window")
                continue

            # Slide buffer
            if len(frame_buffer) == self.past_length + self.pred_length:
                frame_buffer.pop(0)
                act_buffer.pop(0)
                if self.cond_fields:
                    cond_buffer.pop(0)
            frame_buffer.append(frame)
            act_buffer.append(act)
            if self.cond_fields:
                # obs: EE position read as this action starts, i.e. where img was taken
                # cond_buffer.append(torch.as_tensor(np.asarray(obs)[self.cond_fields], dtype=torch.float32))
                cond_buffer.append(cond_state(self.cond_fields, obs, info['finger'], info['finger_effort']))
            # Goal collection: the first frame picks this rollout's sequence (the first action is random)
            self.select_rollout_goal(frame_buffer[-1], obs, cond_buffer[-1] if self.cond_fields else None)
            # self._goal_progress(frame_buffer[-1], obs)   # goal sequence: move on once this goal is reached
            self._goal_progress(frame_buffer[-1], obs, cond_buffer[-1] if self.cond_fields else None)

            # Add sample to replay buffer
            cond_add = None
            if self.cond_fields and len(cond_buffer) == self.past_length + self.pred_length:
                cond_add = torch.stack(cond_buffer[0:self.past_length], dim=0)
                if not (cond_add != 0).any(dim=-1).all():
                    # A failed TF read (all-zero obs) in the past frames: no condition, skip the window
                    continue
            if len(frame_buffer) == self.past_length + self.pred_length:
                act_add = torch.stack(
                    [a for a in act_buffer[self.past_length-1:self.past_length-1+self.pred_length]]
                )
                img_curr = torch.stack(frame_buffer[0:self.past_length], dim=0)
                img_next = torch.stack(frame_buffer[self.past_length:(self.past_length+self.pred_length)], dim=0)
                self.replay_buffer.add(
                    img = img_curr,
                    action = act_add,
                    reward = 0.0,
                    next_img = img_next,
                    done = False,
                    cond = cond_add
                )
                self.data_prev[epoch*self.num_rollout_steps + idx] = img_curr
                self.data_act[epoch*self.num_rollout_steps + idx] = act_add
                self.data_next[epoch*self.num_rollout_steps + idx] = img_next
                # Collect for saving when running the pre-populate phase
                if epoch == -1:
                    # Convert (C,H,W) → (H,W,C) per frame, and stack windows
                    prev_win = torch.stack(frame_buffer[0:self.past_length], dim=0).permute(0, 2, 3, 1).cpu()
                    next_win = torch.stack(frame_buffer[self.past_length:(self.past_length+self.pred_length)], dim=0).permute(0, 2, 3, 1).cpu()
                    self._prepop_prev.append(prev_win)
                    self._prepop_next.append(next_win)
                    self._prepop_act.append(act_add.cpu())
                idx += 1
            if idx == (self.num_rollout_steps-1) and ctrl_freq: # and epoch == self.epochs_warmup:
                print(f"Average control frequency ({mode}): {(1. / np.mean(ctrl_freq)):.3f} Hz. \nDon't forget to move the cube!")

        if cem_times:
            print(f"CEM planning took {np.mean(cem_times):.3f}s per action on average")
        if teleop:
            if log_pending:
                self.state_log.set_last_action(self.env.take_applied())
            self.env.set_mode('policy')   # also stops the arm
            if goal_snaps is not None:
                out = DATA_PATH / 'goals' / Path(self.config['run_path']).name / f'teleop_e{epoch:03d}'
                if out.exists() and any(out.glob('*.npz')):   # e.g. a resumed run redoing this epoch
                    out = out.with_name(f"{out.name}_{time.strftime('%Y%m%d_%H%M%S')}")
                goal_snaps.save(out)
        else:
            self.env.step(np.zeros(self.action_dim))
        if self.state_log is not None:
            self.num_logged_rollouts += 1
            self.state_log.save(Path(self.config['run_path']) / "state_log.pt")
        if epoch == self.epochs_warmup:
            print("4 seconds to change cube position; don't reset position...")
            time.sleep(4.0)
        else:
            obs, _ = self.env.reset()

        self.model.train()

    def train(self, epoch):
        """
        Gradient update for model and asychronous policy
        """
        # World model gradient update
        total_model_loss = 0.0
        scaler = torch.cuda.amp.GradScaler()
        for i in range(self.num_batches):
            if self.stop_requested or not self._ros_ok():
                print("Stop requested, ending training loop.")
                break
            # Unload batch
            x, u, r, x_next, done, c = self.replay_buffer.sample(min(self.batch_size, self.num_rollout_steps))
            x, x_next, u = x.to(self.device), x_next.to(self.device), u.to(self.device)
            c = c.to(self.device) if self.model.cond_size else None

            # Forward pass
            with torch.cuda.amp.autocast():
                # train_return = self.model(x, x_next, u, c)
                train_return = self.model(x, x_next, u, c)
                train_return['x'] = x
                train_return['x_next'] = x_next

                # Model loss and backprop
                model_loss, loss_return = self.model_criterion(train_return, epoch)
            self.plotter.log(loss_return)
            self.model_optimizer.zero_grad()
            scaler.scale(model_loss).backward()
            scaler.step(self.model_optimizer)
            scaler.update()
            torch.cuda.empty_cache()
            # model_loss.backward()
            # self.model_optimizer.step()

            # TODO: Raise exception
            if torch.isnan(model_loss):
                print("NaN loss encountered, stopping training.")
                break

            total_model_loss += model_loss.item() * x.size(0)   # Aggregate total epoch loss

        # Compute average model loss
        avg_model_loss = total_model_loss / (self.batch_size*self.num_batches)
        # One column per camera view (multi-camera frames stack the views' RGB in channels)
        views = config_views(self.config)
        fig, ax = plt.subplots(2, len(views), figsize=(6 * len(views), 8), squeeze=False)
        for i, view in enumerate(views):
            suffix = f" ({view})" if len(views) > 1 else ""
            ax[0, i].imshow(cv2.cvtColor(train_return['x_pred'][0,0][3*i:3*i+3].permute(1,2,0).detach().cpu().to(torch.float32).numpy(), cv2.COLOR_BGR2RGB))
            ax[0, i].set_title("Model Prediction" + suffix)
            ax[1, i].set_title("Ground Truth" + suffix)
            ax[1, i].imshow(cv2.cvtColor(train_return['x_next'][0,-1][3*i:3*i+3].permute(1,2,0).cpu().numpy(), cv2.COLOR_BGR2RGB))
        run_path = Path(self.config['run_path'])
        run_path.mkdir(parents=True, exist_ok=True)
        fig.savefig(run_path / "train_pred.png")
        plt.close(fig)

        return avg_model_loss

    def learn(self):
        try:
            model_loss = 0.0
            pbar = tqdm(range(self.start_epoch, self.num_epochs), desc="Training")
            if self.stop_requested or not self._ros_ok():
                print("Stop requested, ending learning loop.")
                return
            for epoch in range(self.start_epoch, self.num_epochs):
                if self.stop_requested or not self._ros_ok():
                    print("Stop requested, ending learning loop.")
                    break
                self.curr_epoch = epoch
                # Periodic expert demo (epoch 0 too, unless the library already seeded the buffer)
                if self.demo_every > 0 and epoch % self.demo_every == 0 and (epoch > 0 or not self.library_in_buffer):
                    self._add_demo(epoch)
                model_loss = self.train(epoch)
                if (epoch % 10) == 0:
                    print(f"Training done at {epoch}".format(epoch))

                pbar.set_postfix({
                    'Epoch': epoch+1,
                    'Model Loss': f"{model_loss:.4f}"})
                pbar.update(1)

                self.collect_rollouts(epoch)
                if (epoch % 10) == 0:
                    print(f"Collected rollouts at {epoch}".format(epoch))
                if (epoch+1) % 10 == 0:
                    # show model video every 10 epochs
                    self.model.eval()
                    # if self.config['train']['eval']: self.evaluate(self.config['run_path'], max_steps=self.eval_num_rollout_steps)
                    if self.config['train']['eval']: self.evaluate(self.config['run_path'])
                    self.model.train()
                self.plotter.save(self.config['run_path'])
                if self.stop_requested or not self._ros_ok():
                    break   # cut short: not a finished epoch
                self._end_epoch(epoch)

            pbar.close()
        except KeyboardInterrupt:
            self.interrupted = True
            print('Manual interrupt occured, ending training')


class HardwareOfflineTrainer(ClosedLoopHardwareTrainer):
    """
    Hardware training on recorded data only: the hardware trainer's own
    gradient step (ClosedLoopHardwareTrainer.train), no robot, no rollouts.
    The whole training split goes into a replay buffer sized to hold it (so
    nothing is evicted); each epoch runs closed_loop.num_batches batches of
    train.batch_size sampled from it. Evaluate afterwards on the robot with the
    closed-loop config (train.load_path + eval_only).

    With ``closed_loop.replay_log`` (an online run's ``state_log.pt``) it
    instead replays that run's buffer schedule: a FIFO buffer of
    ``buffer_capacity`` seeded like the online run (the training split, or with
    ``epochs_warmup < 0`` the logged epoch -1 rollouts), then each epoch trains
    and adds the windows logged at that epoch, with ``demo_every`` demos as
    online. Use the online run's data/closed_loop settings.
    """
    def __init__(self, dataset, model, config, device):
        BaseTrainer.__init__(self, dataset, model, config, device)   # split, optimizer, loss, plotter
        self.env = None             # main.py skips the robot visualization without an env
        self.uses_ros = False       # train() checks _ros_ok()
        self.stop_requested = False
        self.closed_cfg = config.get('closed_loop', {})
        self.num_batches = config['closed_loop']['num_batches']
        self.past_length = config['trans']['past_length']
        self.pred_length = config['trans']['pred_length']
        self.replay_log = self.closed_cfg.get('replay_log')
        if self.replay_log:
            self._init_replay(config, device)
            return
        # train() samples min(batch_size, num_rollout_steps); there are no rollouts here
        self.num_rollout_steps = self.batch_size
        self.replay_buffer = ReplayBuffer(self.in_image_shape, model.control_size,
                                          len(self.dataset), device, config)
        for i in range(len(self.dataset)):
            x, x_next, u, *c = self.dataset[i]   # + measured condition if conditional
            self.replay_buffer.add(img=x, action=u, reward=0.0, next_img=x_next, done=False,
                                   cond=c[0] if c else None)
        print(f"Replay buffer holds all {self.replay_buffer.size} training windows (offline)")

    def _init_replay(self, config, device):
        """Buffer, seed and per-epoch segments for ``closed_loop.replay_log`` (see the class doc)."""
        path = Path(self.replay_log)
        path = path if path.is_absolute() else PROJECT_ROOT / path
        self.log = torch.load(path, weights_only=False, mmap=True)   # mmap: raw frames can be many GB
        self.data_cfg = data_cfg_with_defaults(config['data'])
        self.cond_fields = cond_fields(config)
        self.view_cfgs = view_data_cfgs(config)   # extra cameras (vae.views); empty for one
        missing = [v for v in self.view_cfgs if f'images_{v}' not in self.log or f'valid_{v}' not in self.log]
        if missing:
            raise ValueError(f"replay_log {self.replay_log} has no {missing} frames, but the model uses those "
                             f"cameras (vae.views); it was recorded without them in hardware.extra_cameras")
        base = getattr(self.dataset, 'dataset', None)
        res = [int(self.log['images'].shape[1]), int(self.log['images'].shape[2])]
        if (self.data_cfg['crop'] is not None and base is not None
                and base.recording.get('resolution') != res):
            raise ValueError(f"data.crop is in native pixels but replay_log frames are {res}, "
                             f"data.libraries {base.recording.get('resolution')}")
        if self.log['action'].shape[1] < self.model.control_size:
            raise ValueError(f"replay_log records {self.log['action'].shape[1]}D actions, "
                             f"trans.control_size is {self.model.control_size}")
        period = control_period(config.get('hardware'))
        self.replay_epochs = {}   # logged epoch -> its (start, end) segments, in log order
        for start, end in split_segments(self.log, period):
            self.replay_epochs.setdefault(int(self.log['epoch'][start]), []).append((start, end))

        # As online: sample min(batch_size, num_rollout_steps) from a FIFO of buffer_capacity
        self.num_rollout_steps = config['closed_loop']['num_rollout_steps']
        self.replay_buffer = ReplayBuffer(self.in_image_shape, self.model.control_size,
                                          config['closed_loop']['buffer_capacity'], device, config)
        if config['closed_loop'].get('epochs_warmup', 3) >= 0:
            for i in range(len(self.dataset)):
                x, x_next, u, *c = self.dataset[i]
                self.replay_buffer.add(img=x, action=u, reward=0.0, next_img=x_next, done=False,
                                       cond=c[0] if c else None)
        else:
            self._add_replay(-1)   # the online run seeded with random robot rollouts instead
        self.library_in_buffer = self.replay_buffer.size > 0 and -1 not in self.replay_epochs
        self._init_demos()
        epochs = sorted(e for e in self.replay_epochs if e >= 0)
        print(f"Replay of {path}: {len(self.log['phase'])} frames in "
              f"{sum(map(len, self.replay_epochs.values()))} segments over epochs "
              f"{epochs[0] if epochs else '-'}-{epochs[-1] if epochs else '-'}; buffer "
              f"{self.replay_buffer.size}/{self.replay_buffer.capacity} after seeding")
        if epochs and self.num_epochs > epochs[-1] + 1:
            print(f"Replay: epochs {epochs[-1] + 1}-{self.num_epochs - 1} have no logged rollouts "
                  f"and train on the buffer as it stands")

    def _add_replay(self, epoch):
        """
        Add the windows logged at ``epoch``, in log order, as collect_rollouts
        added them online: every past+pred span within a segment, preprocessed
        like the library frames, skipping windows whose past frames have a
        failed EE read when conditional. Returns the number added.
        """
        P, F = self.past_length, self.pred_length
        added = 0
        for start, end in self.replay_epochs.get(epoch, []):
            if end - start < P + F:
                continue
            frames = np.stack([preprocess_np(f, self.data_cfg) for f in self.log['images'][start:end].numpy()])
            # Extra cameras: stacked after the main frame in channels; windows need every frame of them
            valid = np.ones(end - start, dtype=bool)
            for v, cfg in self.view_cfgs.items():
                frames = np.concatenate([frames, np.stack(
                    [preprocess_np(f, cfg) for f in self.log[f'images_{v}'][start:end].numpy()])], axis=-1)
                valid &= self.log[f'valid_{v}'][start:end].numpy().astype(bool)
            actions = self.log['action'][start:end, :self.model.control_size].float()
            # ee = self.log['ee_pos'][start:end][:, self.cond_fields].float() if self.cond_fields else None
            ee = (cond_state(self.cond_fields, self.log['ee_pos'][start:end].numpy(),
                               self.log['finger'][start:end].numpy(),
                               self.log['finger_effort'][start:end].numpy() if 'finger_effort' in self.log
                               else np.nan) if self.cond_fields else None)
            for s in range(end - start - (P + F) + 1):
                cond = ee[s:s + P] if ee is not None else None
                if cond is not None and not ((cond != 0).any(dim=-1) & torch.isfinite(cond).all(dim=-1)).all():
                    continue
                if not valid[s:s + P + F].all():
                    continue
                self.replay_buffer.add(img=to_tensor(frames[s:s + P]), action=actions[s + P - 1:s + P - 1 + F],
                                       reward=0.0, next_img=to_tensor(frames[s + P:s + P + F]), done=False,
                                       cond=cond)
                added += 1
        return added

    def learn(self):
        try:
            pbar = tqdm(range(self.start_epoch, self.num_epochs), desc="Training (offline)")
            for epoch in pbar:
                self.curr_epoch = epoch
                if self.replay_log:
                    # Same order as ClosedLoopHardwareTrainer.learn: demo, train, then this epoch's rollouts
                    if (self.demo_every > 0 and epoch % self.demo_every == 0
                            and (epoch > 0 or not self.library_in_buffer)):
                        self._add_demo(epoch)
                model_loss = self.train(epoch)
                postfix = {'Model Loss': f"{model_loss:.4f}"}
                if self.replay_log:
                    postfix['Added'] = self._add_replay(epoch)
                    postfix['Buffer'] = self.replay_buffer.size
                pbar.set_postfix(postfix)
                self.plotter.save(self.config['run_path'])
                self._end_epoch(epoch)
        except KeyboardInterrupt:
            self.interrupted = True
            print('Manual interrupt occured, ending training')

    def _checkpoint_extra(self):
        if self.replay_log:   # the buffer's contents depend on the epochs replayed so far
            return {'replay_buffer': self.replay_buffer.state_dict(), 'demo_next': self._demo_next}
        return {}   # the replay buffer is rebuilt from the library at startup

    def _restore_extra(self, state):
        if self.replay_log:
            if 'replay_buffer' not in state:
                raise ValueError('closed_loop.replay_log: this checkpoint has no replay buffer '
                                 '(saved without replay); resume it without replay_log')
            self.replay_buffer.load_state_dict(state['replay_buffer'])
            self._demo_next = state.get('demo_next', 0)
