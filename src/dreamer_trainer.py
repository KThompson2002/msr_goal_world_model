"""
Trainers for the Dreamer-style model on hardware (``trans.model: dreamer``; src/model/dreamer_rssm.py).

Ported from branch ``claude-dreamer`` (src/dreamer_trainer.py there, written for Meta-World) to the episode
libraries and the Stretch. What differs from the window-model hardware trainers:

- **Storage**: a step-wise :class:`SequenceReplayBuffer` instead of past + pred windows. Library episodes go in
  whole, laid end to end with episode-start flags (``SequenceDataset.episode_sequences``).
- **Training**: ``train.batch_size`` sequences of ``train.seq_len`` real steps per update, filtered by the model from
  the zero state (``DreamerRSSM.observe``), :class:`DreamerLoss`, gradient-norm clip ``train.grad_clip`` (Dreamer:
  100), fp32 (no autocast).
- **Robot state** (``trans.proprio_obs_fields``): each frame's measured state is an observation of the model.

- **Offline** (``closed_loop.policy: hardware_offline``, :class:`DreamerHardwareOfflineTrainer`), with or without
  ``closed_loop.replay_log`` (playback of an online run's ``state_log.pt``).
- **On the robot** (``closed_loop.policy: hardware``, :class:`DreamerHardwareTrainer`): online training, with CEM
  rollouts (``closed_loop.objective: informative | pixel | goal``) added to the sequence buffer, and the goal-directed eval
  (``Evaluator._collect_dreamer_hardware_rollout``; alone with ``train.eval_only``).

Author: Kyle Thompson
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.dataset import cat_sequences, step_sequence
from src.model.dreamer_rssm import kl_diag_gaussian
from src.preprocess import data_cfg_with_defaults, preprocess_np
from src.remote_env import control_period, move_to_random_start
from src.replay_buffer import SequenceReplayBuffer
from src.state_log import split_segments
from src.trainer import PROJECT_ROOT, BaseTrainer, ClosedLoopHardwareTrainer
from src.utils import cond_state


class DreamerSequenceMixin:
    """
    What the offline and the robot trainer share: the sequence buffer (``self.replay_buffer``), demos from the episode
    library (``self.library``) and the gradient updates on buffer sequences.
    """
    test_batch = None   # held-out sequences (offline trainer)

    def _init_sequence_cfg(self, config):
        train_cfg = config['train']
        self.seq_len = int(train_cfg.get('seq_len', 32))
        self.grad_clip = float(train_cfg.get('grad_clip', 100.0) or 0.0)
        self.context = int(train_cfg.get('context', 5))     # filtered steps before the open-loop prediction plot

    def _add_steps(self, seq, what):
        """Add a ``(frames, prev_actions, is_first, proprio)`` sequence to the FIFO, oldest steps first out."""
        frames, acts, first, prop = seq
        cap = self.replay_buffer.capacity
        if len(frames) > cap:
            print(f'Replay: {what} has {len(frames)} steps, more than the buffer ({cap}); keeping the newest')
            frames, acts, first, prop = (None if x is None else x[-cap:] for x in (frames, acts, first, prop))
            first = first.clone()
            first[0] = True
            acts = acts.clone()
            acts[0] = 0.0
        self.replay_buffer.add_many(frames, acts, first, prop)
        return len(frames)

    def _init_demos(self):
        """``closed_loop.demo_every`` (0: never): the training episodes whose source is in ``demo_sources``, cycled in
        order (:meth:`_add_demo`)."""
        self.demo_every = int(self.closed_cfg.get('demo_every', 0))
        self._demo_next = 0
        sources = self.closed_cfg.get('demo_sources', ['teleop'])
        self.demo_episodes = [e for e, ep in enumerate(self.library.episodes)
                              if e not in self.library.test_episodes and ep['source'] in sources]
        if self.demo_every > 0 and not self.demo_episodes:
            raise ValueError(f'closed_loop.demo_every is {self.demo_every} but data.libraries has no training '
                             f'episodes with source in {sources}')

    def _add_demo(self, epoch):
        """The next demo episode into the buffer (as ``ClosedLoopHardwareTrainer._add_demo``)."""
        e = self.demo_episodes[self._demo_next % len(self.demo_episodes)]
        n = self._add_steps(self.library.episode_sequences(proprio_fields=self.proprio_fields, episodes=[e]),
                            f'demo episode {e}')
        print(f"Epoch {epoch}: added demo {self._demo_next % len(self.demo_episodes) + 1}/"
              f"{len(self.demo_episodes)} ({n} steps) to the sequence buffer")
        self._demo_next += 1

    def _to_device(self, batch):
        return tuple(None if x is None else x.to(self.device) for x in batch)

    def train(self, epoch):
        """``num_batches`` updates on buffer sequences; returns the mean loss."""
        self.model.train()
        total = 0.0
        for _ in range(self.num_batches):
            frames, actions, first, proprio = self.replay_buffer.sample(self.batch_size, self.seq_len)
            out = self.model(frames, actions, first, proprio)
            loss, terms = self.model_criterion(out, epoch)
            if torch.isnan(loss):
                raise FloatingPointError(f'NaN loss at epoch {epoch}: {terms}')
            self.plotter.log(terms)
            self.model_optimizer.zero_grad()
            loss.backward()
            if self.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.model_optimizer.step()
            total += loss.item()
        return total / max(1, self.num_batches)

    @torch.no_grad()
    def plot_prediction(self, path, n_show=10):
        """A held-out (else training) sequence: real frames, the filtered reconstruction, and the open-loop prediction
        from step ``context`` under the recorded actions (prior means)."""
        self.model.eval()
        if self.test_batch is not None:
            frames, actions, first, proprio = (None if x is None else x[:1] for x in self.test_batch)
        else:
            frames, actions, first, proprio = self.replay_buffer.sample(1, self.seq_len)
        frames, actions, first, proprio = self._to_device((frames, actions, first, proprio))
        T = frames.shape[1]
        c = min(self.context, T - 1)
        out = self.model.observe(frames, actions, first, proprio=proprio, sample=False)
        recon = self.model.decode(out['h'][0], out['post_mu'][0])                       # [T, 3, H, W]
        hs, zs, _, _ = self.model.imagine(out['h'][:, c - 1], out['post_mu'][:, c - 1], actions[:, c:], sample=False)
        pred = self.model.decode(hs[0], zs[0])                                          # [T - c, 3, H, W]
        cols = list(range(max(0, c - 2), min(T, c - 2 + n_show)))
        fig, ax = plt.subplots(3, len(cols), figsize=(1.6 * len(cols), 5.2), squeeze=False)
        show = lambda a, img: (a.imshow(img.permute(1, 2, 0).clamp(0, 1).cpu().numpy()), a.axis('off'))
        for j, t in enumerate(cols):
            show(ax[0, j], frames[0, t]); ax[0, j].set_title(f't={t}', fontsize=8)
            show(ax[1, j], recon[t])
            if t >= c:
                show(ax[2, j], pred[t - c])
            else:
                ax[2, j].axis('off')
        ax[0, 0].text(-0.1, 0.5, 'real', transform=ax[0, 0].transAxes, ha='right', va='center')
        ax[1, 0].text(-0.1, 0.5, 'filtered', transform=ax[1, 0].transAxes, ha='right', va='center')
        ax[2, cols.index(c)].text(-0.1, 0.5, 'open loop', transform=ax[2, cols.index(c)].transAxes,
                                  ha='right', va='center')
        fig.suptitle(f'filtered for {c} steps, then predicted from the recorded actions')
        fig.tight_layout()
        Path(path).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(path) / 'train_pred.png', dpi=110)
        plt.close(fig)
        self.model.train()


class DreamerHardwareOfflineTrainer(DreamerSequenceMixin, BaseTrainer):
    """
    Offline training of the Dreamer-style model on ``data.libraries``: the training episodes fill a sequence buffer
    sized to hold them; each epoch runs ``closed_loop.num_batches`` updates. After every epoch the model is scored
    on held-out sequences (the test episodes; ``Test ...`` terms in the loss plot) and ``train_pred.png`` shows a
    test episode filtered for ``train.context`` steps then predicted open loop under its recorded actions.
    """
    supports_resume = True

    def __init__(self, dataset, model, config, device):
        if not hasattr(dataset, 'episode_sequences'):
            raise ValueError('the Dreamer trainers need an episode-library dataset (data: block)')
        BaseTrainer.__init__(self, dataset, model, config, device)   # split, optimizer, loss, plotter
        self.library = dataset      # BaseTrainer replaces self.dataset with its train subset
        self.env = None             # main.py skips the robot visualization without an env
        self.uses_ros = False
        self.stop_requested = False
        self.closed_cfg = config.get('closed_loop', {})
        self.num_batches = int(self.closed_cfg['num_batches'])
        self._init_sequence_cfg(config)
        self.proprio_fields = list(getattr(model, 'proprio_fields', []))

        self.replay_log = self.closed_cfg.get('replay_log')
        if self.replay_log:
            self._init_replay(config, dataset, device)
        else:
            frames, acts, first, prop = dataset.episode_sequences('train', self.proprio_fields)
            self.replay_buffer = SequenceReplayBuffer(frames.shape[1:], model.control_size, len(frames), device,
                                                      proprio_size=len(self.proprio_fields))
            self.replay_buffer.add_many(frames, acts, first, prop)
            print(f'Sequence buffer holds all {len(frames)} training steps ({int(first.sum())} episode starts); '
                  f'{self.batch_size} x {self.seq_len}-step sequences per update')
        if len(self.replay_buffer) < self.seq_len:
            raise ValueError(f'train.seq_len {self.seq_len} is longer than the {len(self.replay_buffer)} '
                             f'steps in the buffer')

        # Held-out sequences: fixed windows of the test episodes (none without test episodes)
        self.test_history = {}   # loss term -> [(epoch, value)]
        self.test_batch = None
        if dataset.test_episodes:
            tf, ta, tfirst, tp = dataset.episode_sequences('test', self.proprio_fields)
            tfirst = tfirst.clone()
            starts = torch.nonzero(tfirst).flatten().tolist() + [len(tf)]
            L = self.seq_len
            wins = [(a, a + L) for s, e in zip(starts[:-1], starts[1:]) for a in range(s, e - L + 1, L)]
            if wins:
                sl = lambda x: torch.stack([x[a:b] for a, b in wins])
                first_w = sl(tfirst)
                first_w[:, 0] = True   # every window starts from the zero state
                self.test_batch = (sl(tf).float() / 255.0, sl(ta), first_w,
                                   sl(tp) if tp is not None else None)
                print(f'Held-out: {len(wins)} test sequences of {self.seq_len} steps '
                      f'({len(starts) - 1} test episodes, tiled)')
            else:
                print(f'Held-out: no test episode has {self.seq_len} steps; no test loss')

    # ---- closed_loop.replay_log: playback of an online run -------------------------------------------------------
    def _init_replay(self, config, dataset, device):
        """
        Replay an online run's buffer schedule from its ``state_log.pt`` (as ``HardwareOfflineTrainer`` does for
        the window model): a FIFO sequence buffer of ``closed_loop.buffer_capacity`` *steps*, seeded with the
        training episodes of ``data.libraries``; each epoch adds the ``demo_every`` demo (as online: before
        training, from epoch 1 when the library seeded the buffer), trains, then adds the rollout(s) logged at
        that epoch. Use the online run's data / closed_loop settings. Each logged rollout segment
        (:func:`src.state_log.split_segments`) is one episode: frames preprocessed like the library frames,
        previous actions within the segment, robot state from the logged EE position, finger and effort.
        """
        path = Path(self.replay_log)
        path = path if path.is_absolute() else PROJECT_ROOT / path
        self.log = torch.load(path, weights_only=False, mmap=True)   # mmap: raw frames can be many GB
        self.data_cfg = data_cfg_with_defaults(config['data'])
        if self.log['action'].shape[1] < self.model.control_size:
            raise ValueError(f"replay_log records {self.log['action'].shape[1]}D actions, "
                             f"trans.control_size is {self.model.control_size}")
        if self.data_cfg['crop'] is not None:
            raise ValueError('closed_loop.replay_log: data.crop is in native pixels, but the log holds the '
                             'already-resized render() frames')
        need = [f for f in self.proprio_fields if f >= 3]
        if 3 in need and 'finger' not in self.log:
            raise ValueError('replay_log has no finger readings, but trans.proprio_obs_fields uses field 3')
        if 4 in need and 'finger_effort' not in self.log:
            raise ValueError('replay_log has no finger_effort, but trans.proprio_obs_fields uses field 4 (effort)')
        period = control_period(config.get('hardware'))
        self.replay_epochs = {}   # logged epoch -> its (start, end) segments, in log order
        for start, end in split_segments(self.log, period):
            self.replay_epochs.setdefault(int(self.log['epoch'][start]), []).append((start, end))

        library = dataset.episode_sequences('train', self.proprio_fields)
        capacity = int(self.closed_cfg['buffer_capacity'])
        self.replay_buffer = SequenceReplayBuffer(library[0].shape[1:], self.model.control_size, capacity, device,
                                                  proprio_size=len(self.proprio_fields))
        if self.closed_cfg.get('epochs_warmup', 3) < 0:
            self._add_replay(-1)   # the online run seeded with random robot rollouts instead
        else:
            self._add_steps(library, 'library')
        self.library_in_buffer = len(self.replay_buffer) > 0 and -1 not in self.replay_epochs

        self._init_demos()
        epochs = sorted(e for e in self.replay_epochs if e >= 0)
        print(f"Replay of {path}: {len(self.log['phase'])} frames in "
              f"{sum(map(len, self.replay_epochs.values()))} segments over epochs "
              f"{epochs[0] if epochs else '-'}-{epochs[-1] if epochs else '-'}; sequence buffer "
              f"{len(self.replay_buffer)}/{capacity} steps after seeding"
              + (f'; a demo of {len(self.demo_episodes)} every {self.demo_every} epochs' if self.demo_every else ''))
        if epochs and self.num_epochs > epochs[-1] + 1:
            print(f"Replay: epochs {epochs[-1] + 1}-{self.num_epochs - 1} have no logged rollouts "
                  f"and train on the buffer as it stands")

    def _log_segment(self, start, end):
        """One logged rollout segment -> a :func:`step_sequence` (with its dropped-frame count)."""
        frames = np.stack([preprocess_np(f, self.data_cfg) for f in self.log['images'][start:end].numpy()])
        actions = self.log['action'][start:end, :self.model.control_size].float()
        effort = self.log['finger_effort'][start:end].numpy() if 'finger_effort' in self.log else np.nan
        finger = self.log['finger'][start:end].numpy() if 'finger' in self.log else np.full(end - start, np.nan)
        state = cond_state(list(range(5)), self.log['ee_pos'][start:end].numpy(), finger, effort)
        return step_sequence(frames, actions, state, self.proprio_fields)

    def _add_replay(self, epoch):
        """Add the rollout segments logged at ``epoch``, in log order; returns the number of steps added."""
        parts, dropped = [], 0
        for start, end in self.replay_epochs.get(epoch, []):
            *seq, d = self._log_segment(start, end)
            dropped += d
            if len(seq[0]):
                parts.append(seq)
        if dropped:
            print(f'Replay epoch {epoch}: dropped {dropped} frames with a failed robot-state read')
        return self._add_steps(cat_sequences(parts), f'epoch {epoch}') if parts else 0

    @torch.no_grad()
    def test_terms(self, epoch):
        """Loss terms on the held-out sequences (posterior means: no sampling noise), or None."""
        if self.test_batch is None:
            return None
        self.model.eval()
        frames, actions, first, proprio = self._to_device(self.test_batch)
        out = self.model(frames, actions, first, proprio)
        _, terms = self.model_criterion(out, epoch)
        self.model.train()
        return terms

    def learn(self):
        run_path = Path(self.config['run_path'])
        try:
            pbar = tqdm(range(self.start_epoch, self.num_epochs), desc='Training (Dreamer, offline)')
            for epoch in pbar:
                self.curr_epoch = epoch
                if self.replay_log and (self.demo_every > 0 and epoch % self.demo_every == 0
                                        and (epoch > 0 or not self.library_in_buffer)):
                    self._add_demo(epoch)   # same order as online: demo, train, then this epoch's rollouts
                loss = self.train(epoch)
                postfix = {'Loss': f'{loss:.1f}'}
                if self.replay_log:
                    postfix['Added'] = self._add_replay(epoch)
                    postfix['Buffer'] = len(self.replay_buffer)
                test = self.test_terms(epoch)
                if test is not None:
                    for k, v in test.items():
                        self.test_history.setdefault(k, []).append((epoch, v))
                    postfix['Test recon'] = f"{test[r'$x$ Reconstruction Loss']:.1f}"
                pbar.set_postfix(postfix)
                if epoch % 5 == 0 or epoch == self.num_epochs - 1:
                    self.plot_prediction(run_path)
                    self.plot_test_history(run_path)
                self.plotter.save(run_path)
                self._end_epoch(epoch)
        except KeyboardInterrupt:
            self.interrupted = True
            print('Manual interrupt occured, ending training')

    test_history = None

    def plot_test_history(self, path):
        """Held-out loss terms per epoch -> ``test_loss.png``."""
        if not self.test_history:
            return
        keys = list(self.test_history)
        fig, axs = plt.subplots(len(keys), 1, figsize=(7, 2.4 * len(keys)), squeeze=False)
        for ax, k in zip(axs[:, 0], keys):
            ep, v = zip(*self.test_history[k])
            ax.plot(ep, v, marker='.')
            ax.set_title(f'held-out {k}', fontsize=9)
            ax.grid(True)
        axs[-1, 0].set_xlabel('epoch')
        fig.tight_layout()
        fig.savefig(Path(path) / 'test_loss.png', dpi=100)
        plt.close(fig)

    def _checkpoint_extra(self):
        extra = {'test_history': self.test_history}
        if self.replay_log:   # the buffer's contents depend on the epochs replayed so far
            extra.update(replay_buffer=self.replay_buffer.state_dict(), demo_next=self._demo_next)
        return extra   # without replay the buffer is rebuilt from the library at startup

    def _restore_extra(self, state):
        self.test_history = state.get('test_history') or {}
        if self.replay_log:
            if 'replay_buffer' not in state:
                raise ValueError('closed_loop.replay_log: this checkpoint has no sequence buffer '
                                 '(saved without replay); resume it without replay_log')
            self.replay_buffer.load_state_dict(state['replay_buffer'])
            self._demo_next = state.get('demo_next', 0)


class DreamerHardwareTrainer(DreamerSequenceMixin, ClosedLoopHardwareTrainer):
    """
    The Dreamer-style model on the robot (``closed_loop.policy: hardware``): online training, and the robot eval.

    Reuses :class:`ClosedLoopHardwareTrainer` for the env, goals (single, sequence, collection with
    ``goal_select``), goal-reached tests, ``eval_goal_path`` and the eval videos; only what touches the model differs:

    - **State**: the eval rollout (``Evaluator._collect_dreamer_hardware_rollout``) filters the live episode: after
      each frame, ``obs_step`` with the action that led to it and the frame's robot state; reset at the rollout start
      and after a dropped frame.
    - **Training** (``learn`` of the window trainer): the buffer starts with ``data.libraries``; each epoch trains on
      buffer sequences, then adds one rollout (:meth:`collect_rollouts`).
    - **Planning** (:meth:`plan`): CEM over ``plan_horizon`` actions, same settings and warm start as the window
      model. Each candidate is imagined from the state predicted after the action still running, and scored by
      ``closed_loop.objective`` (the eval: ``eval_objective`` with an ``eval_goal_path``). ``informative``:
      :meth:`info_gain`. ``pixel``: :meth:`pixel_gain`. ``goal``: minus the distance from the goal head's readout of each imagined state to the
      goal's embedding, reduced over the horizon by ``closed_loop.goal_reduce`` (``mean`` default | ``min`` |
      ``last``; ``goal_next_step: True`` scores the first step only).
    - **Goal space**: goals, the latent reached tests (``kl``, ``mu_ratio``, ``mu_progress``, ``half_gap``) and goal
      selection compare history-free goal embeddings ``g(o, s)`` (``DreamerRSSM.goal_embed_stats``) of the frame
      and its robot state (``trans.proprio_obs_fields``), so goals need those readings (``.npz`` goals from
      src/make_goal.py; ``finger`` for field 3, ``finger_effort`` for field 4).
    """
    GOAL_REDUCE = ('mean', 'min', 'last')
    OBJECTIVES = ('goal', 'informative', 'pixel')
    REPLAY_FILE = 'actions.json'    # a goal sequence's demo actions (src/make_goal.py, collect --goal-every)
    supports_action_replay = True   # closed_loop.eval_objective: action_replay (replay_plan)

    def __init__(self, dataset, model, config, device):
        closed = config.get('closed_loop', {})
        self.eval_only = bool(config['train'].get('eval_only', False))
        if closed.get('objective') not in self.OBJECTIVES:
            raise NotImplementedError(f"Dreamer model on the robot: closed_loop.objective must be "
                                      f"{' | '.join(self.OBJECTIVES)} (got {closed.get('objective')!r})")
        if closed.get('eval_goal_path') and closed.get('eval_objective', 'goal') not in ('goal', 'action_replay'):
            raise NotImplementedError('Dreamer model on the robot: closed_loop.eval_objective must be goal | '
                                      'action_replay')
        if not self.eval_only and int(closed.get('epochs_warmup', 3)) < 0:
            raise NotImplementedError('Dreamer model on the robot: the buffer is seeded by data.libraries; '
                                      'set closed_loop.epochs_warmup >= 0')
        if int(closed.get('teleop_epochs', 0)) > 0:
            raise NotImplementedError('Dreamer model on the robot: closed_loop.teleop_epochs is not ported yet')
        if closed.get('eval_teleop', False):
            raise NotImplementedError('Dreamer model on the robot: closed_loop.eval_teleop is not ported yet')
        self.goal_reduce = closed.get('goal_reduce', 'mean')
        if self.goal_reduce not in self.GOAL_REDUCE:
            raise ValueError(f"closed_loop.goal_reduce must be {' | '.join(self.GOAL_REDUCE)}, got {self.goal_reduce!r}")
        # informative / pixel: weight gamma^k on imagined step k (branch claude-dreamer's cem_gamma, 0.75 there). Default 1.0
        # keeps the undiscounted mean of configs written before this option
        self.cem_gamma = float(closed.get('cem_gamma', 1.0))
        if not 0.0 < self.cem_gamma <= 1.0:
            raise ValueError(f'closed_loop.cem_gamma must be in (0, 1], got {self.cem_gamma}')
        self.library = dataset   # the base class replaces self.dataset with its train subset
        self._init_sequence_cfg(config)
        super().__init__(dataset, model, config, device)
        if not config['train'].get('eval', True):
            raise ValueError('the robot trainer needs train.eval: True (it builds the evaluator)')
        self.data_prev = self.data_act = self.data_next = None   # window storage, unused here
        # The base class filled a window buffer; this model trains on sequences
        self.replay_buffer = SequenceReplayBuffer(self.in_image_shape, model.control_size, closed['buffer_capacity'],
                                                  device, proprio_size=len(self.proprio_fields))
        if not self.eval_only:
            n = self._add_steps(dataset.episode_sequences('train', self.proprio_fields), 'library')
            print(f'Sequence buffer: {n}/{self.replay_buffer.capacity} steps from data.libraries; '
                  f'{self.batch_size} x {self.seq_len}-step sequences per update')
            if n < self.seq_len:
                raise ValueError(f'train.seq_len {self.seq_len} is longer than the {n} steps in the buffer')
        self._replay_cache = {}   # goal sequence dir -> its demo actions [T, A] (replay_actions)
        if self.eval_objective == 'action_replay' and self.eval_goal_path:
            with self.eval_goals():   # every candidate needs its actions: fail now, not at the first eval
                seqs = (self._goal_candidates(self.goal_collection) if self.goal_collection is not None
                        else [self.goal_sequence_path])
                lengths = [len(self.replay_actions(s)) for s in seqs]
            print(f'[replay] eval: open-loop replay of the demo actions of the selected goal sequence in '
                  f'{self.eval_goal_path} ({len(seqs)} demos, {min(lengths)}-{max(lengths)} actions)')
        print(f"Dreamer on the robot, {self.obj_fun} objective: CEM {self.num_action_samples} samples x {self.cem_iters} iters over "
              f"{self.plan_horizon} steps, discount {self.cem_gamma}, goal distance ({self.goal_reduce}"
              f"{', first step only' if self.goal_next_step else ''}); robot state fields {self.proprio_fields}")

    @property
    def proprio_fields(self):
        return list(self.model.proprio_fields)

    # ---- robot state ---------------------------------------------------------------------------------------------
    def robot_state(self, obs, finger=np.nan, effort=np.nan):
        """The model's robot state ``[P]`` (raw units) from the env's EE position and gripper readings; None when
        the reading failed (all-zero EE position, or a NaN field the model uses)."""
        s = cond_state(self.proprio_fields, obs, np.nan if finger is None else finger, effort).float()
        if not np.any(np.asarray(obs, dtype=np.float32)) or not torch.isfinite(s).all():
            return None
        return s

    # ---- goals in the history-free goal space ------------------------------------------------------------------
    def _read_goal(self, goal_file):
        goal = super()._read_goal(goal_file)   # cond_fields is empty: check the robot state fields here
        if goal['ee_pos'] is None:
            raise ValueError(f'goal {goal_file.name}: the Dreamer model embeds goals with their robot state; '
                             f'use .npz goals with their EE position (src/make_goal.py)')
        if 3 in self.proprio_fields and (goal['finger'] is None or not np.isfinite(goal['finger'])):
            raise ValueError(f'goal {goal_file.name} has no finger reading, but trans.proprio_obs_fields uses the '
                             f'finger; re-make it with src/make_goal.py')
        if 4 in self.proprio_fields and not np.isfinite(goal['effort']):
            raise ValueError(f'goal {goal_file.name} has no finger effort reading, but trans.proprio_obs_fields '
                             f'uses the effort; re-make it with src/make_goal.py')
        return goal

    @torch.no_grad()
    def _frame_posterior(self, frame, cond=None):
        """Goal embedding ``(mu, log_var)`` ``[1, S]`` of a frame ``[3, h, w]``; ``cond`` is its robot state ``[P]``
        (:meth:`robot_state`)."""
        if self.proprio_fields and cond is None:
            raise ValueError('the Dreamer model embeds a frame with its robot state: pass it as cond')
        prop = None if cond is None else torch.as_tensor(cond, dtype=torch.float32, device=self.device)[None]
        mu, log_var = self.model.goal_embed_stats(frame[None].to(self.device), prop)
        return mu.float(), log_var.float()

    def _goal_posterior(self, goal):
        return self._frame_posterior(goal['image'], self.robot_state(goal['ee_pos'], goal['finger'], goal['effort']))

    def _encode_goal(self, c_t):
        """Goal embedding of the current goal (``mu_goal``, ``log_var_goal`` ``[1, S]``)."""
        self.mu_goal, self.log_var_goal = self._goal_posterior(self.goal_sequence[self.goal_idx])

    # ---- planning ----------------------------------------------------------------------------------------------
    def _action_bounds(self):
        low = torch.as_tensor(self.env.action_space.low, device=self.device, dtype=torch.float32)
        high = torch.as_tensor(self.env.action_space.high, device=self.device, dtype=torch.float32)
        return low, high

    @torch.no_grad()
    def score(self, h, z, actions):
        """Objective of candidate action sequences ``[B, T, A]`` from state ``(h, z)`` ``[1, ...]`` (higher is better,
        as CEM keeps the top): :meth:`info_gain`, :meth:`pixel_gain`, or minus the goal-space distance of the
        imagined steps."""
        if self.obj_fun == 'informative':
            return self.info_gain(h, z, actions)
        if self.obj_fun == 'pixel':
            return self.pixel_gain(h, z, actions)
        B = actions.shape[0]
        hs, _, mus, _ = self.model.imagine(h.expand(B, -1), z.expand(B, -1), actions, sample=False)
        dist = torch.linalg.norm(self.model.goal_pred(hs, mus) - self.mu_goal[:, None], dim=-1)   # [B, T]
        if self.goal_next_step or self.goal_reduce == 'last':
            d = dist[:, 0] if self.goal_next_step else dist[:, -1]
        elif self.goal_reduce == 'min':
            d = dist.min(dim=1).values
        else:
            d = dist.mean(dim=1)
        return -d

    @torch.no_grad()
    def info_gain(self, h, z, actions):
        """Pixel information gain, the ``informative`` objective of branch claude-dreamer: at each imagined step the
        prior mean is decoded (frame and robot state) and re-encoded at the same h, and the score is
        ``e_k = KL(q(z | h, Enc(Dec(h, mu_p))) || p(z | h))`` at step k. Score ``(1/H) sum_k cem_gamma^k e_k``
        (as the branch)."""
        B, T = actions.shape[:2]
        hs, _, mu_p, lv_p = self.model.imagine(h.expand(B, -1), z.expand(B, -1), actions, sample=True)
        hs, mu_p, lv_p = (x.flatten(0, 1) for x in (hs, mu_p, lv_p))
        state = self.model.decode_proprio(hs, mu_p) if self.proprio_fields else None
        mu_r, lv_r = self.model.posterior(hs, self.model.encode(self.model.decode(hs, mu_p), state))
        return self._discounted_mean(kl_diag_gaussian(mu_r, lv_r, mu_p, lv_p).reshape(B, T))

    @torch.no_grad()
    def pixel_gain(self, h, z, actions):
        """
        The window model's ``pixel`` objective on this model: how much the imagined view changes from step to step.
        Each imagined step's prior mean is decoded (frame and robot state) and encoded on its own, at the initial
        state h_0 (``goal_embed_stats``, the history-free posterior), so the KL compares what the frames show and
        not the history carried in h. Step 0 is the current state ``(h, z)`` decoded the same way, so both sides
        of the first KL carry the decoder's blur. ``e_k = KL(q_k || q_{k-1})``; score
        ``(1/H) sum_k cem_gamma^k e_k``. Unlike ``informative``, it rewards motion the model predicts well.
        """
        B, T = actions.shape[:2]
        hs, _, mu_p, _ = self.model.imagine(h.expand(B, -1), z.expand(B, -1), actions, sample=True)
        hs = torch.cat([h[:, None].expand(B, 1, -1), hs], dim=1).flatten(0, 1)        # [B * (T + 1), D]
        zs = torch.cat([z[:, None].expand(B, 1, -1), mu_p], dim=1).flatten(0, 1)
        state = self.model.decode_proprio(hs, zs) if self.proprio_fields else None
        mu, lv = self.model.goal_embed_stats(self.model.decode(hs, zs), state)
        mu, lv = mu.reshape(B, T + 1, -1), lv.reshape(B, T + 1, -1)
        e = kl_diag_gaussian(mu[:, 1:].flatten(0, 1), lv[:, 1:].flatten(0, 1),
                             mu[:, :-1].flatten(0, 1), lv[:, :-1].flatten(0, 1)).reshape(B, T)
        return self._discounted_mean(e)

    def _discounted_mean(self, e):
        """``(1/T) sum_k cem_gamma^k e[:, k]`` of per-step scores ``[B, T]``."""
        T = e.shape[1]
        if self.cem_gamma == 1.0:
            return e.mean(dim=1)
        weights = self.cem_gamma ** torch.arange(T, device=e.device, dtype=e.dtype)
        return (e * weights).sum(dim=1) / T

    # ---- eval_objective: action_replay ---------------------------------------------------------------------------
    def replay_actions(self, seq=None):
        """Demo actions ``[T, A]`` (device tensor, clipped to the action bounds) of goal sequence ``seq`` (default:
        the one the eval selected), from its ``actions.json``."""
        seq = Path(self.goal_sequence_path if seq is None else seq)
        if seq not in self._replay_cache:
            path = seq / self.REPLAY_FILE
            if not path.exists():
                raise FileNotFoundError(f'eval_objective action_replay: no {path} (make the goals with '
                                        f'src.collect --goal-every, which saves the demo actions)')
            with open(path) as f:
                demo = json.load(f)
            act = np.asarray(demo['action'], dtype=np.float32).reshape(len(demo['action']), -1)
            if act.shape[1] != self.action_dim:
                raise ValueError(f'{path}: {act.shape[1]}-D actions, but the robot takes {self.action_dim}')
            period = (demo.get('recording') or {}).get('control_period')
            if period is not None and abs(float(period) - self.control_period) > 1e-3:
                print(f'[replay] warning: {path} was recorded at {float(period):.3f} s per action, the eval runs at '
                      f'{self.control_period:.3f} s: the replay plays it {float(period) / self.control_period:.2f}x '
                      f'as fast')
            low, high = self._action_bounds()
            self._replay_cache[seq] = torch.as_tensor(act, device=self.device).clamp(low, high)
        return self._replay_cache[seq]

    def replay_plan(self, k, n):
        """Demo actions ``k .. k + n - 1`` ``[n, A]`` of the selected sequence; zeros (stop) past its end."""
        act = self.replay_actions()
        out = torch.zeros(n, act.shape[1], device=act.device)
        part = act[k:k + n]
        out[:len(part)] = part
        return out

    @torch.no_grad()
    def plan(self, h, z, mu=None, sigma=None):
        """CEM from state ``(h, z)`` ``[1, ...]`` (the state the first planned action will start from), warm-started
        from ``(mu, sigma)`` ``[plan_horizon, A]``, with the window model's settings (samples, iters, elite_frac,
        alpha smoothing, sigma_min). Returns ``(mu, costs of the last iteration's samples, sigma)``."""
        mu = self.init_control.clone() if mu is None else mu
        sigma = self.sigma.clone() if sigma is None else sigma
        low, high = self._action_bounds()
        n_elite = max(1, int(self.elite_frac * self.num_action_samples))
        for _ in range(self.cem_iters):
            samples = torch.normal(mu.expand(self.num_action_samples, -1, -1),
                                   sigma.expand(self.num_action_samples, -1, -1)).clamp(low, high)
            costs = self.score(h, z, samples)
            elites = samples[costs.argsort()[-n_elite:]]
            mu = (self.alpha * mu + (1 - self.alpha) * elites.mean(dim=0)).clamp(low, high)
            sigma = torch.nan_to_num(self.alpha * sigma + (1 - self.alpha) * elites.std(dim=0, unbiased=False),
                                     nan=self.sigma_min).clamp(min=self.sigma_min)
        return mu, costs, sigma

    def _select_information_action(self, *args, **kwargs):
        raise NotImplementedError('the Dreamer model plans from its filtered state: use DreamerHardwareTrainer.plan')

    # ---- online training -----------------------------------------------------------------------------------------
    def train(self, epoch):
        loss = super().train(epoch)
        if epoch % 5 == 0 or epoch == self.num_epochs - 1:
            self.plot_prediction(self.config['run_path'])
        return loss

    def evaluate(self, run_path):
        """Goal rollout of ``eval_num_rollout_steps`` (the base class stops after 50)."""
        print('\n*** EVAL ***\n')
        self.model.eval()
        self.evaluator.visualize_planner(self, run_path, max_steps=self.eval_num_rollout_steps, closed_loop=True)

    @torch.no_grad()
    def collect_rollouts(self, epoch):
        """
        One rollout of ``num_rollout_steps`` control periods into the sequence buffer, from home (or a random height,
        ``hardware.start_z_range``). Random actions at epoch ``epochs_warmup``, CEM after. Timing and filtering as in
        the eval rollout: each action is planned while the previous one runs, from the state predicted after it. After
        a frame the model can't use (no image, failed robot-state read) the next one starts a new episode in the
        buffer, with one random action since there is no state to plan from.
        """
        model, env, A = self.model, self.env, self.action_dim
        model.eval()
        mode = self._action_mode(epoch)
        print(f'Epoch {epoch} rollout: {mode} actions')
        env.reset()   # after an eval the arm is wherever it stopped
        move_to_random_start(env, self.config.get('hardware'))
        self.reset_goal_sequence()
        self._init_cem_mu_sig()
        mu, sigma = self.init_control.clone(), self.sigma.clone()
        state = None                                     # filtered (h, z); None: the next usable frame starts an episode
        in_flight = torch.zeros(1, A, device=self.device)   # action running since the last frame
        tick, stored, cem_times = None, 0, []
        try:
            for step in range(self.num_rollout_steps):
                if self.stop_requested or not self._ros_ok():
                    break
                if state is not None:
                    h_p, z_p, _, _ = model.img_step(*state, in_flight, sample=False)
                if mode == 'random' or state is None:
                    act = torch.from_numpy(env.action_space.sample()).float().to(self.device)
                else:
                    tic = time.time()
                    mu, _, sigma = self.plan(h_p, z_p, mu=mu, sigma=sigma)
                    act = mu[0].clone()
                    mu[:-1] = mu[1:].clone()
                    mu[-1] = self.init_control[0]
                    sigma[:-1] = sigma[1:].clone()
                    sigma[-1] = self.sigma_init
                    cem_times.append(time.time() - tic)

                if tick is not None:
                    time.sleep(max(0.0, tick + self.control_period - time.time()))
                tick = time.time()
                img = env.render()
                if img is None:
                    print(f'No image from the robot at step {step}; stopping the arm, starting a new episode')
                    env.step(np.zeros(A))
                    state = None
                    continue
                obs, _, _, _, info = env.step(act.cpu().numpy())
                act = torch.as_tensor(info['action'], dtype=torch.float32, device=self.device)   # command in effect
                if self.state_log is not None:
                    self.state_log.add(img, obs, act, epoch=epoch, rollout=self.num_logged_rollouts, step=step,
                                       t=time.time(), phase='rollout', info=info)
                robot = self.robot_state(obs, info.get('finger', np.nan), info.get('finger_effort', np.nan))
                if robot is None:
                    print(f'No robot-state reading at step {step} (failed TF read?); starting a new episode')
                    state = None
                    continue

                frame = self._model_frame(img, info)
                first = state is None
                self.replay_buffer.add(frame, torch.zeros(A) if first else in_flight[0], first, robot)
                stored += 1
                x, s = frame[None].to(self.device), robot[None].to(self.device)
                if first:
                    h, z, _, _ = model.observe_first(x, s, sample=False)
                else:
                    h, z, _, _ = model.obs_step(*state, in_flight, model.encode(x, s), sample=False)
                state, in_flight = (h, z), act[None]
                self.select_rollout_goal(frame, obs, robot)   # goal objective only; no-ops without a goal
                self._goal_progress(frame, obs, robot)
        finally:
            env.step(np.zeros(A))   # stop the arm
        print(f'Added {stored} steps to the sequence buffer ({len(self.replay_buffer)}/{self.replay_buffer.capacity})'
              + (f'; CEM planning took {np.mean(cem_times):.3f}s per action' if cem_times else ''))
        if self.state_log is not None:
            self.num_logged_rollouts += 1
            self.state_log.save(Path(self.config['run_path']) / 'state_log.pt')
        env.reset()   # back home while the next epoch trains
        model.train()
