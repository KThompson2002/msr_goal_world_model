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

Only offline training (``closed_loop.policy: hardware_offline``) is ported so far. The robot trainer (filtering the
live episode, CEM from the filtered state, goals in the history-free goal space) and the robot eval rollout come
next.

Author: Kyle Thompson
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.replay_buffer import SequenceReplayBuffer
from src.trainer import BaseTrainer


class DreamerHardwareOfflineTrainer(BaseTrainer):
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
        self.env = None             # main.py skips the robot visualization without an env
        self.uses_ros = False
        self.stop_requested = False
        self.closed_cfg = config.get('closed_loop', {})
        self.num_batches = int(self.closed_cfg['num_batches'])
        train_cfg = config['train']
        self.seq_len = int(train_cfg.get('seq_len', 32))
        self.grad_clip = float(train_cfg.get('grad_clip', 100.0) or 0.0)
        self.context = int(train_cfg.get('context', 5))     # filtered steps before the open-loop prediction plot
        self.proprio_fields = list(getattr(model, 'proprio_fields', []))

        frames, acts, first, prop = dataset.episode_sequences('train', self.proprio_fields)
        self.replay_buffer = SequenceReplayBuffer(frames.shape[1:], model.control_size, len(frames), device,
                                                  proprio_size=len(self.proprio_fields))
        self.replay_buffer.add_many(frames, acts, first, prop)
        print(f'Sequence buffer holds all {len(frames)} training steps ({int(first.sum())} episode starts); '
              f'{self.batch_size} x {self.seq_len}-step sequences per update')
        if len(frames) < self.seq_len:
            raise ValueError(f'train.seq_len {self.seq_len} is longer than the {len(frames)} training steps')

        # Held-out sequences: fixed windows of the test episodes (none without test episodes)
        self.test_history = {}   # loss term -> [(epoch, value)]
        self.test_batch = None
        if dataset.test_episodes:
            tf, ta, tfirst, tp = dataset.episode_sequences('test', self.proprio_fields)
            starts = torch.nonzero(tfirst).flatten().tolist() + [len(tf)]
            wins = [(s, s + self.seq_len) for s, e in zip(starts[:-1], starts[1:]) if e - s >= self.seq_len]
            if wins:
                sl = lambda x: torch.stack([x[a:b] for a, b in wins])
                self.test_batch = (sl(tf).float() / 255.0, sl(ta), sl(tfirst),
                                   sl(tp) if tp is not None else None)
                print(f'Held-out: {len(wins)} test sequences of {self.seq_len} steps')
            else:
                print(f'Held-out: no test episode has {self.seq_len} steps; no test loss')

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

    def learn(self):
        run_path = Path(self.config['run_path'])
        try:
            pbar = tqdm(range(self.start_epoch, self.num_epochs), desc='Training (Dreamer, offline)')
            for epoch in pbar:
                self.curr_epoch = epoch
                loss = self.train(epoch)
                postfix = {'Loss': f'{loss:.1f}'}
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
        return {'test_history': self.test_history}   # the buffer is rebuilt from the library at startup

    def _restore_extra(self, state):
        self.test_history = state.get('test_history') or {}
