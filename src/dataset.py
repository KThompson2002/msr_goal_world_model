"""
Torch datasets for world-model training.

``E2CDataset`` -- pre-windowed ``.pt`` file (sim datasets, legacy hardware
scans). Expects three keys:

- ``prev_images``: ``[N, past_length, H, W, C]`` uint/float tensor.
- ``next_images``: ``[N, pred_length, H, W, C]`` uint/float tensor.
- ``actions``:     ``[N, pred_length, A]`` float tensor.

Images are permuted to ``[N, T, C, H, W]`` on load. Actions are passed through
unmodified (per-env normalization is handled inside the trainer).

``SequenceDataset`` -- hardware episode libraries (``src/episode_store.py``),
selected by the config's ``data:`` block. Windows are built in memory at load
time from the config, so the same recordings serve any image size, crop,
past/pred length, control size or frame skip. See its docstring.

Authors: Jared Berry, Ayush Gaggar, Kyle Thompson
"""
from pathlib import Path

import numpy as np
import torch

from src.episode_store import MUST_MATCH, EpisodeLibrary
from src.preprocess import data_cfg_with_defaults, output_hw, preprocess_np, to_tensor
from src.utils import cond_fields, cond_state


PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "data"
CONFIG_PATH = PROJECT_ROOT / "config"
LIBRARY_PATH = DATA_PATH / "hardware"


class E2CDataset(torch.utils.data.Dataset):
    """(past_images, future_images, controls) tuples for world-model pretraining."""
    def __init__(self, config):
        env_name = config['train']['dataset'].split('_')[0]
        dataset_dir = DATA_PATH / env_name
        data = torch.load(dataset_dir / f"{config['train']['dataset']}.pt")
        self.X = data["prev_images"].permute(0, 1, 4, 2, 3)      # [N, past_length, C, H, W]
        self.X_next = data["next_images"].permute(0, 1, 4, 2, 3) # [N, pred_length, C, H, W]
        self.in_img_shape = [
            self.X[0, 0].shape[0] * config['trans']['past_length'],
            *self.X[0, 0].shape[1:],
        ]
        if len(self.X.shape) == 5:
            self.past_length = self.X.shape[1]
            assert self.past_length == config['trans']['past_length'], (
                f"past_length={config['trans']['past_length']} in config file, "
                f"but dataset has past_length={self.past_length}"
            )
        else:
            self.past_length = 1
        self.pred_length = config['trans']['pred_length']
        self.U = data["actions"]
        control_size = config['trans'].get('control_size')
        if control_size is not None and self.U.shape[-1] > control_size:
            self.U = self.U[..., :control_size]

    @property
    def control_size(self):
        return self.U.shape[-1]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.X_next[idx], self.U[idx]


def library_path(name):
    """A bare name is under data/hardware/; a path with '/' is relative to the repo root."""
    return PROJECT_ROOT / name if '/' in name else LIBRARY_PATH / name


def skip_actions(actions, k, hold_idx=None):
    """
    Actions for every ``k``-th frame: the mean of the ``k`` actions until the
    next kept frame. Velocities held for equal periods average to the same
    displacement over the longer step. ``hold_idx`` (the gripper) takes the
    last value of each block instead, i.e. the target in effect at its end.
    """
    if k == 1:
        return actions
    T = len(actions)
    out = np.stack([actions[i:i + k].mean(axis=0) for i in range(0, T, k)])
    if hold_idx is not None:
        out[:, hold_idx] = [actions[min(i + k, T) - 1, hold_idx] for i in range(0, T, k)]
    return out.astype(np.float32)


class SequenceDataset(torch.utils.data.Dataset):
    """
    Sliding windows over hardware episode libraries, built at load time.

    Config (``data:`` block; ``train.dataset`` still names the run)::

        data:
          libraries:
            - name: stretch_yz_3hz_v1       # under data/hardware/ (or a repo-relative path)
              sources: [teleop, scan]      # optional: keep only these sources
              episodes: [0, 1, 2]          # optional: manifest positions to keep
          image_size: 64                   # } see src/preprocess.py
          crop: null                       # }
          interpolation: linear            # }
          frame_skip: 1                    # keep every k-th frame (control_period = recorded * k)
          test_fraction: 0.1               # held-out episodes (default 1 - train.train_ratio)
          test_episodes: null              # or {library: [manifest positions]} to pick them

    Item ``i`` is ``(X, X_next, U)``: ``X`` the ``past_length`` frames
    ``[s, s+past)``, ``X_next`` the ``pred_length`` frames after them, each
    ``(T, 3, h, w)`` float in [0, 1], and ``U`` the ``pred_length`` actions
    ``[s+past-1, s+past-1+pred)`` that produce ``X_next``, sliced to
    ``trans.control_size``. Windows never span episodes. Frames are kept
    preprocessed as uint8, so memory scales with the model input size, not
    the recorded resolution.

    With ``vae.conditional`` the item is ``(X, X_next, U, C)``: ``C`` the
    measured EE position ``ee_pos[s, s+past)`` of the ``X`` frames, sliced to
    ``vae.cond_fields`` (raw base_link metres; the model normalizes if asked).
    Windows whose past frames include a failed TF read (all-zero ``ee_pos``)
    are dropped.
    """
    def __init__(self, config):
        self.data_cfg = data_cfg_with_defaults(config['data'])
        self.past_length = int(config['trans']['past_length'])
        self.pred_length = int(config['trans']['pred_length'])
        self.cond_fields = cond_fields(config)
        self.conditional = bool(self.cond_fields)
        self.frame_skip = int(self.data_cfg.get('frame_skip', 1))
        if self.frame_skip < 1:
            raise ValueError('data.frame_skip must be >= 1')
        libraries = self.data_cfg.get('libraries') or []
        if not libraries:
            raise ValueError('data.libraries is empty')

        self.frames, self.actions, self.ee_pos, self.episodes = [], [], [], []   # per kept episode
        self.robot_state = []   # per kept episode: (T', 5) [x, y, z, finger, effort] (cond_state)
        self.recording = None
        for lib_cfg in libraries:
            lib_cfg = {'name': lib_cfg} if isinstance(lib_cfg, str) else lib_cfg
            self._load_library(lib_cfg)
        if not self.episodes:
            raise ValueError('No episodes matched data.libraries')

        # Control size: drop trailing action fields (e.g. the gripper) if the model has fewer
        action_dim = self.recording['action_dim']
        control_size = config['trans'].get('control_size') or action_dim
        if control_size > action_dim:
            raise ValueError(f'trans.control_size is {control_size} but the libraries record '
                             f'{action_dim}D actions {self.recording["action_fields"]}')
        self.actions = [a[:, :control_size] for a in self.actions]
        self.action_fields = self.recording['action_fields'][:control_size]
        self._check_config(config)

        # Window index: (episode, start)
        span = self.past_length + self.pred_length
        self.index = [(e, s) for e, f in enumerate(self.frames) for s in range(len(f) - span + 1)]
        too_short = sum(len(f) < span for f in self.frames)
        if too_short:
            print(f'[SequenceDataset] {too_short} episodes shorter than {span} frames give no windows')
        if self.conditional:
            # A failed TF lookup recorded ee_pos as all zeros: no condition for that frame
            # NaN: a reading the library lacks (e.g. no finger effort recorded)
            valid = [(p != 0).any(dim=-1) & torch.isfinite(p).all(dim=-1) for p in self.ee_pos]
            n = len(self.index)
            self.index = [(e, s) for e, s in self.index if valid[e][s:s + self.past_length].all()]
            if len(self.index) < n:
                print(f'[SequenceDataset] dropped {n - len(self.index)} windows with a failed EE position read')
        if not self.index:
            raise ValueError('No windows: every episode is shorter than past_length + pred_length')

        h, w = output_hw(self.data_cfg)
        self.in_img_shape = [3 * self.past_length, h, w]
        self.test_episodes = self._pick_test_episodes(config)
        print(f'[SequenceDataset] {len(self.episodes)} episodes, {len(self.index)} windows '
              f'({len(self.test_episodes)} test episodes); frames {h}x{w}, '
              f'{1.0 / self.control_period:.2f} Hz, actions {self.action_fields}'
              + (f', condition ee_pos{self.cond_fields}' if self.conditional else ''))

    @property
    def control_size(self):
        return len(self.action_fields)

    @property
    def control_period(self):
        return self.recording['control_period'] * self.frame_skip

    def _load_library(self, lib_cfg):
        lib = EpisodeLibrary(library_path(lib_cfg['name']))
        rec = lib.recording
        if self.recording is None:
            self.recording = rec
        else:
            diffs = [k for k in MUST_MATCH if rec.get(k) != self.recording.get(k)]
            if diffs:
                raise ValueError(f"Library {lib_cfg['name']} was recorded with different {diffs} "
                                 f"than the first library; they can't be mixed")
            if self.data_cfg['crop'] is not None and rec.get('resolution') != self.recording.get('resolution'):
                raise ValueError(f"data.crop is in native pixels but library {lib_cfg['name']} has "
                                 f"resolution {rec.get('resolution')}, not {self.recording.get('resolution')}")
        fields = rec['action_fields']
        # A latched gripper target keeps its last value over a skipped block; a
        # velocity-mode direction is averaged like the arm velocities
        latch = rec.get('gripper_mode', 'latch') == 'latch'
        hold_idx = fields.index('gripper') if 'gripper' in fields and latch else None
        sources = lib_cfg.get('sources')
        keep = lib_cfg.get('episodes')
        for i, entry in enumerate(lib.episodes):
            if (sources is not None and entry['source'] not in sources) or (keep is not None and i not in keep):
                continue
            ep = lib.load_episode(i)
            k = self.frame_skip
            frames = np.stack([preprocess_np(f, self.data_cfg) for f in ep['images'][::k]])
            self.frames.append(torch.from_numpy(frames))   # (T', h, w, 3) uint8
            self.actions.append(torch.from_numpy(skip_actions(ep['action'], k, hold_idx)))
            # Position at each kept frame (read as its action started), not averaged
            effort = ep['finger_effort'][::k] if 'finger_effort' in ep else np.nan
            # All of [x, y, z, finger, effort] (cond_state; zeros on a failed TF read), for episode_sequences
            self.robot_state.append(cond_state(list(range(5)), ep['ee_pos'][::k], ep['finger'][::k], effort))
            if self.conditional:
                # self.ee_pos.append(torch.from_numpy(ep['ee_pos'][::k][:, self.cond_fields].astype(np.float32)))
                state = cond_state(self.cond_fields, ep['ee_pos'][::k], ep['finger'][::k], effort)
                self.ee_pos.append(state)

            self.episodes.append({'library': lib_cfg['name'], 'position': i, **entry})

    def _check_config(self, config):
        """The model's step must mean what it meant when the data was recorded."""
        hw_cfg = config.get('hardware') or {}
        period = float(hw_cfg.get('control_period', 0.0))
        if period > 0 and abs(period - self.control_period) > 1e-3:
            raise ValueError(
                f"hardware.control_period is {period}s but the data steps every "
                f"{self.control_period:.3f}s (recorded {self.recording['control_period']}s x "
                f"frame_skip {self.frame_skip}); the robot would run actions for a different "
                f"time than the model learned")
        if hw_cfg and 'gripper' in self.action_fields:
            mode = hw_cfg.get('gripper_mode', 'latch')
            recorded = self.recording.get('gripper_mode', 'latch')
            if mode != recorded:
                raise ValueError(
                    f"hardware.gripper_mode is '{mode}' but the data was recorded with "
                    f"'{recorded}'; the gripper action would mean something else on the robot")
        if hw_cfg and config.get('closed_loop', {}).get('closed_loop', False):
            # Until the control loop uses src.preprocess, it sees env.render(): a plain
            # cv2.resize of the full frame to hardware.image_size
            live = int(hw_cfg.get('image_size', 64))
            if output_hw(self.data_cfg) != (live, live) or self.data_cfg['crop'] is not None:
                raise ValueError(
                    f"data.image_size/crop must match what the control loop sees "
                    f"({live}x{live}, uncropped) until the trainer uses src.preprocess")
            if self.data_cfg['interpolation'] != 'linear':
                print("[SequenceDataset] WARNING: data.interpolation is not 'linear', but the "
                      "control loop's frames are; train and deploy images will differ slightly")

    def _pick_test_episodes(self, config):
        """Held-out episode ids (positions in self.episodes)."""
        explicit = self.data_cfg.get('test_episodes')
        if explicit:
            return {e for e, ep in enumerate(self.episodes)
                    if ep['position'] in (explicit.get(ep['library']) or [])}
        frac = self.data_cfg.get('test_fraction')
        if frac is None:
            frac = 1.0 - float(config['train'].get('train_ratio', 0.9))
        # Only episodes long enough to give windows; keep at least one for training
        candidates = sorted({e for e, _ in self.index})
        n = len(candidates)
        n_test = min(max(int(round(frac * n)), 1 if frac > 0 else 0), n - 1)
        rng = np.random.default_rng(config.get('seed', 0))
        return set(rng.choice(candidates, size=n_test, replace=False).tolist()) if n_test > 0 else set()

    def episode_split(self):
        """(train, test) subsets whose windows come from disjoint episodes."""
        train = [i for i, (e, _) in enumerate(self.index) if e not in self.test_episodes]
        test = [i for i, (e, _) in enumerate(self.index) if e in self.test_episodes]
        return torch.utils.data.Subset(self, train), torch.utils.data.Subset(self, test)

    def episode_sequences(self, split='train', proprio_fields=None, episodes=None):
        """
        Whole episodes as step sequences for the Dreamer-style model (src/model/dreamer_rssm.py).

        Returns ``(frames [N, 3, h, w] uint8, prev_actions [N, A], is_first [N] bool, proprio [N, P] or None)``,
        the ``split`` ('train' | 'test' | 'all') episodes laid end to end, or with ``episodes`` (ids into
        ``self.episodes``) those, in that order. Each episode goes through :func:`step_sequence`.
        """
        if split not in ('train', 'test', 'all'):
            raise ValueError(f"split must be train | test | all, got '{split}'")
        if episodes is None:
            episodes = [e for e in range(len(self.frames))
                        if not ((split == 'train' and e in self.test_episodes)
                                or (split == 'test' and e not in self.test_episodes))]
        parts, dropped = [], 0
        for e in episodes:
            *seq, d = step_sequence(self.frames[e], self.actions[e], self.robot_state[e], proprio_fields)
            parts.append(seq)
            dropped += d
        if not parts:
            raise ValueError(f'no {split} episodes')
        if dropped:
            print(f'[SequenceDataset] episode_sequences: dropped {dropped} frames with a failed robot-state read')
        return cat_sequences(parts)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        e, s = self.index[idx]
        P, F = self.past_length, self.pred_length
        frames = self.frames[e]
        item = (to_tensor(frames[s:s + P]),
                to_tensor(frames[s + P:s + P + F]),
                self.actions[e][s + P - 1:s + P - 1 + F])
        if self.conditional:
            item += (self.ee_pos[e][s:s + P],)
        return item


def step_sequence(frames, actions, robot_state, proprio_fields=None):
    """
    One episode as a step sequence for the Dreamer-style model: ``frames (T, h, w, 3)`` uint8, ``actions (T, A)``
    (action k starts at frame k), ``robot_state (T, 5)`` (:func:`src.utils.cond_state` of all fields).

    Returns ``(frames [N, 3, h, w] uint8, prev_actions [N, A], is_first [N] bool, proprio [N, P] or None,
    dropped)``. ``prev_actions[k]`` is the action that led to frame k (action k-1; zero at the start). With
    ``proprio_fields`` (indices into ``[x, y, z, finger, effort]``) each frame's robot state is returned; frames with
    a failed reading (all-zero EE position, or a NaN field) are dropped and the next kept frame starts a new episode,
    since the model can't filter through a frame without its state.
    """
    frames = torch.as_tensor(frames)
    a = torch.as_tensor(actions).float()
    prev = torch.cat([torch.zeros(1, a.shape[1]), a[:-1]])
    start = torch.zeros(len(frames), dtype=torch.bool)
    start[0] = True
    keep = torch.ones(len(frames), dtype=torch.bool)
    prop = None
    if proprio_fields:
        s = torch.as_tensor(robot_state)
        keep = s[:, :3].ne(0).any(dim=-1) & torch.isfinite(s[:, proprio_fields]).all(dim=-1)
        # A kept frame right after a dropped one starts a new episode (zero action, reset state)
        start = start | torch.cat([torch.tensor([True]), ~keep[:-1]])
        prev[start] = 0.0
        prop = s[keep][:, proprio_fields].float()
    return (frames[keep].movedim(-1, -3).contiguous(), prev[keep], start[keep], prop, int((~keep).sum()))


def cat_sequences(parts):
    """Lay :func:`step_sequence` results ``(frames, prev_actions, is_first, proprio)`` end to end."""
    frames, acts, first, props = zip(*parts)
    return (torch.cat(frames), torch.cat(acts), torch.cat(first),
            None if props[0] is None else torch.cat(props))
