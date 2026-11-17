"""
Per-frame log of hardware captures: image, end-effector position and the
commanded action, one record per frame the trainer or scan captures.

Record k pairs the frame captured right before action k with the EE position
reported when action k was sent, so frame k+1 (same ``phase``/``rollout``,
``step`` + 1) shows the result of action k. ``ee_pos`` is the measured
``[x, y, z]`` of ``link_grasp_center`` in ``base_link`` (m), so it reflects
any CBF clamping; ``action`` is the commanded one. ``ee_pos`` is all zeros
when the TF lookup failed.

Enabled with ``hardware.log_states: True``. Saved as a dict of tensors::

    images   (N, H, W, 3) uint8    raw RGB frame
    ee_pos   (N, 3) float32
    action   (N, action_dim) float32
    epoch, rollout, step  (N,) int64
    t        (N,) float64          time.time() when the action was sent
    gripper_target (N,) int64      +1 open / -1 closed target in effect, 0 without a gripper
    finger   (N,) float32          measured joint_gripper_finger_left position (NaN if unknown)
    finger_effort (N,) float32     measured gripper effort, ~% max current (NaN if unknown)
    phase    list[str]             'scan' | 'rollout' | 'teleop'

plus, with ``hardware.extra_cameras``, ``images_<name>``, ``valid_<name>``,
``frame_age_<name>`` and ``latency_<name>`` per extra camera, as in the
episode library (see ``src/episode_store.py``). Logs without them still load.

In teleop the action for a frame is only known once its period ends, so the
caller adds the record with a placeholder and fills it in with
:meth:`set_last_action`.

Author: Kyle Thompson
"""
from pathlib import Path

import numpy as np
import torch

from src.episode_store import extra_info, extra_names, extra_record, stack_extra


def log_states_enabled(hw_cfg):
    """Whether the config's ``hardware:`` block asks for a state log."""
    return bool((hw_cfg or {}).get('log_states', False))


def split_segments(log, period, max_gap=2.0):
    """
    [(start, end), ...] index ranges of uninterrupted frames in a saved log
    (the dict :meth:`StateLog.save` writes), in log order. A segment ends
    where ``epoch``, ``rollout`` or ``phase`` changes, ``step`` doesn't follow
    on, or two frames are more than ``max_gap`` control periods apart (a
    failed camera read adds no record, so it only shows up as a gap in ``t``).
    """
    epoch, rollout, step = (log[k].numpy() for k in ('epoch', 'rollout', 'step'))
    t, phase = log['t'].numpy(), log['phase']
    n = len(phase)
    cuts = [0]
    for i in range(1, n):
        if (epoch[i] != epoch[i - 1] or rollout[i] != rollout[i - 1] or phase[i] != phase[i - 1]
                or step[i] != step[i - 1] + 1 or t[i] - t[i - 1] > max_gap * period):
            cuts.append(i)
    return list(zip(cuts, cuts[1:] + [n])) if n else []


class StateLog:
    def __init__(self):
        self.records = []

    def __len__(self):
        return len(self.records)

    def add(self, image, ee_pos, action, epoch, rollout, step, t, phase, info=None):
        info = info or {}
        self.records.append({
            'image': np.asarray(image, dtype=np.uint8).copy(),
            'ee_pos': np.asarray(ee_pos, dtype=np.float32).reshape(3),
            'action': self._as_array(action),
            'epoch': int(epoch),
            'rollout': int(rollout),
            'step': int(step),
            't': float(t),
            'gripper_target': int(info.get('gripper_target', 0)),
            'finger': float(info.get('finger', np.nan)),
            'finger_effort': float(info.get('finger_effort', np.nan)),
            'phase': phase,
            'extra': extra_record(info),
        })

    def set_last_action(self, action):
        """Replace the action of the most recent record."""
        self.records[-1]['action'] = self._as_array(action)

    @staticmethod
    def _as_array(action):
        if torch.is_tensor(action):
            action = action.detach().cpu().numpy()
        return np.asarray(action, dtype=np.float32).copy()

    @classmethod
    def load(cls, path):
        """Read back a log written by :meth:`save` (to keep appending to it after a resume)."""
        d = torch.load(path, weights_only=False)
        log = cls()
        names = extra_names(d)
        for i in range(len(d['phase'])):
            log.records.append({
                'image': d['images'][i].numpy(),
                'ee_pos': d['ee_pos'][i].numpy(),
                'action': d['action'][i].numpy(),
                'epoch': int(d['epoch'][i]),
                'rollout': int(d['rollout'][i]),
                'step': int(d['step'][i]),
                't': float(d['t'][i]),
                'gripper_target': int(d['gripper_target'][i]),
                'finger': float(d['finger'][i]),
                'finger_effort': float(d['finger_effort'][i]) if 'finger_effort' in d else np.nan,
                'phase': d['phase'][i],
                'extra': extra_record(extra_info(d, i, names)),
            })
        return log

    def save(self, path):
        """Write the whole log to ``path``, replacing any previous save."""
        if not self.records:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        r = self.records
        torch.save({
            'images': torch.from_numpy(np.stack([x['image'] for x in r])),
            'ee_pos': torch.from_numpy(np.stack([x['ee_pos'] for x in r])),
            'action': torch.from_numpy(np.stack([x['action'] for x in r])),
            'epoch': torch.tensor([x['epoch'] for x in r], dtype=torch.int64),
            'rollout': torch.tensor([x['rollout'] for x in r], dtype=torch.int64),
            'step': torch.tensor([x['step'] for x in r], dtype=torch.int64),
            't': torch.tensor([x['t'] for x in r], dtype=torch.float64),
            'gripper_target': torch.tensor([x['gripper_target'] for x in r], dtype=torch.int64),
            'finger': torch.tensor([x['finger'] for x in r], dtype=torch.float32),
            'finger_effort': torch.tensor([x['finger_effort'] for x in r], dtype=torch.float32),
            'phase': [x['phase'] for x in r],
            **{k: torch.from_numpy(v) for k, v in stack_extra([x['extra'] for x in r]).items()},
        }, path)
