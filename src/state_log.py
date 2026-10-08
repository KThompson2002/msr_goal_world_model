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
    phase    list[str]             'scan' | 'rollout'

Author: Kyle Thompson
"""
from pathlib import Path

import numpy as np
import torch


def log_states_enabled(hw_cfg):
    """Whether the config's ``hardware:`` block asks for a state log."""
    return bool((hw_cfg or {}).get('log_states', False))


class StateLog:
    def __init__(self):
        self.records = []

    def __len__(self):
        return len(self.records)

    def add(self, image, ee_pos, action, epoch, rollout, step, t, phase):
        if torch.is_tensor(action):
            action = action.detach().cpu().numpy()
        self.records.append({
            'image': np.asarray(image, dtype=np.uint8).copy(),
            'ee_pos': np.asarray(ee_pos, dtype=np.float32).reshape(3),
            'action': np.asarray(action, dtype=np.float32).copy(),
            'epoch': int(epoch),
            'rollout': int(rollout),
            'step': int(step),
            't': float(t),
            'phase': phase,
        })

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
            'phase': [x['phase'] for x in r],
        }, path)
