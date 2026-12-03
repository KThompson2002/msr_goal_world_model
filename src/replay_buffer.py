"""
Replay buffers for online policy training.
"""
import random
from typing import Tuple

import torch

from src.utils import cond_fields


class ReplayBuffer:
    """Simple ring buffer with random (without-replacement) minibatch sampling.

    Args:
        img_shape: Shape of stacked image obs ``(past_length * C, H, W)``.
        control_size: Dimension of the control vector.
        capacity: Maximum number of transitions stored at once.
        device: Torch device to keep tensors on.
        config: Loaded yaml config; used to pull ``past_length`` / ``pred_length``
            and the CVAE condition size (``vae.cond_fields``).

    ``C`` holds each transition's measured condition for its ``past_length``
    frames; it is empty (last dim 0) for an unconditional model.
    """
    def __init__(self, img_shape, control_size, capacity, device, config):
        self.ptr = 0
        self.size = 0
        self.capacity = capacity
        self.device = device

        C_tot, H, W = img_shape
        C = C_tot // config['trans']['past_length']
        self.X = torch.zeros((capacity, config['trans']['past_length'], C, H, W), device=device)
        self.rewards = torch.zeros((capacity, 1), device=device)
        self.dones = torch.zeros((capacity, 1), device=device)
        self.C = torch.zeros((capacity, config['trans']['past_length'], len(cond_fields(config))), device=device)

        pred_length = config['trans']['pred_length']
        if pred_length > 1:
            self.U = torch.zeros((capacity, pred_length, control_size), device=device)
            self.X_next = torch.zeros((capacity, pred_length, C, H, W), device=device)
        else:
            self.U = torch.zeros((capacity, control_size), device=device)
            self.X_next = torch.zeros((capacity, C, H, W), device=device)

    def __len__(self) -> int:
        return self.size

    @torch.no_grad()
    def add(
        self,
        img: torch.Tensor,
        action: torch.Tensor,
        reward: float,
        next_img: torch.Tensor,
        done: bool,
        cond: torch.Tensor = None,
    ) -> None:
        """Insert one transition, evicting the oldest if capacity is reached.

        ``cond`` ``(past_length, cond_size)``: measured condition of ``img``'s
        frames, required when the buffer is conditional.
        """
        if self.C.shape[-1]:
            if cond is None:
                raise ValueError('Conditional replay buffer needs the measured condition (cond=)')
            self.C[self.ptr] = cond.to(self.device)
        self.X[self.ptr] = img.to(self.device).contiguous()
        self.U[self.ptr] = action.to(self.device)
        self.rewards[self.ptr] = torch.tensor([reward], device=self.device, dtype=torch.float32)
        self.X_next[self.ptr] = next_img.to(self.device).contiguous()
        self.dones[self.ptr] = torch.tensor([done], device=self.device, dtype=torch.float32)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def state_dict(self):
        """Stored transitions (on the CPU) and the ring position, for a training checkpoint."""
        n = self.size
        return {'capacity': self.capacity, 'ptr': self.ptr, 'size': n,
                **{k: getattr(self, k)[:n].cpu() for k in ('X', 'U', 'rewards', 'X_next', 'dones', 'C')}}

    def load_state_dict(self, state):
        """Restore what :meth:`state_dict` saved; the buffer must have the same capacity and shapes."""
        if state['capacity'] != self.capacity:
            raise ValueError(f"checkpoint replay buffer has capacity {state['capacity']}, "
                             f"this one {self.capacity} (keep closed_loop.buffer_capacity when resuming)")
        n = state['size']
        for k in ('X', 'U', 'rewards', 'X_next', 'dones', 'C'):
            dst = getattr(self, k)
            if state[k].shape[1:] != dst.shape[1:]:
                raise ValueError(f'checkpoint replay buffer {k} is {tuple(state[k].shape[1:])} per '
                                 f'transition, this one {tuple(dst.shape[1:])}')
            dst[:n] = state[k].to(self.device)
        self.ptr, self.size = state['ptr'], n

    def sample(
        self, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a minibatch *without* replacement: ``(X, U, rewards, X_next, dones, C)``.

        If ``batch_size > len(self)``, returns all available transitions.
        """
        idx = random.sample(range(self.size), min(batch_size, self.size))
        return (
            self.X[idx],
            self.U[idx],
            self.rewards[idx],
            self.X_next[idx],
            self.dones[idx],
            self.C[idx],
        )


class SequenceReplayBuffer:
    """Step-wise ring buffer of real trajectories for the Dreamer-style model (src/model/dreamer_rssm.py).

    Each slot is one real step: the frame ``o_t`` (uint8 ``[3, H, W]``), the action ``a_{t-1}`` that led to it (zero
    at an episode start), ``is_first`` and, with ``proprio_size > 0``, the frame's raw robot state.
    ``sample(B, L)`` returns ``L`` consecutive slots per sequence. A sequence may run across an episode boundary,
    where ``is_first`` makes the model reset (DreamerV3), and its first step is always marked ``is_first`` so every
    sequence starts from the zero state (DreamerV1/V2). Sequences never cross the write head (the newest slot is
    followed by the oldest).
    """
    def __init__(self, frame_shape, control_size, capacity, device, proprio_size=0):
        self.capacity, self.device = int(capacity), device
        self.ptr, self.size = 0, 0
        self.obs = torch.zeros((self.capacity, *frame_shape), dtype=torch.uint8, device=device)
        self.act = torch.zeros((self.capacity, control_size), device=device)
        self.first = torch.zeros(self.capacity, dtype=torch.bool, device=device)
        self.prop = torch.zeros((self.capacity, proprio_size), device=device) if proprio_size else None

    def __len__(self):
        return self.size

    @staticmethod
    def _to_uint8(frames):
        """Frames ``[..., 3, H, W]``: uint8 as is, float in [0, 1] rounded to uint8."""
        frames = torch.as_tensor(frames)
        if frames.dtype == torch.uint8:
            return frames
        return (frames.float().clamp(0, 1) * 255.0).round().to(torch.uint8)

    @torch.no_grad()
    def add(self, frame, prev_action, is_first, proprio=None):
        """One step: ``frame [3, H, W]`` (uint8, or float in [0, 1]), ``prev_action [A]`` (the action that led to
        it), ``is_first``, and the frame's raw robot state ``proprio [P]`` (required iff the buffer stores it)."""
        self.add_many(torch.as_tensor(frame)[None], torch.as_tensor(prev_action, dtype=torch.float32)[None],
                      torch.as_tensor([bool(is_first)]), None if proprio is None else torch.as_tensor(proprio)[None])

    @torch.no_grad()
    def add_many(self, frames, prev_actions, is_first, proprio=None):
        """``N`` steps in order: ``frames [N, 3, H, W]``, ``prev_actions [N, A]``, ``is_first [N]``,
        ``proprio [N, P]`` (required iff the buffer stores it)."""
        if (proprio is None) != (self.prop is None):
            raise ValueError('pass proprio exactly when the buffer stores it (robot state as an observation)')
        n = len(frames)
        if n > self.capacity:
            raise ValueError(f'adding {n} steps to a buffer of capacity {self.capacity}')
        idx = (self.ptr + torch.arange(n, device=self.device)) % self.capacity
        self.obs[idx] = self._to_uint8(frames).to(self.device)
        self.act[idx] = torch.as_tensor(prev_actions, dtype=torch.float32).to(self.device)
        self.first[idx] = torch.as_tensor(is_first, dtype=torch.bool).to(self.device)
        if self.prop is not None:
            self.prop[idx] = torch.as_tensor(proprio, dtype=torch.float32).to(self.device)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def _starts(self, n, L):
        """Start slots of ``n`` length-``L`` windows that do not cross the write head."""
        if self.size < L:
            raise ValueError(f'buffer holds {self.size} steps, fewer than the sequence length {L}')
        if self.size < self.capacity:
            return torch.randint(0, self.size - L + 1, (n,), device=self.device)
        # full ring: the oldest slot is ptr; offsets 0 .. capacity - L from it stay clear of the head
        return (self.ptr + torch.randint(0, self.capacity - L + 1, (n,), device=self.device)) % self.capacity

    @torch.no_grad()
    def sample(self, batch_size, seq_len):
        """``(frames [B, L, 3, H, W] float in [0, 1], actions [B, L, A], is_first [B, L] bool,
        proprio [B, L, P] or None)``."""
        idx = (self._starts(batch_size, seq_len)[:, None] + torch.arange(seq_len, device=self.device)) % self.capacity
        first = self.first[idx].clone()
        first[:, 0] = True   # every sequence starts from the zero state
        return (self.obs[idx].float() / 255.0, self.act[idx], first,
                self.prop[idx] if self.prop is not None else None)

    def state_dict(self):
        """Stored steps (on the CPU) and the ring position, for a training checkpoint."""
        n = self.size
        state = {'capacity': self.capacity, 'ptr': self.ptr, 'size': n,
                 'obs': self.obs[:n].cpu(), 'act': self.act[:n].cpu(), 'first': self.first[:n].cpu()}
        if self.prop is not None:
            state['prop'] = self.prop[:n].cpu()
        return state

    def load_state_dict(self, state):
        """Restore what :meth:`state_dict` saved; the buffer must have the same capacity and shapes."""
        if state['capacity'] != self.capacity:
            raise ValueError(f"checkpoint sequence buffer has capacity {state['capacity']}, this one {self.capacity}")
        if ('prop' in state) != (self.prop is not None):
            raise ValueError('checkpoint sequence buffer and this one differ in storing the robot state')
        n = state['size']
        for k in ('obs', 'act', 'first') + (('prop',) if self.prop is not None else ()):
            dst = getattr(self, k)
            if state[k].shape[1:] != dst.shape[1:]:
                raise ValueError(f'checkpoint sequence buffer {k} is {tuple(state[k].shape[1:])} per step, '
                                 f'this one {tuple(dst.shape[1:])}')
            dst[:n] = state[k].to(self.device)
        self.ptr, self.size = state['ptr'], n
