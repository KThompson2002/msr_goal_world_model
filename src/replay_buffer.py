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
