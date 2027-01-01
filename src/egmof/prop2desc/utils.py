# Revised from code:
# 1. https://github.com/hspark1212/diffusion_world/
# 2. https://github.com/lucidrains/denoising-diffusion-pytorch

from typing import Any

import torch
from torch import nn

from ..scaling import (
    minmax_decode,
    minmax_decode_target,
    minmax_encode,
    minmax_encode_target,
    standard_decode,
    standard_decode_target,
    standard_encode,
    standard_encode_target,
    to_float32_tensor,
)


def exists(x):
    """Return True if `x` is not None."""
    return x is not None


def default(val, d):
    """Return `val` if not None, otherwise `d` (call `d()` if callable)."""
    if exists(val):
        return val
    return d() if callable(d) else d


def to_tensor(t: Any | None) -> torch.Tensor | None:
    """Convert a python scalar / array-like to a float32 tensor (or pass through tensors)."""
    return to_float32_tensor(t)


class Scaler(nn.Module):
    """Feature scaler for diffusion inputs/targets (standard or min-max)."""

    def __init__(
        self,
        mode: str,
        eps: float = 1e-6,
        decode_eps: bool = True,
        **kwargs: dict[str, Any],
    ) -> None:
        super().__init__()
        self.mode = mode
        self.decode_eps = decode_eps
        self.register_buffer('eps', to_tensor(eps))
        if mode == 'standard':
            self.register_buffer('mean', to_tensor(kwargs["mean"]))
            self.register_buffer('std', to_tensor(kwargs["std"]))
            self.register_buffer('target_mean', to_tensor(kwargs["target_mean"]))
            self.register_buffer('target_std', to_tensor(kwargs["target_std"]))
        elif mode == 'minmax':
            self.register_buffer('min', to_tensor(kwargs["min"]))
            self.register_buffer('max', to_tensor(kwargs["max"]))
            self.register_buffer('target_min', to_tensor(kwargs["target_min"]))
            self.register_buffer('target_max', to_tensor(kwargs["target_max"]))
        else:
            raise ValueError(f'mode must be one of [standard, minmax], not {mode}')

    def encode(self, batch=None, target=None):
        """Scale `batch` and/or `target` into the normalized space."""
        assert self.mode in ['standard', 'minmax']

        if target is None:
            if batch is None:
                raise ValueError('One of the batch and target must not be None')
            s_batch = getattr(self, f'{self.mode}_encode')(batch)
            return s_batch
        elif batch is None:
            t_batch = getattr(self, f'{self.mode}_encode_target')(target)
            return t_batch
        else:
            s_batch = getattr(self, f'{self.mode}_encode')(batch)
            t_batch = getattr(self, f'{self.mode}_encode_target')(target)
            return s_batch, t_batch

    def decode(self, batch=None, target=None):
        """Inverse-scale `batch` and/or `target` back to original space."""
        assert self.mode in ['standard', 'minmax']

        if target is None:
            if batch is None:
                raise ValueError('One of the batch and target must not be None')
            s_batch = getattr(self, f'{self.mode}_decode')(batch)
            return s_batch
        elif batch is None:
            t_batch = getattr(self, f'{self.mode}_decode_target')(target)
            return t_batch
        else:
            s_batch = getattr(self, f'{self.mode}_decode')(batch)
            t_batch = getattr(self, f'{self.mode}_decode_target')(target)
            return s_batch, t_batch

    def standard_encode(self, batch):
        return standard_encode(batch, self.mean, self.std, self.eps)

    def standard_encode_target(self, target):
        return standard_encode_target(target, self.target_mean, self.target_std, self.eps)

    def minmax_encode(self, batch):
        return minmax_encode(batch, self.min, self.max, self.eps)

    def minmax_encode_target(self, target):
        return minmax_encode_target(target, self.target_min, self.target_max, self.eps)

    def standard_decode(self, batch):
        return standard_decode(batch, self.mean, self.std, self.eps, decode_eps=self.decode_eps)

    def standard_decode_target(self, target):
        return standard_decode_target(
            target, self.target_mean, self.target_std, self.eps, decode_eps=self.decode_eps
        )

    def minmax_decode(self, batch):
        return minmax_decode(batch, self.min, self.max, self.eps, decode_eps=self.decode_eps)

    def minmax_decode_target(self, target):
        return minmax_decode_target(
            target, self.target_min, self.target_max, self.eps, decode_eps=self.decode_eps
        )
