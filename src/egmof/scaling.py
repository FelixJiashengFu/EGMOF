from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler as SklearnStandardScaler


def to_float32_tensor(value: Any) -> torch.Tensor | None:
    """Convert a Python scalar, array-like, or tensor to a float32 tensor."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.to(dtype=torch.float32)
    return torch.tensor(value, dtype=torch.float32)


def _to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    return value


def _to_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def _eps_scalar(eps: float | torch.Tensor) -> float:
    return eps.item() if isinstance(eps, torch.Tensor) else eps


def standard_encode(
    batch: Any,
    mean: torch.Tensor,
    std: torch.Tensor,
    eps: float | torch.Tensor = 1e-6,
) -> Any:
    """Standardize ``batch`` as ``(batch - mean) / (std + eps)``."""
    if isinstance(batch, torch.Tensor):
        mean_d = mean.to(device=batch.device)
        std_d = std.to(device=batch.device)
        eps_d = _to_device(eps, batch.device)
        return (batch - mean_d) / (std_d + eps_d)
    return (batch - _to_numpy(mean)) / (_to_numpy(std) + _eps_scalar(eps))


def standard_decode(
    batch: Any,
    mean: torch.Tensor,
    std: torch.Tensor,
    eps: float | torch.Tensor = 1e-6,
    *,
    decode_eps: bool = False,
) -> Any:
    """Inverse-standardize ``batch`` with optional ``eps`` in the scale factor."""
    if isinstance(batch, torch.Tensor):
        mean_d = mean.to(device=batch.device)
        std_d = std.to(device=batch.device)
        if decode_eps:
            eps_d = _to_device(eps, batch.device)
            return batch * (std_d + eps_d) + mean_d
        return batch * std_d + mean_d
    mean_np = _to_numpy(mean)
    std_np = _to_numpy(std)
    if decode_eps:
        return batch * (std_np + _eps_scalar(eps)) + mean_np
    return batch * std_np + mean_np


def standard_encode_target(
    target: Any,
    target_mean: Any,
    target_std: Any,
    eps: float | torch.Tensor = 1e-6,
) -> Any:
    """Standardize ``target`` as ``(target - target_mean) / (target_std + eps)``."""
    if isinstance(target, torch.Tensor):
        mean_d = _to_device(target_mean, target.device)
        std_d = _to_device(target_std, target.device)
        eps_d = _to_device(eps, target.device)
        return (target - mean_d) / (std_d + eps_d)
    return (target - target_mean) / (target_std + eps)


def standard_decode_target(
    target: Any,
    target_mean: Any,
    target_std: Any,
    eps: float | torch.Tensor = 1e-6,
    *,
    decode_eps: bool = False,
) -> Any:
    """Inverse-standardize ``target`` with optional ``eps`` in the scale factor."""
    if isinstance(target, torch.Tensor):
        mean_d = _to_device(target_mean, target.device)
        std_d = _to_device(target_std, target.device)
        if decode_eps:
            eps_d = _to_device(eps, target.device)
            return target * (std_d + eps_d) + mean_d
        return target * std_d + mean_d
    if decode_eps:
        return target * (target_std + eps) + target_mean
    return target * target_std + target_mean


def minmax_encode(
    batch: Any,
    min_val: torch.Tensor,
    max_val: torch.Tensor,
    eps: float | torch.Tensor = 1e-6,
) -> Any:
    """Min-max scale ``batch`` as ``(batch - min_val) / (max_val - min_val + eps)``."""
    if isinstance(batch, torch.Tensor):
        min_d = min_val.to(device=batch.device)
        max_d = max_val.to(device=batch.device)
        eps_d = _to_device(eps, batch.device)
        return (batch - min_d) / (max_d - min_d + eps_d)
    min_np = _to_numpy(min_val)
    max_np = _to_numpy(max_val)
    return (batch - min_np) / (max_np - min_np + _eps_scalar(eps))


def minmax_decode(
    batch: Any,
    min_val: torch.Tensor,
    max_val: torch.Tensor,
    eps: float | torch.Tensor = 1e-6,
    *,
    decode_eps: bool = True,
) -> Any:
    """Inverse min-max scale ``batch`` with optional ``eps`` in the range factor."""
    if isinstance(batch, torch.Tensor):
        min_d = min_val.to(device=batch.device)
        max_d = max_val.to(device=batch.device)
        if decode_eps:
            eps_d = _to_device(eps, batch.device)
            return batch * (max_d - min_d + eps_d) + min_d
        return batch * (max_d - min_d) + min_d
    min_np = _to_numpy(min_val)
    max_np = _to_numpy(max_val)
    if decode_eps:
        return batch * (max_np - min_np + _eps_scalar(eps)) + min_np
    return batch * (max_np - min_np) + min_np


def minmax_encode_target(
    target: Any,
    target_min: Any,
    target_max: Any,
    eps: float | torch.Tensor = 1e-6,
) -> Any:
    """Min-max scale ``target`` as ``(target - target_min) / (target_max - target_min + eps)``."""
    if isinstance(target, torch.Tensor):
        min_d = _to_device(target_min, target.device)
        max_d = _to_device(target_max, target.device)
        eps_d = _to_device(eps, target.device)
        return (target - min_d) / (max_d - min_d + eps_d)
    return (target - target_min) / (target_max - target_min + eps)


def minmax_decode_target(
    target: Any,
    target_min: Any,
    target_max: Any,
    eps: float | torch.Tensor = 1e-6,
    *,
    decode_eps: bool = True,
) -> Any:
    """Inverse min-max scale ``target`` with optional ``eps`` in the range factor."""
    if isinstance(target, torch.Tensor):
        min_d = _to_device(target_min, target.device)
        max_d = _to_device(target_max, target.device)
        if decode_eps:
            eps_d = _to_device(eps, target.device)
            return target * (max_d - min_d + eps_d) + min_d
        return target * (max_d - min_d) + min_d
    if decode_eps:
        return target * (target_max - target_min + eps) + target_min
    return target * (target_max - target_min) + target_min


class StandardFeatureScaler:
    """Shared standard feature scaler for numpy arrays and PyTorch tensors."""

    decode_eps: bool = False

    def __init__(
        self,
        mean: Any,
        std: Any,
        target_mean: Any,
        target_std: Any,
        eps: float = 1e-6,
        decode_eps: bool = False,
    ) -> None:
        self.mean = to_float32_tensor(mean)
        self.std = to_float32_tensor(std)
        self.target_mean = target_mean
        self.target_std = target_std
        self.eps = eps
        self.decode_eps = decode_eps

    def to(self, dtype: torch.dtype | None = None, device: torch.device | str | None = None) -> StandardFeatureScaler:
        self.mean = self.mean.to(dtype=dtype, device=device)
        self.std = self.std.to(dtype=dtype, device=device)
        return self

    def encode(self, batch: Any) -> Any:
        return standard_encode(batch, self.mean, self.std, self.eps)

    def encode_target(self, target: Any) -> Any:
        return standard_encode_target(target, self.target_mean, self.target_std, self.eps)

    def decode(self, batch: Any) -> Any:
        return standard_decode(
            batch,
            self.mean,
            self.std,
            self.eps,
            decode_eps=getattr(self, "decode_eps", False),
        )

    def decode_target(self, target: Any) -> Any:
        return standard_decode_target(
            target,
            self.target_mean,
            self.target_std,
            self.eps,
            decode_eps=getattr(self, "decode_eps", False),
        )


def scale_features(
    x: np.ndarray,
    *,
    scaled: bool = True,
    scaler: Any = None,
    scaler_cls: type[StandardFeatureScaler] = StandardFeatureScaler,
) -> tuple[Any, Any]:
    """Fit or apply a standard feature scaler to descriptor matrix ``x``."""
    if not scaled:
        return x, scaler
    if scaler is None:
        standard_scaler = SklearnStandardScaler()
        x_scaled = standard_scaler.fit_transform(x)
        mean = np.array(standard_scaler.mean_).squeeze()
        std = np.array(np.sqrt(standard_scaler.var_)).squeeze()
        return x_scaled, scaler_cls(mean, std, 0, 1)
    return scaler.encode(x), scaler
