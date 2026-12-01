"""Frozen reward oracles for the sine task.

`_r_amp_vals` and `_r_smooth_vals` are copied verbatim from edit-flows-guidance-demo/guidance.py.
Both act on amplitude values v_k = c[a_k] (bin centers, c_v = v / V) with a validity mask.

Oracle interface used by LPDP (`lpdp.py`): an oracle is a callable
    R(batch: np.ndarray[uint8] of shape (N, L)) -> np.ndarray[float64] of shape (N,)
that scores N complete amplitude-token sequences of equal length L (no BOS / PAD).
`TokenReward` adapts the (vals, mask) reward functions to that interface.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

V = 128  # number of amplitude tokens; must match ef_core.V


def bin_centers(device=None, dtype=torch.float64) -> torch.Tensor:
    """c_v: amplitude encoded by token v (same as ef_core.bin_centers, in float64)."""
    return torch.arange(V, dtype=dtype, device=device) / V


# ---------------- copied from edit-flows-guidance-demo/guidance.py ----------------
def _r_amp_vals(vals: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    n = mask.sum(1).to(vals.dtype)
    return (vals * mask).sum(1) / n.clamp_min(1)


def _r_smooth_vals(vals: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    n = mask.sum(1).to(vals.dtype)
    m2 = (mask[:, 1:] & mask[:, :-1]).to(vals.dtype)
    d = vals[:, 1:] - vals[:, :-1]
    return -(d * d * m2).sum(1) / n.clamp_min(1)


REWARD_VALS: dict[str, Callable] = {"amp": _r_amp_vals, "smooth": _r_smooth_vals}
# ----------------------------------------------------------------------------------


class TokenReward:
    """Batched oracle over equal-length uint8 amplitude-token matrices (see module docstring)."""

    def __init__(self, name: str):
        if name not in REWARD_VALS:
            raise KeyError(f"unknown reward {name!r}; choose from {sorted(REWARD_VALS)}")
        self.name = name
        self._fn = REWARD_VALS[name]
        self._c = bin_centers()

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        if batch.ndim != 2:
            raise ValueError(f"expected (N, L) token matrix, got shape {batch.shape}")
        a = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.int64))
        if a.numel() and int(a.max()) >= V:
            raise ValueError("reward oracle received a non-amplitude token (>= V)")
        mask = torch.ones_like(a, dtype=torch.bool)
        return self._fn(self._c[a], mask).numpy().astype(np.float64)

    def __repr__(self) -> str:
        return f"TokenReward({self.name!r})"


def reward_of_states(name: str, x: torch.Tensor) -> torch.Tensor:
    """Reward of model states x (B, Lmax) = [BOS, a..., PAD...] -> (B,) float64. For evaluation."""
    a = x.detach().cpu().long()
    mask = a < V   # drops BOS and PAD wherever they are
    vals = bin_centers()[torch.where(mask, a, torch.zeros_like(a))] * mask
    return REWARD_VALS[name](vals, mask)
