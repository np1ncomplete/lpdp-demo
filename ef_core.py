"""Core utilities for the insertion-only Edit Flows sampler.

`run_benchmark.py` is a top-level script (it loads data, builds targets and runs a
benchmark on import), so it cannot be imported. Instead we pull the exact class /
function definitions we need out of it with `ast`, so the architecture is guaranteed
to match the checkpoint and no code is duplicated.
"""
from __future__ import annotations

import ast
import math
import os
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent
RUN_BENCHMARK = REPO / "sine_ef.py"
CKPT = REPO / "results" / "checkpoint.pt"

V = 128                    # number of amplitude tokens (0..127)
PAD_TOKEN = 128
BOS_TOKEN = 129
N_TOKENS = V + 2           # model vocab (amplitudes + PAD + BOS)


def extract_defs(path: Path, names: Iterable[str], namespace: dict) -> dict:
    """Exec only the top-level defs/classes called `names` from `path` into `namespace`."""
    names = set(names)
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    found = {n.name for n in nodes}
    missing = names - found
    if missing:
        raise KeyError(f"definitions not found in {path}: {missing}")
    mod = ast.Module(body=nodes, type_ignores=[])
    exec(compile(mod, str(path), "exec"), namespace)
    return namespace


def _model_namespace() -> dict:
    from typing import Tuple, cast
    from torchtyping import TensorType as T
    ns = dict(torch=torch, nn=nn, F=F, Tuple=Tuple, cast=cast, T=T)
    return extract_defs(RUN_BENCHMARK, ["SinusoidalTimeEmbedding", "SimpleEditFlowsTransformer"], ns)


def load_model(device: torch.device, ckpt: Path = CKPT) -> nn.Module:
    ns = _model_namespace()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = ns["SimpleEditFlowsTransformer"](
        vocab_size=ck["vocab_size"], hidden_dim=ck["hidden_dim"], num_layers=ck["num_layers"],
        num_heads=ck["num_heads"], max_seq_len=ck["max_seq_len"],
        bos_token_id=ck["bos_token_id"], pad_token_id=ck["pad_token_id"],
    )
    model.load_state_dict(ck["model_state_dict"])
    assert ck["pad_token_id"] == PAD_TOKEN and ck["bos_token_id"] == BOS_TOKEN and ck["vocab_size"] == N_TOKENS
    return model.to(device).eval()


# ----- schedule (same as run_benchmark.py: CubicScheduler(a=1, b=1), adaptive h) -----
def kappa(t: torch.Tensor, a: float = 1.0, b: float = 1.0) -> torch.Tensor:
    return -2 * t**3 + 3 * t**2 + a * (t**3 - 2 * t**2 + t) + b * (t**3 - t**2)


def dkappa(t: torch.Tensor, a: float = 1.0, b: float = 1.0) -> torch.Tensor:
    return -6 * t**2 + 6 * t + a * (3 * t**2 - 4 * t + 1) + b * (3 * t**2 - 2 * t)


def adaptive_h(h: float, t: torch.Tensor) -> torch.Tensor:
    """Same as get_adaptive_h in run_benchmark.py."""
    return torch.minimum(h * torch.ones_like(t), (1 - kappa(t)) / dkappa(t))


# ----- state representation -----
# A batch of states is a LongTensor x of shape (B, Lmax) = [BOS, a_0, ..., a_{n-1}, PAD, ...].
# The model returns per-row insertion rates; row r is the gap *after* token r, so
# row 0 (BOS) = insert at the front, row r = insert after amplitude a_{r-1}.
# Gap index i in {0..n} (used everywhere below) == model row i == "new token lands at
# amplitude position i". This matches apply_ins_del_operations / _virtual_apply_edit.

def lengths_of(x: torch.Tensor) -> torch.Tensor:
    """Number of amplitude tokens n per row."""
    return ((x != PAD_TOKEN) & (x != BOS_TOKEN)).sum(1)


@torch.no_grad()
def insertion_rates(model: nn.Module, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Unguided insertion rates u[b, i, v] = lambda_ins[b, i] * Q_ins[b, i, v].

    Returns (B, Lmax, V): only amplitude tokens v < V, and zero rows for PAD positions.
    Insertion of special tokens (PAD/BOS) is disallowed for *all* methods.
    """
    pad = x == PAD_TOKEN
    rates, ins_probs, _ = model(x, t, pad)
    u = rates[:, :, 0:1] * ins_probs[:, :, :V]
    return u.masked_fill(pad.unsqueeze(-1), 0.0).float()


def apply_insertions(x: torch.Tensor, ins_mask: torch.Tensor, ins_tok: torch.Tensor, max_len: int) -> torch.Tensor:
    """Insert ins_tok[b, r] after row r wherever ins_mask[b, r]. Pure insertion version of
    apply_ins_del_operations (identical placement rule: new token goes 1 after row r)."""
    B, L = x.shape
    n_new = (x != PAD_TOKEN).sum(1) + ins_mask.sum(1)
    Lnew = int(min(max(int(n_new.max()), 1), max_len))
    out = torch.full((B, Lnew), PAD_TOKEN, dtype=x.dtype, device=x.device)
    cum = torch.cumsum(ins_mask.long(), 1)
    before = F.pad(cum[:, :-1], (1, 0))
    pos = torch.arange(L, device=x.device).unsqueeze(0) + before
    keep = (x != PAD_TOKEN) & (pos < Lnew)
    bi = torch.arange(B, device=x.device).unsqueeze(1).expand(B, L)
    out[bi[keep], pos[keep]] = x[keep]
    ipos = pos + 1
    iv = ins_mask & (ipos < Lnew)
    out[bi[iv], ipos[iv]] = ins_tok[iv]
    return out


def amplitudes(x: torch.Tensor) -> list[list[int]]:
    return [[int(v) for v in row.tolist() if v < V] for row in x.cpu()]


def bin_centers(device=None) -> torch.Tensor:
    """c_v: amplitude encoded by token v. Tokens are round(clip(y*V, 0, V-1)), so the bin of
    token v is [v-0.5, v+0.5)/V and its center is v/V."""
    return torch.arange(V, dtype=torch.float32, device=device) / V
