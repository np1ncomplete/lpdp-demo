"""LPDP (Local Perturbation Discrete Programming): reward-guided sampling for Edit Flows.

Baseline implementation following the spec in main.ipynb, Section B.3. Five stages, each a
separately testable function:

    Stage 0  base_proposal_from_outputs / P0Cache   p0(a|x,t) from the model's edit rates u_t
    Stage 1  root_scores, root_band                 exact one-step q_t over ALL a in A(x_t),
                                                    score band B_delta and TopK_{K_root}
    Stage 2  local_neighborhood                     N_r(z, a_prev), site-local second edits
    Stage 3  typed_candidates                       C(z, a_prev) via Mixed / ST-after / ST-first
    Stage 4  expand_local_graph, backup_value       depth-H local graph, Max / LSE backup
    Stage 5  select_root                            S_LPDP = q_t + lam * V_{H-1}; apply argmax only

`lpdp_step` runs one guided step on one sequence; `lpdp_sample` is the batched sampler. It
mirrors the notebook's `sample()` (same loop and return dict) and calls the notebook's unguided
`_ctmc_step` outside the guidance window. Neither the model nor the unguided sampler is changed.

Representation
--------------
A state z is the `bytes` of its amplitude tokens (each < V = 128; no BOS/PAD). The model sees
[BOS, z..., PAD...]. Edits on z have a flat integer index into its edit table:

    [ ins: (n+1)*V  |  sub: n*V  |  del: n ]
    ins (g, v): insert v at gap g in 0..n -> new token lands at amplitude position g
                (model row g = BOS row for g = 0; same placement as apply_ins_del_operations)
    sub (k, v): z[k] <- v, model row k+1      del k: remove z[k], model row k+1

A(z) excludes substituting a token with itself (not a jump), inserting PAD/BOS, insertions that
exceed max_len and deletions below min_len.

Sites, for the radius r: every edit has a site in doubled integer coordinates, with token k at
2k and gap g (between z[g-1] and z[g]) at 2g-1. A candidate b on z has site 2g-1 (ins) or 2k
(sub/del). The previous edit a_prev, seen in the coordinates of z = f(parent, a_prev), sits at
2g (ins: the new token), 2k (sub) or 2k-1 (del: the hole it left).
N_r(z, a_prev) = { b in A(z) : |site(b) - site(a_prev)| <= 2r }.
With r = 1, after an insertion N_1 covers the new token, its two neighbours and the two gaps
next to it.

Time index: lookahead depth i is scored at the sampler's own time t_{s+i}, obtained by iterating
the sampler's adaptive step h_fn from t_s. At depth 1 this is exactly the time of the next step,
so the p0 cache also hits across guided steps.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from itertools import islice
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

V = 128                 # amplitude tokens 0..V-1 (ef_core.V)
PAD_TOKEN = 128
BOS_TOKEN = 129
INS, SUB, DEL = 0, 1, 2
OP_NAMES = ("ins", "sub", "del")
RULES = ("mixed", "st_after", "st_first")
BACKUPS = ("max", "lse")

# Default guidance window: the last 16 of 256 steps. Chosen by a pilot over early / mid / late 16-step
# windows on the sine task (main.ipynb B.3.3, B.4.1): late was best for both R_amp and R_smooth.
DEFAULT_WINDOW_FRAC = (240 / 256, 1.0)


# =====================================================================================
# Config
# =====================================================================================
@dataclass
class LPDPConfig:
    """All LPDP hyper-parameters. Defaults follow Table 7 of the paper (as in main.ipynb B.3.3).

    lam is the root correction strength lambda (a reserved word in Python). It is used ONLY
    in S_LPDP (Stage 5). gamma is the discount inside the backup recursion (Stage 4).

    Guidance window: give exactly one of
      window_frac  = (start_frac, end_frac), fractions of the total number of sampler steps,
                     mapped to [round(start*S), round(end*S));
      window_steps = (start, end), explicit sampler step indices [start, end).
    Outside the window the unguided sampler step is used.
    """
    K_root: int = 16
    K_loc: int = 8
    r: int = 1
    delta: float = 2.0
    H: int = 2
    beta: float = 20.0
    tau: float = 1.0
    gamma: float = 1.0
    lam: float = 0.5
    rule: str = "st_after"            # "mixed" | "st_after" | "st_first"
    backup: str = "max"               # "max" | "lse"
    window_frac: Optional[tuple[float, float]] = DEFAULT_WINDOW_FRAC
    window_steps: Optional[tuple[int, int]] = None
    min_len: int = 1                  # deletions may not shrink a sequence below this
    max_len: Optional[int] = None     # max amplitude tokens; None -> model.max_seq_len - 1 (BOS)

    def __post_init__(self):
        def _int(name, lo):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < lo:
                raise ValueError(f"{name} must be an integer >= {lo}, got {v!r}")

        def _real(name, lo=None, strict=False, allow_inf=False):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)) or math.isnan(v):
                raise ValueError(f"{name} must be a real number, got {v!r}")
            if math.isinf(v) and not allow_inf:
                raise ValueError(f"{name} must be finite, got {v!r}")
            if lo is not None and (v <= lo if strict else v < lo):
                raise ValueError(f"{name} must be {'>' if strict else '>='} {lo}, got {v!r}")

        _int("K_root", 1); _int("K_loc", 1); _int("r", 0); _int("H", 1); _int("min_len", 1)
        if self.max_len is not None:
            _int("max_len", self.min_len)
        _real("delta", 0.0, allow_inf=True)
        _real("beta"); _real("gamma", 0.0); _real("lam", 0.0); _real("tau", 0.0, strict=True)
        if self.rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}, got {self.rule!r}")
        if self.backup not in BACKUPS:
            raise ValueError(f"backup must be one of {BACKUPS}, got {self.backup!r}")
        if self.r == 0 and self.rule in ("st_first", "st_after"):
            # With r = 0, N_0 after an insertion holds only sub/del of the new token, and after
            # a deletion only re-insertions into the hole. The same-type subset is then always
            # empty for ins/del parents and the typed rule would always fall back.
            raise ValueError(f"r=0 is incompatible with rule={self.rule!r}: the same-type subset of N_0 is "
                             "empty for every insertion/deletion parent (use r>=1 or rule='mixed')")
        if (self.window_frac is None) == (self.window_steps is None):
            raise ValueError("give exactly one of window_frac or window_steps (set the other to None)")
        if self.window_frac is not None:
            s, e = self.window_frac
            if not (0.0 <= s < e <= 1.0):
                raise ValueError(f"window_frac must satisfy 0 <= start < end <= 1, got {self.window_frac}")
        else:
            s, e = self.window_steps
            if not (isinstance(s, (int, np.integer)) and isinstance(e, (int, np.integer)) and 0 <= s < e):
                raise ValueError(f"window_steps must be integers with 0 <= start < end, got {self.window_steps}")

    def window_range(self, n_total_steps: int) -> tuple[int, int]:
        """Guided sampler-step indices [start, end) for a run of n_total_steps steps."""
        if self.window_steps is not None:
            s, e = int(self.window_steps[0]), int(self.window_steps[1])
            if e > n_total_steps:
                raise ValueError(f"window_steps end {e} exceeds the {n_total_steps} sampler steps")
            return s, e
        s = int(round(self.window_frac[0] * n_total_steps))
        e = int(round(self.window_frac[1] * n_total_steps))
        if e <= s:
            raise ValueError(f"window_frac {self.window_frac} selects no steps out of {n_total_steps}")
        return s, e


# =====================================================================================
# Edit layout helpers
# =====================================================================================
def n_edit_slots(n: int) -> int:
    return (n + 1) * V + n * V + n


def decode(idx: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Edit indices -> (op, pos, tok) arrays; tok = -1 for deletions."""
    idx = np.asarray(idx, dtype=np.int64)
    n_ins, n_sub = (n + 1) * V, n * V
    op = np.where(idx < n_ins, INS, np.where(idx < n_ins + n_sub, SUB, DEL)).astype(np.int64)
    j = np.where(op == INS, idx, np.where(op == SUB, idx - n_ins, idx - n_ins - n_sub))
    pos = np.where(op == DEL, j, j // V)
    tok = np.where(op == DEL, -1, j % V)
    return op, pos, tok


def decode1(idx: int, n: int) -> tuple[int, int, int]:
    op, pos, tok = decode(np.array([idx]), n)
    return int(op[0]), int(pos[0]), int(tok[0])


def encode(op: int, pos: int, tok: int, n: int) -> int:
    if op == INS:
        assert 0 <= pos <= n and 0 <= tok < V
        return pos * V + tok
    if op == SUB:
        assert 0 <= pos < n and 0 <= tok < V
        return (n + 1) * V + pos * V + tok
    assert op == DEL and 0 <= pos < n
    return (n + 1) * V + n * V + pos


def valid_mask(z: bytes, min_len: int, max_len: int) -> np.ndarray:
    """Membership of each edit slot in A(z)."""
    n = len(z)
    ins = np.full((n + 1) * V, n + 1 <= max_len)
    sub = np.ones((n, V), dtype=bool)
    if n:
        sub[np.arange(n), np.frombuffer(z, dtype=np.uint8)] = False   # sub to the same token: no jump
    dele = np.full(n, n - 1 >= min_len)
    return np.concatenate([ins, sub.reshape(-1), dele])


def edit_sites2(idx: np.ndarray, n: int) -> np.ndarray:
    """Doubled site coordinate of edits on a state of length n (see module docstring)."""
    op, pos, _ = decode(idx, n)
    return np.where(op == INS, 2 * pos - 1, 2 * pos)


def prev_site2(op: int, pos: int) -> int:
    """Doubled site of the previous edit (op, pos) in the coordinates of the child it produced."""
    if op == INS or op == SUB:
        return 2 * pos
    return 2 * pos - 1


def apply_edit(z: bytes, idx: int) -> bytes:
    """f(z, a) for a single edit index."""
    op, pos, tok = decode1(idx, len(z))
    if op == INS:
        return z[:pos] + bytes((tok,)) + z[pos:]
    if op == SUB:
        return z[:pos] + bytes((tok,)) + z[pos + 1:]
    return z[:pos] + z[pos + 1:]


def children_of(z: bytes, idx: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Vectorised f(z, a) for many edits. Returns [(positions into idx, uint8 matrix of children)],
    one group per edit type, so every matrix has rows of equal length."""
    n = len(z)
    base = np.append(np.frombuffer(z, dtype=np.uint8), np.uint8(0))   # sentinel for n = 0 indexing
    op, pos, tok = decode(idx, n)
    out = []
    sel = np.flatnonzero(op == INS)
    if sel.size:
        g = pos[sel][:, None]
        j = np.arange(n + 1)[None, :]
        src = np.where(j < g, j, j - 1).clip(0, n)
        mat = base[src]
        mat[j.repeat(sel.size, 0) == g] = tok[sel].astype(np.uint8)
        out.append((sel, mat))
    sel = np.flatnonzero(op == SUB)
    if sel.size:
        mat = np.tile(base[:n], (sel.size, 1))
        mat[np.arange(sel.size), pos[sel]] = tok[sel].astype(np.uint8)
        out.append((sel, mat))
    sel = np.flatnonzero(op == DEL)
    if sel.size:
        k = pos[sel][:, None]
        j = np.arange(n - 1)[None, :]
        out.append((sel, base[np.where(j < k, j, j + 1)]))
    return out


def _topk(idx: np.ndarray, score: np.ndarray, k: int) -> np.ndarray:
    """Top-k of idx by score (descending), ties broken by smaller edit index. Deterministic."""
    order = np.lexsort((idx, -score))
    return idx[order[:k]]


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    if m == -math.inf:
        return -math.inf
    return m + math.log(float(np.sum(np.exp(x - m))))


# =====================================================================================
# Caches (R keyed by sequence; p0 keyed by sequence + time index). LRU-bounded.
# =====================================================================================
class _LRU:
    def __init__(self, max_entries: Optional[int]):
        self.d: dict = {}
        self.max_entries = max_entries

    def get(self, k):
        v = self.d.pop(k, None)
        if v is not None:
            self.d[k] = v
        return v

    def put(self, k, v):
        self.d[k] = v
        if self.max_entries is not None and len(self.d) > self.max_entries:
            for old in list(islice(self.d, len(self.d) - self.max_entries)):
                del self.d[old]

    def __len__(self):
        return len(self.d)


class CachedOracle:
    """Wraps a batched reward oracle R(uint8 (N, L)) -> (N,) with a sequence-keyed cache.

    logical = number of R(sequence) evaluations the algorithm requests (= the cost without caching);
    actual  = number of sequences the underlying oracle was really called on.
    """

    def __init__(self, fn: Callable[[np.ndarray], np.ndarray], max_entries: Optional[int] = 100_000):
        self.fn = fn
        self.cache = _LRU(max_entries)
        self.logical = 0
        self.actual = 0

    def query(self, mat: np.ndarray) -> np.ndarray:
        mat = np.ascontiguousarray(mat, dtype=np.uint8)
        N = mat.shape[0]
        out = np.empty(N, dtype=np.float64)
        miss: dict[bytes, list[int]] = {}
        for i in range(N):
            k = mat[i].tobytes()
            v = self.cache.get(k)
            if v is None:
                miss.setdefault(k, []).append(i)
            else:
                out[i] = v
        if miss:
            rows = [p[0] for p in miss.values()]
            vals = np.asarray(self.fn(mat[rows]), dtype=np.float64)
            if vals.shape != (len(rows),):
                raise ValueError(f"reward oracle returned shape {vals.shape}, expected ({len(rows)},)")
            for (k, p), v in zip(miss.items(), vals):
                self.cache.put(k, float(v))
                out[p] = v
        self.logical += N
        self.actual += len(miss)
        return out

    def query_one(self, z: bytes) -> float:
        return float(self.query(np.frombuffer(z, dtype=np.uint8)[None, :])[0])


@dataclass
class EditTable:
    """Stage-0 output for one state: log p0(a | z, t) over the flat edit layout (-inf outside A(z))."""
    z: bytes
    t: float
    logp0: np.ndarray
    valid: np.ndarray

    @property
    def n(self) -> int:
        return len(self.z)


# =====================================================================================
# Stage 0: base proposal
# =====================================================================================
def base_proposal_from_outputs(z: bytes, t: float, rates: torch.Tensor, ins_probs: torch.Tensor,
                               sub_probs: torch.Tensor, min_len: int, max_len: int) -> EditTable:
    """p0(a|z,t) = u_t(f(z,a)|z) / sum_{a' in A(z)} u_t(f(z,a')|z), from the model outputs of the
    single state [BOS, z] (rates (Lx, 3) = [ins, sub, del], probs (Lx, V+2); rows 0..n used)."""
    n = len(z)
    rates = rates.double()
    log_ins = torch.log(rates[:n + 1, 0:1]) + torch.log(ins_probs[:n + 1, :V].double())
    log_sub = torch.log(rates[1:n + 1, 1:2]) + torch.log(sub_probs[1:n + 1, :V].double())
    log_del = torch.log(rates[1:n + 1, 2])
    log_u = torch.cat([log_ins.reshape(-1), log_sub.reshape(-1), log_del]).cpu().numpy()
    valid = valid_mask(z, min_len, max_len)
    log_u = np.where(valid, log_u, -np.inf)
    log_z = _logsumexp(log_u)
    if not math.isfinite(log_z):
        raise ValueError(f"state of length {n} has no valid edit with positive rate (A(z) empty)")
    return EditTable(z=z, t=t, logp0=log_u - log_z, valid=valid)


class P0Cache:
    """Batched, cached Stage 0. Key = (sequence, time index t).

    logical = p0 evaluations requested (= model forward passes without caching, one per state);
    actual  = states actually run through the model (batched into calls of <= batch_size rows).
    """

    def __init__(self, model: nn.Module, min_len: int, max_len: int, device=None,
                 max_entries: Optional[int] = 256, batch_size: int = 64):
        self.model = model
        self.min_len, self.max_len = min_len, max_len
        self.device = device if device is not None else next(model.parameters()).device
        self.cache = _LRU(max_entries)
        self.batch_size = batch_size
        self.logical = 0
        self.actual = 0
        self.batched_calls = 0

    @torch.no_grad()
    def _forward(self, zs: list[bytes], t: float) -> list[EditTable]:
        out = []
        for c in range(0, len(zs), self.batch_size):
            chunk = zs[c:c + self.batch_size]
            L = max(len(z) for z in chunk) + 1
            x = torch.full((len(chunk), L), PAD_TOKEN, dtype=torch.long)
            x[:, 0] = BOS_TOKEN
            for i, z in enumerate(chunk):
                if z:
                    x[i, 1:len(z) + 1] = torch.from_numpy(np.frombuffer(z, dtype=np.uint8).astype(np.int64))
            pad = x == PAD_TOKEN
            tt = torch.full((len(chunk), 1), t, dtype=torch.float32)
            rates, ins_p, sub_p = self.model(x.to(self.device), tt.to(self.device), pad.to(self.device))
            self.batched_calls += 1
            for i, z in enumerate(chunk):
                out.append(base_proposal_from_outputs(z, t, rates[i], ins_p[i], sub_p[i], self.min_len, self.max_len))
        return out

    def get(self, zs: Sequence[bytes], t: float) -> list[EditTable]:
        t = float(t)
        res: list[Optional[EditTable]] = [None] * len(zs)
        miss: dict[bytes, list[int]] = {}
        for i, z in enumerate(zs):
            v = self.cache.get((z, t))
            if v is None:
                miss.setdefault(z, []).append(i)
            else:
                res[i] = v
        if miss:
            for (z, p), tab in zip(miss.items(), self._forward(list(miss), t)):
                self.cache.put((z, t), tab)
                for i in p:
                    res[i] = tab
        self.logical += len(zs)
        self.actual += len(miss)
        return res  # type: ignore[return-value]


# =====================================================================================
# Stage 1: exact one-step root scoring, score band, TopK_{K_root}
# =====================================================================================
def score_edits(logp0: np.ndarray, r_child: np.ndarray, r_z: float, beta: float) -> np.ndarray:
    """q(z, b) = log p0(b | z, t) + beta * (R(f(z,b)) - R(z)), used at every depth (with z's own t)."""
    return logp0 + beta * (r_child - r_z)


def reward_children(z: bytes, idx: np.ndarray, oracle: CachedOracle) -> np.ndarray:
    out = np.empty(len(idx), dtype=np.float64)
    for sel, mat in children_of(z, idx):
        out[sel] = oracle.query(mat)
    return out


def root_scores(table: EditTable, oracle: CachedOracle, beta: float) -> tuple[np.ndarray, float]:
    """q_t(x_t, a) for ALL a in A(x_t) (flat layout, -inf outside A), and R(x_t)."""
    idx = np.flatnonzero(table.valid)
    r_z = oracle.query_one(table.z)
    q = np.full(table.valid.shape, -np.inf)
    q[idx] = score_edits(table.logp0[idx], reward_children(table.z, idx, oracle), r_z, beta)
    return q, r_z


def root_band(q: np.ndarray, valid: np.ndarray, delta: float, K_root: int) -> tuple[np.ndarray, np.ndarray, float]:
    """B_delta = {a : q >= q* - delta};  B_delta_Kroot = TopK_{K_root}(B_delta; q), sorted by q desc.
    Returns (band, kept, q*)."""
    idx = np.flatnonzero(valid)
    qs = q[idx]
    q_star = float(qs.max())
    if not math.isfinite(q_star):
        raise ValueError("all root scores are -inf")
    band = idx[qs >= q_star - delta]
    kept = _topk(band, q[band], K_root)
    return band, kept, q_star


# =====================================================================================
# Stage 2: site-local neighbourhood
# =====================================================================================
def local_neighborhood(table: EditTable, prev_op: int, prev_pos: int, r: int) -> np.ndarray:
    """N_r(z, a_prev): valid edits of z whose site is within r of a_prev's site (module docstring).
    (prev_op, prev_pos) are a_prev's own type and position on its parent."""
    idx = np.flatnonzero(table.valid)
    d = np.abs(edit_sites2(idx, table.n) - prev_site2(prev_op, prev_pos))
    return idx[d <= 2 * r]


# =====================================================================================
# Stage 3: typed local candidate rule rho
# =====================================================================================
def typed_candidates(cand: np.ndarray, logp0: np.ndarray, ops: np.ndarray, prev_op: int,
                     rule: str, K_loc: int) -> tuple[np.ndarray, bool]:
    """C(z, a_prev) of size <= K_loc, ranked by p0. Arrays are aligned: cand[i] has log p0 logp0[i]
    and type ops[i]. Returns (C, fell_back).
      mixed    : top-K_loc of N_r by p0, all types competing.
      st_after : Mixed shortlist filtered to type(a_prev); empty -> the shortlist.
      st_first : N_r restricted to type(a_prev), then top-K_loc; empty -> the Mixed set.
    """
    cand, logp0, ops = np.asarray(cand), np.asarray(logp0), np.asarray(ops)
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}")
    order = np.lexsort((cand, -logp0))            # p0 desc, ties by edit index
    mixed_pos = order[:K_loc]
    if rule == "mixed":
        return cand[mixed_pos], False
    if rule == "st_after":
        keep = mixed_pos[ops[mixed_pos] == prev_op]
        if keep.size == 0:
            return cand[mixed_pos], True
        return cand[keep], False
    typed = order[ops[order] == prev_op][:K_loc]   # st_first
    if typed.size == 0:
        return cand[mixed_pos], True
    return cand[typed], False


# =====================================================================================
# Stage 4: depth-H local graph and backup
# =====================================================================================
@dataclass
class LocalNode:
    """Node z of a local lookahead graph, with its candidates C(z, a_prev), their scores q(z, b)
    at z's time index, and child nodes f(z, b) (None where the recursion bottoms out)."""
    z: bytes
    t: float
    cand: np.ndarray
    q: np.ndarray
    children: list = field(default_factory=list)
    fell_back: bool = False


def combine(values: np.ndarray, backup: str, tau: float) -> float:
    """Max: max_b values;  LSE: tau * log sum_b exp(values / tau)."""
    if backup == "max":
        return float(np.max(values))
    if backup == "lse":
        return tau * _logsumexp(np.asarray(values, dtype=np.float64) / tau)
    raise ValueError(f"unknown backup {backup!r}")


def backup_value(node: Optional[LocalNode], h: int, gamma: float, backup: str, tau: float) -> float:
    """V_h(z, a_prev) = op_{b in C} [ q(z,b) + gamma * V_{h-1}(f(z,b), b) ],  V_0 = 0.
    An empty C (no valid edit near a_prev) is treated as terminal (value 0) and is counted in
    the step stats."""
    if h == 0 or node is None:
        return 0.0
    if h < 0:
        raise ValueError("h must be >= 0")
    if len(node.cand) == 0:
        return 0.0
    kids = node.children if node.children else [None] * len(node.cand)
    cont = np.array([backup_value(c, h - 1, gamma, backup, tau) for c in kids], dtype=np.float64)
    return combine(node.q + gamma * cont, backup, tau)


def expand_local_graph(x: bytes, kept: np.ndarray, t: torch.Tensor, h_fn: Callable, cfg: LPDPConfig,
                       p0: P0Cache, oracle: CachedOracle) -> tuple[list[LocalNode], dict]:
    """Build the local graphs rooted at y_a = f(x, a) for each retained root a, levels 1..H-1.
    Level i is scored at time index t_{s+i} (fresh model pass at each node, through P0Cache).
    Only radius + typed rule + K_loc prune here: the root score band is never re-applied."""
    n = len(x)
    info = dict(n_nodes=0, n_fallbacks=0, n_empty=0)
    levels = cfg.H - 1
    frontier = []           # (z, prev_op, prev_pos, parent node, slot)
    for a in kept:
        op, pos, _ = decode1(int(a), n)
        frontier.append((apply_edit(x, int(a)), op, pos, None, -1))
    roots: list[LocalNode] = []
    t_i = t
    for depth in range(1, levels + 1):
        t_i = t_i + h_fn(t_i)
        tables = p0.get([f[0] for f in frontier], float(t_i))
        nxt = []
        for (z, op, pos, parent, slot), tab in zip(frontier, tables):
            N = local_neighborhood(tab, op, pos, cfg.r)                         # Stage 2
            n_ops, _, _ = decode(N, tab.n)
            C, fb = typed_candidates(N, tab.logp0[N], n_ops, op, cfg.rule, cfg.K_loc)   # Stage 3
            if C.size:
                q = score_edits(tab.logp0[C], reward_children(z, C, oracle), oracle.query_one(z), cfg.beta)
            else:
                q = np.zeros(0)
            node = LocalNode(z=z, t=float(t_i), cand=C, q=q, children=[None] * len(C), fell_back=fb)
            info["n_nodes"] += 1
            info["n_fallbacks"] += int(fb)
            info["n_empty"] += int(C.size == 0)
            if parent is None:
                roots.append(node)
            else:
                parent.children[slot] = node
            if depth < levels:
                c_ops, c_pos, _ = decode(C, tab.n)
                for j, b in enumerate(C):
                    nxt.append((apply_edit(z, int(b)), int(c_ops[j]), int(c_pos[j]), node, j))
        frontier = nxt
    return roots, info


# =====================================================================================
# Stage 5: root selection
# =====================================================================================
def select_root(q_kept: np.ndarray, v_kept: np.ndarray, lam: float) -> tuple[int, int, np.ndarray]:
    """S_LPDP = q_t + lam * V_{H-1}(f(x_t,a), a) over the retained roots.
    Returns (argmax S, argmax q, S) as positions into the kept array (first index on ties)."""
    S = q_kept + lam * v_kept
    return int(np.argmax(S)), int(np.argmax(q_kept)), S


# =====================================================================================
# One guided step and the sampler
# =====================================================================================
def lpdp_step(x: bytes, t: torch.Tensor, h_fn: Callable, cfg: LPDPConfig, p0: P0Cache,
              oracle: CachedOracle) -> tuple[bytes, dict]:
    """One LPDP-guided step on one sequence at time t ((1,1) float32). Applies exactly one edit."""
    o0, oa0, f0, fa0 = oracle.logical, oracle.actual, p0.logical, p0.actual
    table = p0.get([x], float(t))[0]                                      # Stage 0
    q, r_x = root_scores(table, oracle, cfg.beta)                         # Stage 1
    band, kept, q_star = root_band(q, table.valid, cfg.delta, cfg.K_root)
    info = dict(n_nodes=0, n_fallbacks=0, n_empty=0)
    if cfg.H == 1 or cfg.lam == 0:
        # V_0 = 0 (H = 1), or lam * V vanishes (lam = 0): S_LPDP == q_t, so skip the lookahead.
        v = np.zeros(len(kept))
    else:
        roots, info = expand_local_graph(x, kept, t, h_fn, cfg, p0, oracle)   # Stages 2-3
        v = np.array([backup_value(nd, cfg.H - 1, cfg.gamma, cfg.backup, cfg.tau) for nd in roots])  # Stage 4
    i_s, i_q, S = select_root(q[kept], v, cfg.lam)                        # Stage 5
    a, a_q = int(kept[i_s]), int(kept[i_q])
    x_new = apply_edit(x, a)
    if x_new == x:
        raise AssertionError("an edit in A(x) left the sequence unchanged")
    op, pos, tok = decode1(a, len(x))
    qop, qpos, qtok = decode1(a_q, len(x))
    rec = dict(oracle_logical=oracle.logical - o0, oracle_actual=oracle.actual - oa0,
               fwd_logical=p0.logical - f0, fwd_actual=p0.actual - fa0)
    # R(x_new) below is bookkeeping, not part of the algorithm: keep it out of the counters.
    saved = (oracle.logical, oracle.actual)
    r_after = oracle.query_one(x_new)
    oracle.logical, oracle.actual = saved
    rec.update(
        t=float(t), n=len(x), n_edits=int(table.valid.sum()), band_size=int(band.size), kept_size=int(kept.size),
        q_star=q_star, a_op=OP_NAMES[op], a_pos=pos, a_tok=tok, aq_op=OP_NAMES[qop], aq_pos=qpos, aq_tok=qtok,
        changed=bool(a != a_q), S_star=float(S[i_s]), V_star=float(v[i_s]), logp0_star=float(table.logp0[a]),
        R_before=r_x, R_after=r_after,
        n_local_nodes=info["n_nodes"], n_fallbacks=info["n_fallbacks"], n_empty_C=info["n_empty"],
    )
    return x_new, rec


def states_to_bytes(x: torch.Tensor) -> list[bytes]:
    """(B, Lmax) model states -> amplitude-token bytes per row (drops BOS / PAD)."""
    x = x.detach().cpu()
    return [bytes(row[row < V].to(torch.uint8).tolist()) for row in x]


def bytes_to_states(zs: Sequence[bytes]) -> torch.Tensor:
    L = max(len(z) for z in zs) + 1
    x = torch.full((len(zs), L), PAD_TOKEN, dtype=torch.long)
    x[:, 0] = BOS_TOKEN
    for i, z in enumerate(zs):
        if z:
            x[i, 1:len(z) + 1] = torch.tensor(list(z), dtype=torch.long)
    return x


def count_steps(n_steps: int, h_fn: Callable) -> int:
    """Number of iterations of the notebook's sampler loop `while t.max() <= 1 - 1/n_steps`."""
    default_h = 1.0 / n_steps
    t = torch.zeros(1, 1)
    s = 0
    while t.max().item() <= (1.0 - default_h):
        t = t + h_fn(t)
        s += 1
    return s


def lpdp_sample(
    model: nn.Module,
    x0: torch.Tensor,
    reward: Callable[[np.ndarray], np.ndarray],
    cfg: LPDPConfig,
    unguided_step: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    h_fn: Callable[[torch.Tensor], torch.Tensor],
    n_steps: int = 256,
    device=None,
    return_trajectory: bool = False,
    oracle_cache_entries: Optional[int] = 100_000,
    p0_cache_entries: Optional[int] = 256,
    progress: bool = False,
) -> dict:
    """LPDP-guided counterpart of the notebook's `sample()`.

    x0            (B, Lmax) initial states [BOS, a..., PAD...]
    reward        batched oracle R(uint8 (N, L)) -> (N,), e.g. rewards.TokenReward("amp")
    unguided_step (x, t) -> (x_next, t_next): the repo's unguided step, e.g.
                  lambda x, t: _ctmc_step(x, t, default_h)[:2]
    h_fn          t -> adaptive step size, the one the unguided step uses, e.g.
                  lambda t: get_adaptive_h(1 / n_steps, t, scheduler)

    Guided steps (cfg window) apply exactly one LPDP edit per row and advance t by h_fn(t);
    all other steps call unguided_step. Each row has its own R / p0 caches.
    Returns {"final", "trajectory", "logprob": None, "stats": [per-row, per-guided-step dicts],
             "window": (start, end), "n_total_steps"}.
    """
    model.eval()
    max_len = cfg.max_len if cfg.max_len is not None else int(model.max_seq_len) - 1
    S = count_steps(n_steps, h_fn)
    g0, g1 = cfg.window_range(S)
    default_h = 1.0 / n_steps
    x = x0.detach().cpu().clone()
    B = x.shape[0]
    t = torch.zeros(B, 1)
    oracles = [CachedOracle(reward, oracle_cache_entries) for _ in range(B)]
    p0s = [P0Cache(model, cfg.min_len, max_len, device, p0_cache_entries) for _ in range(B)]
    stats: list[dict] = []
    traj = [x.clone()] if return_trajectory else None
    s = 0
    while t.max().item() <= (1.0 - default_h):
        if g0 <= s < g1:
            bos_missing = (x[:, 0] != BOS_TOKEN).tolist()
            if any(bos_missing):
                warnings.warn(f"step {s}: {sum(bos_missing)} rows lost their BOS token in unguided steps; "
                              "LPDP re-adds it (recorded as stats['bos_readded'])")
            zs = states_to_bytes(x)
            new = []
            for b, z in enumerate(zs):
                z_new, rec = lpdp_step(z, t[b:b + 1], h_fn, cfg, p0s[b], oracles[b])
                rec.update(step=s, row=b, bos_readded=bool(bos_missing[b]))
                stats.append(rec)
                new.append(z_new)
            x = bytes_to_states(new)
            t = t + h_fn(t)
            if s == g1 - 1:      # window over: free the caches
                oracles = [CachedOracle(reward, oracle_cache_entries) for _ in range(B)]
                p0s = [P0Cache(model, cfg.min_len, max_len, device, p0_cache_entries) for _ in range(B)]
            if progress:
                print(f"[lpdp] step {s} guided  mean R {np.mean([r['R_after'] for r in stats[-B:]]):.4f}", flush=True)
        else:
            x, t = unguided_step(x, t)
            x = x.detach().cpu()
        s += 1
        if return_trajectory:
            traj.append(x.clone())
    return dict(final=x, trajectory=traj, logprob=None, stats=stats, window=(g0, g1), n_total_steps=S)


def summarize_stats(stats: Sequence[dict]) -> dict:
    """Averages over all guided steps (and rows): oracle / forward-pass counts without caching
    (logical) and with caching (actual), hit rates, and how often the lookahead changed the pick."""
    if not stats:
        return {}
    a = {k: np.array([r[k] for r in stats], dtype=np.float64) for k in
         ("oracle_logical", "oracle_actual", "fwd_logical", "fwd_actual", "changed", "band_size", "kept_size",
          "n_fallbacks", "n_local_nodes", "n_empty_C", "n_edits")}
    ol, oa, fl, fa = (a[k].sum() for k in ("oracle_logical", "oracle_actual", "fwd_logical", "fwd_actual"))
    return dict(
        guided_steps=len(stats),
        oracle_calls_per_step_uncached=float(a["oracle_logical"].mean()),
        oracle_calls_per_step_actual=float(a["oracle_actual"].mean()),
        oracle_cache_hit_rate=float(1 - oa / ol) if ol else float("nan"),
        fwd_passes_per_step_uncached=float(a["fwd_logical"].mean()),
        fwd_passes_per_step_actual=float(a["fwd_actual"].mean()),
        p0_cache_hit_rate=float(1 - fa / fl) if fl else float("nan"),
        frac_steps_lookahead_changed_choice=float(a["changed"].mean()),
        mean_band_size=float(a["band_size"].mean()),
        mean_kept_size=float(a["kept_size"].mean()),
        mean_edits_per_state=float(a["n_edits"].mean()),
        fallback_rate=float(a["n_fallbacks"].sum() / a["n_local_nodes"].sum()) if a["n_local_nodes"].sum() else float("nan"),
        empty_C_nodes=int(a["n_empty_C"].sum()),
        bos_readded=int(sum(bool(r.get("bos_readded", False)) for r in stats)),
    )
