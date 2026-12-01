"""Evaluation pipeline for LPDP on the sine task, shared by main.ipynb (B.4), the tests and the
sbatch CLI.

    python lpdp_eval.py --rewards amp smooth --windows early mid late --N 32 --out eval_out/pilot.csv

The unguided step is the notebook's `_ctmc_step`: inside the notebook it is passed in directly; in
scripts it is AST-extracted from sine_ef.py (the auto-export of main.ipynb), so both run the same code.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Callable, Optional, cast

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import lpdp as L
from rewards import REWARD_VALS, TokenReward, reward_of_states

REPO = Path(__file__).resolve().parent
N_STEPS = 256
GUIDED_STEPS = 16
WINDOWS = {   # 16 of 256 guided steps, as in the paper
    "early": (0, GUIDED_STEPS),
    "mid": (N_STEPS // 2 - GUIDED_STEPS // 2, N_STEPS // 2 + GUIDED_STEPS // 2),
    "late": (N_STEPS - GUIDED_STEPS, N_STEPS),
}


def load_sine_components(device: Optional[torch.device] = None):
    """Model (checkpoint from .env) + the notebook's sampler helpers, extracted from sine_ef.py.
    Returns (model, device, ns) with ns["_ctmc_step"], ns["get_adaptive_h"], ns["scheduler"]."""
    import ef_core
    import env
    from flow import CubicScheduler, KappaScheduler
    from torchtyping import TensorType as T
    from utils.baselines import EPS, AlphaType
    from utils.utils import GAP_TOKEN

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ef_core.load_model(device, env.checkpoint_path())
    scheduler = CubicScheduler(a=1.0, b=1.0)
    ns = dict(torch=torch, F=F, T=T, cast=cast, Optional=Optional, Callable=Callable, model=model, device=device,
              scheduler=scheduler, EPS=EPS, AlphaType=AlphaType, PAD_TOKEN=L.PAD_TOKEN, GAP_TOKEN=GAP_TOKEN,
              KappaScheduler=KappaScheduler)
    ef_core.extract_defs(REPO / "sine_ef.py", ["_ctmc_step", "apply_ins_del_operations", "get_adaptive_h"], ns)
    return model, device, ns


def sine_x0(N: int, seed: int, min_len: int = 64, max_len: int = 128) -> torch.Tensor:
    """Low-frequency sine prior x0 (1-2.5 cycles, noise 0.05), as the indel checkpoint was trained on
    (scripts/train_indels.py). Returns model states (N, Lmax) = [BOS, a..., PAD...]."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(N):
        n = int(rng.integers(min_len, max_len + 1))
        x = np.linspace(0, 4 * np.pi, n)
        B = 2 * np.pi * rng.uniform(1.0, 2.5) / (4 * np.pi)
        y = 0.5 * np.sin(B * (x - rng.uniform(0, 2 * np.pi))) + 0.5 + rng.normal(0, 0.05, n)
        rows.append(bytes(np.round(np.clip(y * L.V, 0, L.V - 1)).astype(np.uint8).tolist()))
    return L.bytes_to_states(rows)


def run_unguided(unguided_step: Callable, x0: torch.Tensor, n_steps: int, seed: int) -> torch.Tensor:
    """Same loop as the notebook's sample() with guidance=None."""
    torch.manual_seed(seed)
    default_h = 1.0 / n_steps
    x, t = x0.clone(), torch.zeros(x0.shape[0], 1)
    while t.max().item() <= 1 - default_h:
        x, t = unguided_step(x, t)
    return x


def all_rewards(x: torch.Tensor) -> dict[str, np.ndarray]:
    out = {name: reward_of_states(name, x).numpy() for name in REWARD_VALS}
    out["length"] = (x < L.V).sum(1).numpy().astype(float)
    return out


def evaluate(model, device, unguided_step, h_fn, rewards: list[str], cfgs: dict[str, L.LPDPConfig], N: int = 32,
             seed: int = 0, n_steps: int = N_STEPS, log: Callable = print):
    """Unguided vs LPDP on the same x0 batch and seed. For each guided reward and config, report
    the mean final reward, paired difference to unguided, and the guided-step instrumentation.
    Returns (summary DataFrame, {(reward, name): lpdp_sample output}, unguided final states)."""
    x0 = sine_x0(N, seed)
    t0 = time.time()
    x_ung = run_unguided(unguided_step, x0, n_steps, seed)
    base = all_rewards(x_ung)
    log(f"unguided: {time.time() - t0:.0f}s  " + "  ".join(f"{k}={v.mean():.4f}" for k, v in base.items()))
    rows = [dict(guided_reward="-", config="unguided", **{f"final_{k}": v.mean() for k, v in base.items()})]
    outs = {}
    for reward in rewards:
        for name, cfg in cfgs.items():
            torch.manual_seed(seed)
            t0 = time.time()
            out = L.lpdp_sample(model, x0, TokenReward(reward), cfg, unguided_step, h_fn, n_steps, device)
            wall = time.time() - t0
            outs[(reward, name)] = out
            fin = all_rewards(out["final"])
            d = fin[reward] - base[reward]
            st = L.summarize_stats(out["stats"])
            row = dict(guided_reward=reward, config=name, window=str(out["window"]),
                       **{f"final_{k}": v.mean() for k, v in fin.items()},
                       delta_vs_unguided=d.mean(), delta_se=d.std(ddof=1) / np.sqrt(N),
                       frac_rows_improved=float((d > 0).mean()), wall_s=wall, **st)
            rows.append(row)
            log(f"{reward:6s} {name:10s} window={out['window']}  {reward}={fin[reward].mean():.4f} "
                f"(unguided {base[reward].mean():.4f}, paired d={d.mean():+.4f} +- {row['delta_se']:.4f})  "
                f"changed={st['frac_steps_lookahead_changed_choice']:.2f}  oracle/step={st['oracle_calls_per_step_uncached']:.0f} "
                f"fwd/step={st['fwd_passes_per_step_uncached']:.1f}  {wall:.0f}s")
    return pd.DataFrame(rows), outs, x_ung


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rewards", nargs="+", default=["amp", "smooth"])
    ap.add_argument("--windows", nargs="+", default=list(WINDOWS))
    ap.add_argument("--N", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="LPDPConfig overrides, e.g. beta=200 rule=mixed")
    ap.add_argument("--out", default="eval_out/eval.csv")
    args = ap.parse_args()
    over = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        over[k] = json.loads(v) if v[0] in "0123456789-[{tfn" else v
    model, device, ns = load_sine_components()
    print(f"device={device}", flush=True)
    default_h = 1.0 / N_STEPS
    h_fn = lambda t: ns["get_adaptive_h"](default_h, t, ns["scheduler"])
    ung = lambda x, t: ns["_ctmc_step"](x, t, default_h)[:2]
    cfgs = {w: L.LPDPConfig(window_frac=None, window_steps=WINDOWS[w], **over) for w in args.windows}
    df, _, _ = evaluate(model, device, ung, h_fn, args.rewards, cfgs, args.N, args.seed,
                        log=lambda s: print(s, flush=True))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(), flush=True)
    print(f"wrote {out}  config overrides={over}  base={dataclasses.asdict(L.LPDPConfig())}")


if __name__ == "__main__":
    main()
