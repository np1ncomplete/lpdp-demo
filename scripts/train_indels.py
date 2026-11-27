"""Retrain the sine-wave Edit Flows model for insertions + deletions from a low-frequency sine prior.

Same architecture, data, schedule and loss as the training loop in main.py / run_benchmark.py
(helpers are pulled by AST, unmodified: make_batch from main.py, the rest from run_benchmark.py), with
two changes:
  * coupling: GeneratorCoupling, x0 = low-frequency sine (1-2.5 cycles, length 64-128) -> x1 = sine
    with 2.5-4 cycles (length 64-128), as in the repo's GeneratorCoupling setting;
  * alignment: minimum-edit alignment WITHOUT substitutions (only match / insert / delete), so the
    z-space targets contain insertions and deletions only. The substitution head never receives a
    positive target, so the loss (which includes the total rate u_tot) drives substitution rates to ~0.
Also max_seq_len = 512 positions (x_t can reach len(x0) + len(x1) + BOS = 257 > the old 256).

Run:  .venv/bin/python scripts/train_indels.py --steps 20000 [--resume]
      .venv/bin/python scripts/train_indels.py --debug        (few steps, prints alignment stats)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Tuple, cast

import numba
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchtyping import TensorType as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ef_core as E                                                    # noqa: E402
from flow import (Coupling, EmptyCoupling, GeneratorCoupling, KappaScheduler,  # noqa: E402
                  CubicScheduler, sample_p, x2prob)
from utils.utils import PAD_TOKEN, BOS_TOKEN, GAP_TOKEN, rm_gap_tokens  # noqa: E402

V = 128
L = 128


# ----- alignment without substitutions (numba) -----
@numba.njit(cache=True)
def _align_no_sub(a, b, gap):
    m, n = a.shape[0], b.shape[0]
    dp = np.zeros((m + 1, n + 1), dtype=np.int32)
    for i in range(m + 1):
        dp[i, 0] = i
    for j in range(n + 1):
        dp[0, j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i, j] = dp[i - 1, j - 1]
            else:
                dp[i, j] = 1 + min(dp[i - 1, j], dp[i, j - 1])
    za = np.empty(m + n, dtype=np.int64)
    zb = np.empty(m + n, dtype=np.int64)
    k = 0
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1] and dp[i, j] == dp[i - 1, j - 1]:
            za[k] = a[i - 1]; zb[k] = b[j - 1]; i -= 1; j -= 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            za[k] = a[i - 1]; zb[k] = gap; i -= 1          # delete a[i-1]
        else:
            za[k] = gap; zb[k] = b[j - 1]; j -= 1          # insert b[j-1]
        k += 1
    return za[:k][::-1].copy(), zb[:k][::-1].copy()


def align_no_sub_xs_to_zs(x_0: torch.Tensor, x_1: torch.Tensor):
    """Drop-in replacement for opt_align_xs_to_zs (batch of single pairs) with no substitutions."""
    za, zb = [], []
    for b in range(x_0.shape[0]):
        p, q = _align_no_sub(x_0[b].cpu().numpy().astype(np.int64), x_1[b].cpu().numpy().astype(np.int64), GAP_TOKEN)
        za.append(torch.tensor(p)); zb.append(torch.tensor(q))
    return torch.stack(za).to(x_0), torch.stack(zb).to(x_1)


def training_namespace():
    ns = dict(np=np, torch=torch, F=F, T=T, cast=cast, Tuple=Tuple, Coupling=Coupling, EmptyCoupling=EmptyCoupling,
              KappaScheduler=KappaScheduler, sample_p=sample_p, PAD_TOKEN=PAD_TOKEN, BOS_TOKEN=BOS_TOKEN,
              GAP_TOKEN=GAP_TOKEN, opt_align_xs_to_zs=align_no_sub_xs_to_zs, Callable=object)
    from typing import Callable
    ns["Callable"] = Callable
    E.extract_defs(E.RUN_BENCHMARK, ["make_sinusoidal_sequence", "make_x0_with_bounds",
                                     "sample_cond_pt", "make_ut_mask_from_z", "fill_gap_tokens_with_repeats"], ns)
    # NB: run_benchmark.py's make_batch hard-codes an empty x0 (the coupling.sample call is commented out),
    # which is why results/checkpoint.pt is insertion-only. main.py's make_batch is identical except that it
    # actually calls coupling.sample, so take it from there.
    return E.extract_defs(E.REPO / "main.py", ["make_batch"], ns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="results/checkpoint_indels.pt")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    if args.debug:
        args.steps, args.save_every, args.out = 20, 10, "results/feasibility_indels_triv/debug_ckpt.pt"

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ns = training_namespace()
    min_seq_len, max_seq_len = 64, 128
    num_cycles_fn = lambda: np.random.uniform(2.5, 4)                       # target, as in the repo
    x_int_fn = lambda: np.random.uniform(0, 2 * np.pi)
    prior_cycles_fn = lambda: np.random.uniform(1.0, 2.5)                   # low-frequency prior, as in the repo
    generator_fn = lambda x1: ns["make_x0_with_bounds"](batch_size=int(x1.shape[0]), min_length=min_seq_len,
                                                        max_length=max_seq_len, vocab_size=V, pad_token=PAD_TOKEN,
                                                        num_cycles_fn=prior_cycles_fn, x_int_fn=x_int_fn)
    coupling = GeneratorCoupling(generator_fn=generator_fn)
    scheduler = CubicScheduler(a=1.0, b=1.0)

    Model = E._model_namespace()["SimpleEditFlowsTransformer"]
    model = Model(vocab_size=V + 2, hidden_dim=512, num_layers=8, num_heads=32, max_seq_len=4 * L,
                  pad_token_id=V, bos_token_id=V + 1).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".log.jsonl")
    start = 0
    if args.resume and out.exists():
        ck = torch.load(out, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"]); optim.load_state_dict(ck["optimizer_state_dict"])
        start = ck["step"]; print(f"resumed from step {start}")

    def save(step):
        tmp = out.with_suffix(".tmp")
        torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optim.state_dict(),
                    "vocab_size": model.vocab_size, "hidden_dim": model.hidden_dim, "num_layers": model.num_layers,
                    "num_heads": model.num_heads, "max_seq_len": model.max_seq_len,
                    "bos_token_id": model.bos_token_id, "pad_token_id": model.pad_token_id, "step": step,
                    "coupling": "GeneratorCoupling low-freq sine (1-2.5 cyc) -> sine (2.5-4 cyc), len 64-128",
                    "alignment": "min-edit, no substitutions"}, tmp)
        tmp.replace(out)

    model.train()
    t0 = time.time(); acc = {}
    for step in range(start, args.steps):
        x_0, x_1, z_0, z_1, t, _ = ns["make_batch"](batch_size=args.batch_size, min_length=min_seq_len,
                                                     max_length=max_seq_len, vocab_size=V, coupling=coupling,
                                                     seq_align_fn=align_no_sub_xs_to_zs,
                                                     num_cycles_fn=num_cycles_fn, x_int_fn=x_int_fn)
        z_t = ns["sample_cond_pt"](x2prob(z_0, V + 3), x2prob(z_1, V + 3), t, scheduler)
        x_t, x_pad_mask, z_gap_mask, z_pad_mask = rm_gap_tokens(z_t)
        uz_mask = ns["make_ut_mask_from_z"](z_t, z_1, vocab_size=V + 2)
        u_t, ins_probs, sub_probs = model(x_t.to(device), t.to(device), x_pad_mask.to(device))
        lam_ins, lam_sub, lam_del = u_t[:, :, 0], u_t[:, :, 1], u_t[:, :, 2]
        ux_cat = torch.cat([lam_ins.unsqueeze(-1) * ins_probs, lam_sub.unsqueeze(-1) * sub_probs,
                            lam_del.unsqueeze(-1)], dim=-1)
        uz_cat = ns["fill_gap_tokens_with_repeats"](ux_cat, z_gap_mask.to(device), z_pad_mask.to(device))
        u_tot = u_t.sum(dim=(1, 2))
        sched_coeff = (scheduler.derivative(t) / (1 - scheduler(t))).to(device)
        log_uz = torch.clamp(uz_cat.log(), min=-20)
        loss = (u_tot - (log_uz * uz_mask.to(device) * sched_coeff.unsqueeze(-1)).sum(dim=(1, 2))).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        optim.zero_grad(); loss.backward(); optim.step()

        n_sub_targets = int(uz_mask[:, :, V + 2:2 * (V + 2)].sum())
        n_ins_t = int(uz_mask[:, :, :V + 2].sum()); n_del_t = int(uz_mask[:, :, -1].sum())
        for k, v in dict(loss=loss.item(), u_ins=lam_ins.sum(1).mean().item(), u_sub=lam_sub.sum(1).mean().item(),
                         u_del=lam_del.sum(1).mean().item(), ins_targets=n_ins_t, del_targets=n_del_t,
                         sub_targets=n_sub_targets, xt_len=float((~x_pad_mask).sum(1).float().mean())).items():
            acc.setdefault(k, []).append(v)
        if args.debug or (step + 1) % 100 == 0:
            rec = {k: float(np.mean(v)) for k, v in acc.items()}; acc = {}
            rec.update(step=step + 1, elapsed_s=time.time() - t0)
            print(json.dumps(rec), flush=True)
            with open(log_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            save(step + 1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
