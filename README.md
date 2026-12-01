# lpdp-demo
*notebook by Shiyi Y. Chen - [X](https://x.com/shiyi_y_chen), [Website](https://np1ncomplete.github.io/)*

Unofficial implementation of LPDP (Kim et al., 2026) (Local Perturbation Discrete Programming: Inference-Time Reward Control for Variable-Length DNA Generation with Edit Flows).

### Layout
| file | contents |
| --- | --- |
| `main.ipynb` | Part A (Edit Flows model, training), Part B (rewards, unguided sampler, LPDP walkthrough, evaluation in B.4) |
| `lpdp.py` | LPDP: `LPDPConfig`, one function per stage, `lpdp_step`, `lpdp_sample`, `summarize_stats` |
| `lpdp_eval.py` | evaluation pipeline (used by B.4 and by `scripts/eval_lpdp.sbatch`) |
| `rewards.py` | reward oracles `amp` and `smooth` (copied from `edit-flows-guidance-demo`) |
| `tests/test_lpdp.py` | unit tests and an end-to-end test (`-m slow`) |
| `sine_ef.py` | **auto-generated** export of `main.ipynb` (do not edit) |

### Setup
- Checkpoints are not stored here. Put the directory that contains `results/checkpoint_indels.pt` in a gitignored `.env` file:
  `checkpt = "../edit-flows-guidance-demo"`
- Environment: `../edit-flows-guidance-demo/.venv` (see `requirements.txt`).
- Notebook export: `main.ipynb` is exported to `sine_ef.py` by `scripts/export_notebook.sh`. The script runs
  - from the git pre-commit hook (`git config core.hooksPath .githooks`), and
  - from the Claude Code PostToolUse hook in `.claude/settings.json`.

### Running
```bash
PY=../edit-flows-guidance-demo/.venv/bin/python
$PY -m pytest -m "not slow"                       # unit tests (CPU, ~25 s)
sbatch scripts/eval_lpdp.sbatch --N 32            # window pilot / CLI evaluation, 1 GPU
MODE=notebook sbatch scripts/eval_lpdp.sbatch     # execute main.ipynb in place, 1 GPU
MODE=pytest   sbatch scripts/eval_lpdp.sbatch     # all tests incl. the end-to-end one, 1 GPU
```

### Acknowledgement
Thanks to Stephen Z. Lu, who has released an [educational implementation of the Edit Flows model (Havasi et al., 2025)](https://github.com/TheMatrixMaster/edit-flows-demo), which helped substantially with the implementation of this work. 