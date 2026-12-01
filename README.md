# lpdp-demo
*notebook by Shiyi Y. Chen - [X](https://x.com/shiyi_y_chen), [Website](https://np1ncomplete.github.io/)*

Unofficial implementation of LPDP (Kim et al., 2026) (Local Perturbation Discrete Programming: Inference-Time Reward Control for Variable-Length DNA Generation with Edit Flows). There we first train a sinusoidal wave-generative model, and then see how LPDP guides the model at inference time to generate sine waves of higher amplitude/smoothness. 

### Layout
| file | contents |
| --- | --- |
| `main.ipynb` | Part A (Edit Flows model, training), Part B (rewards, unguided sampler, LPDP walkthrough, evaluation in B.4) |
| `lpdp.py` | LPDP: `LPDPConfig`, one function per stage, `lpdp_step`, `lpdp_sample`, `summarize_stats` |
| `lpdp_eval.py` | evaluation pipeline (used by B.4 and by `scripts/eval_lpdp.sbatch`) |
| `rewards.py` | reward oracles `amp` and `smooth` (copied from `edit-flows-guidance-demo`) |
| `sine_ef.py` | **auto-generated** export of `main.ipynb` (do not edit) |

### Setup
- Notebook export: `main.ipynb` is exported to `sine_ef.py` by `scripts/export_notebook.sh`.

### Acknowledgement
Thanks to Stephen Z. Lu, who has released an [educational implementation of the Edit Flows model (Havasi et al., 2025)](https://github.com/TheMatrixMaster/edit-flows-demo), which helped substantially with the implementation of this work. 
