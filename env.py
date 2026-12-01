"""Resolve machine-local paths from the repo's (gitignored) `.env` file.

`.env` holds `checkpt = "<dir>"`: the directory whose `results/` folder contains the trained
Edit Flows checkpoints (they are not copied into this repo). Relative paths are resolved
against the repo root, so `"../edit-flows-guidance-demo"` works from any working directory.
An environment variable of the same name overrides the file.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
ENV_FILE = REPO / ".env"
DEFAULT_CKPT_NAME = "checkpoint_indels.pt"   # insertion + deletion model, low-freq sine prior x0


def load_env(path: Path = ENV_FILE) -> dict[str, str]:
    """Parse `key = value` lines (optional quotes, `#` comments). Raises if the file is missing."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; create it with a line like: checkpt = \"../edit-flows-guidance-demo\"")
    out: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{lineno}: expected `key = value`, got {raw!r}")
        k, v = (s.strip() for s in line.split("=", 1))
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out[k] = v
    return out


def checkpoint_dir() -> Path:
    raw = os.environ.get("checkpt") or load_env().get("checkpt")
    if not raw:
        raise KeyError(f"`checkpt` is not set in {ENV_FILE} or the environment")
    p = Path(raw).expanduser()
    return (p if p.is_absolute() else REPO / p).resolve()


def checkpoint_path(name: str = DEFAULT_CKPT_NAME) -> Path:
    p = checkpoint_dir() / "results" / name
    if not p.exists():
        raise FileNotFoundError(f"checkpoint {p} does not exist (check `checkpt` in {ENV_FILE})")
    return p
