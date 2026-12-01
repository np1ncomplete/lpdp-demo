#!/usr/bin/env bash
# Export main.ipynb -> sine_ef.py (jupytext percent format). One-way: the notebook is the source.
# sine_ef.py is what ef_core.RUN_BENCHMARK points at (it AST-extracts the model classes from it),
# and what the tests AST-extract the unguided sampler step from.
# Triggered by: the git pre-commit hook (.githooks/pre-commit) and the Claude Code PostToolUse
# hook (.claude/settings.json). Run by hand with: scripts/export_notebook.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JUPYTEXT="$(command -v jupytext || true)"
[ -z "$JUPYTEXT" ] && JUPYTEXT="$REPO/../edit-flows-guidance-demo/.venv/bin/jupytext"
[ -x "$JUPYTEXT" ] || { echo "export_notebook: jupytext not found" >&2; exit 1; }
cd "$REPO"
"$JUPYTEXT" --quiet --to py:percent --output .sine_ef.tmp.py main.ipynb
{ echo "# AUTO-GENERATED from main.ipynb by scripts/export_notebook.sh -- do not edit by hand."
  cat .sine_ef.tmp.py; } > sine_ef.py.new
rm -f .sine_ef.tmp.py
"$(dirname "$JUPYTEXT")/python" -c "import ast,sys; ast.parse(open('sine_ef.py.new').read())" \
  || { echo "export_notebook: exported script is not valid Python" >&2; rm -f sine_ef.py.new; exit 1; }
if ! cmp -s sine_ef.py.new sine_ef.py 2>/dev/null; then mv sine_ef.py.new sine_ef.py; echo "exported main.ipynb -> sine_ef.py"; else rm -f sine_ef.py.new; fi
