#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "Python check"
if ! command -v python3.11 >/dev/null 2>&1; then
    echo "ERROR: python3.11 not installed" >&2
    exit 1
fi
if [[ ! -d .venv311 ]]; then
    python3.11 -m venv .venv311
fi
source .venv311/bin/activate
if ! python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)'; then
    echo "ERROR: .venv311 must use Python 3.11" >&2
    exit 1
fi
pip install --upgrade pip wheel setuptools
pip install -r requirements.txt

PYTHON="$ROOT/.venv311/bin/python"

"$PYTHON" scripts/prepare_data.py
"$PYTHON" scripts/compare_models.py
"$PYTHON" scripts/train_selected_models.py

MODEL_COUNT="$(find models -mindepth 3 -maxdepth 3 -type f -name model.pkl | wc -l | tr -d ' ')"
echo "Bootstrap done: ${MODEL_COUNT} models ready in models/"
