#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python scripts/prepare_data.py
python scripts/compare_models.py
python scripts/train_selected_models.py

MODEL_COUNT="$(find models -mindepth 3 -maxdepth 3 -type f -name model.pkl | wc -l | tr -d ' ')"
echo "Bootstrap done: ${MODEL_COUNT} models ready in models/"
