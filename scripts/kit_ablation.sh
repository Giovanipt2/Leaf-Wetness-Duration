#!/usr/bin/env bash
# Run the hand-in kit on the full data with each contribution disabled (public-LB ablation,
# DEC-064) and convert each output to a validated Kaggle file in submissions/kit_<name>.csv.
# Usage: scripts/kit_ablation.sh <name> '<params JSON>'   e.g. nophysics '{"physics_features": false}'
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
kit="${root}/data/raw/code_kit"
name="$1"; params="$2"
echo "== $(date +%H:%M) kit ${name} ${params}"
(cd "${kit}" && "${root}/.venv/bin/python" run.py --team "${root}/submission" \
  --train "${root}/data/raw/train" --test "${root}/data/raw/test" --params "${params}" \
  --out "${root}/submissions/kit_${name}_raw.csv") > "${root}/logs/kit_${name}.log" 2>&1
grep -E "^fit" "${root}/logs/kit_${name}.log"
(cd "${root}" && uv run python scripts/kit_to_kaggle.py \
  --input "submissions/kit_${name}_raw.csv" --output "submissions/kit_${name}.csv")
