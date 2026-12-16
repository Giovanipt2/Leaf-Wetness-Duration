#!/usr/bin/env bash
# Check submission/ exactly as the organisers will: fresh Python 3.12 venv, plain pip,
# the kit's run.py on the kit's sample/ data (DEC-019: this check is separate from the harness).
#
# For every boolean contribution flag of submission/model.py, add one more run with
# --params '{"<flag>": false}' to FLAGS below.
#
# Usage: scripts/check_submission.sh            (needs `lw download-data` done first)
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
kit="${repo_root}/data/raw/code_kit"
team="${repo_root}/submission"
FLAGS=("hourly_sequence_model" "physics_features" "median_map")  # contributions (DEC-064)

work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
python312="$(uv python find 3.12)"

echo "== fresh venv (Python 3.12) + pip install -r submission/requirements.txt"
"${python312}" -m venv "${work}/env"
"${work}/env/bin/pip" install --quiet --disable-pip-version-check -r "${team}/requirements.txt"

run_kit() {
  echo "== run.py $*"
  (cd "${kit}" && "${work}/env/bin/python" run.py --team "${team}" \
    --train "${kit}/sample/train" --test "${kit}/sample/test" --out "${work}/predictions.csv" "$@")
}

run_kit
for flag in "${FLAGS[@]+"${FLAGS[@]}"}"; do
  run_kit --params "{\"${flag}\": false}"
done
echo "== submission OK"
