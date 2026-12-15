#!/usr/bin/env bash
# Run a queue of lw commands one after another (e.g. overnight), DEC-057.
#
# Usage: scripts/run_queue.sh <queue file> [log folder]
#   queue file: one command per line (blank lines and lines starting with # are skipped),
#               e.g. "uv run lw tune --experiment giovani_seq_gru_tune".
#   log folder: default logs/queue_<timestamp>/ (git-ignored).
# Each command gets its own log; a failing command is recorded and the queue goes on.
# On macOS the whole queue runs under `caffeinate -i` so the machine does not sleep.
set -uo pipefail

queue_file="${1:?usage: scripts/run_queue.sh <queue file> [log folder]}"
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
log_dir="${2:-${repo_root}/logs/queue_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${log_dir}"
summary="${log_dir}/summary.txt"

if [[ "$(uname)" == "Darwin" && -z "${QUEUE_CAFFEINATED:-}" ]]; then
  QUEUE_CAFFEINATED=1 exec caffeinate -i "$0" "${queue_file}" "${log_dir}"
fi

cd "${repo_root}"
index=0
while IFS= read -r command || [[ -n "${command}" ]]; do
  [[ -z "${command// }" || "${command}" == \#* ]] && continue
  index=$((index + 1))
  log="${log_dir}/$(printf '%02d' "${index}").log"
  echo "$(date '+%F %T') START  [${index}] ${command}" | tee -a "${summary}"
  if bash -c "${command}" >"${log}" 2>&1; then
    status="OK"
  else
    status="FAILED (exit $?)"
  fi
  echo "$(date '+%F %T') ${status} [${index}] ${command}  (log: ${log})" | tee -a "${summary}"
done <"${queue_file}"
echo "$(date '+%F %T') QUEUE FINISHED" | tee -a "${summary}"
