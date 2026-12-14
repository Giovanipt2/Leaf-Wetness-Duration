#!/usr/bin/env bash
# Export the runtime dependencies locked in uv.lock to requirements.txt (exact pins, no hashes).
#
# uv is the source of truth for dependencies; requirements.txt is a generated mirror kept for
# reproducibility with plain pip (the organisers re-run the code with pip + Python 3.12).
# Run this script after every `uv add` / `uv remove` / `uv lock --upgrade` and commit both files.
# tests/test_requirements_sync.py fails if the two drift apart.
#
# Usage: scripts/export_requirements.sh
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

uv export --frozen --no-dev --no-hashes --no-emit-project --output-file requirements.txt
