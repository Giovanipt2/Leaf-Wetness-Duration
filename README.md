# Leaf Wetness Duration — Hackathon 2026 (IMT Mines Alès / INRAE)

Predict `dh`, the daily leaf wetness duration (hours, 0–24), at unseen INRAE AgroClim stations
from standard weather inputs. Rules, design and phase plan:
[`docs/PROJECT_DEFINITION.md`](docs/PROJECT_DEFINITION.md). Decisions:
[`docs/DECISIONS.md`](docs/DECISIONS.md).

> Never use data from the 14 test stations, nor any 2024/2026 data, for training or tuning
> (PROJECT_DEFINITION §2).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
git clone https://github.com/Giovanipt2/Leaf-Wetness-Duration.git
cd Leaf-Wetness-Duration
uv sync                # creates .venv with the pinned dependencies (incl. dev tools)
uv run lw --help       # command-line interface of the research harness
```

## Development commands

```bash
uv run pytest                                      # tests
uv run ruff check . && uv run ruff format --check . # lint + format check
scripts/export_requirements.sh                     # refresh requirements.txt after any uv add/remove
```

`uv.lock` is the source of truth for dependencies; `requirements.txt` is a generated mirror for
plain-pip reproducibility and must be committed together with `pyproject.toml` and `uv.lock`.

## Repository layout

```
src/leafwet/    research harness (package) and CLI `lw`
  data/ models/ training/ tuning/ registry/ evaluation/ viz/ utils/
tests/          pytest suite (synthetic data only)
scripts/        helper scripts
docs/           project definition, decisions, team guide
data/           raw and external data, caches (git-ignored)
```

The full target layout is in PROJECT_DEFINITION §4.

## Branches

One branch per step or idea (`step-<id>-<slug>`, `exp-<member>-<slug>`), merged through a
reviewed pull request. Never push to `main`; stage files by name (no `git add -A`).
