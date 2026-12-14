# Decision log

Every project decision that is not already in `PROJECT_DEFINITION.md` is recorded here, newest last.
Entries are never rewritten: a changed decision gets a new entry that references the old one.

Format: `DEC-NNN — title` followed by date, decision, reason and alternatives considered.
EDA decisions keep their tag from PROJECT_DEFINITION §7 in the title (e.g. `DEC-012 (D-folds) — ...`).

---

## DEC-001 — Package `leafwet`, CLI `lw`
- **Date**: 2026-12-14 (step 1.1)
- **Decision**: the research harness lives in `src/leafwet/` and is exposed as the console script
  `lw`. The distribution name stays `leaf-wetness-duration` (`[tool.uv.build-backend] module-name`).
- **Reason**: matches the layout of PROJECT_DEFINITION §4; replaces the `uv init` scaffold
  (`src/leaf_wetness_duration/`, script `leaf-wetness-duration`).
- **Alternatives**: rename the distribution to `leafwet` too (no practical gain).

## DEC-002 — Python pinned to 3.12
- **Date**: 2026-12-14 (step 1.1)
- **Decision**: `requires-python = ">=3.12,<3.13"`, `.python-version = 3.12`.
- **Reason**: the organisers re-run the code kit with Python 3.12; pinning avoids using features or
  wheels that would not exist there.
- **Alternatives**: `>=3.12` (allows 3.13 locally, risk of divergence).

## DEC-003 — uv manages dependencies; `requirements.txt` is a generated mirror
- **Date**: 2026-12-14 (step 1.1)
- **Decision**: dependencies are added with `uv add --bounds exact` (exact pins) and locked in
  `uv.lock`. A root `requirements.txt` with the runtime dependencies is exported by
  `scripts/export_requirements.sh` and committed with every dependency change;
  `tests/test_requirements_sync.py` fails if it drifts from the lock file. Every addition, update
  or removal is announced to the team with its reason. `submission/requirements.txt` (Phase 5) is
  derived from it, restricted to what `submission/` imports.
- **Reason**: uv for development; the kit check installs with plain pip, so an always-up-to-date
  pinned requirements file keeps the project reproducible by the organisers.
- **Alternatives**: hand-written requirements file (drifts); only `uv.lock` (not usable by pip).

## DEC-004 — CLI built on argparse
- **Date**: 2026-12-14 (step 1.1)
- **Decision**: `lw` uses the standard-library `argparse` with one sub-parser per command.
- **Reason**: no extra dependency for a small set of commands.
- **Alternatives**: Typer / Click (nicer help and typing, one more dependency tree).

## DEC-005 — Lint and test configuration
- **Date**: 2026-12-14 (step 1.1)
- **Decision**: ruff with line length 100, target py312, rules `E W F I B UP N SIM D ANN`
  (Google docstring convention, `ANN401` ignored); pytest with `testpaths = ["tests"]` and
  `-ra --strict-markers`.
- **Reason**: enforces the team standards (type hints and Google docstrings everywhere) in code,
  not only in review.
- **Alternatives**: ruff defaults only (`E F`), leaving docstrings and type hints to review.

## DEC-006 — `CLAUDE.md` is personal and git-ignored
- **Date**: 2026-12-14 (step 1.1)
- **Decision**: `CLAUDE.md`, `CLAUDE.local.md` and `.claude/` are git-ignored; each member keeps
  their own assistant settings. The hard rules that apply to everybody live in
  `PROJECT_DEFINITION.md` and `TEAM_GUIDE.md` (step 1.9).
- **Reason**: the file encodes one member's working preferences; teammates use other tools or
  other settings.
- **Alternatives**: commit a shared `CLAUDE.md` (imposes one person's preferences).

## DEC-007 — Only lightweight run artefacts are committed
- **Date**: 2026-12-14 (step 1.1)
- **Decision**: from `runs/<experiment>/<model>/seed_<k>/`, git keeps `config.yaml`, `meta.json`,
  `history.csv` and `eval/` (metrics, including per-station MAE). `oof/`, `checkpoints/`, `*.log`
  and weight files (`*.pt`, `*.ckpt`) are git-ignored. OOF predictions needed for the ensemble
  are regenerated on the team's T4 container.
- **Reason**: lets `lw aggregate` compare every member's runs after merge (per-station metrics are
  enough for the paired bootstrap by station) while never committing predictions or large files.
- **Alternatives**: ignore `runs/` entirely and share a folder on the container; also commit
  `oof/*.parquet` (~1–2 MB each, conflicts with the no-predictions rule).

## DEC-008 — One branch and one pull request per step
- **Date**: 2026-12-14 (step 1.1)
- **Decision**: each step is developed on `step-<id>-<slug>` created from an up-to-date `main`;
  after tests and ruff pass and the step is reviewed, it is committed (files named explicitly),
  pushed and opened as a pull request; a human merges it. The next step starts from the updated
  `main`.
- **Reason**: teammates can pull the common base step by step as soon as it is merged.
- **Alternatives**: stacked branches (faster, but harder merges).

## DEC-009 — Structural cleanup of PROJECT_DEFINITION
- **Date**: 2026-12-14 (step 1.1)
- **Decision**: removed the duplicated feature table and EDA plan (both copies were identical),
  renumbered sections (§5.1–5.4, §6.1–6.5, §7.1) and fixed the cross-reference to the common
  contracts (§5.4). No rule or design content was changed, except the mentions of `CLAUDE.md` and
  `requirements.txt` that follow DEC-003 and DEC-006.
- **Reason**: a single source of truth must not contain copies that can diverge.
- **Alternatives**: leave the document as is.
