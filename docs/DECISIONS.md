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

## DEC-010 — Climate type of the training stations and primary metric
- **Date**: 2026-12-14 (team decision before step 1.2; implemented in step 1.5)
- **Decision**: each training station gets its type from the official Joly et al. (2010)
  typology (defined per commune), stored with its source in `configs/stations_climate.yaml`; the
  nearest test station is used only to break ties. The primary metric is the climate-balanced
  MAE: mean of the per-type MAEs over the 7 test types (1, 2, 3, 4, 5, 7, 8). Stations of type 6
  and the 4 overseas stations stay in training and in the folds (never alone in a fold); their
  score is reported separately, for information. Whether to keep them in training is an EDA
  decision. The existence of a type-6 training station is checked in step 1.5.
- **Reason**: mirrors the test (2 stations for each of 7 types, types weighted equally).
- **Alternatives**: nearest test station as the main rule (cannot produce type 6).

## DEC-011 — Climate type is not a model feature (for now)
- **Date**: 2026-12-14
- **Decision**: the climate type is used only for folds and metrics. Station descriptors given
  to the models are lat, lon, altitude and the overseas flag. If the EDA shows a clear gain, the
  type becomes a feature as a declared external source (URL + version in `external_data.md`,
  boolean flag in `Model`).
- **Reason**: the type of the training stations comes from an external map; as a model input it
  would fall under the external-data rules of the code kit.
- **Alternatives**: use it as a feature now (extra compliance work before knowing its value).

## DEC-012 — Lags and windows never cross into forbidden years
- **Date**: 2026-12-14 (implemented in steps 1.3 and features)
- **Decision**: features are computed on a continuous calendar per station (indexed by date, never
  by row position), only from data read through the leakage guard. When the previous day is not
  available the value is NaN (e.g. training 2025-01-01, test 2024-01-01 and 2026-01-01). A
  dedicated test covers it.
- **Reason**: a row shift would make 2025-01-01 look back at 2023-12-31 (or at 2024 data), and
  2026-01-01 at 2024-12-31.
- **Alternatives**: none acceptable under the rules.

## DEC-013 — Data access through Kaggle
- **Date**: 2026-12-14 (implemented in step 1.3)
- **Decision**: competition slug `hackathon-2-ia-2026`. Each member accepts the competition rules
  and creates an API token (`~/.kaggle/kaggle.json`). `lw download-data` copies the files from the
  kagglehub cache to `data/raw/`; the manifest of expected files is generated from the first
  download. The setup is documented in `TEAM_GUIDE.md`.
- **Reason**: one reproducible way to get the same data on every machine.

## DEC-014 — DataBundle as the internal model interface
- **Date**: 2026-12-14 (implemented in steps 1.3 and 1.7)
- **Decision**: `DataBundle(daily, hourly, stations)` is created only by the guarded loader;
  folds filter a bundle by station and year. Harness models implement
  `fit(train_bundle, valid_bundle=None)` and `predict(bundle)`. The kit interface is unchanged:
  `Model.fit(train_dir, external_dir)` builds the bundle internally. Step 1.7 runs a minimal
  version through the kit's `run.py` on `sample/` to validate the contract early.
- **Reason**: daily, hourly and sequence models consume the same object and the same folds.

## DEC-015 — Team members and file prefixes
- **Date**: 2026-12-14
- **Decision**: Giovani (common base and shared code), Abdel, Dhruv, Yanis. Personal files use the
  prefixes `giovani_`, `abdel_`, `dhruv_`, `yanis_`. The hard rules are repeated briefly in
  `TEAM_GUIDE.md`.

## DEC-016 — Run comparability across fold and data versions
- **Date**: 2026-12-14 (implemented in steps 1.6 and 1.7)
- **Decision**: every run's `meta.json` records the hash of `configs/folds.yaml` and of
  `configs/data.yaml`; `lw aggregate` shows both and warns when a table mixes versions.
- **Reason**: folds are regenerated once after the EDA and sensor cleaning changes the evaluated
  days; without these hashes, old and new runs would be compared unfairly.

## DEC-017 — NumPy and PyTorch as runtime dependencies
- **Date**: 2026-12-14 (step 1.2)
- **Decision**: added `numpy==2.5.5` and `torch==2.15.0` (main dependencies).
- **Reason**: seeding and RNG-state snapshots cover NumPy and PyTorch; automatic device
  selection (CUDA/MPS/CPU) needs PyTorch; sequence models (PROJECT_DEFINITION §6.4 E) use it.
  The Linux wheels of this torch build target CUDA 13 (NVIDIA driver ≥ 580 required).
- **Alternatives**: optional extra with lazy imports (more code paths to test).

## DEC-018 — Data download, manifest and loaders
- **Date**: 2026-12-14 (step 1.3)
- **Decision**:
  - `lw download-data` copies the kagglehub cache into `data/raw/`, mirroring the Kaggle layout
    (`train/`, `test/`, `code_kit/`, `sample_submission.csv`). It returns without network access
    when every file of the manifest is present with the right size; otherwise it copies only
    missing or different files. Kaggle files that differ from the manifest stop the command
    unless `--update-manifest` is given.
  - `configs/data_manifest.json` (committed) lists the 213 files with size and SHA-256.
  - The Kaggle token lives in the git-ignored `.env` (`KAGGLE_API_TOKEN`); `.env.example` is the
    committed template.
  - Loaders: `station_id` as string, `date_j` renamed `date` (datetime), `hour_start =
    date + (heure − 1) h` (so `heure` 24 stays on its own day). `load_train_bundle` refuses test
    stations and non-training years, both when requested and when found in the files.
  - `lag_by_date` is the calendar-safe lag primitive (DEC-012).
- **Dependencies added**: `pandas==3.1.1` (same version as the kit's template), `kagglehub==1.0.3`
  (download), `python-dotenv==1.2.4` (reads `.env`).
- **Checked on the real data**: the 14 test stations are exactly the stations of `test/` absent
  from `train/` and those of `sample_submission.csv`; `train/` holds only training years; `test/`
  holds 366 days of 2024 and 341 of 2026 for 53 stations; no duplicate station-day(-hour); all
  files share the same header.

## DEC-019 — Kit check kept separate from the research harness
- **Date**: 2026-12-14
- **Decision**: the kit's `sample/` data and `run.py` are used only to check that `submission/`
  runs (interface, output format); they never feed training, validation, folds or design
  decisions. The harness keeps the guarded `load_train_bundle`; `submission/predict` will use a
  separate, unguarded reader of `test_dir` (built in step 1.7), so the two never interfere.
- **Reason**: avoid confusion and side effects between the smoke check of the hand-in and the
  actual modelling work.

## DEC-020 — Configuration system (simplified)
- **Date**: 2026-12-14 (step 1.4)
- **Decision**: `leafwet.config` loads YAML into three frozen dataclasses: `DataConfig`
  (`configs/data.yaml`), `ModelConfig` (`configs/models/<name>.yaml`: name, params, flags) and
  `ExperimentConfig` (`configs/experiments/<name>.yaml`: name, model, seeds, overrides).
  Unknown keys, missing required keys and wrong basic types raise `ConfigError`; overrides may
  only change keys that already exist; a config's `name` must equal its file name;
  `config_hash` is the first 12 hex characters of the SHA-256 of the canonical JSON (key order
  does not matter). `save_config` writes a run's `config.yaml` atomically.
- **Reason**: team decision to keep 1.4 minimal (YAML + frozen dataclass + hash) while catching
  typos early and giving runs a stable identity.
- **Dependency**: `pyyaml==6.0.4` declared explicitly (it was already installed through
  kagglehub).
- **Not done (on purpose)**: schema per model for `params`, config inheritance, backward
  compatibility of hashes.

## DEC-021 — Climate type of the training stations: raster cell at the station (updates DEC-010)
- **Date**: 2026-12-14 (step 1.5)
- **Decision**: the type of each training station is the Joly et al. (2010) raster cell
  (250 m, EPSG:27572) at its coordinates; a cell on the sea (Marseillan Plage) takes the
  majority type of the 5×5 window. `scripts/derive_station_climate.py` downloads the raster
  (URL and SHA-256 in the script) and generates `configs/stations_climate.yaml`.
  San-Giuliano (Corsica) is outside the typology, like the 4 overseas stations: group `outside`,
  kept in training and folds, scored separately.
- **Reason**: applied to the 14 test stations, the raster reproduces the subject's types for
  13/14 (Montreuil-Bellay sits on the 3/4 border), the commune table only 12/14. The two sources
  differ for 3 training stations, all on borders (Carquefou, Bretenière, Creysse).
- **Facts found**: no training station of type 6; type counts 1:1, 2:2, 3:8, 4:8, 5:3, 7:2, 8:10,
  outside:5. Type 1 (Montagne) has a single training station, so its CV score is noisy.
- **Alternatives**: commune table (DEC-010 wording), nearest test station (cannot give type 6).

## DEC-022 — Common folds
- **Date**: 2026-12-14 (step 1.5)
- **Decision**: 5 folds of whole stations, seed 0 (`configs/data.yaml`). Climate groups are taken
  from largest to smallest, shuffled inside each group with the seed, and dealt to the folds in
  turn, so each group is spread over as many folds as it has stations and fold sizes differ by
  at most one (7–8 stations; one `outside` station per fold). Views: `spatial` (primary, all
  years) and `spatiotemporal` (train without 2023/2025, validate on the fold's stations in
  2023/2025). `lw make-folds` writes `configs/folds.yaml` (with a fingerprint that detects hand
  edits) and refuses to overwrite different folds without `--force`. Models consume the split
  through `iter_folds(frame, folds, view)` or `split_bundle(bundle, folds, fold, view)`.
- **Reason**: everybody uses the same split; whole stations prevent spatial and temporal leakage.

## DEC-023 — Metrics
- **Date**: 2026-12-14 (step 1.5)
- **Decision**: primary metric = climate-balanced MAE: per-station MAE, averaged over the
  stations of each type, then over the 7 test types (1, 2, 3, 4, 5, 7, 8). Also reported: plain
  MAE and bias over all scored rows, `outside_mae` (informational), per station, per climate,
  per month. Rows with missing truth are ignored (as on Kaggle); a missing prediction is an
  error. The OOF frame of a whole CV (all folds) is scored at once.
- **Reason**: the private leaderboard has one station per type with equal weights; averaging
  stations inside a type keeps stations with more years from weighing more.

## DEC-024 — Run registry, early stopping and exact resume (full step 1.6)
- **Date**: 2026-12-14 (step 1.6)
- **Decision**: the full version of step 1.6 is implemented now (not the simplified one first
  considered):
  - `registry.run`: run folder `runs/<experiment>/<model>/seed_<k>/` with `config.yaml`,
    `meta.json` (run hash, model-config hash, data-config hash, folds fingerprint, flags, status,
    timings, resume count, git and machine info) and `history.csv`. `begin_run` decides
    start / skip (completed, same hash) / resume (unfinished, same hash) / conflict (other hash:
    nothing overwritten), with `dry_run`.
  - `training.early_stopping.EarlyStopping` (patience, min_delta, min/max) with a saved state.
  - `training.checkpoint.Checkpointer`: atomic `last.pt` (weights, optimizer, scheduler,
    early-stopping state, history, RNG states) and `best.pt` (best validation weights).
  - `training.loop.train_with_checkpoints`: resumes from `last.pt`, saves `best.pt` then
    `last.pt` each epoch, and **loads the best weights into the model at the end**, so
    prediction always uses the best epoch.
- **Verified by tests**: a training interrupted midway through epoch 4 and resumed in a fresh
  process gives bit-identical weights and history to an uninterrupted one; the model returned
  holds the weights of the best epoch.
- **Reason**: robustness from the start (long GRU trainings on the shared T4 can be interrupted).

## DEC-025 — Early stopping on the validation fold; final selection by CV + public LB
- **Date**: 2026-12-14 (team decision before step 1.7)
- **Decision**:
  1. Early stopping (networks and GBDT) uses the scored validation fold itself; no inner
     validation split.
  2. The final model, trained on all 39 training stations (no validation fold), uses the median
     of the best epochs / iterations found across the 5 folds.
  3. Final selection: the CV ranks the candidates; the public leaderboard confirms or breaks ties.
     The public LB has 7 stations (one per climate type), so differences of about 0.1 h may be
     noise; if a model is clearly better on the public LB but worse on CV, the CV wins.
- **Reason**: simplicity and time (4 days, 5-page report). The optimism caused by choosing the
  epoch on the scored fold is small and affects every model the same way, so comparisons stay
  fair; the public LB adds a check on fully unseen data.
- **Declared limitation**: the CV score of models with early stopping is slightly optimistic.
- **Alternatives**: inner validation stations inside each fold (honest score, harder to explain);
  nested CV (too costly).
- **Supersedes**: the rule "never select on the public leaderboard" (PROJECT_DEFINITION §2/§8 and
  CLAUDE.md updated accordingly).

## DEC-026 — PyTorch and LightGBM never share a process on macOS
- **Date**: 2026-12-14 (step 1.7)
- **Problem**: on macOS, PyTorch bundles its own OpenMP runtime (`libomp`) while LightGBM links
  Homebrew's. Loaded in the same process they abort (OMP error #15) or segfault, even with
  `KMP_DUPLICATE_LIB_OK=TRUE` (tested). Linux (T4 container) is not affected.
- **Decision**:
  - `leafwet.utils.seeding` and `leafwet.utils.env` never import PyTorch; they handle it only if a
    network already loaded it. A GBDT run never loads PyTorch (covered by a test).
  - Models are imported on demand: one model per module, module name = model name
    (`src/leafwet/models/<name>.py`, checked by `@register`). Only the requested model's module is
    imported, so a broken module of one member does not affect the others either.
  - Ensembles combine saved OOF / test predictions, never two loaded model families.
  - Tests that load PyTorch live in `tests/networks/`; on macOS `uv run pytest` runs them in a
    child process (`tests/conftest.py`, `tests/test_networks_isolated.py`).
- **Reason**: the only reliable fix is a single OpenMP runtime per process.

## DEC-027 — Model interface, baselines, CV runner and minimal kit check
- **Date**: 2026-12-14 (step 1.7)
- **Decision**:
  - `BaseModel` (`fit(train, valid=None, work_dir=None)`, `predict(bundle) -> array` aligned with
    `bundle.daily`, `fit_info()`, `save/load`), registered with `@register("<name>")`.
  - Baselines `baseline_median` and `baseline_lightgbm` (raw daily inputs + lat/lon/altitude via
    `leafwet.data.features.daily_features`, native early stopping on the validation fold).
  - `lw train --experiment <name> [--dry-run]`: one experiment = one model + overrides + seeds +
    view. Per fold: seed, split, fit, predict, clip to [0, 24], `oof/fold_<k>.parquet` (a done
    fold is never recomputed, so runs resume fold by fold); then merged OOF, `eval/`, and
    `meta.json` with total fit time and `median_best_*` values (final model, DEC-025).
  - `lw evaluate` recomputes `eval/` from `oof/`; `lw aggregate [--experiment <prefix>]` ranks
    completed runs (mean over seeds) by reading `eval/metrics.json`, shows the folds and data
    hashes and warns when they are mixed (DEC-016). `lw models` lists the models.
  - `submission/model.py`: self-contained minimal hand-in (LightGBM, raw daily inputs,
    701 trees = median best iteration of the CV) with exact pins in `submission/requirements.txt`;
    `scripts/check_submission.sh` runs the kit's `run.py` on `sample/` in a fresh pip venv.
- **First results (spatial CV, seed 0)**: baseline_median 5.88 h, baseline_lightgbm 3.48 h
  climate-balanced MAE; spatio-temporal view 3.23 h.
- **Dependencies added**: `lightgbm==4.7.0` (GBDT baseline; native API, so no scikit-learn),
  `pyarrow==26.0.1` (Parquet OOF files).

## DEC-028 — Network template and command-level tests (step 1.8)
- **Date**: 2026-12-14 (steps 1.8 and 1.9, done together to unblock the team)
- **Decision**:
  - `baseline_mlp` (`src/leafwet/models/baseline_mlp.py`): MLP on the daily features, the
    template for PyTorch models. It learns imputation and scaling in `fit`, trains with
    `train_with_checkpoints` (early stopping on the validation fold, checkpoints in
    `work_dir`, best weights restored), and reports `best_epoch` counted from 1 so the CV
    median is directly the final model's `max_epochs` (DEC-025). Default `device: cpu` for
    reproducibility; `auto` on the T4 container.
  - `tests/test_cli.py` covers `lw models`, `make-folds` (unchanged), `train --dry-run` (the
    committed reference run is recognised: run identity is reproducible), `aggregate` and
    `verify-data`. Together with the tests written at each step, the §9 list is covered:
    leakage guards, folds, metrics, run state, atomic writes, early stopping and exact resume.
  - `docs/TEAM_GUIDE.md`: setup, hard rules, file ownership, "add your model in 4 steps"
    (checked end-to-end with the guide's own example), results, networks.
- **Reference result**: baseline_mlp 3.57 h climate-balanced MAE (spatial CV, seed 0).

## DEC-029 — Cost contract recorded by every run
- **Date**: 2026-12-14 (before the team starts modelling)
- **Context**: the teaching staff ask for a cost analysis (parameters, FLOPs, training and
  inference time) and cost-benefit plots. Fitted fold models are not kept, so inference cost can
  only be measured during training: the contract must exist before any team run.
- **Decision**:
  - The runner measures, per fold: `fit_time_s`, `predict_time_s`, `predict_ms_per_1k_rows`,
    `model_size_bytes` (pickle size). Models report `n_parameters` and `flops_per_sample` through
    the optional `BaseModel.cost_info()` (unknown when not implemented). Everything goes to
    `history.csv`; `meta.json` gets `"cost"` (times summed over folds, other fields median) next
    to the machine info.
  - Definitions: networks count trainable weights and forward-pass FLOPs with PyTorch's
    `FlopCounterMode` (`leafwet.training.torch_cost`); LightGBM counts tree nodes and, as an upper
    bound of operations, the deepest path of each tree plus one addition per tree; the median
    model has 1 parameter and 0 FLOPs.
  - `lw aggregate` shows the cost columns and a `machine` column, and warns when times come from
    several machines; `leafwet.evaluation.cost.pareto_front` marks the configurations no other one
    beats on error and cost. The plots themselves are produced in Phase 6 from the saved runs.
  - Finalists are re-run on the T4 container so their times are comparable.
- **Reference runs** were re-generated with the cost fields (same metrics).

## DEC-030 — EDA scope, and a planning session before any model
- **Date**: 2026-12-14
- **Decision**:
  - EDA uses training data only, through the guarded loader. From the test folder only the
    station list and the row counts per year are read; no variable is looked at.
  - Before Phase 3 (models), the team holds a **model-planning session** based on the EDA
    decisions: architectures, inputs and outputs, feature handling per model family, and a simple
    hyperparameter search for every model. LightGBM and the L1 objective are baselines only until
    then; nothing about the final models is fixed yet.
- **Reason**: design decisions must rest on the EDA evidence, not on the initial guesses of §6.

## DEC-031 — EDA implementation
- **Date**: 2026-12-14 (Phase 2)
- **Decision**:
  - `notebooks/01_eda.ipynb` follows the 16 steps of §7 in five parts (A structure, B target,
    C space, D time, E features); each step ends with an empty findings → decision block. It is
    committed without outputs and is the source from now on.
  - Computations live in tested modules: `leafwet.eda` (one section per part) and
    `leafwet.data.engineered` (candidate physics features of §6.2: dew point (Magnus), dew-point
    depression, VPD (Tetens), humid hours night/day, longest humid run, rain hours, hours since
    rain, calm night hours, dew-favourable hours, radiative cooling `tn − i1n`, day of year,
    astronomical day length, previous-day lags and smoothed previous days). Conventions: night =
    hour with `rg` = 0 (clock fallback 21:00–06:00); hourly wind `vt` taken in km/h; look-backs
    restart after gaps (DEC-012).
  - Figures follow `leafwet.viz.style` (validated categorical palette in fixed order per climate
    type, one-hue sequential and blue↔red diverging maps, recessive chrome) and are saved as PDF
    in `report/figures/eda/` (generated, never edited).
- **Dependencies added**: `matplotlib==3.11.2` (figures), `scikit-learn==1.10.0` (Lasso screen,
  mutual information), `statsmodels==0.15.0` (STL, ACF/PACF); dev: `ipykernel==7.4.0`,
  `nbclient==0.11.0`, `nbformat==5.11.1` (run the notebook: `uv run jupyter execute --inplace
  notebooks/01_eda.ipynb`). scikit-learn and LightGBM were checked to coexist in one process.

## DEC-032 (D-loader) — Data dictionary; the loader stays raw
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: the Kaggle variable table, completed by the EDA checks, is the reference:
  `docs/DATA_DICTIONARY.md` (units, clock, windows, anomalies). Mainland and Corsica are in UTC,
  overseas stations in local time. The loader returns raw values; cleaning and encoding live in
  separate layers. Leakage guards unchanged.
- **Reason**: units and windows verified on the data (EDA_FINDINGS, step 1); one place to look.
- **Alternatives**: clean inside the loader (mixes reading and modelling choices).

## DEC-033 (D-coverage) — Missing values and fallback
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: missing `dh` excluded from training and evaluation (hourly models mask missing
  hours); GBDT keeps NaN, networks use median imputation + indicator learned in `fit` (sequences
  add a mask); hourly-derived features are NaN when a day has < 20 valid hours of each variable
  used; lags never cross gaps (2024 is a gap); `predict` never returns NaN (fallback: training
  median of `dh` per month × climate type); no variable dropped.
- **Reason**: inputs < 1 % missing, gaps short (median 1 day); NaN-safe predictions are required.
- **Alternatives**: drop sparse variables (none is sparse); interpolate gaps (invents data).

## DEC-034 (D-clean-inputs) — Input cleaning rules
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: clip daily `dh`/`u4`/`u8`/`u9` to [0, 24] and hourly `h`/`u8`/`u9` to [0, 1]
  (hourly `u8 + u9` ≤ 1); set to NaN: hourly `h` > 1, hourly `rr` > 100, hourly `rg` > 400, daily
  `par` > 2500, `etpp` > 15, hourly `vt` > 200, daily `v` > 15 m/s, daily `rg` > 3600; a
  station-day with impossible values in several variables is removed; no jump rule. Same rules in
  `fit` and `predict`, limits in `configs/data.yaml`.
- **Reason**: the out-of-range values are isolated logger errors (e.g. repeated 218.4 mm at
  97015001); hourly data are not filtered by INRAE.
- **Alternatives**: spike/jump filters (no evidence they are needed).

## DEC-035 (D-loss) — Losses and sample weights as hyperparameters
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: L1 by default, output clipped to [0, 24] (networks may use 24·sigmoid); the loss
  and the sample weights are hyperparameters. Daily candidates: L1, Huber δ = 1 and 3, L2. Hourly
  models use a per-hour loss followed by a **daily L1 step** (networks: L1 on the daily sum + a
  per-hour auxiliary; hourly GBDT: per-hour mean → OOF daily sum → feature of a daily L1 model);
  per-hour L1 only as a variant. Weights: none / metric weights / intermediate. Two-part and
  quantile models optional.
- **Reason**: the metric is MAE (median); a per-hour mean loss sums to the mean, too high on
  uncertain days; per-hour L1 biases low when hours are independent.
- **Alternatives**: fix one loss now (no evidence to choose).

## DEC-036 (D-hourly-target) — Hourly models are valid
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: hourly models predict `h` (clipped to [0, 1], `h` > 1 → NaN, missing hours
  masked); prediction = sum of the 24 hours, scored with the same daily metric and folds; they
  train only on days with a valid, unflagged `dh`. Daily models compute hourly-derived features on
  the civil day; the civil-day rain comes from the hourly `rr`, the 06–06 `rr` is kept.
- **Reason**: Σh matches `dh` on the civil day (|Σh − dh| > 2 h on 0.5 % of days).
- **Alternatives**: daily models only (loses timing).

## DEC-037 (D-clean-sensor) — Sensor-failure days removed from training and CV evaluation
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: removed: zero runs ≥ 30 days, non-zero constant runs ≥ 7 days, days with an hourly
  `h` out of range, complete days with |Σh − dh| > 2 h, and `dh` = 0 with ≥ 5 mm of civil-day
  hourly rain. `wet_dry_day` not used. Main CV on clean days, all days also reported. Flags exist
  for training and evaluation only; rules in `configs/data.yaml`, tested module. The EDA flags
  (`leafwet.eda.sensor_flags`, `USED_FLAGS`) follow these rules.
- **Reason**: Kaggle excludes obvious sensor failures; flagged days (3.7 %) carry 9.4 % of the
  error.
- **Alternatives**: 14- or 20-day zero runs (more ambiguous days); 06–06 rain rule (window
  artefact).

## DEC-038 (D-folds, D-overseas) — Types and folds kept, outside stations stay
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: climate types (DEC-021) and folds (`d9b3bb0a57e4`) unchanged; outside-typology
  stations (overseas, Corsica) stay in training and are reported separately; type-1 noise (one
  station) documented.
- **Reason**: coherent types; removing outside stations changes nothing measurable (2.848 →
  2.851 h on the main subset).
- **Alternatives**: drop outside stations; regenerate folds.

## DEC-039 (D-station-bias) — Site descriptors yes, station identity never
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: latitude, longitude, altitude are features by default (ablation without them);
  never `station_id` nor the climate type. Phase-3 candidates: distance to the sea; neighbour
  inputs (low priority). No neighbour-bias interpolation.
- **Reason**: station bias is weakly spatial (ρ 0.21 nearest neighbour, 0.31 IDW): mostly
  irreducible. Many choices are uncertain, so they are tested broadly on CV (DEC-025).
- **Alternatives**: target encoding of stations (impossible for unseen stations).

## DEC-040 (D-years) — Post-2018 regime correction; main ranking metric
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: the 2018 regime shift is corrected; data option tested per model: (a) `post_2018`
  indicator (1 from 2018-07-01 and in the test years), (b) drop data before 2018-07-01, (c) drop
  2018, indicator from 2019. Binary regime only. **Main ranking metric: spatial CV on clean days of
  years ≥ 2019**; all years and spatio-temporal also reported.
- **Reason**: the `dh`–weather relation shifted by ~+2 h in 37 of 38 stations during 2018;
  without correction the bias is −0.75 h on the main subset; variants within noise (2.753 / 2.779
  / 2.764 h). Hypothesis: the test stations changed too.
- **Alternatives**: trend feature (would extrapolate to 2026).

## DEC-041 (D-calendar) — Calendar features
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: day-of-year sine/cosine (period 365.25) + astronomical day length; no month,
  weekday or year; interactions learnt by the models; "without calendar" ablation.
- **Reason**: most seasonality comes through the weather inputs; a year feature would extrapolate.
- **Alternatives**: month category (redundant).

## DEC-042 (D-day-boundary) — Aligned-night features
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: candidate features over the previous night (sunset D−1 → sunrise D + ~4 h) and the
  next night (sunset D → 24 h) from hourly `t`, `u`, `rr`, `vt`, `rg`: humid hours, dew-point
  depression, rain, calm hours, cooling. Astronomical windows by default (solar noon ≈ 12 −
  lon/15 UTC ± day length / 2), fixed 18 h → 12 h / 18 h → 24 h as a variant; NaN at edges.
- **Reason**: 39 % of wet spells cross midnight; a civil-day model misses the evening before.
- **Alternatives**: sequence models only (kept too, DEC-044).

## DEC-043 (D-window, D-features, D-redundancy) — Lags, physics features, redundancy
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: lags D−1, D−2 of `u9`, `um`, `rr` and civil-day rain hours (depth 1/2/3, default
  2) and EWM (α 0.3/0.5/0.7, default 0.5); nothing beyond 3 days. All engineered physics features
  kept; nothing removed for redundancy by default (reduced set = CV option, |ρ| 0.95 a
  convention); new candidates `tx − tn`, `ux − un`, clearness index; time-of-day columns and `gvx`
  cyclic for networks, `irrx` = 0 → no-rain indicator. No target autoregression.
- **Reason**: input memory 2–3 days after removing the cycles; physics features −0.23 h.
- **Alternatives**: one feature per cluster (loses the information inside clusters).

## DEC-044 (D-hourly-features, D-feature-set, D-sequence, D-normalisation) — Feature set, sequences, scaling
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: generic hourly aggregates dropped; default daily set = daily inputs + site
  descriptors + physics features + lags/smoothing + regime option, after cleaning; candidates and
  ablations listed in EDA_FINDINGS. No long multi-day sequence; hourly / short-sequence models
  (72–96 h) are justified experiments (GRU then small Transformer). Normalisation: none for GBDT;
  global standardisation learned in `fit` for networks, `log1p` on rain, sine/cosine for cyclic
  inputs; no per-station normalisation.
- **Reason**: aggregates −0.014 h; the remaining error is a level error (station-year), not
  short-term dynamics.
- **Alternatives**: per-station normalisation (unseen stations, test years forbidden).

## DEC-045 — EDA notebook completed with the complementary checks
- **Date**: 2026-12-15 (step 2.1)
- **Decision**: every number of `docs/EDA_FINDINGS.md` is printed by `notebooks/01_eda.ipynb`;
  the checks first run from scratch scripts (gaps without test years, hourly completeness,
  out-of-range rows, windows of the daily variables, clock, time-of-day codes, zero runs, civil-day
  rain, variance shares, spatial bias, regime residuals, deseasonalised lags, main-subset scores,
  ablations, regime variants) are new tested functions of `leafwet.eda`. The decision blocks of
  the notebook were removed (decisions live only in EDA_FINDINGS); this replaces the
  "findings → decision block" of DEC-031. The executed notebook is committed **with its
  outputs** (2.2 MB), replacing "committed without outputs" of DEC-031: it is not expected to be
  re-run, so its outputs stay readable on GitHub without a large recurring diff.
- **Reason**: reproducibility; no duplicated decision text; results readable without running.

## DEC-046 — Model-planning session: greedy tuning order
- **Date**: 2026-12-15 (Phase 3 planning)
- **Decision**: each model family is tuned greedily, one axis at a time from the current default,
  the winner of each stage becoming the new default:
  0. coarse hyperparameter tuning of the default configuration (anchor, short Optuna budget);
  1. regime variant (a / b / c, DEC-040);
  2. loss (DEC-035 candidates);
  3. sample weights;
  4. features, one block at a time, kept if they help: aligned-night windows (astronomical vs
     fixed) → lag depth and EWM α → `tx − tn`, `ux − un`, clearness index → redundancy-reduced set;
  5. fine hyperparameter tuning (larger Optuna budget);
  6. re-check of the runner-up of stages 1–3 under the final configuration.
  A difference below ~0.03 h keeps the simpler / default option; close calls use 3 seeds and a
  station-paired comparison. Report ablations (raw only, without calendar, without site
  descriptors) are measurements on the final configuration, not decision stages.
- **Reason**: decide first what defines the data and is most invariant to the other choices
  (regime, then loss and weights), run the most numerous stage (features) under stable settings,
  and tune the hyperparameters, which interact with everything, last; stage 0 avoids comparing
  variants with a badly tuned model.
- **Alternatives**: full factorial (too costly); one joint Optuna search over every choice
  (confounds effects, no ablations to report).

## DEC-047 — GBDT libraries: LightGBM and CatBoost
- **Date**: 2026-12-15 (Phase 3 planning)
- **Decision**: family B uses LightGBM and CatBoost; the hourly GBDT (family C, ~3.3 M rows) uses
  LightGBM only. CatBoost is added as a pinned dependency once its coexistence with PyTorch on
  macOS (DEC-026) is checked.
- **Reason**: CatBoost's symmetric trees and ordered boosting err differently from LightGBM
  (ensemble diversity) and are robust with default settings on medium-sized data; MAE, Huber and
  NaN supported natively.
- **Alternatives**: XGBoost (trees close to LightGBM's, less diversity).

## DEC-048 — Hyperparameter search with Optuna
- **Date**: 2026-12-15 (Phase 3 planning)
- **Decision**: continuous hyperparameters (stages 0 and 5 of DEC-046) are searched with Optuna
  (seeded TPE sampler). Objective: the main metric (clean days ≥ 2019, DEC-040) over the 5
  spatial folds, reported after each fold so poor trials are pruned early. Search spaces live in
  the model YAML; the study is stored in SQLite inside the experiment folder (resumable, not
  committed); only the best trial becomes a registered run (OOF + cost). Structural choices
  (regime, loss, weights, features) stay explicit greedy comparisons.
- **Reason**: smarter than a hand-made grid; pruning saves time; tuning and selecting on the same
  CV is slightly optimistic but equally so for every model (the spatio-temporal view is a second
  check).
- **Alternatives**: grid or random search by hand.

## DEC-049 — Physical simulation: simple leaf-water bucket
- **Date**: 2026-12-15 (Phase 3 planning)
- **Decision**: family D is an hourly "bucket" of water on the leaf: rain fills it (interception),
  condensation adds water when the dew-point depression and the wind are below thresholds,
  evaporation driven by VPD, radiation and wind empties it; the leaf is wet while the bucket holds
  water. Its few parameters (thresholds, capacity, drying rate) are fitted in `fit` on training
  data only. Output (simulated wet hours per civil day and per aligned-night window) is a feature
  of the daily models; the residual target `dh − dh_sim` is a variant. Built after families B and
  C; a fuller energy-balance version only if time allows and the CV shows a gain.
- **Reason**: physics does not depend on the station (unseen-station generalisation) and models
  the water memory across midnight that the static humid-hour counts miss; clear original
  contribution with an ablation. Expected gain as a feature is a hypothesis.
- **Alternatives**: plain relative-humidity rule (already in the features as `rh90_hours`); full
  Penman–Monteith balance (needs night longwave radiation, not observed).

## DEC-050 — No external data for now; no overseas indicator
- **Date**: 2026-12-15 (Phase 3 planning)
- **Decision**: our track uses no external data for now (distance to the sea and ERA5-Land are
  left to teammates who want to test them). The "overseas" indicator of PROJECT_DEFINITION §6.2 is
  not added.
- **Reason**: the feature, regime and loss search already costs many runs; latitude already
  separates the overseas stations and the indicator would be 0 for every test station.

## DEC-051 — Device policy for the first experiments
- **Date**: 2026-12-15 (Phase 3 planning)
- **Decision**: decision experiments run on Giovani's laptop (MPS for networks, CPU for GBDTs and
  Optuna); the T4 is left to teammates and to the re-run of finalists. Device handling stays
  automatic (`resolve_device("auto")`) and is hardened: float32 tensors, MPS CPU fallback, device
  recorded in `meta.json`. Greedy comparisons only compare runs made on the same device; cost
  figures come from the T4 re-runs (DEC-029).
- **Reason**: one T4 per group; MPS and CUDA results are not bit-identical.

## DEC-052 — Common data and evaluation contract, applied by the runner
- **Date**: 2026-12-15 (step 3.0)
- **Decision**:
  - `lw train` prepares the data once per run for every model (`leafwet.data.prepare`): sensor
    flags on the raw bundle (`leafwet.data.sensor`, DEC-037), input cleaning
    (`leafwet.data.cleaning`, DEC-034; limits and thresholds in `configs/data.yaml`), and the
    model's regime option. A station-day with impossible values in ≥ 2 variables is corrupted:
    its inputs become NaN and it is flagged.
  - Each model config has a `data` section (`DataOptions`): `regime` = `drop_pre` (default,
    variant b: no feature needed, so it serves the teammates' models unchanged) / `indicator` (a)
    / `drop_2018` (c) / `none` (ablation); `drop_flagged` (default true; false only for the
    ablation).
  - Targets are **masked, never deleted**: training targets hidden on flagged and
    regime-excluded days (hourly `h` also hidden wherever `dh` is unknown); the validation
    bundle given to `fit` keeps targets only on the main subset (clean days ≥ 2019), so early
    stopping optimises the ranking metric; `predict` receives no target; the OOF keeps the
    unmasked truth and a `flagged` column.
  - Ranking metric `cb_mae_main` (climate-balanced MAE on clean days ≥ 2019) in `eval/metrics.json`
    and `lw aggregate`, with `cb_mae_clean` and the all-days metric next to it; older runs without
    `flagged` are ranked last with a warning.
  - `leafwet.models.fallback.MonthClimateMedian` (median `dh` per month × climate type, learned in
    `fit`) fills missing predictions; test-station types come from the subject
    (`TEST_STATION_GROUPS`). The EDA flags now call the production module (identical numbers).
  - The reference runs are regenerated under the contract.
- **Reason**: every model, including the teammates' original-feature track, is trained and
  ranked on the same data and metric, so the two tracks are comparable; masking keeps the lags,
  night windows and hourly sequences of neighbouring days intact.
- **Alternatives**: delete flagged rows (breaks lags and sequences); per-model cleaning (no
  guarantee the tracks match); early stopping on all validation days (optimises another number
  than the ranking metric).

## DEC-053 — Automated tests run on synthetic data
- **Date**: 2026-12-15 (step 3.1; practice in place since step 1.3, recorded now)
- **Decision**: the pytest suite builds its own small fake datasets (`tests/synthetic.py` and
  hand-made frames in each test) and never reads `data/`. Synthetic data must respect the
  physical relations the code relies on (e.g. `dh` = Σh of the civil day, fixed in step 3.0);
  tests that check a flag or a rule break that relation on purpose. Integration on the real data
  is checked by running the commands themselves (`lw train` of the reference runs, the EDA
  notebook) before a commit.
- **Reason**: `data/` is never committed, so tests must run on a fresh clone; the suite stays
  fast (~5 s); a hand-made case has a known correct answer; leakage tests need fake "test
  stations" and 2024/2026 rows, which the real test data must never provide.
- **Alternatives**: slow tests on the real data, skipped when `data/` is absent (more
  integration coverage, slower suite; kept as an option if a real-data bug slips through).

## DEC-054 — Modelling tools of our track (step 3.1)
- **Date**: 2026-12-15 (step 3.1)
- **Decision**:
  - **Features** (`leafwet.data.build`): `params.features` of a model (`FeatureOptions`) switches
    the blocks of D-feature-set — `physics`, `calendar`, `site`, `lag_days` (0–3, default 2, lags
    of `u9`, `um`, `rr`, `rain_hours`), `smoothing` + `ewm_alpha`, `night_windows`
    (`none` / `astronomical` / `fixed`, default `none`), `extra_physics` (`tx − tn`, `ux − un`,
    clearness index; default off). Hourly-derived features need ≥ 20 valid hours of each input
    they use (D-coverage); `hourly_to_daily` without that argument keeps the EDA behaviour.
    Overseas stations (clock in local time) use a 12 h solar noon in the astronomical windows.
  - **No feature cache**: measured on the real data, the whole table takes 0.5–1.5 s (≈ 10 % of a
    fold's LightGBM training); a disk cache would add a stale-data risk for little gain, and
    keeping every fold in memory during a study would cost ~1.5 GB. Features are recomputed.
  - **Loss and weights** (`leafwet.training.objectives`): `loss` l1 / huber (`huber_delta`) / l2
    mapped to LightGBM and CatBoost; `weights` none / station / sqrt_station / metric and
    `outside_weight`, computed in `fit` on the training rows with a target, mean 1.
  - **Family-B models**: `giovani_gbdt_lgbm` and `giovani_gbdt_catboost`, configs listing every
    option (greedy overrides), `*_default` experiments as the greedy starting point. The
    redundancy-reduced feature set is implemented when stage 4 reaches it.
  - **`lw tune`** (`leafwet.tuning.search`): experiment `search` (dotted `params.*` paths; `data.*`
    refused) and `tune` (`trials`, `timeout_minutes`, `prune`, `seed`); in-memory CV with the
    contract of `lw train`, metric reported after each fold (median pruner), TPE sampler; study
    in `runs/<exp>/tuning/study.db` (git-ignored, resumable), `trials.csv` and `best.yaml`
    committed; the best configuration is then trained as a normal run.
  - **Devices**: importing `leafwet` sets `PYTORCH_ENABLE_MPS_FALLBACK=1`;
    `utils.device.as_float32_tensor`; `meta.json` records MPS availability and `lw aggregate`
    labels machines `cuda device / mps / cpu`.
  - **Dependencies**: `optuna==5.1.0`, `catboost==1.2.10` (reasons in DEC-047/048). CatBoost was
    checked to coexist with PyTorch and LightGBM in one process on macOS (both import orders).
- **Reason**: everything the greedy stages vary is a config value, so each stage is a set of
  experiment files run by the same commands, on the same contract as the teammates' models.

## DEC-055 — Review fixes before the greedy stages (step 3.1.1)
- **Date**: 2026-12-15 (step 3.1.1)
- **Decision**:
  - **Early stopping always on the climate-balanced MAE**: LightGBM `metric: l1`, CatBoost
    `eval_metric: MAE`, whatever the training loss (both libraries otherwise stop on the loss
    itself — Huber or RMSE — which would bias the loss comparison of greedy stage 2); validation
    rows weighted by `objectives.validation_weights` (1 / (stations of the type × days of the
    station), outside stations 0), so the weighted validation MAE equals the ranking metric on the
    validation days. Real data: LightGBM 2.758 → 2.751 h, CatBoost 2.783 → 2.758 h.
  - **LightGBM threads**: default `num_threads` = performance cores on macOS, CPUs of the process
    elsewhere (`leafwet.utils.threads`); overridable in the YAML. Using all 18 logical cores
    (6 performance) was 2.3× slower with identical predictions; CatBoost is not affected.
  - **`lw compare --a EXP[:seed] --b EXP[:seed]`** (`leafwet.evaluation.compare`, PROJECT_DEFINITION
    §8): difference of the ranking metric on the common main-subset days, 90 % interval from a
    station bootstrap stratified by climate type, share of replicates where B is better. Needs
    the local OOF files. First use: reference LightGBM vs MLP, +0.126 h, interval
    [+0.056, +0.192] — station sampling alone gives ~±0.07 h, more than the 0.03 h assumed in
    DEC-046; the noise floor is measured at the start of step 3.2 (3 seeds of the default).
  - **Greedy decision rule (replaces the 0.03 h threshold of DEC-046)**: a change is adopted only
    if the whole 90 % interval of `lw compare` (default A vs candidate B) is below 0; otherwise
    the default (or the simpler option) is kept.
  - **Phase 5 checklist** (PROJECT_DEFINITION §9): the final model trains the CV median best
    iteration (`median_best_iteration` of the chosen run's `meta.json`), not `num_boost_round`;
    `submission/` calls `prepare_inputs` in `fit` and `predict` and ships the station-climate
    file read by the weights and the fallback.
  - Spatio-temporal view: `cb_mae_main` = `cb_mae_clean` by construction (validation years 2023
    and 2025 are all ≥ 2019); documented in the team guide.
- **Reason**: an impartial review of steps 3.0–3.1 before spending compute on the greedy stages.

## DEC-056 — Seed-averaged comparisons, CatBoost anchor, prediction and submission tools
- **Date**: 2026-12-15 (step 3.2)
- **Decision**:
  - **Comparison protocol** (replaces single-seed comparisons): every greedy candidate runs 3
    seeds; `lw compare --a EXP --b EXP` compares the **mean of the seeds' OOF predictions**
    (`experiment:seed` still compares one seed). The rule of DEC-055 (whole 90 % interval below
    0) applies to these means.
  - **CatBoost anchor**: `early_stopping_rounds` 300 and `iterations` 6000 (cap only). With
    patience 100 one seed stopped at 181 trees on one fold and the seed spread was 0.043 h, an
    interval [+0.026, +0.061] for two seeds of the same configuration; patience 300 gives
    0.010 h and better scores for every seed, but hit the 3,000 cap on several folds.
  - **Shortened greedy plan for the first day of submissions** (team lead, 2026-12-15): stage 0
    and stages 1–3 for both GBDT libraries; stage 4 only the aligned-night windows and the extra
    physics; the other stage-4 options, the fine tuning and the re-check go to the overnight
    queue. Remaining time goes to the other model families (sequence models first: a teammate's
    LSTM reaches ~2.5 h on the harness).
  - **`lw predict --experiment X`** (`leafwet.inference`): for every completed seed run, reload
    its exact `config.yaml`, set the training length to the run's CV median
    (`median_best_iteration` → `num_boost_round` / `iterations`; `median_best_epoch` →
    `max_epochs`), train on all training stations under the common contract without validation,
    predict the 14 test stations read from `test/` (inputs only, prediction only) prepared with
    `prepare_inputs`, average the seeds, clip, write `submissions/<experiment>.csv` in the
    sample's order and validate it (columns, ids and order, 9,898 rows, range, no missing).
  - **`lw submit --file F --message M --confirm`**: validates again, submits with the official
    `kaggle` CLI (dev dependency `kaggle==2.2.5`; `kagglehub` cannot submit) using the token of
    `.env`, and appends the submission to `submissions/log.csv` (committed). Without `--confirm`
    it only validates. Each submission needs the team lead's explicit approval (3 per day).
- **Reason**: the station bootstrap does not cover training randomness; a real public-LB
  measurement is needed before choosing between families, and each daily submission must not be
  wasted.

## DEC-057 — Family E (hourly sequence models) and the first overnight queue
- **Date**: 2026-12-15 (step 3.3)
- **Decision**:
  - **Priority** (team lead): the sequence models get the night; family B's remaining stages,
    family C (hourly GBDT, expected close to B) and family D (bucket, little expected for a
    model that already sees the hourly series) wait. CatBoost keeps its anchor (tuned gain
    0.005 h, within noise).
  - **Data** (`leafwet.data.sequences`, NumPy only): one sample per station-day D; window =
    `window_hours` (48–96) before D + the 24 hours of D on a padded per-station hourly grid
    (gaps → NaN + mask, windows never read another station, batches gathered by index); value
    channels `t`, `u`, `log1p(rr)`, `rg`, wind, `i5`, `u8`, `u9`, dew-point depression, VPD;
    time channels hour sine/cosine and night; context = raw daily inputs + site + calendar
    (`basic`) or the family-B feature table (`full`), aligned on the training columns;
    standardisation and context imputation learned in `fit`.
  - **Models** (`models/sequence_base.py` + `giovani_seq_gru` bidirectional GRU,
    `giovani_seq_transformer` pre-norm encoder with learned positions): per-hour sigmoid of the
    24 hours of D, `dh` = their sum; loss L1 on the daily sum + `aux_weight` × masked hourly
    cross-entropy (D-loss); AdamW, gradient clipping, early stopping on the climate-balanced
    validation MAE, checkpoints per fold, MPS. Final model: CV median best epoch.
  - **Measured on one fold** (regime b): GRU 128 × 2, batch 512, lr 2e-3: best 2.256 at epoch 8
    (LightGBM tuned ≈ 2.37 on the same fold), 18.5 s/epoch; Transformer 64 × 2: 2.366 at epoch
    14, 6.5 s/epoch; batch 1024 2.2× faster than 256 but slower to learn per epoch; CPU 2× slower
    than MPS.
  - **Overnight studies in regime (a)** (`indicator`, all years: ~1.5× more training days, which
    networks are expected to use better; hyperparameters tuned for the data volume they will be
    used with); the best configuration of each study is then checked in regime (b) with the
    same parameters (slightly favouring (a), acknowledged). Search: GRU — hidden {64, 128, 256},
    layers {1, 2}, dropout 0–0.4, lr 5e-4–3e-3, window {48, 72, 96}, aux {0, 0.1, 1}, context
    {basic, full}; Transformer — width {64, 128}, layers {2, 3, 4}, dropout 0–0.3,
    lr 3e-4–2e-3, same window / aux / context. Fixed: batch 512 (GRU) / 256 (Transformer),
    weight decay 1e-4, 40 epochs, patience 6. Budgets 3 h (GRU) and 2 h (Transformer), pruner
    after 3 complete trials (`tune.startup_trials`). Seeds 1 and 2 of the best GRU at the end.
  - **Tools**: `scripts/run_queue.sh` (sequential commands under `caffeinate`, a failure does
    not stop the queue, logs in `logs/`, git-ignored); `scripts/experiment_from_best.py`
    (experiment from a study's `best.yaml` with another regime or seeds); `lw compare` accepts
    `expA+expB` (mean of all their runs). The whole queue was rehearsed in miniature on the real
    data before the night.

## DEC-058 — Two parallel overnight queues (GPU and CPU) until the morning
- **Date**: 2026-12-15 (step 3.3)
- **Decision**:
  - The night is ~13 h (until ~9 h); two queues run in parallel, in separate processes and run
    folders: the **GPU queue** (networks on MPS) and the **CPU queue** (GBDTs). PyTorch and
    LightGBM never share a process (DEC-026); each study has its own SQLite file.
  - **GPU queue** (`scripts/queues/2026-12-15_overnight.txt`): GRU study 4 h 30 (weight decay
    added to the search, layers kept to {1, 2}: a 256 × 3 trial would cost ~4× and could eat
    half the study before pruning acts), check in regime (b), seeds 1–2; Transformer study 3 h
    (weight decay added), check in (b), seeds 1–2; seeds 3–4 of the best GRU (5-seed average for
    the submissions); comparisons.
  - **CPU queue** (`scripts/queues/2026-12-15_overnight_cpu.txt`): greedy stages 1–4 of family B
    as **one-axis variants of each anchor** (LightGBM `s0_best`, CatBoost `s0_anchor`): regime
    (a), (c); Huber δ 1 and 3, L2; weights station, sqrt_station, metric; aligned-night windows;
    extra physics — 3 seeds each, compared with the anchor in the morning. This replaces the
    chained greedy stages for the night (nobody to decide between stages); winners are combined
    and confirmed the next day (interactions between these axes are expected to be small).
  - **Threads**: `LEAFWET_NUM_THREADS` (environment) limits LightGBM and CatBoost threads (4 in
    the CPU queue) so the GPU queue keeps its pace; thread counts never change predictions, so
    they stay out of the configuration and of the run identity. Times measured tonight are
    contaminated by the parallel runs (cost analysis re-runs the finalists, DEC-029).
  - `lw predict` accepts `expA+expB` (mean of all their runs), for seeds spread over several
    experiments or ensembles.

## DEC-059 — Out-of-the-box candidates and the tasks of Wednesday 16/12
- **Date**: 2026-12-15
- **Decision**:
  - **A — post-processing for the MAE** (median calibration of the predictions, optional
    "dry day" classifier snapping to 0 h; fitted on the other folds' OOF predictions, global,
    on clean days ≥ 2019) and **B — ensemble / light stacking for the MAE** (non-negative weights
    summing to 1 minimising the climate-balanced MAE, fitted on the other folds; stacking only
    if it passes `lw compare`): Giovani + Claude, Wednesday morning.
  - **C — analog model** (k nearest neighbours on standardised, group-weighted family-B
    features; weighted median of the neighbours' `dh`; Optuna over k, weighting, metric and
    group weights): delegated to a teammate through the harness (TEAM_GUIDE §8), re-run locally
    and added to the ensemble.
  - **D — terrain and land-cover station descriptors** and **E — ERA5-Land hourly reanalysis**:
    optional teammate tasks with a 14:00 cut-off; E only if the organisers can reproduce the
    download (account requirement).
  - Not pursued: classical time-series models and time-series foundation models (they need
    the past target or forecast the future; this is covariate nowcasting), TabPFN (data size),
    pseudo-labels or per-station normalisation on test-year inputs (forbidden).

## DEC-060 — Ensemble (phase B), MAE post-processing (phase A) and the morning results
- **Date**: 2026-12-16
- **Decision**:
  - **`lw ensemble --name N --members A B …`** (`leafwet.evaluation.ensemble`): members are
    seed-averaged configurations; non-negative weights summing to 1 minimise the climate-balanced
    MAE of the main subset, solved exactly as a linear program (row weights make the weighted MAE
    equal the ranking metric); fold k uses weights learned on the other folds (honest OOF), the
    final weights (all folds) combine the members' test files. Stored as a derived run
    (`runs/N/ensemble/seed_0`) that `lw compare` / `lw aggregate` read as any run.
  - **`lw postprocess --name N --input X --method map|snap|both`** (`leafwet.evaluation.
    postprocess`): monotone map from a prediction to the weighted conditional median (quantile
    bins + pool-adjacent-violators), or a snap to 0 h below a threshold; nested fit on the main
    subset; applied to the source's test file.
  - **Results (CV, main subset)**: GRU 5 seeds 2.545; ensemble GRU 0.748 / LightGBM combined
    0.202 / Transformer 0.050 (CatBoost 0) 2.537 (−0.0085 [−0.015, −0.002]); + median map 2.526
    (−0.011 [−0.015, −0.007]); total vs GRU −0.020 [−0.027, −0.013]. Snap redundant with the map.
  - **Overnight decisions**: GRU keeps regime (a) (−0.023 vs (b), interval touching 0); LightGBM
    combined = anchor + regime (a) + night windows + extra physics, 2.669 (−0.042 vs anchor);
    CatBoost: only the night windows pass; L1 beats Huber / L2 everywhere; no weight scheme
    helps.
  - **Error analysis** (final candidate): the error is day-level, not station-level (an oracle
    knowing each station's median offset gains only 0.025 h); the main weakness is the
    compression of extremes (24 h days −3.9 h, dry days +1.1 h) and winter (MAE 3.2 vs 1.9 in
    summer); GRU and LightGBM daily errors correlate at 0.92. Per-climate corrections are not
    pursued (the type-8 bias comes mostly from one seaside station).
  - GRU refinements are compared with the 4 non-selected seeds (1–4): seed 0 is the trial chosen
    by Optuna and is optimistic.

## DEC-061 — Analog k-NN (negative result), dynamic weights rejected, look-ahead inputs
- **Date**: 2026-12-16
- **Decision**:
  - **Analog k-NN** (`giovani_analog_knn`, TEAM_GUIDE §8 implemented here): neighbours are
    always days of other stations — forced by the problem (test stations have no target) and
    mirrored by the spatial CV; legitimate "local" information enters through the site group
    weight. Default 3.117, tuned (200 trials, 9 s per CV) 2.960; ensemble weight 0 despite
    lower error correlation with the GRU (0.85). Kept as a documented negative result.
  - **Dynamic (context-dependent) ensemble weights rejected after a diagnostic**: the GRU is the
    best member in every season, every predicted-level band and every disagreement quartile
    (other members win only by ~0.02 h on easy days). Station descriptors and climate types
    were excluded as gating context beforehand (they would learn per-station weights).
  - **"Saturated whole day" features rejected after a diagnostic**: they correlate with `dh`
    (0.55) but barely with the candidate's residual (−0.12, wrong direction: saturated days are
    already over-predicted).
  - **GRU refinements rejected** (fair comparison with the 4 non-selected seeds): window 144 h
    +0.007, aux weight 3 +0.022.
  - **Look-ahead inputs** (nowcasting: the test provides every input of its years): GRU
    `lookahead_hours` (inputs of the first hours of D+1 after the 24 hours of D; station grids
    padded at both ends so a window never reads another station; NaN + mask after the last
    day) and feature-builder `lead_days` (D+1's inputs and the previous-night features of D+1,
    i.e. the night D→D+1). Targets are never read ahead. Tested: GRU look-ahead 12 h (3 seeds),
    LightGBM combined + lead 1. **Rejected**: LightGBM +0.0030 [+0.0005, +0.0051] vs
    s5_combined; GRU single seeds 2.601 / 2.611 / 2.595 vs 2.612 / 2.596 / 2.601 / 2.590 for
    the non-selected seeds (no gain; the 3-seed average is +0.0125 [+0.0033, +0.0215] vs the
    4-seed average). Defaults stay at 0, so every model only reads inputs up to the end of
    day D: an end-of-day estimate, usable in operation without waiting for the next day.
  - Seeds 5–9 of the best GRU (10-seed average for the submissions).

## DEC-062 — External source ERA5 (Open-Meteo), Météo-France observations excluded, ensemble e5
- **Date**: 2026-12-16 (step 3.5)
- **Decision**:
  - **Source**: hourly ERA5 (0.25°) from the Open-Meteo archive API at the station coordinates
    (`scripts/download_era5_openmeteo.py`, one CSV per station and period, exact URLs in
    `data/external/era5_openmeteo/manifest.csv`): total and low cloud cover, boundary-layer
    height, total column water vapour, 10 m wind, top-soil moisture, 2 m temperature and dew
    point. Public, no account, CC BY 4.0. Training stations 2017–2023 and 2025 (2015–2016 left
    out for the free daily quota), the 14 test stations only for their test years (predict only).
  - **Integration** (`leafwet.data.era5`): instant `T` → station hour ending at `T`
    (`hour_start = T − 1 h`; checked on real data: the station/ERA5 temperature correlation peaks
    at this alignment, 0.97–0.99 on the mainland, 0.90 in French Guiana; Guadeloupe's 0.25° cell is
    mostly sea, r ≈ 0.6, outside the metric). Left join on the bundle's own rows, reading only its
    stations' files. Switched on by **model parameters** (`params.features.era5`, `params.era5`),
    not by the data options, whose hash defines every completed run.
  - **Météo-France "données climatologiques de base" excluded**: their files contain `DHUMEC`
    (leaf wetness duration), forbidden by the rules even if the column is dropped; their station
    numbering also matches the INRAE ids (risk of data measured at the test stations).
  - **Pilot result** (training files 2019–2023 only, `LEAFWET_ERA5_DIR` snapshot; pilots are never
    used by `lw predict`): LightGBM + 14 daily ERA5 aggregates −0.0019 [−0.0124, +0.0073]
    (2019–2023 rows only: −0.0010 [−0.013, +0.010]); residual correlation of the ERA5 features
    with the candidate's error |ρ| ≤ 0.12 even on near-saturation days. Full runs (all years):
    LightGBM −0.0022 [−0.0137, +0.0077]; ensemble with the ERA5 LightGBM −0.0010 [−0.0041,
    +0.0017]; GRU with hourly ERA5 channels (3 seeds 2.600 / 2.583 / 2.616) +0.0026 [−0.0084,
    +0.0141] vs the non-selected seeds (the pilot's seed 0 at 2.570 was seed luck). **ERA5 is not
    adopted**; the final model uses no external data.
  - **Ensemble e5** = GRU (10 seeds) + LightGBM s5_combined + median map: 2.5172, −0.0019
    [−0.0032, −0.0005] vs e4 (the Transformer's nested weights were noise); preferred candidate.
- **Reason**: the diagnosed gap (near-saturation days, 36 % of the error) needs night radiative
  cooling, which the stations do not measure; ERA5 is the only allowed, reproducible source of it.
- **Alternatives**: CDS ERA5 (needs an account: not reproducible by the organisers), satellite
  radiation (shortwave only, redundant with `rg`), CERRA (ends 2021), terrain (station-level error
  is small).

## DEC-063 — Physical leaf-water simulation: built, gated out (negative result)
- **Date**: 2026-12-16 (step 3.5)
- **Decision**: `leafwet.data.wetness_sim` (hourly water bucket: rain interception, Penman–Monteith
  condensation / evaporation of a wet surface, isothermal net radiation with Brutsaert's sky
  emissivity raised by the cloud fraction, leaf boundary-layer conductance; fixed physical
  parameters) is kept as a tested module but **not used by any model**: it failed the pre-agreed
  gate (Spearman correlation of a simulated feature with the residual of the e5 candidate ≥ 0.15
  overall or on near-saturation days).
- **Evidence** (training data, main rows): physically plausible fluxes (night dew up to
  0.05 mm/h, day evaporation 0.2–0.9 mm/h); hourly correlation with the observed `h` 0.51–0.57;
  daily corr(`sim_dh`, `dh`) up to 0.74 over a 20-point parameter sweep chosen on that
  correlation (not on the residual), but uncalibrated (MAE 4.3–4.6 h, bias +2.4 to +3.2 h).
  Residual correlation |ρ| ≤ 0.114 overall and ≤ 0.03 on near-saturation days. ERA5 cloud cover
  made the simulation *worse* in every configuration (best corr 0.67 vs 0.74 with a constant
  cloud fraction).
- **Reason**: the simulation is a fixed function of inputs the GRU already reads; it reproduces
  the wetness the models already explain and adds nothing on the days they miss. Together with
  DEC-062 this supports the report's conclusion that the remaining error is an information limit
  (sensor- and site-specific), not a modelling limit.
- **Alternatives**: calibrating the parameters in `fit` (a monotone recalibration does not change
  rank correlations; the sweep bounds the gain), simulation channels in the GRU (no information
  beyond its inputs, per the gate).

## DEC-064 — Code kit (Phase 5 skeleton) for the ensemble e5
- **Date**: 2026-12-16 (step 3.5)
- **Decision**:
  - `submission/` hands in the e5 ensemble: the GRU's 10 seed runs and LightGBM s5_combined's 3
    seed runs, each with its saved configuration and the CV median training length (the same
    final models as `lw predict`), combined with the CV ensemble weights (0.795 / 0.205) and the
    monotone median map. Weights and map are **hyperparameters selected by cross-validation on
    the training data** (like the number of boosting rounds), stored in the generated
    `submission/final_config.json`; recomputing them inside `fit` would need the full CV
    (50 GRU fits), beyond the 6-hour budget.
  - **Contributions** (boolean constructor parameters, True by default): `hourly_sequence_model`
    (off: LightGBM alone, with its own median map), `physics_features` (off: LightGBM without
    the hourly-derived physics, night windows and extra physics; GRU without the dew-point
    depression and VPD channels), `median_map` (off: raw ensemble).
  - **One code base**: the model code is `leafwet.kit` (tested in the harness); `submission/`
    holds a generated copy of `src/leafwet`, `configs/data.yaml`, `configs/stations_climate.yaml`,
    `final_config.json` and exact pins (`scripts/build_submission.py`, never edited by hand;
    `tests/test_submission_sync.py` fails when the copy is stale). `submission/model.py` (hand
    written) sets `LEAFWET_ROOT` to the hand-in folder, so the shipped configs resolve whatever
    the working directory. The competition folders are read by an unguarded reader used only
    by the kit (`read_folder_bundle`, DEC-019).
  - **OpenMP isolation**: the LightGBM member trains and predicts in a `spawn` child process. On
    macOS, LightGBM (Homebrew `libomp`) and PyTorch (bundled `libomp`) in one process abort or
    deadlock whatever the import order (checked); harmless on Linux.
  - **Checks**: the kit's map reproduces the frozen e5 candidate to 5e-5 h (CSV rounding);
    `scripts/check_submission.sh` (fresh pip venv, Python 3.12, kit `run.py` on `sample/`) passes
    for the full model and each ablation.
- **Pending (Phase 5)**: run the kit on the full training data (fit time vs the 6-hour budget;
    its test predictions must match the frozen candidate up to GPU nondeterminism).

## DEC-065 — TCN track: overnight results (regime, seeds, Optuna)
- **Date**: 2026-12-17 (step 3.6)
- **Decision**: keep Dhruv's TCN (`dhruv_tcn`) with its default configuration and `drop_pre`.
  - Regime indicator instead of dropping pre-2018 data: −0.0113 [−0.0277, +0.0052], not adopted.
  - Optuna (16 trials) found 2.4651 on seed 0 vs 2.5002; on new seeds 1–3 the tuned
    configuration gives −0.0058 [−0.0227, +0.0117]: the gain was the tuning seed, not adopted.
  - Night ensemble (GRU 10 + LightGBM + TCN 8 + map) 2.4088 and the morning mix
    (−0.0015 [−0.0051, +0.0022]) were superseded by DEC-066.

## DEC-066 — Final model: Yanis's 14-network ensemble, ablation on Kaggle
- **Date**: 2026-12-17 (step 3.6)
- **Decision**: hand in TCN (6 seeds) 0.20 + TFT (5 seeds) 0.55 + TCN-BiGRU (3 seeds) 0.25,
  no median map (it no longer helps: +0.0015). CV 2.3769 with these weights, **2.3784 with
  weights learned on the other folds** (the value reported). Against the night model:
  −0.0304 [−0.0399, −0.0207]. Adding GRU or LightGBM, or more TCN seeds, did not help (g1–g6,
  `results/ensembles_spatial.md`).
- **Contributions** (kit switches): `physics_features` (C1), `attention_model` (C2, TFT),
  `recurrent_model` (C3, TCN-BiGRU with the dawn of D+1).
- **Checks**: the CV runs (commit 356e784) and the hand-in code (f608a1d, HEAD differs by
  formatting only, identical AST) follow the same model path; `final_config.json` matches the
  14 CV runs (flags, data, parameters, median epochs, `cv_max_epochs`);
  `scripts/check_submission.sh` passes for the full model and the 3 switches.
- **Kaggle (public LB, 7 stations)**: hand-in kit run on a T4 (fit 3087 s) 2.36880 — the
  selected final submission; second training of the same model (`lw predict`) 2.35837, so
  run-to-run noise ≈ 0.010 h. Member ablations compared with the second training (same member
  files): no TFT 2.34753 (−0.011), no TCN-BiGRU 2.37656 (+0.018). No physics (kit on MPS)
  2.46443 (+0.096 vs the hand-in run). CV of the physics switch on one TFT seed:
  +0.0702 [+0.0410, +0.0993].
- **CV of the member switches** (fixed weights, rescaled; `paired_comparison`, the function of
  `lw compare`): no TFT 2.3914, +0.0145 [+0.0093, +0.0200]; no TCN-BiGRU 2.3824,
  +0.0055 [+0.0024, +0.0085]. `results/ensembles_spatial.md` gives wider intervals from another
  bootstrap; the report uses these.
- **Reading**: C1 and C3 are confirmed on both benches; C2 helps in CV (+0.015 without it)
  but not on the 7 public stations, within the LB noise. As fixed
  beforehand (DEC-025), CV ranks; the model is unchanged.

## DEC-067 — Repository clean-up after the final model
- **Date**: 2026-12-17 (step 3.7)
- **Decision**:
  - Teammates' bundles integrated, then removed from the working tree: every run and test
    prediction they held was already in `runs/` and `submissions/` (identical sha256); Yanis's T4
    kit log and the no-physics comparison are kept as `logs/kit_ens14_full_t4.log` and
    `logs/yanis_tft_nophysics_compare.txt` (git-ignored, like every log).
  - `scripts/report_tables.py` → `scripts/report_figures.py`: only the error-analysis figure of
    the final model is generated; the e5-era tables (`report/tables/main_results.tex`,
    `negative_results.tex`), no longer used by the report, are removed. The report tables are
    written from the runs' metrics, costs, `submissions/log.csv` and `lw compare`.
  - `configs/kit_final_spec.json` → `configs/night_ensemble_spec.json` (it holds the superseded
    night ensemble of DEC-065; the hand-in reads `configs/final_ensemble.json`).
  - Report checked number by number against the runs: the LightGBM row of the results table
    now takes its cost from the same tuned run as its CV and LB, and the member ablation
    intervals are those of `lw compare`.

## DEC-068 — Format of the code hand-in
- **Date**: 2026-12-17 (step 3.9)
- **Decision**:
  - The code is handed in as `dist/janaqi_fan_club.zip`: one folder `janaqi_fan_club/` with the
    committed content of `submission/` (`scripts/package_submission.py`), as the kit's README asks
    for "a folder containing `model.py`, `requirements.txt` and any other module".
    `submission/README.md` (hand-written) explains the run, the three switches and the hardware.
  - No `external_data.md`: the final model uses no external data.
  - The whole package is shipped, unused modules included: it is the code that produced the
    selected submission, and pruning it now would bring a risk without a benefit.
  - The selected Kaggle submission must correspond to the code handed in (subject §12), so only
    `kit_ens14_full_t4.csv` (public LB 2.36880) is selected, not the `lw predict` file.
- **Checks**: archive extracted outside the repository, fresh Python 3.12 venv with plain pip, the
  kit's `run.py` on `sample/`: full model and the three switches pass (2190 predictions each, every
  switch changes them). Run on macOS (Apple GPU); for Linux x86_64 only the resolution of the pins
  was checked (binary wheels exist for all), not an installation.

## DEC-069 — Repository presentation
- **Date**: 2026-12-17 (step 4.0)
- **Decision**:
  - `README.md` presents the project (problem, findings, model, results); the internal manual
    moves to `docs/DEVELOPMENT.md`.
  - README figures are PNG files in `docs/figures/`, generated by `scripts/readme_figures.py`
    (GitHub does not render PDF images).
  - Architecture diagrams go in `docs/diagrams/` under fixed names (`arch_1_tcn.png`,
    `arch_2_tft.png`, `arch_3_tcn_bigru.png`, `arch_4_ensemble.png`). The current files are
    placeholders, to be overwritten by the final exports.
  - The slides of the defence go in `slides/Daily_Leaf_Wetness_Duration.pdf` (placeholder for now).
  - `quickstart_lightgbm` is the README example: `baseline_lightgbm` has a committed run, which
    `lw train` skips. It must have no committed run.
- **Checks**: in a fresh clone without data, `uv sync`, `lw aggregate` and the test suite pass;
  with the data, `quickstart_lightgbm` gives 2.9922 h, as `baseline_lightgbm`.

## DEC-070 — Report corrected after the hand-in
- **Date**: 2026-12-17 (step 4.1)
- **Decision**: the report of the repository differs from the one handed in on three points, stated in
  a footnote of C1. `i5` is the air temperature 50 cm above ground (DATA_DICTIONARY), not 5 cm; the
  look-ahead test of the GRU used the first 12 h of D+1, not the whole day (DEC-061);
  2.369 h is the selected submission, not the best public score (second training 2.358, without the
  TFT 2.348). Wording only: models, numbers and conclusions are unchanged.
