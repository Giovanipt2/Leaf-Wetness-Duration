# PROJECT_DEFINITION — Leaf Wetness Duration (Hackathon 2026)

Source of truth for rules, design decisions and the phase plan. Changes go through the team and are logged in `docs/DECISIONS.md`.

## 1. Problem
Predict `dh`, the daily leaf wetness duration (hours, 0–24), for 14 unseen INRAE AgroClim test stations over 2024 and 2026 (to 7 Dec), from standard weather inputs (daily + hourly) and optional public external data. This is **nowcasting at unseen stations**, not forecasting: the target is empty for every test day.
- Train: 39 stations (incl. 4 overseas: French Guiana, Guadeloupe), years 2015–2023 + 2025, daily `dh` and hourly `h`.
- Test: inputs of all 53 stations for 2024 and 2026; `dh`, `h` empty.
- Files: `stations.csv`, `daily/<id>.csv`, `hourly/<id>.csv` (same format in train/ and test/). Daily filtered by INRAE; hourly unfiltered. Daily `rr` is cumulated 6h–6h. Hourly `heure` 1..24 refers to the previous hour.
- Wetness sources: rain, dew (clear calm nights, radiative cooling), fog/drizzle. Drying: sun, wind, low humidity.

## 2. Rules (subject PDF prevails over Kaggle)
- Metric: MAE (hours) over the 14 test stations × 2 test years; obvious sensor-failure days excluded. Public LB = 7 stations, private (final) = other 7, one station per climate type each; climate types weighted about equally.
- Test stations (2 per climate type): Montagne — Chaux-des-Prés, Laqueuille; Semi-continental — Bergheim, Mirecourt; Océanique dégradé — Le Pin-au-Haras, Mons-en-Chaussée; Océanique altéré — Le Rheu, Montreuil-Bellay; Océanique franc — Ploudaniel, Saint-Laurent-de-la-Prée; Sud-Ouest — Auzeville-Tolosane, Prigonrieux; Méditerranéen — Avignon, Gruissan.
- **Forbidden**: any data measured at test stations (any variable, any year); any test-year data (any source) for training or tuning; any external leaf-wetness data. **Team decision: no use of test-year data in any form other than raw inputs inside `predict`** (no per-station normalisation from test years, no transductive tricks).
- Allowed: everything else (station id/coordinates, public reanalyses, satellite, Météo-France). Each external file: exact URL + version in `external_data.md`.
- Code kit interface (`submission/`): `Model(**params)` — every original contribution **and every external source** is a boolean param, True by default; `fit(train_dir, external_dir=None) -> self` does all preprocessing + training; `predict(test_dir, external_dir=None) -> DataFrame[station_id, date, dh]`, one row per station-day of `test_dir/daily`, dh in [0, 24], no NaN. `requirements.txt` exact pins. External files are downloaded by organisers into `external_dir`; code reads raw files, processes inside fit/predict, tolerates missing days. Everything learned is learned in `fit`.
- Check: `python run.py --team submission --train sample/train --test sample/test` (+ `--external`, + `--params '{"flag": false}'` per flag) in a fresh venv, Python 3.12.
- `fit` ≤ 6 h on organisers' machine (our target ≤ 3 h on our T4 container).
- Submission file `id,dh`, id = `<station_id>_<date>`, 9,898 rows. **3 submissions/day for the whole team** (6 on Thu 17/12), reset 01:00 Paris.
- Deadlines (Paris): report Thu 17/12 16:00; code + final Kaggle selection Thu 17/12 23:59 (must match handed-in code); defences Fri 18/12.
- Report: LaTeX, ≤ 5 pages (preprocessing, models, results), sections **"Original contributions"** (≤ 3 items, < 150 words each, each with ablation) and **"Declaration of the use of generative AI"**.
- **Cost analysis** (requested by the teaching staff): number of parameters, FLOPs, training and inference time of the models, plus cost-benefit plots combining the main metric with these costs (DEC-029).
- Grading /40: 20 report + oral, 10 private ranking, 10 originality.

## 3. Team and workflow
- 4 members. Private repo `Giovanipt2/Leaf-Wetness-Duration`. One branch per step/idea (`step-<id>-<slug>`, `exp-<member>-<slug>`), PRs reviewed by a human, never push to `main`.
- Day 1 afternoon: **internal competition, on validation only (no Kaggle)** — each member explores the data and implements own models (e.g. mixture of experts, geographically-weighted mixture regressions) on top of the common base, using the **same folds, same metric, same OOF format**. The team then compares the results (manually/visually, from `lw aggregate` and the run folders) and narrows down to the promising strategies, which the whole team develops together. Only those refined strategies are later submitted to Kaggle.
- Giovani: common base (Phase 1), then EDA (Phase 2), then the models of §6.
- After the plan is closed: `docs/TASKS.md` with the task split.

## 4. Repository layout
Layout planned at the start of the project. The current one is in `README.md`; some planned files
(`external_data.md`, `TASKS.md`, `run_ablations.py`) were never needed.

```
submission/            handed in: model.py, requirements.txt, external_data.md, modules
src/leafwet/           research harness (package), CLI `lw`
  cli.py config.py
  data/        download/verify, loaders + leakage guards, cleaning, features, splits, cache
  models/      registry; base interface fit/predict/save/load; baselines
  training/    trainer for networks, early stopping, checkpointer, per-fold runner
  tuning/      Optuna/grid on grouped CV
  registry/    RunRecord, run state (start/skip/resume/conflict)
  evaluation/  metrics, evaluate (OOF → metrics.json), aggregate, intervals
  viz/         generated figures
  utils/       device, seeding, atomic I/O, env/git info
configs/  data.yaml · models/<model>.yaml · experiments/<name>.yaml
runs/<experiment>/<model>/seed_<k>/   run folders
submissions/   Kaggle files + log.csv
results/       generated tables
report/        main.tex, references.bib, figures/<topic>/, tables/ (generated)
notebooks/01_eda.ipynb
docs/          PROJECT_DEFINITION.md, EDA_FINDINGS.md, DECISIONS.md, TEAM_GUIDE.md, TASKS.md
scripts/       check_submission.sh, run_ablations.py
tests/         pytest on synthetic data (tests/synthetic.py)
data/          raw/{train,test}, external/, cache/  (git-ignored)
pyproject.toml, uv.lock, requirements.txt (exported from uv.lock), README.md
CLAUDE.md, .claude/   personal AI-assistant settings (git-ignored, not shared)
```

## 5. Engineering infrastructure
### 5.1 Kept as is
- **Two layers, one code base.** `submission/` (handed in: model.py, requirements.txt, external_data.md, helper modules) and a research harness (`src/<pkg>/`, configs, runs, CLI) that calls the *same* Model/feature/model functions.
- Submission rules: fit rebuilds everything from raw files; never reads runs/, cache or saved artefacts; tuned hyperparameters allowed only as code constants; every flag off must fall back to baseline; predict outputs one row per station-day with dh clipped to [0, 24], no NaN (mandatory fallback for missing inputs); auto device; `seed` constructor param seeding every RNG.
- **Leakage guards in code + tests**: loader accepts only allowed (station, year) pairs and raises otherwise.
- **Validation**: GroupKFold by station, balanced by climate type; never random day splits; metric = MAE averaged per climate type with equal weight (+ plain MAE). Optional year-held-out view (e.g. validate on 2025).
- **OOF predictions saved per run**; every metric, table and figure computed from saved predictions by pure metric functions.
- **Run folders** `runs/<experiment>/<model>/seed_<k>/` with config.yaml, meta.json (incl. config_hash, git commit, fit_time_s, flags), history.csv, oof/, eval/, train.log. Completed runs never edited.
- **Run state** start / skip / resume / conflict, hash-checked, with `--dry-run`. Re-running a command is always safe.
- **Atomic writes** (tmp + fsync + os.replace) for every artefact.
- **Feature cache** `data/cache/<fingerprint>/` (harness only; submission never uses it).
- **Kaggle submission tooling** (`submit` + file validator + log) — built later, in Phase 5, only for the refined finalist strategies. Public LB never ranks models on its own: CV ranks, the public LB confirms or breaks ties (DEC-025).
- **Ablation experiment**: full model + one run per flag off; paired comparison by station; Thursday's 6 submissions planned from this table.
- **EDA notebook with decision IDs (D-xxx)** + `docs/EDA_FINDINGS.md` + decision log `docs/DECISIONS.md`.
- Generated tables/figures only; never edited by hand.
- **Never**: use test data; select on public LB alone (CV ranks, public LB confirms, DEC-025); commit data/, caches, large binaries; edit completed runs; add a dependency without a reason.

### 5.2 Adapted to this project
- **Data download**: `download-data` command using `kagglehub.competition_download('hackathon-2-ia-2026')`; skips if every expected file exists in `data/raw/`, otherwise fetches only what is missing; records file counts/sizes.
- **Climate type of each training station**: needed for balanced folds and the metric, but only the test stations' types are given. To derive (from the Joly 2010 typology map/coordinates or nearest test station). 4 overseas stations: outside typology, decided in EDA (D-overseas).
- **Checkpointing / early stopping**: decided per model family, independently of TrajAir (no inherited assumption). Each family uses what it needs (native early stopping for GBDT; epoch checkpoints + resume for networks if any).
- **Configuration**: one `configs/data.yaml` + one YAML per model + experiment overrides, loaded into frozen dataclasses with strict keys. Simplified if time is short (keep strictness and the hash, drop sophistication).
- **Uncertainty**: paired bootstrap by station for ablations/model choice; full intervals only for the report's main table.
- **Environment**: uv for development, but `submission/requirements.txt` exported with exact pins and tested with plain pip + Python 3.12 (the kit's check).
- **Tests**: minimal but required set: leakage guards, metric functions, submission validator, Model on kit `sample/` with each flag on/off, run-state logic.
- **Time-budget check**: harness logs fit_time_s; final config ≤ 3 h on our container.

### 5.3 Dropped or postponed (too heavy for 4 days)
- Iteration-level GBDT checkpoints; elaborate config-hash backward-compat rules; full report figure pipeline beyond what the report needs. Revisit only if time allows.

### 5.4 Common contracts for the internal competition (must exist before teammates start)
- **Model interface** (`src/leafwet/models/base.py`): `fit(train_frame | train_dir, valid=None)`, `predict(frame) -> np.ndarray`, `save/load`, `params` dict, `flags` dict. Register with a decorator `@register("name")`; config in `configs/models/<name>.yaml`.
- **Fixed folds — common split script** (`src/leafwet/data/splits.py`, command `lw make-folds`, output `configs/folds.yaml`, committed; generated once with a fixed seed, everybody uses this file and never builds their own split):
  - **Spatial grouping**: K folds (default 5) of training stations, each station in exactly one validation fold; folds balanced by climate type (each fold covers as many climate types as possible); the 4 overseas stations are spread and never alone in a fold.
  - **Temporal structure respected**: never split days at random. Each validation fold is a block of whole station series, so consecutive days (and hourly windows for sequence models) never straddle train/validation.
  - **Spatio-temporal view (mimics the test: unseen station AND unseen years)**: optional `holdout_years` (default 2023 + 2025): the model trains on the fold's training stations without the hold-out years and is scored on the validation stations in the hold-out years. Primary score = spatial CV on all years; the spatio-temporal score is reported alongside.
  - Climate type of training stations: provisional assignment from coordinates (nearest test-station climate / typology map), stored in `configs/stations_climate.yaml`; confirmed or corrected by the EDA (D-folds), after which folds are regenerated once and frozen.
  - A helper `iter_folds(frame)` yields (fold, train_idx, valid_idx) so every model, from GBDT to GRU, consumes the same split.
- **Metric**: `evaluation/metrics.py` — MAE, climate-balanced MAE, per station/climate/month, bias. **Ranking metric = climate-balanced MAE on the main subset (clean days of years ≥ 2019, `cb_mae_main`)**, with clean days and all days reported next to it (DEC-040, DEC-052).
- **Data contract** (DEC-052, `src/leafwet/data/prepare.py`): the runner prepares the data for every model — input cleaning (DEC-034), sensor-failure flags (DEC-037), regime option (`data.regime` in the model config, DEC-040) — and masks targets instead of deleting days (training: flagged and regime-excluded days hidden; validation for early stopping: main subset only; `predict`: no target).
- **OOF format**: `oof/predictions.parquet` with station_id, date, dh_true, dh_pred, fold, flagged. Leaderboard of the internal competition = `lw aggregate --experiment internal`.
- **Cost contract** (DEC-029): every fold records `fit_time_s`, `predict_time_s`, `predict_ms_per_1k_rows`, `model_size_bytes` (measured by the runner) and `n_parameters`, `flops_per_sample` (reported by the model through `BaseModel.cost_info()`) in `history.csv`; `meta.json` holds the run summary under `"cost"` and the machine. `lw aggregate` shows them, so the cost analysis never needs a re-run.
- **Example**: one baseline model (median + LightGBM on raw daily columns) running end-to-end through the CLI, as a template.

## 6. Modelling design (initial; EDA can change it)

### 6.1 Decisions (iteration 3, 2026-12-14)
- **Autoregression on the target: out of the main line** (test dh empty; time). Can return later if justified.
- **Engineered features = one candidate contribution "physics-informed features"**, evaluated as an ablation: (A) raw dataset columns only, (B) raw + engineered (default), (C) engineered only if time. Note: generic feature engineering is common among teams → originality comes from the *physical* grounding (dew/drying), stronger if paired with the physical simulation.
- New feature candidates trimmed: keep **dew-favourable hours** (T−Td < 1 °C and wind < 1 m/s, at night) and **exponentially smoothed rain/RH of previous days** (one α, cheap); drop the cloudiness/longwave proxy (rg is daytime only, night cloud cover not observable; tn−i1n already captures radiative cooling) and the VPD-weighted dry-down time (redundant with hours since rain + VPD; hard to defend).

### 6.2 Engineered feature set (what and why)
| Feature | Definition | Why |
|---|---|---|
| Dew point Td | Magnus formula from T, RH (hourly) | Condensation happens when surface T ≤ Td |
| Dew-point depression T−Td (min, night mean) | T − Td | Proximity to condensation, better than RH alone (T-independent) |
| Hours RH ≥ 90 / 95 %, night vs day | from hourly u | Standard empirical predictor of wetness; split because night = dew, day = rain |
| Longest humid run | max consecutive hours RH ≥ 90 % | Wetness is a continuous state; one long spell ≠ scattered hours |
| Rain hours, hours since last rain | hourly rr | Rain wets directly; leaves stay wet after rain |
| Radiative cooling tn − i1n | daily | Clear calm nights: ground air colder than shelter → dew on leaves even if shelter RH < 90 % |
| Calm night hours | hourly vx < ~1–2 m/s at night | Wind prevents dew and dries leaves |
| VPD mean/min | from T, RH | Evaporative demand → drying speed |
| Dew-favourable hours | night, T−Td < 1 °C and calm | Combines the three dew conditions in one physically meaningful count |
| Previous-day / exp-smoothed rain & RH | lags with decay α | Persistence of wetness across midnight / days |
| Day of year (sin/cos), day length | calendar + latitude | Seasonal night length = dew opportunity |

Engineered physics features are **one candidate original contribution**, ablated as (A) raw only, (B) raw + engineered (default), (C) engineered only if time. Station descriptors: lat, lon, altitude, overseas flag (climate type only for folds and metrics, DEC-011); **no station_id category**. Missing data: GBDT NaN-native; daily-only fallback when hourly missing; last fallback per-climate/season median learned in fit.

### 6.3 Feature selection and normalisation
- Hand-engineered features: yes (dew point, T−Td, VPD, humid-hour counts/runs, hours since rain, radiative cooling tn−i1n, calm night hours, lags, day length). Reason: encode known physics of dew and drying so the model generalises to unseen stations with less data.
- Extra hand-made candidates: hours where T−Td < 1 °C while wind < 1 m/s at night ("dew-favourable hours"); estimated longwave cooling from cloudiness (rg / clear-sky rg); dry-down time after last rain weighted by VPD and wind; exponentially smoothed rain/RH (α tuned on CV).
- Selection pipeline: (1) EDA: Spearman + mutual information with dh, redundancy clusters (|ρ|>0.95 → keep one); (2) Lasso (standardised, L1) as a linear screen; (3) GBDT permutation importance / SHAP **under grouped CV**; (4) drop-column / group ablation for final cut. Decision rule: remove features that do not improve climate-balanced CV MAE (paired by station).
- Normalisation: not needed for GBDT; required (standardisation, stats from fit) for linear models and neural nets; robust scaling for skewed rain.

### 6.4 Architectures
- A. Baselines: constant median; linear-L1 on u9, rr.
- B. Daily GBDT (LightGBM/CatBoost, L1) — main workhorse.
- C. Hourly model of h summed to dh — candidate contribution.
- D. Physical dew/drying simulation as feature or residual base — candidate contribution.
- E. Sequence models: GRU first (window 48–72 h → 24 hourly outputs), then small Transformer; 1D-CNN optional. Built only if EDA step 16 justifies (residual autocorrelation / hourly gain), but at least one is tested.
- F. Ensemble weighted on OOF (climate-balanced MAE) — last step.
- Target autoregression: **out of main line** (test target empty → exposure bias); input lags / exponential smoothing instead.
- External candidate: ERA5-Land (cloud cover, dew point, longwave radiation) — one flag; decided after EDA.
- Candidate contributions (max 3): physics features (+ simulation), hourly-to-daily model, sensor-failure cleaning or ERA5. Final choice from CV ablations.

### 6.5 Architectures explained
- **GBDT daily (LightGBM/CatBoost)**: one row per station-day, ~hundreds of features; ensemble of decision trees fitted sequentially on residuals. Strong tabular baseline, no normalisation needed, NaN-native, L1 objective.
- **Hourly model summed to dh**: same idea but one row per station-hour, target h∈[0,1]; prediction dh = Σ_24 ĥ. More samples, closer to physics, captures intra-day timing.
- **Physical simulation (feature)**: deterministic leaf-wetness model run hourly, no learning: (a) empirical RH threshold rule (wet if RH ≥ ~87–90 %, extended by rain) and/or (b) energy-balance/Penman–Monteith dew model: condensation when leaf surface (cooled radiatively at night) is below dew point, water accumulates on the leaf, evaporates with radiation/wind/VPD; wet while stored water > 0. Output = simulated wet hours per day → feature (or residual target: learn dh − dh_phys). Generalises to unseen stations; original.
- **GRU**: recurrent net over hourly steps (e.g. past 48–72 h + current day) → 24 per-hour outputs (seq-to-seq, supervised by h) or dh. Natural memory of drying/persistence.
- **1D-CNN / TCN**: convolutions over the hourly axis detect local patterns (evening cooling + calm wind + humidity rise). Faster and often as good as RNNs on short fixed windows; kept as an alternative, not mandatory.
- **Transformer (small)**: attention over hours of a multi-day window; option to add station-level tokens (lat/lon/alt). Needs more data/tuning; lower priority than GRU.
- Sequence models need **normalised inputs** (stats from fit only), masking of missing hours, L1 loss, early stopping on climate-balanced validation MAE.

## 7. EDA plan
### 7.1 Final EDA, in order (each step feeds the next and ends in a decision)
**Phase 0 — Sanity & structure (generic)**
1. Load & schema check: dtypes, units, date ranges, duplicates, station list (train 39 / test 53), overseas flag. → D-loader (parsing rules, leakage guard lists).
2. Missingness: per variable × station × year, daily vs hourly; missing patterns (whole periods vs scattered). → D-coverage: which variables are usable, imputation/fallback strategy.
3. Univariate distributions & outliers of every input (range checks, physically impossible values, unfiltered hourly spikes). → D-clean-inputs: clipping/removal rules.

**Phase 1 — Target**
4. Distribution of dh (overall, by climate, by month): mass at 0 and 24, skew. → D-loss (L1/quantile, two-part), clipping.
5. Daily vs hourly consistency: Σh vs dh, day boundary of `heure`, rr 6h–6h offset. → D-hourly-target (is hourly model valid; day alignment).
6. Sensor failures: constant runs of 0/24, dh>0 on dry sunny windy days, dh=0 on rainy days, Σh≠dh, level shifts. → D-clean-sensor (training rows to drop).

**Phase 2 — Spatial structure (generalisation to unseen stations)**
7. Climate type of the 39 training stations (map/coordinates) and overseas behaviour. → D-folds, D-overseas.
8. Between-station differences: mean dh per station vs altitude/lat/lon/climate; per-station residual of a simple baseline (dh ~ u9). → D-station-bias (how much spatial descriptors help; robustness focus).

**Phase 3 — Temporal structure (time-series analysis)**
9. Per-station time plots of dh + key inputs; yearly means per station (drift, sensor change). → D-years (drop/weight years, cleaning).
10. Seasonality: monthly climatology per climate type; STL on representative stations. → D-calendar features.
11. Diurnal cycle of h by hour × season × climate; wet-spell lengths, spells crossing midnight. → D-day-boundary features, hourly model design.
12. Cross-correlation h vs lagged rain/RH/T−Td. → D-window (lag depth, sequence window length).
13. ACF/PACF of dh. → persistence level (context for step 16).

**Phase 4 — Relationships & features**
14. Bivariate: dh vs raw inputs and engineered features (scatter/binned medians, Spearman, mutual information), by climate. → D-features (keep candidates).
15. Redundancy: correlation clustering among inputs (|ρ| > 0.95). → D-redundancy (drop duplicates).
16. Quick grouped-CV models: baseline linear-L1 and LightGBM with (a) daily raw, (b) + hourly-derived, (c) + engineered; permutation importance; **ACF of OOF residuals**. → D-hourly-features, D-feature-set, D-sequence (sequence models only if residual autocorrelation/hourly gain justify), D-normalisation.

Outputs: figures in report/figures/eda/, every decision with its numbers in docs/EDA_FINDINGS.md, values in configs/data.yaml.

## 8. Validation, selection and submissions
- All comparisons use the common folds (§5.4): spatial CV (primary, climate-balanced MAE) + spatio-temporal view. Paired bootstrap by station for comparisons.
- Internal competition: CV only. Narrowing to promising strategies is a team decision from the CV results.
- Early stopping (networks and GBDT) uses the validation fold itself: simple, slightly optimistic, and equally so for every model. The final model, trained on all 39 stations, uses the median best epoch / iteration across the 5 folds (DEC-025).
- Kaggle (Phase 5 onwards): only refined finalist strategies are submitted, via `lw submit`. Thursday's 6 submissions planned from the ablation table.
- Final selection (DEC-025): the CV ranks the candidates; the public LB (7 stations, one per climate type, hence noisy: differences of ~0.1 h may be noise) confirms or breaks ties. If a model is clearly better on the public LB but worse on CV, trust the CV. The selected submission is reproduced by `submission/model.py`.

## 9. Phase plan
**Phase 1 — Common base (Giovani, Monday morning/early afternoon; blocks teammates)**
1.1 Repo skeleton, pyproject (uv), ruff, pytest, .gitignore, README, docs/ (CLAUDE.md stays local, git-ignored).
1.2 utils: atomic I/O, seeding + RNG state, device, git/machine info, logging.
1.3 Data: `lw download-data` (kagglehub `hackathon-2-ia-2026`, skip existing, fetch missing, record counts/sizes) + `verify-data`; loaders with leakage guards (allowed station×year list).
1.4 Config system (frozen dataclasses, strict YAML merge, config hash).
1.5 Common split: `lw make-folds` (spatial + spatio-temporal, climate-balanced, provisional climate types) → `configs/folds.yaml` + `iter_folds`; metrics (climate-balanced MAE). Tests: no station in two validation folds, no random day split, deterministic output.
1.6 Run registry (RunRecord, meta.json, history.csv), run state start/skip/resume/conflict with `--dry-run`; early stopping; checkpointer (atomic, best/last, RNG states).
1.7 Model registry + base interface + baseline models; `lw train/evaluate/aggregate` end-to-end on CV.
1.8 Tests (leakage, folds, metrics, run state, atomic writes, early stopping/checkpoint resume).
1.9 `docs/TEAM_GUIDE.md`: concise guide for teammates — where to put model configs (`configs/models/`), where to write architecture code (`src/leafwet/models/`, register), how to train and evaluate on the common folds (`lw train`, `lw evaluate`, `lw aggregate`), how to use early stopping/checkpoints/configs, branch rules. No Kaggle in this phase. Short and objective (≤ 2 pages), with a **file ownership table to avoid merge conflicts**: each member only adds files of their own — `src/leafwet/models/<member>_<model>.py`, `configs/models/<member>_<model>.yaml`, `configs/experiments/<member>_<name>.yaml`, runs under `runs/<member>_<experiment>/` — and registers models via the decorator (no edits to shared files; registry discovers modules automatically). Shared code (`data/`, `evaluation/`, `registry/`, `training/`, `utils/`, `configs/data.yaml`, `configs/folds.yaml`) changes only through a PR reviewed by Giovani. Includes setup (clone, `uv sync`, `lw download-data`), a copy-paste "add your model in 4 steps" recipe and the commands to train, evaluate and compare.
**Phase 2 — EDA (Giovani)**: §7 in `notebooks/01_eda.ipynb` (computations in `leafwet.eda` and `leafwet.data.engineered`, DEC-031), outputs EDA_FINDINGS.md + data.yaml + folds confirmed.
**Phase 3 — Models (parallel)**: starts with a model-planning session based on the EDA (architectures, inputs/outputs, feature handling per model, simple hyperparameter search for each model; DEC-030). Giovani: B, C, D, then E; teammates: own ideas. All on common folds.
**Phase 4 — Internal selection**: compare on CV (manually/visually), narrow to promising strategies; whole team then works on them.
**Phase 5 — Consolidation & Kaggle (Wed–Thu)**: `submission/model.py` (team_template, flags; **checklist, DEC-055**: the final fit trains the chosen run's `median_best_iteration` / `median_best_epoch`, never the `num_boost_round` cap; `prepare_inputs` in `fit` and `predict`; ship the station-climate file used by the weights and the fallback), `lw submit` + file validator + log, Model test on kit sample with flags on/off, `scripts/check_submission.sh`; tuning, ablations, ensemble, fit-time check; finalists re-run on the T4 container so their times are comparable (cost table); Kaggle submissions of finalists only.
**Phase 6 — Report & defence (Thu ≤ 16:00; slides for Fri)**: includes the cost analysis and cost-benefit plots (error vs fit time, inference time, parameters; Pareto front) generated from the saved runs.
