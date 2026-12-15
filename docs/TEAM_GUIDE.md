# Team guide

How to build and compare your models on the common base. Rules and design: `PROJECT_DEFINITION.md`;
every decision and its reason: `DECISIONS.md` (`DEC-xxx`); what each variable means (units, clock,
time windows): `DATA_DICTIONARY.md`; what the EDA found: `EDA_FINDINGS.md`.

## 1. Setup (once)

```bash
git clone https://github.com/Giovanipt2/Leaf-Wetness-Duration.git && cd Leaf-Wetness-Duration
uv sync                                  # Python 3.12 + pinned dependencies
cp .env.example .env                     # then paste your Kaggle token (kaggle.com > Settings > API)
uv run lw download-data                  # join the competition on Kaggle first; skips if already there
uv run lw verify-data && uv run pytest   # data OK + all tests green
uv run lw aggregate                      # reference runs (baselines) you have to beat
```

On the T4 container use `device: auto` for networks; `nvidia-smi` must show a driver ≥ 580
(our PyTorch build uses CUDA 13), otherwise tell Giovani.

## 2. Hard rules

1. Training data only through `load_train_bundle()` / `lw train` (it raises `LeakageError` on test
   stations or 2024/2026). Never read `data/raw/test/` for training, tuning or statistics.
2. No external leaf-wetness data. Anything learned (scaling, imputation, thresholds) is learned in
   `fit` from the training bundle only.
3. Validate only on the common folds (`configs/folds.yaml`, via `lw train`, `iter_folds` or
   `split_bundle`). Never build your own split. Ranking metric: `cb_mae_main`, the
   climate-balanced MAE on clean days of years ≥ 2019 (DEC-040, DEC-052).
4. Never edit generated files: `configs/folds.yaml`, `configs/stations_climate.yaml`,
   `configs/data_manifest.json`, completed `runs/`.
5. Git: one branch per idea `exp-<member>-<slug>`; stage files **by name** (never `git add -A`);
   never push to `main`; open a PR. Never commit `data/`, `.env`, `oof/`, checkpoints, predictions.
6. No Kaggle submission in this phase: only the team's finalists are submitted later (Phase 5).
   Selection: the CV ranks, the public leaderboard only confirms (DEC-025).
7. New dependency: ask first, then `uv add --bounds exact <pkg>` + `scripts/export_requirements.sh`.

## 3. Who owns what (no merge conflicts)

| Files | Owner |
|---|---|
| `src/leafwet/models/<member>_<model>.py` | you (prefix `giovani_`, `abdel_`, `dhruv_`, `yanis_`) |
| `configs/models/<member>_<model>.yaml`, `configs/experiments/<member>_<name>.yaml` | you |
| `runs/<member>_<name>/` (created by `lw train`) | you |
| `tests/test_<member>_*.py` (optional) | you |
| everything else: `data/`, `evaluation/`, `registry/`, `training/`, `utils/`, `configs/data.yaml`, `configs/folds.yaml`, `submission/` | shared: change only through a PR reviewed by Giovani |

Need a change in shared code (e.g. a new feature in `leafwet/data/features.py`)? Open an issue or
ask Giovani; do not edit it in your experiment branch.

## 4. Add your model in 4 steps

**1. Branch:** `git checkout main && git pull && git checkout -b exp-abdel-ridge`

**2. Model** `src/leafwet/models/abdel_ridge.py` (file name = model name):

```python
"""Ridge regression on the raw daily features (Abdel)."""

import os
from typing import Any, Self

import numpy as np

from leafwet.data.bundle import DataBundle
from leafwet.data.features import daily_features
from leafwet.models.base import BaseModel
from leafwet.models.registry import register


@register("abdel_ridge")
class RidgeModel(BaseModel):
    """Closed-form ridge regression; ``params["alpha"]`` is the L2 penalty."""

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        x = daily_features(train)
        self.columns_, self.medians_ = list(x.columns), x.median()  # learned in fit only
        known = train.daily["dh"].notna().to_numpy()
        a = np.c_[x.fillna(self.medians_).to_numpy()[known], np.ones(known.sum())]
        alpha = self.params.get("alpha", 1.0)
        self.w_ = np.linalg.solve(
            a.T @ a + alpha * np.eye(a.shape[1]), a.T @ train.daily["dh"].to_numpy()[known]
        )
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:  # one value per bundle.daily row
        x = daily_features(bundle, self.columns_).fillna(self.medians_).to_numpy()
        return np.c_[x, np.ones(len(x))] @ self.w_  # clipped to [0, 24] by the runner

    def fit_info(self) -> dict[str, Any]:  # optional: stored in history.csv
        return {}
```

What you receive: `bundle.daily` (one row per station-day, target `dh`), `bundle.hourly` (24 rows
per day, `heure` 1–24 = previous hour, target `h`), `bundle.stations` (lat, lon, altitude). Lags:
use `leafwet.data.calendar.lag_by_date` (never `shift`: years have gaps, DEC-012).

**The common data contract (DEC-052) is applied for you by `lw train`**, to every model:

- inputs are already cleaned (impossible values → NaN, rounding overshoots clipped; DEC-034);
- in `fit(train, valid)`, the targets (`dh` and the hourly `h`) of sensor-failure days and of
  the days excluded by the regime option are **NaN** — the days themselves stay, so lags and
  hourly windows are intact. Always train on `dh.notna()` rows only (as in the example);
- `valid` (early stopping only) has targets only on the main subset (clean days ≥ 2019);
- `predict(bundle)` receives no target at all;
- the regime option is the `data` section of your model YAML (default `drop_pre`: targets before
  2018-07-01 hidden; `indicator` adds a `post_2018` input column; see DEC-040);
- `predict` must never return NaN: if your model can, fill the gaps with
  `leafwet.models.fallback.MonthClimateMedian` (median per month × climate type, learned in
  `fit`).

**3. Configs:**

```yaml
# configs/models/abdel_ridge.yaml
name: abdel_ridge
params: {alpha: 1.0}
flags: {}            # one boolean per candidate contribution, e.g. {physics_features: true}
data: {regime: drop_pre, drop_flagged: true}   # optional: these are the defaults (DEC-052)
```
```yaml
# configs/experiments/abdel_ridge_v1.yaml
name: abdel_ridge_v1
model: abdel_ridge
seeds: [0]           # more seeds = mean ± std in the leaderboard
view: spatial        # or spatiotemporal (train without 2023/2025, validate on them)
overrides: {params: {alpha: 10.0}}   # optional; only keys that exist in the model config
```

**4. Train and compare:**

```bash
uv run lw train --experiment abdel_ridge_v1 --dry-run   # start / skip / resume / conflict
uv run lw train --experiment abdel_ridge_v1             # 5 folds -> runs/abdel_ridge_v1/...
uv run lw aggregate                                     # everyone's runs, best first
git add src/leafwet/models/abdel_ridge.py configs/models/abdel_ridge.yaml \
        configs/experiments/abdel_ridge_v1.yaml runs/abdel_ridge_v1   # oof/ and checkpoints are ignored
```

Optional but useful for the report's cost analysis: add `cost_info()` returning
`{"n_parameters": ..., "flops_per_sample": ...}` (see the baselines); times and model size are
measured for you.

Changed the code or the config? Use a **new experiment name** (`abdel_ridge_v2`): a run folder
with another configuration is refused (`conflict`), never overwritten. An interrupted run
resumes where it stopped when you run the same command again.

## 5. Reading the results

`runs/<experiment>/<model>/seed_<k>/`: `meta.json` (hashes, fit time, `median_best_*`),
`history.csv` (one row per fold), `eval/metrics.json` + `per_station.csv`, `per_climate.csv`,
`per_month.csv` (tables on the main subset). `lw aggregate` columns: `cb_mae_main` (ranking
metric: mean of the 7 test climate types on clean days ≥ 2019) and its `cb_mae_main_std` over
seeds, `mae_main`, `bias_main` (pred − true), `outside_mae_main` (overseas + Corsica, information
only), `cb_mae_clean` (clean days, all years), `cb_mae_all` (every day), and cost:
`fit_time_s`, `predict_ms_per_1k_rows`, `n_parameters`, `flops_per_sample`, `model_size_bytes`
(DEC-029). Compare only rows with the same `folds_fingerprint` and `data_config_hash`; times only
on the same `machine` (warnings tell you otherwise). In the **spatio-temporal** view
`cb_mae_main` equals `cb_mae_clean` by construction: its validation years (2023, 2025) are all
≥ 2019, so only the all-days number differs.

Is B really better than A? `uv run lw compare --a <experiment>[:seed] --b <experiment>[:seed]`
gives B − A on the same days with a 90 % interval (station bootstrap within each climate type);
an interval that contains 0 means "not distinguishable". It needs the OOF files, so compare runs
trained on your machine.
The Montagne type has a single training station: its share of `cb_mae` is noisy.

## 6. Shared tools you may use

- **Feature table** `leafwet.data.build.build_features(bundle, FeatureOptions(...))`: raw inputs
  plus physics, calendar, lags, smoothing, night windows and extra physics, each a switch
  (DEC-054). The original-feature track simply does not use it.
- **Loss and weights** `leafwet.training.objectives`: `lightgbm_objective(params)`,
  `catboost_loss(params)`, `sample_weights(stations, groups, params)`.
- **Hyperparameter search** `lw tune --experiment <name>` (Optuna, DEC-048): add to the
  experiment YAML

```yaml
search:                      # dotted paths under params. only
  params.learning_rate: {type: float, low: 0.02, high: 0.2, log: true}
  params.num_leaves: {type: int, low: 15, high: 127, log: true}
tune: {trials: 30, timeout_minutes: 60}
```

  It runs the same CV as `lw train`, prunes bad trials after a fold, writes
  `runs/<name>/tuning/best.yaml` and `trials.csv` (commit them; `study.db` is ignored), then
  trains the best configuration as a normal run. Running it again resumes the study.

## 7. Networks (PyTorch)

Copy `src/leafwet/models/baseline_mlp.py`: it uses `train_with_checkpoints` (early stopping on
the validation fold, `last.pt` / `best.pt` in `work_dir`, exact resume after a crash, **best
weights restored at the end**). Convert inputs with `leafwet.utils.device.as_float32_tensor`
(MPS has no float64); unsupported MPS operations fall back to the CPU automatically and reports `best_epoch` so the final model knows how many epochs
to train, and counts its parameters and FLOPs with `leafwet.training.torch_cost`. Import `torch`
only in your model module. **macOS:** PyTorch and LightGBM cannot run in
the same process (DEC-026): never import both in one model; ensembles combine saved predictions.

## 8. Tasks of Wednesday 16/12 (DEC-059)

Context: the CV tracks the public leaderboard (CV 2.710 → public 2.690). The final submission
will be an **ensemble** of the best models; a model that errs *differently* from the others
helps it, provided it is not much worse. Everything below runs through the harness exactly
like the other models, so Giovani can re-run and compare it locally without any adaptation.

### Task C (priority) — analog model: k nearest neighbours (owner: colleague 1)

**Idea.** For each day to predict, find the *k* training days (from other stations) whose
weather looks the most like it, and predict the **weighted median** of their `dh`. This is the
"analog method" of meteorology: no fitted parameters, a completely different inductive bias
from the GBDTs and the networks, hence useful diversity for the ensemble.

**Step 1 — branch and files.**

```bash
git checkout main && git pull && git checkout -b exp-<you>-analog-knn
```

Create exactly these files (replace `<you>` by your prefix: `abdel`, `dhruv`, `yanis`):

| File | Content |
|---|---|
| `src/leafwet/models/<you>_analog_knn.py` | the model (step 2) |
| `configs/models/<you>_analog_knn.yaml` | its default parameters (step 3) |
| `configs/experiments/<you>_analog_knn_default.yaml` | one CV run (step 4) |
| `configs/experiments/<you>_analog_knn_tune.yaml` | the Optuna search (step 5) |
| `tests/test_<you>_analog_knn.py` | a small test on synthetic data (step 6) |

No other file may change.

**Step 2 — the model** (`@register("<you>_analog_knn")`, subclass of `BaseModel`, Google
docstrings, type hints). In `fit(train, valid=None, work_dir=None)`:

1. Features: `table = build_features(train, FeatureOptions())` (from `leafwet.data.build`, the
   same table as family B) and keep only the columns listed in `params["features"]` (a list of
   names, step 3). Never use `station_id`, the climate type, `dh` or `h`.
2. Transform: `log1p` on the skewed columns `rr`, `rain_hours`, `hours_since_rain`,
   `rr_lag1` if they are selected.
3. Imputation and scaling **learned on `train` only**: median of each column (store it), then
   mean and standard deviation (store them); missing values → median.
4. Feature weights: multiply each standardised column by the weight of its group
   (`params["group_weights"]`, step 3). The distance between two days then uses these weights.
5. Keep only the rows with a known target: `known = train.daily["dh"].notna()` (the harness
   has already hidden the flagged days and the pre-2018 targets: **do not** filter anything
   yourself).
6. Index them with `sklearn.neighbors.NearestNeighbors(n_neighbors=k, metric=params["metric"],
   algorithm="auto")`; store the target array of those rows.
7. `valid` is not used (no early stopping); accept it and ignore it.
8. Fit the fallback: `self.fallback_ = MonthClimateMedian(prediction_groups()).fit(train.daily)`
   (`leafwet.models.fallback`, `leafwet.data.climate`).

In `predict(bundle)`:

1. Same `build_features` → same columns (`reindex(columns=...)`) → same `log1p`, imputation,
   scaling and weights, **with the values stored in `fit`**.
2. Query the *k* neighbours (in batches of ~5,000 rows to bound memory).
3. Prediction = **weighted median** of the neighbours' `dh` (weights: 1 for `"uniform"`, or
   `1 / (distance + 1e-6)` for `"distance"`). Weighted median, not mean: the metric is the MAE.
   Vectorised recipe: sort each row's targets, cumulate the sorted weights, take the first
   target whose cumulative weight reaches half of the row total.
4. `return self.fallback_.fill(values, bundle.daily.reset_index(drop=True))`; one value per row
   of `bundle.daily`, in the same order. The runner clips to [0, 24].

Also implement `cost_info()` → `{"n_parameters": <stored rows × columns>, "flops_per_sample":
<stored rows × columns>}` (brute-force distance count, an upper bound) and `fit_info()` → `{}`.

**Step 3 — `configs/models/<you>_analog_knn.yaml`** (list every parameter: overrides and the
search can only change existing keys):

```yaml
name: <you>_analog_knn
params:
  n_neighbors: 50
  weighting: distance          # uniform | distance
  metric: euclidean            # euclidean | manhattan
  features: [u9, um, rh90_hours_night, rh90_longest_run, dpd_night_mean, dpd_min, vpd_min,
             rain_hours, hours_since_rain, rr, calm_night_hours, rad_cooling,
             doy_sin, doy_cos, day_length, altitude, latitude, longitude]
  group_weights:               # multiplier of each group of standardised features
    humidity: 1.0              # u9, um, rh90_hours_night, rh90_longest_run, dpd_night_mean, dpd_min, vpd_min
    rain: 1.0                  # rain_hours, hours_since_rain, rr
    night: 1.0                 # calm_night_hours, rad_cooling
    calendar: 1.0              # doy_sin, doy_cos, day_length
    site: 1.0                  # altitude, latitude, longitude
flags: {}
data:
  regime: drop_pre             # same as the GBDT anchors (DEC-052)
  drop_flagged: true
```

Put the column → group mapping in the model module as a constant (a feature absent from the
mapping gets weight 1). Keep the number of columns small (≤ 20): with many columns all
distances look alike and the method degrades.

**Step 4 — first CV run** (`configs/experiments/<you>_analog_knn_default.yaml`):

```yaml
name: <you>_analog_knn_default
model: <you>_analog_knn
seeds: [0]          # the model is deterministic: one seed is enough
view: spatial
```

```bash
uv run lw train --experiment <you>_analog_knn_default
uv run lw compare --a giovani_gbdt_lgbm_s0_best --b <you>_analog_knn_default
```

The second command needs Giovani's OOF files: run only the first one and report the line
`main … | clean … | all days …`. Expected: worse than LightGBM alone (≈ 2.9–3.1 h is fine).

**Step 5 — Optuna search** (`configs/experiments/<you>_analog_knn_tune.yaml`):

```yaml
name: <you>_analog_knn_tune
model: <you>_analog_knn
seeds: [0]
view: spatial
search:
  params.n_neighbors: {type: int, low: 5, high: 300, log: true}
  params.weighting: {type: categorical, choices: [uniform, distance]}
  params.metric: {type: categorical, choices: [euclidean, manhattan]}
  params.group_weights.humidity: {type: float, low: 0.25, high: 3.0, log: true}
  params.group_weights.rain: {type: float, low: 0.25, high: 3.0, log: true}
  params.group_weights.night: {type: float, low: 0.1, high: 3.0, log: true}
  params.group_weights.calendar: {type: float, low: 0.1, high: 3.0, log: true}
  params.group_weights.site: {type: float, low: 0.1, high: 3.0, log: true}
tune: {trials: 60, timeout_minutes: 90, prune: true, seed: 0, startup_trials: 5}
```

```bash
uv run lw tune --experiment <you>_analog_knn_tune
```

It runs the same 5-fold CV, contract and metric as every other model, prunes bad trials after
a fold, writes `runs/<you>_analog_knn_tune/tuning/best.yaml` and trains the best configuration.
The group weights are the "learned distance": they decide which kind of weather similarity
matters. If a trial takes more than ~2 min, reduce the search (fewer neighbours, fewer columns).

**Step 6 — test** (`tests/test_<you>_analog_knn.py`): build a tiny bundle as in
`tests/test_data_build.py` (or with `tests/synthetic.py`), fit, predict, and check that the
predictions have one value per daily row, no NaN, and that with `n_neighbors: 1` a training day
is predicted by its own `dh`. Then `uv run pytest` and
`uv run ruff check . && uv run ruff format --check .` must be green.

**Step 7 — deliver.** Commit by naming the files (never `git add -A`): the five files above
plus `runs/<you>_analog_knn_default` and `runs/<you>_analog_knn_tune` (the `oof/` folders and
`study.db` are ignored automatically). Open a PR and send Giovani the two metric lines and
`best.yaml`. He re-runs the experiment locally (minutes) to put it next to the overnight models
and into the ensemble.

**Rules recap.** No test data (the harness guards it); everything learned (medians, scaling,
neighbour index) is learned in `fit`; never read `data/raw` yourself — `lw train`, `lw tune`
and the bundles they pass you are the only inputs; never change shared code; if something in
the harness blocks you, ask Giovani instead of working around it.

### Task D (optional) — terrain and land-cover descriptors (owner: colleague 2)

**Goal.** Static descriptors of each of the 53 stations that might explain the station-level
error (the largest remaining part of the error): topographic position index (TPI, station
elevation minus the mean elevation within 500 m and within 2 km; negative = valley bottom, where
cold air, fog and dew accumulate), slope, northness (cosine of the aspect), Corine Land Cover
class at the station and share of forest / water within 1 km, distance to the sea and to the
nearest water body.

**Deliver** (by 14:00 Wednesday, otherwise drop it): `scripts/<you>_station_terrain.py` that
downloads the public sources (Copernicus DEM GLO-30, Corine Land Cover 2018, a public
coastline) into `data/external/` (git-ignored) and writes `data/external/station_terrain.csv`
(`station_id` + one column per descriptor, the 53 stations of `train/stations.csv` and
`test/stations.csv` — coordinates only, no measured variable); and a section in
`docs/external_data.md` with each exact URL and version. Giovani integrates it as an optional
feature block (DEC-050 would be revisited). Caveat: with 39 training stations, many static
columns can let a model memorise stations; the spatial CV will tell.

### Task E (optional) — ERA5-Land hourly reanalysis (owner: colleague 3)

**Goal.** Hourly ERA5-Land at the 53 station coordinates, 2015–2026: surface net thermal
radiation (night radiative cooling, the driver of dew), 2 m dew point, skin temperature,
volumetric soil water layer 1 (ERA5-Land has no cloud cover; that would need ERA5 at 0.25°).
The CDS point time-series product is the fastest way.

**Deliver** (hard cut-off 14:00 Wednesday): a download script, the files in `data/external/era5/`
(git-ignored), one CSV per station with UTC timestamps (our mainland clock is UTC; overseas
stations are in local time, DATA_DICTIONARY), and `docs/external_data.md`. Major caveat: the
organisers must be able to download the same files for the final kit; a source that needs a
personal account may make the submission non-reproducible — check this first.
