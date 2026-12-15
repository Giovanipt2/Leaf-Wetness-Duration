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
