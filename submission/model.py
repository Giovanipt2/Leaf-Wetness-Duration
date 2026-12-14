"""Hand-in model for the organisers' code kit (minimal version, step 1.7).

Self-contained on purpose: the organisers run only this folder (``run.py --team submission``)
with ``requirements.txt``, so nothing is imported from the research harness. This first version
only validates the kit contract early (DEC-019, DEC-027); the final model replaces it in Phase 5.

Model: LightGBM (L1 objective) on the raw daily inputs plus latitude, longitude and altitude,
trained on every training station with a fixed number of trees equal to the median best
iteration of the common cross-validation (DEC-025). ``fit`` learns everything from
``train_dir``; ``predict`` only reads ``test_dir`` inputs.
"""

import glob
import os
import random

import lightgbm as lgb
import numpy as np
import pandas as pd

STATION_COLUMN = "station_id"
"""Station identifier column."""

DATE_COLUMN = "date_j"
"""Day column of the distributed files."""

TARGET_COLUMN = "dh"
"""Daily leaf wetness duration (hours)."""

STATION_FEATURES = ["latitude", "longitude", "altitude"]
"""Station descriptors added to the daily inputs."""

NUM_BOOST_ROUND = 701
"""Median best iteration of `baseline_lightgbm` over the 5 CV folds (runs/, DEC-025)."""

LGB_PARAMS = {
    "objective": "l1",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}
"""Same settings as configs/models/baseline_lightgbm.yaml."""

MIN_DH = 0.0
"""Smallest possible prediction (hours)."""

MAX_DH = 24.0
"""Largest possible prediction (hours)."""


def read_daily(folder: str) -> pd.DataFrame:
    """Read every daily file of a data folder and add the station descriptors.

    Args:
        folder: ``train_dir`` or ``test_dir`` (contains ``stations.csv`` and ``daily/``).

    Returns:
        One row per station-day of ``folder/daily``.
    """
    files = sorted(glob.glob(os.path.join(folder, "daily", "*.csv")))
    daily = pd.concat(
        [pd.read_csv(path, dtype={STATION_COLUMN: str}) for path in files], ignore_index=True
    )
    stations = pd.read_csv(os.path.join(folder, "stations.csv"), dtype={STATION_COLUMN: str})
    return daily.merge(stations[[STATION_COLUMN, *STATION_FEATURES]], on=STATION_COLUMN, how="left")


class Model:
    """Model handed in to the organisers (interface of the code kit)."""

    def __init__(self, seed: int = 0) -> None:
        """Create the model.

        Args:
            seed: Seed of every random generator (Python, NumPy, LightGBM).
        """
        self.seed = seed

    def _features(self, daily: pd.DataFrame) -> pd.DataFrame:
        """Select the input columns learned in ``fit`` (missing ones become NaN).

        Args:
            daily: Rows from :func:`read_daily`.

        Returns:
            Feature frame.
        """
        return daily.reindex(columns=self.features_)

    def fit(self, train_dir: str, external_dir: str | None = None) -> "Model":
        """Train on every station-day of ``train_dir`` with a known target.

        Args:
            train_dir: Training data folder.
            external_dir: Unused (no external data yet).

        Returns:
            The fitted model.
        """
        random.seed(self.seed)
        np.random.seed(self.seed)
        daily = read_daily(train_dir)
        daily = daily[daily[TARGET_COLUMN].notna()]
        excluded = {STATION_COLUMN, DATE_COLUMN, TARGET_COLUMN}
        numeric = daily.drop(columns=list(excluded)).select_dtypes("number")
        self.features_ = list(numeric.columns)
        self.fallback_ = float(daily[TARGET_COLUMN].median())
        dataset = lgb.Dataset(numeric, daily[TARGET_COLUMN])
        self.booster_ = lgb.train({**LGB_PARAMS, "seed": self.seed}, dataset, NUM_BOOST_ROUND)
        return self

    def predict(self, test_dir: str, external_dir: str | None = None) -> pd.DataFrame:
        """Predict every station-day of ``test_dir/daily``.

        Args:
            test_dir: Test data folder (inputs only).
            external_dir: Unused (no external data yet).

        Returns:
            Columns ``station_id``, ``date``, ``dh``; dh in [0, 24], no NaN.
        """
        daily = read_daily(test_dir)
        predictions = self.booster_.predict(self._features(daily))
        predictions = np.where(np.isfinite(predictions), predictions, self.fallback_)
        return pd.DataFrame(
            {
                STATION_COLUMN: daily[STATION_COLUMN],
                "date": daily[DATE_COLUMN],
                TARGET_COLUMN: np.clip(predictions, MIN_DH, MAX_DH),
            }
        )
