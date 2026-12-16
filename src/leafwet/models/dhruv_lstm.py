"""36-hour LSTM for daily leaf-wetness duration (Dhruv's experiment).

Each station-day window contains the previous afternoon (12 hours) and the target day (24 hours).
The network predicts one wetness fraction per sequence step; only the final 24 predictions are
supervised and summed to produce the target day's ``dh``.
"""

import os
import tempfile
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
from torch import nn

from leafwet.data.bundle import DataBundle
from leafwet.data.climate import TEST_CLIMATE_GROUPS, load_station_groups
from leafwet.data.constants import (
    DAILY_TARGET,
    DATE_COLUMN,
    HOUR_COLUMN,
    HOUR_START_COLUMN,
    HOURLY_TARGET,
    STATION_COLUMN,
)
from leafwet.data.engineered import engineered_features
from leafwet.models.base import BaseModel
from leafwet.models.registry import register
from leafwet.training.checkpoint import Checkpointer
from leafwet.training.early_stopping import EarlyStopping
from leafwet.training.loop import train_with_checkpoints
from leafwet.training.torch_cost import count_parameters, flops_per_sample
from leafwet.utils.device import resolve_device
from leafwet.utils.log import get_logger
from leafwet.utils.paths import resolve_repo_path

logger = get_logger(__name__)

DEFAULTS: dict[str, Any] = {
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.2,
    "learning_rate": 1e-3,
    "weight_decay": 0.0,
    "daily_loss_weight": 1.0,
    "hourly_loss_weight": 0.1,
    "batch_size": 128,
    "max_epochs": 50,
    "patience": 6,
    "device": "cpu",
    "interpolation_max_gap_hours": 3,
    "balance_weight": 0.0,
    "router_hidden_size": 64,
    "router_temperature": 1.0,
    "expert_aux_loss_weight": 0.0,
    "other_climate_loss_weight": 0.25,
}
"""Hyperparameters; the checked-in model YAML is the experiment's source of settings."""

MIN_STD = 1e-6
HOURS_PER_DAY = 24
HISTORY_HOURS = 12
WINDOW_HOURS = HISTORY_HOURS + HOURS_PER_DAY
DEFAULT_MAX_GAP_HOURS = 3
EXCLUDED_HOURLY_COLUMNS = {STATION_COLUMN, DATE_COLUMN, HOUR_START_COLUMN, HOURLY_TARGET}
STATIC_FEATURES = ("latitude", "longitude", "altitude")
N_EXPERTS = 3
CLIMATE_FEATURE_TYPES = tuple(str(value) for value in range(1, 9)) + ("outside",)
COAST_DISTANCE_PATH = "configs/station_coast_distance.csv"

# The 14 test stations' types are given in the hackathon subject. The 39 training-station types
# come from the checked-in Joly et al. raster lookup (configs/stations_climate.yaml).
TEST_STATION_CLIMATES = {
    "39130003": "1",
    "63189002": "1",
    "68028003": "2",
    "88304005": "2",
    "61328003": "3",
    "80557001": "3",
    "35240002": "4",
    "49215002": "4",
    "29179002": "5",
    "17353002": "5",
    "31035002": "7",
    "24340001": "7",
    "84007004": "8",
    "11170004": "8",
}


def _binary_geographic_feature_indices(feature_names: list[str]) -> np.ndarray:
    """Return binary climate/coast flag columns that must stay on their 0/1 scale."""
    return np.asarray(
        [
            index
            for index, name in enumerate(feature_names)
            if name.startswith("geo_climate_") or name.startswith("geo_within_")
        ],
        dtype=int,
    )


def _column_medians(values: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    """Return a finite median per column, using fallback (then zero) for empty columns."""
    medians = np.zeros(values.shape[1], dtype=np.float32)
    for column in range(values.shape[1]):
        finite = values[:, column][np.isfinite(values[:, column])]
        if len(finite):
            medians[column] = np.median(finite)
        elif fallback is not None:
            medians[column] = fallback[column]
    return medians


def _climate_station_weights(
    station_ids: np.ndarray,
    climate_types: np.ndarray,
    other_climate_weight: float = 0.0,
) -> np.ndarray:
    """Weight rows equally by test climate, station within climate, and day within station.

    Climate types outside the leaderboard's seven types share ``other_climate_weight`` total
    mass. The returned weights are normalized to mean one for stable loss scaling.
    """
    station_ids = np.asarray(station_ids, dtype=str)
    climate_types = np.asarray(climate_types, dtype=str)
    weights = np.zeros(len(station_ids), dtype=np.float64)
    if not len(station_ids):
        return weights

    climates = np.unique(climate_types)
    test_climates = [climate for climate in TEST_CLIMATE_GROUPS if climate in climates]
    other_climates = [climate for climate in climates if climate not in TEST_CLIMATE_GROUPS]
    group_mass = 1.0 / max(len(test_climates), 1)
    for climate in climates:
        climate_mask = climate_types == climate
        stations = np.unique(station_ids[climate_mask])
        if climate in TEST_CLIMATE_GROUPS:
            mass = group_mass
        else:
            mass = other_climate_weight / max(len(other_climates), 1)
        for station in stations:
            station_mask = climate_mask & (station_ids == station)
            weights[station_mask] = mass / (len(stations) * station_mask.sum())

    mean_weight = weights.mean()
    if mean_weight <= 0.0:
        return np.ones(len(station_ids), dtype=np.float64)
    return weights / mean_weight


def _interpolate_short_gaps(
    hourly: pd.DataFrame, columns: list[str], max_gap_hours: int
) -> pd.DataFrame:
    """Linearly fill short interior sensor gaps within contiguous hourly station blocks.

    Gaps longer than ``max_gap_hours`` are left missing for climate-region imputation. Missing
    timestamps and year breaks split blocks, so interpolation never bridges them.
    """
    ordered = hourly.sort_values([STATION_COLUMN, HOUR_START_COLUMN]).reset_index(drop=True).copy()
    if not columns or ordered.empty:
        return ordered

    station = ordered[STATION_COLUMN].to_numpy()
    starts = ordered[HOUR_START_COLUMN]
    delta = starts.groupby(ordered[STATION_COLUMN], sort=False).diff()
    new_block = (station[1:] != station[:-1]) | (
        delta.iloc[1:].to_numpy() != np.timedelta64(1, "h")
    )
    block_ids = np.r_[0, np.cumsum(new_block)]
    # pandas may expose a read-only view here; interpolation edits this array in place.
    values = ordered[columns].to_numpy(dtype=np.float32, copy=True)
    values[~np.isfinite(values)] = np.nan

    for positions in pd.Series(block_ids).groupby(block_ids, sort=False).indices.values():
        block_values = values[positions]
        for column in range(block_values.shape[1]):
            series = pd.Series(block_values[:, column])
            missing = series.isna().to_numpy()
            if not missing.any():
                continue
            interpolated = series.interpolate(method="linear", limit_area="inside")
            gap_starts = np.flatnonzero(missing & ~np.r_[False, missing[:-1]])
            gap_ends = np.flatnonzero(missing & ~np.r_[missing[1:], False]) + 1
            for start, end in zip(gap_starts, gap_ends, strict=True):
                if end - start <= max_gap_hours and start > 0 and end < len(series):
                    block_values[start:end, column] = interpolated.iloc[start:end].to_numpy()
        values[positions] = block_values

    ordered.loc[:, columns] = values
    return ordered


class HourlyExpert(nn.Module):
    """One recurrent expert mapping a 36-step sequence to bounded hourly wetness."""

    def __init__(
        self, input_size: int, hidden_size: int, num_layers: int, dropout: float
    ) -> None:
        """Initialize an independent recurrent expert and its hourly prediction head."""
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return shape ``(batch, 36)`` with one wetness prediction per sequence step."""
        sequence, _ = self.lstm(x)
        return torch.sigmoid(self.output(sequence).squeeze(-1))


class HourlyLSTM(nn.Module):
    """Single LSTM or three-expert soft mixture with a weather-aware router."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        use_moe: bool,
        router_hidden_size: int = 64,
        router_temperature: float = 1.0,
        per_hour_router: bool = False,
    ) -> None:
        """Create one recurrent model, or three experts with a weather-aware router."""
        super().__init__()
        self.use_moe = use_moe
        self.per_hour_router = per_hour_router
        if router_temperature <= 0:
            raise ValueError("router_temperature must be positive")
        self.router_temperature = router_temperature
        self.experts = nn.ModuleList(
            [
                HourlyExpert(input_size, hidden_size, num_layers, dropout)
                for _ in range(N_EXPERTS if use_moe else 1)
            ]
        )
        if use_moe:
            # Per-hour routing can react to within-day weather transitions; daily routing uses
            # sequence summaries. Coordinates/altitude provide context, never climate/station ID.
            router_size = (
                input_size + len(STATIC_FEATURES)
                if per_hour_router
                else 2 * input_size + len(STATIC_FEATURES)
            )
            self.router = nn.Sequential(
                nn.Linear(router_size, router_hidden_size),
                nn.ReLU(),
                nn.Linear(router_hidden_size, N_EXPERTS),
            )
            # Start all experts on equal footing instead of giving one a random initial lead.
            nn.init.zeros_(self.router[-1].weight)
            nn.init.zeros_(self.router[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        static: torch.Tensor | None = None,
        return_gates: bool = False,
        return_experts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Return hourly predictions, and optionally the per-day expert weights."""
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-1)
        if not self.use_moe:
            prediction = expert_outputs.squeeze(-1)
            if return_gates:
                gates = prediction.new_ones((len(prediction), 1))
                if return_experts:
                    return prediction, gates, expert_outputs
                return prediction, gates
            if return_experts:
                return prediction, expert_outputs
            return prediction

        if static is None:
            static = x.new_zeros((len(x), len(STATIC_FEATURES)))
        if self.per_hour_router:
            router_input = torch.cat([x, static[:, None, :].expand(-1, x.shape[1], -1)], dim=-1)
            logits = self.router(router_input)
        else:
            sequence_summary = torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=-1)
            router_input = torch.cat([sequence_summary, static], dim=-1)
            logits = self.router(router_input)[:, None, :]
        gates = torch.softmax(logits / self.router_temperature, dim=-1)
        prediction = (expert_outputs * gates).sum(dim=-1)
        if return_gates and return_experts:
            return prediction, gates, expert_outputs
        if return_gates:
            return prediction, gates
        if return_experts:
            return prediction, expert_outputs
        return prediction


@register("dhruv_lstm")
class LSTMModel(BaseModel):
    """Predict hourly ``h`` with a 36-hour LSTM or three-expert MoE."""

    def _param(self, key: str) -> Any:
        return self.params.get(key, DEFAULTS[key])

    def _climate_types(self, station_ids: np.ndarray) -> np.ndarray:
        """Look up Joly climate types without passing the type itself to the network."""
        groups = load_station_groups()
        groups.update(TEST_STATION_CLIMATES)
        return np.asarray([groups.get(str(station), "outside") for station in station_ids])

    def _raw_arrays(
        self, bundle: DataBundle
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[str],
        np.ndarray,
        np.ndarray,
    ]:
        """Build one 36-hour window per daily row, aligned to the target date.

        Steps 1–12 are heure 13–24 from the previous day (12:00–24:00); steps 13–36 are
        heure 1–24 from the target day. Only weather inputs are interpolated; the target ``h`` is
        never imputed. Missing hours remain marked absent and are filled later from training-only
        climate-region medians.
        """
        daily = bundle.daily.reset_index(drop=True)
        hourly = bundle.hourly.copy()
        if HOUR_COLUMN not in hourly or HOUR_START_COLUMN not in hourly:
            raise ValueError(f"hourly data must include {HOUR_COLUMN!r} and {HOUR_START_COLUMN!r}")
        hourly_features = sorted(
            column
            for column in hourly.select_dtypes(include="number").columns
            if column not in EXCLUDED_HOURLY_COLUMNS and column != HOUR_COLUMN
        )
        hourly = _interpolate_short_gaps(
            hourly, hourly_features, int(self._param("interpolation_max_gap_hours"))
        )
        feature_bundle = DataBundle(daily=bundle.daily, hourly=hourly, stations=bundle.stations)

        context = pd.DataFrame(index=daily.index)
        if self.flags.get("engineered_context", True):
            context = engineered_features(feature_bundle).reset_index(drop=True)
            context.columns = [f"daily_{column}" for column in context.columns]

        station_ids = daily[STATION_COLUMN].astype(str).to_numpy()
        if self.flags.get("climate_region_feature", False):
            climate_types = self._climate_types(station_ids)
            for climate in CLIMATE_FEATURE_TYPES:
                context[f"geo_climate_{climate}"] = (
                    climate_types == climate
                ).astype(np.float32)

        if self.flags.get("coast_distance_feature", False):
            coast_path = resolve_repo_path(COAST_DISTANCE_PATH)
            coast_table = pd.read_csv(coast_path, dtype={STATION_COLUMN: str})
            if coast_table[STATION_COLUMN].duplicated().any():
                raise ValueError(f"duplicate station ids in {coast_path}")
            coast_lookup = coast_table.set_index(STATION_COLUMN)["distance_to_coast_km"]
            coast_distance = pd.Series(station_ids).map(coast_lookup).to_numpy(dtype=float)
            if not np.isfinite(coast_distance).all():
                missing_stations = np.unique(station_ids[~np.isfinite(coast_distance)]).tolist()
                raise ValueError(
                    "coast distance is missing for station ids: "
                    + ", ".join(missing_stations)
                )
            context["geo_log_coast_distance"] = np.log1p(coast_distance)
            context["geo_within_25km_coast"] = (coast_distance <= 25.0).astype(np.float32)
            context["geo_within_100km_coast"] = (coast_distance <= 100.0).astype(np.float32)

        context_names = list(context.columns)
        feature_names = [
            *[f"hourly_{column}" for column in hourly_features],
            "hour_sin",
            "hour_cos",
            "hour_present",
            *context_names,
        ]

        n_days = len(daily)
        x = np.full((n_days, WINDOW_HOURS, len(feature_names)), np.nan, dtype=np.float32)
        y_hour = np.full((n_days, WINDOW_HOURS), np.nan, dtype=np.float32)
        y_daily = daily[DAILY_TARGET].to_numpy(dtype=np.float32)
        present = np.zeros((n_days, WINDOW_HOURS), dtype=bool)

        # The sequence slots retain the original heure value: 13..24, then 1..24.
        sequence_hours = np.r_[np.arange(13, 25), np.arange(1, 25)]
        angle = 2.0 * np.pi * sequence_hours / HOURS_PER_DAY
        x[:, :, len(hourly_features)] = np.sin(angle)[None, :]
        x[:, :, len(hourly_features) + 1] = np.cos(angle)[None, :]
        x[:, :, len(hourly_features) + 2] = 0.0

        day_keys = list(zip(daily[STATION_COLUMN].astype(str), daily[DATE_COLUMN], strict=True))
        day_index = {key: index for index, key in enumerate(day_keys)}
        context_values = context.to_numpy(dtype=np.float32) if context_names else None
        context_start = len(hourly_features) + 3
        if context_values is not None:
            for row, (station_id, date) in enumerate(day_keys):
                previous = day_index.get((station_id, date - pd.Timedelta(days=1)))
                if previous is not None:
                    x[row, :HISTORY_HOURS, context_start:] = context_values[previous]
                x[row, HISTORY_HOURS:, context_start:] = context_values[row]

        # Group once by station-day, then place observed input rows in their sequence slots.
        hour_groups = hourly.groupby([STATION_COLUMN, DATE_COLUMN], sort=False).indices
        hour_values = hourly[hourly_features].to_numpy(dtype=np.float32)
        hours = hourly[HOUR_COLUMN].to_numpy(dtype=int)
        hourly_y = (
            hourly[HOURLY_TARGET].to_numpy(dtype=np.float32)
            if HOURLY_TARGET in hourly
            else np.full(len(hourly), np.nan, dtype=np.float32)
        )

        for target_row, (station_id, date) in enumerate(day_keys):
            previous_rows = hour_groups.get((station_id, date - pd.Timedelta(days=1)))
            if previous_rows is not None:
                previous_hours = hours[previous_rows]
                keep = (previous_hours >= 13) & (previous_hours <= 24)
                rows = previous_rows[keep]
                slots = previous_hours[keep] - 13
                x[target_row, slots, : len(hourly_features)] = hour_values[rows]
                x[target_row, slots, len(hourly_features) + 2] = 1.0
                present[target_row, slots] = True

            current_rows = hour_groups.get((station_id, date))
            if current_rows is not None:
                current_hours = hours[current_rows]
                keep = (current_hours >= 1) & (current_hours <= HOURS_PER_DAY)
                rows = current_rows[keep]
                slots = HISTORY_HOURS + current_hours[keep] - 1
                x[target_row, slots, : len(hourly_features)] = hour_values[rows]
                x[target_row, slots, len(hourly_features) + 2] = 1.0
                present[target_row, slots] = True
                y_hour[target_row, slots] = hourly_y[rows]

        station_metadata = bundle.stations.set_index(STATION_COLUMN).reindex(station_ids)
        static = station_metadata.reindex(columns=STATIC_FEATURES).to_numpy(dtype=np.float32)
        return x, y_hour, y_daily, present, feature_names, station_ids, static

    def _impute(self, x: np.ndarray, climate_types: np.ndarray) -> np.ndarray:
        """Fill missing values using training-fitted climate medians, then global fallback."""
        values = x.copy()
        for row, climate in enumerate(climate_types):
            medians = self.climate_medians_.get(str(climate), self.global_medians_)
            values[row] = np.where(np.isfinite(values[row]), values[row], medians[None, :])
        return values

    def _encode(self, x: np.ndarray, climate_types: np.ndarray) -> torch.Tensor:
        """Impute by climate and standardize with statistics learned from training only."""
        values = self._impute(x, climate_types)
        values = (values - self.means_[None, None, :]) / self.stds_[None, None, :]
        return torch.from_numpy(values.astype(np.float32)).to(self.device_)

    def _encode_static(self, static: np.ndarray) -> torch.Tensor:
        """Impute and standardize coordinates/altitude using training-station statistics."""
        values = np.where(np.isfinite(static), static, self.static_medians_[None, :])
        values = (values - self.static_means_[None, :]) / self.static_stds_[None, :]
        return torch.from_numpy(values.astype(np.float32)).to(self.device_)

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Fit hourly targets; early-stop on daily MAE for the target day's summed outputs."""
        self.device_ = resolve_device(self._param("device"))
        (
            x_train_raw,
            y_hour_raw,
            y_daily_raw,
            present,
            self.feature_names_,
            station_ids,
            static_train_raw,
        ) = self._raw_arrays(train)
        train_climates = self._climate_types(station_ids)
        known_daily = np.isfinite(y_daily_raw)
        if not known_daily.any():
            raise ValueError("training bundle contains no known daily dh targets")

        x_train_raw = x_train_raw[known_daily]
        y_hour_raw = y_hour_raw[known_daily]
        y_daily_raw = y_daily_raw[known_daily]
        present = present[known_daily]
        train_climates = train_climates[known_daily]
        station_ids = station_ids[known_daily]
        static_train_raw = static_train_raw[known_daily]
        balanced_objective = bool(self.flags.get("climate_balanced_objective", False))
        if balanced_objective:
            train_weights_np = _climate_station_weights(
                station_ids,
                train_climates,
                other_climate_weight=float(self._param("other_climate_loss_weight")),
            )
        else:
            train_weights_np = np.ones(len(station_ids), dtype=np.float64)

        observed_values = x_train_raw[present]
        self.global_medians_ = _column_medians(observed_values)
        self.climate_medians_ = {}
        for climate in np.unique(train_climates):
            if climate == "outside":
                continue
            sample_mask = np.repeat(train_climates == climate, WINDOW_HOURS) & present.ravel()
            self.climate_medians_[str(climate)] = _column_medians(
                x_train_raw.reshape(-1, x_train_raw.shape[-1])[sample_mask],
                fallback=self.global_medians_,
            )

        filled_train = self._impute(x_train_raw, train_climates)
        self.means_ = filled_train.reshape(-1, filled_train.shape[-1]).mean(axis=0)
        self.stds_ = np.maximum(
            filled_train.reshape(-1, filled_train.shape[-1]).std(axis=0), MIN_STD
        )
        # A climate can be completely absent from a spatial training fold. Scaling a
        # held-out 1 by that column's near-zero training std would create an enormous value.
        binary_geo = _binary_geographic_feature_indices(self.feature_names_)
        self.means_[binary_geo] = 0.0
        self.stds_[binary_geo] = 1.0
        x_train = self._encode(x_train_raw, train_climates)
        station_table = train.stations.reindex(columns=STATIC_FEATURES)
        station_values = station_table.to_numpy(dtype=np.float32)
        self.static_medians_ = _column_medians(station_values)
        station_filled = np.where(
            np.isfinite(station_values), station_values, self.static_medians_[None, :]
        )
        self.static_means_ = station_filled.mean(axis=0)
        self.static_stds_ = np.maximum(station_filled.std(axis=0), MIN_STD)
        static_train = self._encode_static(static_train_raw)
        train_weights = torch.as_tensor(train_weights_np, dtype=torch.float32, device=self.device_)
        y_hour = torch.from_numpy(y_hour_raw).to(self.device_)
        y_mask = torch.isfinite(y_hour)
        y_daily = torch.from_numpy(y_daily_raw).to(self.device_)
        # Bad sensor readings above one hour are excluded from hourly supervision. The daily
        # target still contributes to the aggregate loss, as in the original experiment.
        y_mask &= y_hour.ge(0.0) & y_hour.le(1.0)
        y_hour = torch.nan_to_num(y_hour, nan=0.0).clamp(0.0, 1.0)

        if valid is not None:
            (
                x_valid_raw,
                _,
                y_valid_raw,
                _,
                _,
                valid_station_ids,
                static_valid_raw,
            ) = self._raw_arrays(valid)
            valid_climates = self._climate_types(valid_station_ids)
            valid_known = np.isfinite(y_valid_raw)
            x_valid = self._encode(x_valid_raw[valid_known], valid_climates[valid_known])
            static_valid = self._encode_static(static_valid_raw[valid_known])
            y_valid = torch.from_numpy(y_valid_raw[valid_known]).to(self.device_)
            if balanced_objective:
                valid_weights_np = _climate_station_weights(
                    valid_station_ids[valid_known],
                    valid_climates[valid_known],
                )
            else:
                valid_weights_np = np.ones(int(valid_known.sum()), dtype=np.float64)
            valid_weights = torch.as_tensor(
                valid_weights_np, dtype=torch.float32, device=self.device_
            )

        self.use_moe_ = bool(self.flags.get("use_moe", False))
        self.net_ = HourlyLSTM(
            input_size=len(self.feature_names_),
            hidden_size=int(self._param("hidden_size")),
            num_layers=int(self._param("num_layers")),
            dropout=float(self._param("dropout")),
            use_moe=self.use_moe_,
            router_hidden_size=int(self._param("router_hidden_size")),
            router_temperature=float(self._param("router_temperature")),
            per_hour_router=bool(self.flags.get("per_hour_router", False)),
        ).to(self.device_)
        optimizer = torch.optim.Adam(
            self.net_.parameters(),
            lr=float(self._param("learning_rate")),
            weight_decay=float(self._param("weight_decay")),
        )
        batch_size = int(self._param("batch_size"))
        daily_weight = float(self._param("daily_loss_weight"))
        hourly_weight = float(self._param("hourly_loss_weight"))
        balance_weight = float(self._param("balance_weight"))
        expert_aux_weight = float(self._param("expert_aux_loss_weight"))
        last_loss = {"value": float("inf")}

        def weighted_l1(
            prediction: torch.Tensor,
            target: torch.Tensor,
            weights: torch.Tensor,
            mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            absolute_error = (prediction - target).abs()
            expanded_weights = weights
            while expanded_weights.ndim < absolute_error.ndim:
                expanded_weights = expanded_weights.unsqueeze(-1)
            if mask is not None:
                absolute_error = absolute_error[mask]
                expanded_weights = expanded_weights.expand_as(prediction)[mask]
            else:
                expanded_weights = expanded_weights.expand_as(absolute_error)
            return (absolute_error * expanded_weights).sum() / expanded_weights.sum().clamp_min(
                MIN_STD
            )

        def loss_for(indices: torch.Tensor) -> torch.Tensor:
            if self.use_moe_:
                sequence_predictions, gates, expert_outputs = self.net_(
                    x_train[indices],
                    static_train[indices],
                    return_gates=True,
                    return_experts=True,
                )
            else:
                sequence_predictions = self.net_(x_train[indices], static_train[indices])
                gates = None
                expert_outputs = None
            predictions = sequence_predictions[:, HISTORY_HOURS:]
            masks = y_mask[indices, HISTORY_HOURS:]
            targets = y_hour[indices, HISTORY_HOURS:]
            sample_weights = train_weights[indices]
            if masks.any():
                hourly_loss = weighted_l1(predictions, targets, sample_weights, masks)
            else:
                hourly_loss = predictions.sum() * 0.0
            daily_prediction = predictions.sum(dim=1).clamp(0.0, 24.0)
            daily_loss = weighted_l1(daily_prediction, y_daily[indices], sample_weights)
            loss = daily_weight * daily_loss + hourly_weight * hourly_loss
            if expert_outputs is not None and expert_aux_weight > 0.0:
                expert_daily = expert_outputs[:, HISTORY_HOURS:, :].sum(dim=1).clamp(0.0, 24.0)
                expert_targets = y_daily[indices, None].expand_as(expert_daily)
                aux_weights = sample_weights[:, None].expand_as(expert_daily)
                auxiliary_loss = (
                    (expert_daily - expert_targets).abs() * aux_weights
                ).sum() / (aux_weights.sum().clamp_min(MIN_STD))
                loss = loss + expert_aux_weight * auxiliary_loss
            if gates is not None and balance_weight > 0.0:
                average_gates = gates.reshape(-1, N_EXPERTS).mean(dim=0)
                balance = N_EXPERTS * average_gates.square().sum() - 1.0
                loss = loss + balance_weight * balance
            return loss

        def train_one_epoch(epoch: int) -> float:
            order = torch.randperm(len(x_train), device=self.device_)
            losses = []
            for start in range(0, len(order), batch_size):
                indices = order[start : start + batch_size]
                optimizer.zero_grad()
                loss = loss_for(indices)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            last_loss["value"] = float(np.mean(losses))
            return last_loss["value"]

        def evaluate() -> float:
            if valid is None:
                return last_loss["value"]
            self.net_.eval()
            with torch.no_grad():
                prediction = self.net_(x_valid, static_valid)[:, HISTORY_HOURS:].sum(dim=1)
                prediction = prediction.clamp(0.0, 24.0)
                return weighted_l1(prediction, y_valid, valid_weights).item()

        patience = (
            int(self._param("patience"))
            if valid is not None
            else int(self._param("max_epochs"))
        )
        with tempfile.TemporaryDirectory() as scratch:
            result = train_with_checkpoints(
                self.net_,
                optimizer,
                train_one_epoch,
                evaluate,
                max_epochs=int(self._param("max_epochs")),
                early_stopping=EarlyStopping(patience=patience),
                checkpointer=Checkpointer(work_dir if work_dir is not None else scratch),
                on_epoch_end=lambda row, history: logger.debug("epoch %s", row),
            )
        self.best_epoch_ = result.best_epoch + 1
        self.epochs_run_ = result.epochs_run
        if self.use_moe_:
            self.gate_subset_ = "valid" if valid is not None else "train"
            gate_x = x_valid if valid is not None else x_train
            gate_static = static_valid if valid is not None else static_train
            gate_sums = torch.zeros(N_EXPERTS, device=self.device_)
            gate_top_sums = torch.zeros(N_EXPERTS, device=self.device_)
            gate_entropy_sum = 0.0
            gate_count = 0
            self.net_.eval()
            with torch.no_grad():
                for start in range(0, len(gate_x), batch_size):
                    _, gates = self.net_(
                        gate_x[start : start + batch_size],
                        gate_static[start : start + batch_size],
                        return_gates=True,
                    )
                    flat_gates = gates.reshape(-1, N_EXPERTS)
                    steps_per_day = gates.shape[1]
                    gate_sums += flat_gates.mean(dim=0) * len(gates)
                    top_counts = torch.bincount(
                        flat_gates.argmax(dim=1), minlength=N_EXPERTS
                    ).to(gates.dtype)
                    gate_top_sums += top_counts / steps_per_day
                    entropy = -(
                        gates.clamp_min(MIN_STD) * gates.clamp_min(MIN_STD).log()
                    ).sum(dim=-1)
                    gate_entropy_sum += float(entropy.mean(dim=1).sum().item())
                    gate_count += len(gates)
            self.mean_gate_usage_ = (gate_sums / max(gate_count, 1)).cpu().tolist()
            self.top_gate_usage_ = (gate_top_sums / max(gate_count, 1)).cpu().tolist()
            self.normalized_gate_entropy_ = gate_entropy_sum / max(gate_count, 1) / np.log(
                N_EXPERTS
            )
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Sum the final 24 hourly predictions for each daily row."""
        x_raw, _, _, _, _, station_ids, static_raw = self._raw_arrays(bundle)
        climate_types = self._climate_types(station_ids)
        self.net_.eval()
        with torch.no_grad():
            prediction = self.net_(
                self._encode(x_raw, climate_types), self._encode_static(static_raw)
            )[:, HISTORY_HOURS:].sum(dim=1)
        return prediction.cpu().numpy().astype(float).clip(0.0, 24.0)

    def fit_info(self) -> dict[str, Any]:
        """Return training progress and average validation gate use for the MoE."""
        info: dict[str, Any] = {"best_epoch": self.best_epoch_, "epochs_run": self.epochs_run_}
        if self.use_moe_:
            info.update(
                {
                    f"mean_gate_{self.gate_subset_}_expert_{expert + 1}": weight
                    for expert, weight in enumerate(self.mean_gate_usage_)
                }
            )
            info.update(
                {
                    f"top_gate_{self.gate_subset_}_expert_{expert + 1}": weight
                    for expert, weight in enumerate(self.top_gate_usage_)
                }
            )
            info[f"normalized_gate_entropy_{self.gate_subset_}"] = (
                self.normalized_gate_entropy_
            )
        return info

    def cost_info(self) -> dict[str, float | int | None]:
        """Estimate parameter count and per-sample compute for the fitted network."""
        example = torch.zeros(1, WINDOW_HOURS, len(self.feature_names_), device=self.device_)
        return {
            "n_parameters": count_parameters(self.net_),
            "flops_per_sample": flops_per_sample(self.net_, example),
        }
