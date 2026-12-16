"""Multi-scale FiLM-conditioned 1D TCN for hourly and daily leaf-wetness duration."""

import math
import os
import tempfile
from collections.abc import Callable
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from torch import nn

from leafwet.data.bundle import DataBundle
from leafwet.data.climate import load_station_groups, prediction_groups
from leafwet.data.constants import (
    DAILY_TARGET,
    DATE_COLUMN,
    HOUR_COLUMN,
    HOUR_START_COLUMN,
    HOURLY_TARGET,
    STATION_COLUMN,
)
from leafwet.data.engineered import (
    CALM_WIND_MS,
    DAYS_PER_YEAR,
    DEW_MAX_DEPRESSION,
    DEW_WIND_MS,
    KMH_PER_MS,
    NIGHT_END_HOUR,
    NIGHT_MAX_RG,
    NIGHT_START_HOUR,
    day_length,
    dew_point,
    engineered_features,
    vapour_pressure_deficit,
)
from leafwet.models.base import BaseModel
from leafwet.models.dhruv_lstm import (
    EXCLUDED_HOURLY_COLUMNS,
    HOURS_PER_DAY,
    MIN_STD,
    TEST_STATION_CLIMATES,
    _climate_station_weights,
    _column_medians,
    _interpolate_short_gaps,
)
from leafwet.models.fallback import MonthClimateMedian
from leafwet.models.registry import register
from leafwet.training.checkpoint import Checkpointer
from leafwet.training.early_stopping import EarlyStopping
from leafwet.training.loop import train_with_checkpoints
from leafwet.training.torch_cost import count_parameters, flops_per_sample
from leafwet.utils.device import resolve_device
from leafwet.utils.log import get_logger

logger = get_logger(__name__)

DEFAULTS: dict[str, Any] = {
    "history_hours": 24,
    "hidden_channels": 96,
    "cond_dim": 48,
    "daily_hidden_dim": 96,
    "kernel_size": 3,
    "dilations": [1, 2, 4, 8],
    "dropout": 0.2,
    "learning_rate": 1e-3,
    "min_learning_rate": 1e-5,
    "weight_decay": 1e-4,
    "grad_clip_norm": 1.0,
    "daily_loss_weight": 1.0,
    "hourly_sum_loss_weight": 0.25,
    "hourly_loss_weight": 0.15,
    "hourly_bce_weight": 0.1,
    "daily_bce_weight": 0.1,
    "max_daily_delta": 6.0,
    "wet_epsilon": 0.05,
    "wet_probability_threshold": 0.0,
    "tune_wet_probability_threshold": False,
    "threshold_grid_step": 0.025,
    "batch_size": 128,
    "max_epochs": 60,
    "patience": 10,
    "device": "auto",
    "interpolation_max_gap_hours": 3,
    "other_climate_loss_weight": 0.25,
}
"""Default hyperparameters for the multi-scale FiLM 1D TCN."""

SKEWED_HOURLY_COLUMNS = frozenset({"rr", "rg", "par_h", "vt", "vx"})
"""Non-negative hourly columns compressed with log1p before standardization (DEC-044)."""

HOURLY_MISSING_INDICATORS = ("t", "u", "i5", "rr", "rg", "vt")
"""Hourly sensors that receive explicit missingness mask channels."""

SKEWED_DAILY_COLUMNS = frozenset(
    {
        "rr",
        "rrx",
        "rg",
        "par",
        "etpp",
        "v",
        "vx",
        "vet",
        "vnet",
        "vnt",
        "vnwt",
        "vset",
        "vst",
        "vswt",
        "vwt",
    }
)
"""Non-negative daily columns compressed with log1p before standardization."""

CYCLIC_DAILY_HOURS = ("itn", "itx", "iun", "iux", "ivx", "irrx")
"""Daily decimal-hour columns encoded on the 24h unit circle."""

SKEWED_ENGINEERED_COLUMNS = frozenset({"hours_since_rain", "rr_lag1", "rr_ewm_prev"})
"""Skewed engineered daily features compressed with log1p."""

DAILY_MISSING_INDICATORS = ("i1n", "s1n", "s5m", "etpp", "rr", "tm", "um")
"""Key daily inputs that receive explicit missingness indicators."""

NON_INPUT_DAILY_COLUMNS = frozenset({STATION_COLUMN, DATE_COLUMN, DAILY_TARGET})
"""Daily columns that are never passed as model inputs."""


def _group_norm(channels: int) -> nn.GroupNorm:
    """Return a batch-size-independent GroupNorm compatible with any channel width."""
    groups = math.gcd(channels, 8)
    return nn.GroupNorm(num_groups=max(groups, 1), num_channels=channels)


def _unscaled_channel_indices(names: list[str], prefixes: tuple[str, ...]) -> np.ndarray:
    """Return indices of bounded/binary channels that should stay on their natural scale."""
    exact = {"hour_sin", "hour_cos", "hour_present", "is_target_day", "irrx_no_rain"}
    return np.asarray(
        [
            index
            for index, name in enumerate(names)
            if name in exact or any(name.startswith(prefix) for prefix in prefixes)
        ],
        dtype=int,
    )


def _hourly_hours_since_rain(hourly: pd.DataFrame, is_rain: np.ndarray) -> np.ndarray:
    """Compute causal hours since rain inside contiguous 1-hour station blocks (DEC-012)."""
    if hourly.empty:
        return np.empty(0, dtype=np.float32)
    station = hourly[STATION_COLUMN].to_numpy()
    starts = hourly[HOUR_START_COLUMN]
    step = starts.diff().to_numpy()
    new_block = np.ones(len(hourly), dtype=bool)
    new_block[1:] = (station[1:] != station[:-1]) | (step[1:] != np.timedelta64(1, "h"))
    block = np.cumsum(new_block)
    last_rain = starts.where(is_rain).groupby(block).ffill()
    elapsed = ((starts - last_rain) / pd.Timedelta(hours=1)).to_numpy(dtype=np.float32)
    return np.log1p(np.clip(elapsed, 0.0, None))


def _contiguous_1h_diff(hourly: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    """Compute 1-hour finite differences without crossing station or time gaps."""
    out = np.full(len(values), np.nan, dtype=np.float32)
    if len(values) < 2:
        return out
    station = hourly[STATION_COLUMN].to_numpy()
    step = hourly[HOUR_START_COLUMN].diff().to_numpy()
    contiguous = (station[1:] == station[:-1]) & (step[1:] == np.timedelta64(1, "h"))
    diff = values[1:] - values[:-1]
    out[1:] = np.where(contiguous, diff, np.nan)
    return out


class InceptionStem1D(nn.Module):
    """Multi-scale parallel 1D convolution stem (1h, 3h, 7h, 15h receptive fields)."""

    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        """Initialize parallel temporal branches and residual pointwise projection."""
        super().__init__()
        branch_channels = max(4, hidden_channels // 4)
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(in_channels, branch_channels, kernel_size=1),
                nn.Conv1d(in_channels, branch_channels, kernel_size=3, padding=1),
                nn.Conv1d(in_channels, branch_channels, kernel_size=7, padding=3),
                nn.Conv1d(in_channels, branch_channels, kernel_size=15, padding=7),
            ]
        )
        total_channels = 4 * branch_channels
        self.norm1 = _group_norm(total_channels)
        self.proj = nn.Conv1d(total_channels, hidden_channels, kernel_size=1)
        self.norm2 = _group_norm(hidden_channels)
        self.shortcut = nn.Conv1d(in_channels, hidden_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform ``(batch, in_channels, T)`` into ``(batch, hidden_channels, T)``."""
        multi = torch.cat([branch(x) for branch in self.branches], dim=1)
        out = functional.gelu(self.norm1(multi))
        out = self.norm2(self.proj(out))
        return functional.gelu(out + self.shortcut(x))


class DilatedFiLMBlock(nn.Module):
    """Symmetric dilated residual TCN block with static+seasonal FiLM conditioning."""

    def __init__(
        self,
        channels: int,
        cond_dim: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        """Create a dilated residual block modulated by ``(gamma, beta)`` from metadata."""
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd for symmetric padding, got {kernel_size}")
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation
        )
        self.norm1 = _group_norm(channels)
        self.film = nn.Linear(cond_dim, 2 * channels)
        # Start FiLM at exact identity (gamma=0, beta=0) for stable early optimization.
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation
        )
        self.norm2 = _group_norm(channels)
        self.drop = nn.Dropout1d(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Apply FiLM-modulated dilated convolutions with residual connection."""
        h = self.norm1(self.conv1(x))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        scale = 1.0 + torch.tanh(gamma).unsqueeze(-1)
        h = scale * h + beta.unsqueeze(-1)
        h = self.drop(functional.gelu(h))
        h = self.drop(functional.gelu(self.norm2(self.conv2(h))))
        return x + h


class TCNNet(nn.Module):
    """Multi-scale FiLM 1D TCN with two-stage hourly and calibrated daily heads."""

    def __init__(
        self,
        seq_channels: int,
        static_size: int,
        daily_size: int,
        history_hours: int,
        hidden_channels: int,
        cond_dim: int,
        daily_hidden_dim: int,
        kernel_size: int,
        dilations: tuple[int, ...],
        dropout: float,
        max_daily_delta: float,
        use_hourly_hurdle: bool,
        use_daily_hurdle: bool,
        use_daily_calibration: bool,
    ) -> None:
        """Initialize the backbone, FiLM encoder, daily context encoder, and heads."""
        super().__init__()
        self.static_size = static_size
        self.daily_size = daily_size
        self.history_hours = history_hours
        self.max_daily_delta = max_daily_delta
        self.use_hourly_hurdle = use_hourly_hurdle
        self.use_daily_hurdle = use_daily_hurdle
        self.use_daily_calibration = use_daily_calibration

        self.cond_encoder = nn.Sequential(
            nn.Linear(static_size, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
            nn.LayerNorm(cond_dim),
        )
        self.stem = InceptionStem1D(seq_channels, hidden_channels)
        self.blocks = nn.ModuleList(
            [
                DilatedFiLMBlock(
                    channels=hidden_channels,
                    cond_dim=cond_dim,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
                for dilation in dilations
            ]
        )
        self.post_tcn_norm = _group_norm(hidden_channels)

        self.daily_encoder = nn.Sequential(
            nn.Linear(daily_size, daily_hidden_dim),
            nn.LayerNorm(daily_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(daily_hidden_dim, daily_hidden_dim),
            nn.LayerNorm(daily_hidden_dim),
            nn.GELU(),
        )
        self.hour_context_proj = nn.Linear(daily_hidden_dim + cond_dim, hidden_channels)
        self.hour_fuse = nn.Sequential(
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1),
            _group_norm(hidden_channels),
            nn.GELU(),
        )
        self.hour_wet_head = nn.Conv1d(hidden_channels, 1, kernel_size=1)
        self.hour_dur_head = nn.Conv1d(hidden_channels, 1, kernel_size=1)

        pooled_dim = 4 * hidden_channels + daily_hidden_dim + cond_dim + 1
        self.daily_head = nn.Sequential(
            nn.Linear(pooled_dim, daily_hidden_dim),
            nn.LayerNorm(daily_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(daily_hidden_dim, 2),
        )

    def forward(
        self,
        x: torch.Tensor,
        static: torch.Tensor | None = None,
        daily: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict daily ``dh``, hourly sum, hourly ``h``, and wet logits."""
        if static is None:
            static = x.new_zeros((len(x), self.static_size))
        if daily is None:
            daily = x.new_zeros((len(x), self.daily_size))

        cond = self.cond_encoder(static)
        features = self.stem(x)
        skip_sum = features
        for block in self.blocks:
            features = block(features, cond)
            skip_sum = skip_sum + features
        tcn_out = functional.gelu(self.post_tcn_norm(skip_sum / math.sqrt(len(self.blocks) + 1)))

        target_seq = tcn_out[:, :, self.history_hours :]
        daily_emb = self.daily_encoder(daily)

        ctx_bias = self.hour_context_proj(torch.cat([daily_emb, cond], dim=-1)).unsqueeze(-1)
        hour_features = self.hour_fuse(target_seq + ctx_bias)
        hour_wet_logit = self.hour_wet_head(hour_features).squeeze(1)
        hour_dur = torch.sigmoid(self.hour_dur_head(hour_features).squeeze(1))
        h_pred = (
            torch.sigmoid(hour_wet_logit) * hour_dur if self.use_hourly_hurdle else hour_dur
        )
        dh_hourly = h_pred.sum(dim=1)

        mean_pool = target_seq.mean(dim=-1)
        max_pool = target_seq.amax(dim=-1)
        morning_pool = target_seq[:, :, :8].mean(dim=-1)
        evening_pool = target_seq[:, :, 18:].mean(dim=-1)
        daily_in = torch.cat(
            [
                mean_pool,
                max_pool,
                morning_pool,
                evening_pool,
                daily_emb,
                cond,
                (dh_hourly / float(HOURS_PER_DAY)).unsqueeze(-1),
            ],
            dim=-1,
        )
        day_logits = self.daily_head(daily_in)
        day_wet_logit = day_logits[:, 0]
        if self.use_daily_calibration:
            daily_delta = self.max_daily_delta * torch.tanh(day_logits[:, 1])
            dh_calibrated = (dh_hourly + daily_delta).clamp(0.0, float(HOURS_PER_DAY))
        else:
            dh_calibrated = dh_hourly

        if self.use_daily_hurdle:
            dh_pred = torch.sigmoid(day_wet_logit) * dh_calibrated
        else:
            dh_pred = dh_calibrated

        return dh_pred, dh_hourly, h_pred, hour_wet_logit, day_wet_logit


@register("dhruv_tcn")
class TCNModel(BaseModel):
    """Multi-scale FiLM-conditioned 1D TCN combining hourly physics and daily context."""

    def _param(self, key: str) -> Any:
        return self.params.get(key, DEFAULTS[key])

    def _net_class(self) -> Callable[..., TCNNet]:
        """Network constructor; subclasses swap the backbone here (yanis_cnn)."""
        return TCNNet

    @staticmethod
    def _climate_types(station_ids: np.ndarray) -> np.ndarray:
        groups = load_station_groups()
        groups.update(TEST_STATION_CLIMATES)
        return np.asarray([groups.get(str(station), "outside") for station in station_ids])

    def _build_hourly_feature_table(
        self, hourly: pd.DataFrame, raw_cols: list[str]
    ) -> tuple[pd.DataFrame, list[str]]:
        """Compute cleaned, log-transformed, and physics-derived per-hour features."""
        use_physics = bool(self.flags.get("hourly_physics", True))
        use_diffs = bool(self.flags.get("hourly_diffs", True))
        use_log = bool(self.flags.get("log_transforms", True))

        table = pd.DataFrame(index=hourly.index)
        for col in raw_cols:
            arr = hourly[col].to_numpy(dtype=np.float32)
            if use_log and col in SKEWED_HOURLY_COLUMNS:
                arr = np.where(np.isfinite(arr), np.log1p(np.clip(arr, 0.0, None)), np.nan)
            table[f"hourly_{col}"] = arr.astype(np.float32)

        if use_physics and {"t", "u"} <= set(raw_cols):
            temp = hourly["t"].to_numpy(dtype=np.float64)
            rh = hourly["u"].to_numpy(dtype=np.float64)
            td = dew_point(temp, rh)
            dpd = temp - td
            vpd = vapour_pressure_deficit(temp, rh)
            table["phys_td"] = td.astype(np.float32)
            table["phys_dpd"] = dpd.astype(np.float32)
            table["phys_log_vpd"] = np.where(
                np.isfinite(vpd), np.log1p(np.clip(vpd, 0.0, None)), np.nan
            ).astype(np.float32)
            if "i5" in raw_cols:
                i5 = hourly["i5"].to_numpy(dtype=np.float64)
                table["phys_i5_minus_t"] = (i5 - temp).astype(np.float32)
                table["phys_i5_minus_td"] = (i5 - td).astype(np.float32)

            rg = (
                hourly["rg"].to_numpy(dtype=np.float64)
                if "rg" in raw_cols
                else np.full(len(hourly), np.nan)
            )
            clock = hourly[HOUR_COLUMN].to_numpy()
            night = np.where(
                np.isnan(rg),
                (clock >= NIGHT_START_HOUR) | (clock <= NIGHT_END_HOUR),
                rg <= NIGHT_MAX_RG,
            )
            table["phys_is_night"] = night.astype(np.float32)

            if "vt" in raw_cols:
                wind_ms = hourly["vt"].to_numpy(dtype=np.float64) / KMH_PER_MS
                calm = np.where(
                    np.isfinite(wind_ms), (wind_ms < CALM_WIND_MS).astype(np.float32), np.nan
                )
                dew_fav = np.where(
                    np.isfinite(dpd) & np.isfinite(wind_ms),
                    (night & (dpd < DEW_MAX_DEPRESSION) & (wind_ms < DEW_WIND_MS)).astype(
                        np.float32
                    ),
                    np.nan,
                )
                table["phys_calm"] = calm.astype(np.float32)
                table["phys_dew_fav"] = dew_fav.astype(np.float32)

            if use_diffs:
                table["diff_t_1h"] = _contiguous_1h_diff(hourly, temp.astype(np.float32))
                table["diff_u_1h"] = _contiguous_1h_diff(hourly, rh.astype(np.float32))
                table["diff_dpd_1h"] = _contiguous_1h_diff(hourly, dpd.astype(np.float32))
                if "i5" in raw_cols:
                    table["diff_i5_1h"] = _contiguous_1h_diff(
                        hourly, hourly["i5"].to_numpy(dtype=np.float32)
                    )

        if use_physics and "rr" in raw_cols:
            rr_raw = hourly["rr"].to_numpy(dtype=np.float32)
            is_rain = np.isfinite(rr_raw) & (rr_raw > 0.0)
            table["phys_is_rain"] = np.where(
                np.isfinite(rr_raw), is_rain.astype(np.float32), np.nan
            ).astype(np.float32)
            table["phys_hsr_log"] = _hourly_hours_since_rain(hourly, is_rain)

        for col in HOURLY_MISSING_INDICATORS:
            if col in raw_cols:
                missing_col = ~np.isfinite(hourly[col].to_numpy(dtype=np.float32))
                table[f"miss_h_{col}"] = missing_col.astype(np.float32)

        return table, list(table.columns)

    def _build_daily_and_static_tables(
        self,
        daily: pd.DataFrame,
        hourly_clean: pd.DataFrame,
        stations: pd.DataFrame,
        station_ids: np.ndarray,
    ) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
        """Build static+seasonal FiLM features and full daily context features."""
        use_log = bool(self.flags.get("log_transforms", True))
        station_lookup = stations.set_index(STATION_COLUMN).reindex(station_ids)
        lat = station_lookup["latitude"].to_numpy(dtype=np.float32)
        lon = station_lookup["longitude"].to_numpy(dtype=np.float32)
        alt = station_lookup["altitude"].to_numpy(dtype=np.float32)
        doy = daily[DATE_COLUMN].dt.day_of_year.to_numpy(dtype=np.float64)
        angle = 2.0 * np.pi * doy / DAYS_PER_YEAR
        doy_sin = np.sin(angle).astype(np.float32)
        doy_cos = np.cos(angle).astype(np.float32)
        dl = day_length(lat.astype(np.float64), doy).astype(np.float32)

        static_df = pd.DataFrame(
            {
                "latitude": lat,
                "longitude": lon,
                "altitude": alt,
                "doy_sin": doy_sin,
                "doy_cos": doy_cos,
                "day_length": dl,
            }
        )
        static_cols = list(static_df.columns)
        static_arr = static_df.to_numpy(dtype=np.float32)

        daily_df = pd.DataFrame(index=daily.index)
        if self.flags.get("engineered_context", True):
            feature_bundle = DataBundle(daily=daily, hourly=hourly_clean, stations=stations)
            eng = engineered_features(feature_bundle).reset_index(drop=True)
            for col in eng.columns:
                arr = eng[col].to_numpy(dtype=np.float32)
                if use_log and col in SKEWED_ENGINEERED_COLUMNS:
                    arr = np.where(np.isfinite(arr), np.log1p(np.clip(arr, 0.0, None)), np.nan)
                daily_df[f"eng_{col}"] = arr.astype(np.float32)

        if self.flags.get("daily_context", True):
            numeric_cols = sorted(
                col
                for col in daily.select_dtypes(include="number").columns
                if col not in NON_INPUT_DAILY_COLUMNS
            )
            cyclic_set = set(CYCLIC_DAILY_HOURS) | {"gvx"}
            for col in numeric_cols:
                if col in cyclic_set:
                    continue
                arr = daily[col].to_numpy(dtype=np.float32)
                if use_log and col in SKEWED_DAILY_COLUMNS:
                    arr = np.where(np.isfinite(arr), np.log1p(np.clip(arr, 0.0, None)), np.nan)
                daily_df[f"day_{col}"] = arr.astype(np.float32)

            if "gvx" in daily.columns:
                gvx = daily["gvx"].to_numpy(dtype=np.float64)
                rad = 2.0 * np.pi * gvx / 360.0
                daily_df["day_gvx_sin"] = np.sin(rad).astype(np.float32)
                daily_df["day_gvx_cos"] = np.cos(rad).astype(np.float32)

            for col in CYCLIC_DAILY_HOURS:
                if col in daily.columns:
                    val = daily[col].to_numpy(dtype=np.float64)
                    rad = 2.0 * np.pi * val / float(HOURS_PER_DAY)
                    daily_df[f"day_{col}_sin"] = np.sin(rad).astype(np.float32)
                    daily_df[f"day_{col}_cos"] = np.cos(rad).astype(np.float32)
                    if col == "irrx":
                        daily_df["irrx_no_rain"] = np.where(
                            np.isfinite(val), (val == 0.0).astype(np.float32), np.nan
                        ).astype(np.float32)

            if {"tx", "tn"} <= set(daily.columns):
                daily_df["day_tx_minus_tn"] = (
                    daily["tx"].to_numpy(dtype=np.float32) - daily["tn"].to_numpy(dtype=np.float32)
                )
            if {"ux", "un"} <= set(daily.columns):
                daily_df["day_ux_minus_un"] = (
                    daily["ux"].to_numpy(dtype=np.float32) - daily["un"].to_numpy(dtype=np.float32)
                )
            if {"i5n", "tn"} <= set(daily.columns):
                daily_df["day_i5n_minus_tn"] = (
                    daily["i5n"].to_numpy(dtype=np.float32)
                    - daily["tn"].to_numpy(dtype=np.float32)
                )
            if {"s1n", "tn"} <= set(daily.columns):
                daily_df["day_s1n_minus_tn"] = (
                    daily["s1n"].to_numpy(dtype=np.float32)
                    - daily["tn"].to_numpy(dtype=np.float32)
                )

            for col in DAILY_MISSING_INDICATORS:
                if col in daily.columns:
                    daily_df[f"miss_d_{col}"] = (
                        ~np.isfinite(daily[col].to_numpy(dtype=np.float32))
                    ).astype(np.float32)

        if daily_df.empty:
            daily_df["bias_dummy"] = np.zeros(len(daily), dtype=np.float32)

        daily_cols = list(daily_df.columns)
        return static_arr, static_cols, daily_df.to_numpy(dtype=np.float32), daily_cols

    def _raw_arrays(
        self,
        bundle: DataBundle,
        hourly_raw_cols: list[str] | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[str],
        np.ndarray,
        np.ndarray,
        list[str],
        np.ndarray,
        list[str],
    ]:
        """Assemble vectorized ``(N, T, C)`` sequence tensors, daily context, and targets."""
        history_hours = int(self._param("history_hours"))
        if history_hours < 0:
            raise ValueError(f"history_hours must be >= 0, got {history_hours}")
        window_hours = history_hours + HOURS_PER_DAY

        daily = bundle.daily.reset_index(drop=True)
        hourly = bundle.hourly.copy()
        if HOUR_COLUMN not in hourly or HOUR_START_COLUMN not in hourly:
            raise ValueError(f"hourly data must include {HOUR_COLUMN!r} and {HOUR_START_COLUMN!r}")

        if hourly_raw_cols is None:
            hourly_raw_cols = sorted(
                col
                for col in hourly.select_dtypes(include="number").columns
                if col not in EXCLUDED_HOURLY_COLUMNS and col != HOUR_COLUMN
            )
        self.hourly_raw_cols_ = hourly_raw_cols

        hourly = _interpolate_short_gaps(
            hourly, hourly_raw_cols, int(self._param("interpolation_max_gap_hours"))
        )
        hourly_table, hourly_feat_names = self._build_hourly_feature_table(hourly, hourly_raw_cols)

        station_ids = daily[STATION_COLUMN].astype(str).to_numpy()
        static_arr, static_cols, daily_arr, daily_cols = self._build_daily_and_static_tables(
            daily=daily,
            hourly_clean=hourly,
            stations=bundle.stations,
            station_ids=station_ids,
        )

        seq_feature_names = [
            *hourly_feat_names,
            "hour_sin",
            "hour_cos",
            "hour_present",
            "is_target_day",
        ]

        # Build dense (M+1, 24, C_hourly) lookup grid for vectorized gathering (DEC-012 safe).
        h_stations = hourly[STATION_COLUMN].astype(str).to_numpy()
        h_dates = hourly[DATE_COLUMN].to_numpy()
        h_hours = hourly[HOUR_COLUMN].to_numpy(dtype=int)
        h_vals = hourly_table.to_numpy(dtype=np.float32)
        h_targets = (
            hourly[HOURLY_TARGET].to_numpy(dtype=np.float32)
            if HOURLY_TARGET in hourly
            else np.full(len(hourly), np.nan, dtype=np.float32)
        )

        day_keys = list(zip(h_stations, pd.to_datetime(h_dates), strict=True))
        unique_h_days: dict[tuple[str, pd.Timestamp], int] = {}
        day_codes = np.empty(len(day_keys), dtype=np.int64)
        for idx, key in enumerate(day_keys):
            code = unique_h_days.get(key)
            if code is None:
                code = len(unique_h_days) + 1
                unique_h_days[key] = code
            day_codes[idx] = code

        n_unique_h_days = len(unique_h_days)
        n_hourly_feats = len(hourly_feat_names)
        grid_x = np.full(
            (n_unique_h_days + 1, HOURS_PER_DAY, n_hourly_feats), np.nan, dtype=np.float32
        )
        grid_present = np.zeros((n_unique_h_days + 1, HOURS_PER_DAY), dtype=bool)
        grid_y = np.full((n_unique_h_days + 1, HOURS_PER_DAY), np.nan, dtype=np.float32)

        valid_h = (h_hours >= 1) & (h_hours <= HOURS_PER_DAY)
        grid_x[day_codes[valid_h], h_hours[valid_h] - 1] = h_vals[valid_h]
        grid_present[day_codes[valid_h], h_hours[valid_h] - 1] = True
        grid_y[day_codes[valid_h], h_hours[valid_h] - 1] = h_targets[valid_h]

        n_days = len(daily)
        x = np.full((n_days, window_hours, len(seq_feature_names)), np.nan, dtype=np.float32)
        present = np.zeros((n_days, window_hours), dtype=bool)
        y_hour = np.full((n_days, HOURS_PER_DAY), np.nan, dtype=np.float32)
        y_daily = (
            daily[DAILY_TARGET].to_numpy(dtype=np.float32)
            if DAILY_TARGET in daily
            else np.full(n_days, np.nan, dtype=np.float32)
        )

        daily_dates = pd.to_datetime(daily[DATE_COLUMN])

        # Target day D slots [history_hours : history_hours + 24]
        d0_codes = np.asarray(
            [
                unique_h_days.get((sid, dt), 0)
                for sid, dt in zip(station_ids, daily_dates, strict=True)
            ],
            dtype=np.int64,
        )
        x[:, history_hours:, :n_hourly_feats] = grid_x[d0_codes]
        present[:, history_hours:] = grid_present[d0_codes]
        y_hour[:, :] = grid_y[d0_codes]

        # History slots [0 : history_hours] gathered per day-offset without crossing gaps.
        if history_hours > 0:
            max_day_offset = (history_hours - 1) // HOURS_PER_DAY + 1
            for day_offset in range(1, max_day_offset + 1):
                shifted_dates = daily_dates - pd.Timedelta(days=day_offset)
                dk_codes = np.asarray(
                    [
                        unique_h_days.get((sid, dt), 0)
                        for sid, dt in zip(station_ids, shifted_dates, strict=True)
                    ],
                    dtype=np.int64,
                )
                # Window offset range for this historical day:
                # offset in [-day_offset * 24, -(day_offset - 1) * 24)
                win_end = history_hours - (day_offset - 1) * HOURS_PER_DAY
                win_start = max(0, history_hours - day_offset * HOURS_PER_DAY)
                n_take = win_end - win_start
                h_start = HOURS_PER_DAY - n_take
                x[:, win_start:win_end, :n_hourly_feats] = grid_x[dk_codes, h_start:HOURS_PER_DAY]
                present[:, win_start:win_end] = grid_present[dk_codes, h_start:HOURS_PER_DAY]

        # Known cyclic time, observation presence, and target-day mask.
        slot_hours = np.empty(window_hours, dtype=np.float32)
        for s in range(history_hours):
            offset = s - history_hours
            slot_hours[s] = float(HOURS_PER_DAY - ((-offset - 1) % HOURS_PER_DAY))
        slot_hours[history_hours:] = np.arange(1, HOURS_PER_DAY + 1, dtype=np.float32)
        angle = 2.0 * np.pi * slot_hours / float(HOURS_PER_DAY)

        x[:, :, n_hourly_feats] = np.sin(angle)[None, :]
        x[:, :, n_hourly_feats + 1] = np.cos(angle)[None, :]
        x[:, :, n_hourly_feats + 2] = present.astype(np.float32)
        x[:, :history_hours, n_hourly_feats + 3] = 0.0
        x[:, history_hours:, n_hourly_feats + 3] = 1.0

        return (
            x,
            y_hour,
            y_daily,
            present,
            seq_feature_names,
            station_ids,
            static_arr,
            static_cols,
            daily_arr,
            daily_cols,
        )

    def _align_columns(
        self,
        values: np.ndarray,
        current_names: list[str],
        target_names: list[str],
    ) -> np.ndarray:
        """Align feature columns to the exact names fitted during training."""
        if current_names == target_names:
            return values
        name_to_idx = {name: i for i, name in enumerate(current_names)}
        out = np.full((*values.shape[:-1], len(target_names)), np.nan, dtype=np.float32)
        for j, name in enumerate(target_names):
            src = name_to_idx.get(name)
            if src is not None:
                out[..., j] = values[..., src]
        return out

    def _impute_3d(self, x: np.ndarray, climates: np.ndarray) -> np.ndarray:
        out = x.copy()
        for row, climate in enumerate(climates):
            med = self.seq_climate_medians_.get(str(climate), self.seq_global_medians_)
            out[row] = np.where(np.isfinite(out[row]), out[row], med[None, :])
        return out

    def _impute_2d(
        self,
        values: np.ndarray,
        climates: np.ndarray,
        climate_medians: dict[str, np.ndarray],
        global_medians: np.ndarray,
    ) -> np.ndarray:
        out = values.copy()
        for row, climate in enumerate(climates):
            med = climate_medians.get(str(climate), global_medians)
            out[row] = np.where(np.isfinite(out[row]), out[row], med)
        return out

    def _encode_seq(self, x: np.ndarray, climates: np.ndarray) -> torch.Tensor:
        filled = self._impute_3d(x, climates)
        scaled = (filled - self.seq_means_[None, None, :]) / self.seq_stds_[None, None, :]
        # Transpose to (batch, channels, time) for Conv1d.
        return torch.from_numpy(np.transpose(scaled, (0, 2, 1)).astype(np.float32))

    def _encode_static(self, static: np.ndarray) -> torch.Tensor:
        filled = np.where(np.isfinite(static), static, self.static_medians_[None, :])
        scaled = (filled - self.static_means_[None, :]) / self.static_stds_[None, :]
        return torch.from_numpy(scaled.astype(np.float32))

    def _encode_daily(self, daily: np.ndarray, climates: np.ndarray) -> torch.Tensor:
        filled = self._impute_2d(
            daily, climates, self.daily_climate_medians_, self.daily_global_medians_
        )
        scaled = (filled - self.daily_means_[None, :]) / self.daily_stds_[None, :]
        return torch.from_numpy(scaled.astype(np.float32))

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Fit the Multi-Scale FiLM TCN with AdamW, cosine LR, and checkpoint restoration."""
        self.device_ = resolve_device(str(self._param("device")))
        self.fallback_ = MonthClimateMedian(prediction_groups()).fit(train.daily)

        (
            x_train_raw,
            y_hour_raw,
            y_daily_raw,
            present,
            self.seq_feature_names_,
            station_ids,
            static_train_raw,
            self.static_feature_names_,
            daily_train_raw,
            self.daily_feature_names_,
        ) = self._raw_arrays(train)
        self.window_hours_ = int(x_train_raw.shape[1])
        train_climates = self._climate_types(station_ids)

        known_daily = np.isfinite(y_daily_raw)
        if not known_daily.any():
            raise ValueError("training bundle contains no known daily dh targets")

        x_train_raw = x_train_raw[known_daily]
        y_hour_raw = y_hour_raw[known_daily]
        y_daily_raw = y_daily_raw[known_daily]
        present = present[known_daily]
        station_ids = station_ids[known_daily]
        train_climates = train_climates[known_daily]
        static_train_raw = static_train_raw[known_daily]
        daily_train_raw = daily_train_raw[known_daily]

        # Sequence imputation & scaling learned from training only.
        self.seq_global_medians_ = _column_medians(x_train_raw[present])
        self.seq_climate_medians_ = {}
        flat_seq = x_train_raw.reshape(-1, x_train_raw.shape[-1])
        for climate in np.unique(train_climates):
            if climate == "outside":
                continue
            mask = np.repeat(train_climates == climate, self.window_hours_) & present.ravel()
            self.seq_climate_medians_[str(climate)] = _column_medians(
                flat_seq[mask], fallback=self.seq_global_medians_
            )
        filled_seq = self._impute_3d(x_train_raw, train_climates).reshape(-1, x_train_raw.shape[-1])
        self.seq_means_ = filled_seq.mean(axis=0)
        self.seq_stds_ = np.maximum(filled_seq.std(axis=0), MIN_STD)
        seq_unscaled = _unscaled_channel_indices(self.seq_feature_names_, ("miss_h_",))
        self.seq_means_[seq_unscaled] = 0.0
        self.seq_stds_[seq_unscaled] = 1.0

        # Static+seasonal scaling learned from training only.
        self.static_medians_ = _column_medians(static_train_raw)
        filled_static = np.where(
            np.isfinite(static_train_raw), static_train_raw, self.static_medians_[None, :]
        )
        self.static_means_ = filled_static.mean(axis=0)
        self.static_stds_ = np.maximum(filled_static.std(axis=0), MIN_STD)
        # Keep doy_sin and doy_cos on their natural [-1, 1] unit-circle scale.
        for idx, name in enumerate(self.static_feature_names_):
            if name in ("doy_sin", "doy_cos"):
                self.static_means_[idx] = 0.0
                self.static_stds_[idx] = 1.0

        # Daily context imputation & scaling learned from training only.
        self.daily_global_medians_ = _column_medians(daily_train_raw)
        self.daily_climate_medians_ = {}
        for climate in np.unique(train_climates):
            if climate == "outside":
                continue
            mask = train_climates == climate
            self.daily_climate_medians_[str(climate)] = _column_medians(
                daily_train_raw[mask], fallback=self.daily_global_medians_
            )
        filled_daily = self._impute_2d(
            daily_train_raw, train_climates, self.daily_climate_medians_, self.daily_global_medians_
        )
        self.daily_means_ = filled_daily.mean(axis=0)
        self.daily_stds_ = np.maximum(filled_daily.std(axis=0), MIN_STD)
        daily_unscaled = _unscaled_channel_indices(
            self.daily_feature_names_, ("miss_d_",)
        )
        for idx, name in enumerate(self.daily_feature_names_):
            if name.endswith("_sin") or name.endswith("_cos"):
                self.daily_means_[idx] = 0.0
                self.daily_stds_[idx] = 1.0
        self.daily_means_[daily_unscaled] = 0.0
        self.daily_stds_[daily_unscaled] = 1.0

        # Keep tensors on CPU until batching to reduce GPU memory pressure on large folds.
        x_train = self._encode_seq(x_train_raw, train_climates)
        static_train = self._encode_static(static_train_raw)
        daily_train = self._encode_daily(daily_train_raw, train_climates)

        if self.flags.get("climate_balanced_objective", False):
            train_weights_np = _climate_station_weights(
                station_ids,
                train_climates,
                other_climate_weight=float(self._param("other_climate_loss_weight")),
            )
        else:
            train_weights_np = np.ones(len(y_daily_raw), dtype=np.float64)
        train_weights = torch.as_tensor(train_weights_np, dtype=torch.float32)

        y_daily = torch.from_numpy(y_daily_raw)
        y_hour = torch.from_numpy(y_hour_raw)
        y_mask = torch.isfinite(y_hour) & y_hour.ge(0.0) & y_hour.le(1.0)
        y_hour = torch.nan_to_num(y_hour, nan=0.0).clamp(0.0, 1.0)

        if valid is not None:
            (
                x_valid_raw,
                _,
                y_valid_raw,
                _,
                v_seq_cols,
                v_station_ids,
                static_valid_raw,
                v_static_cols,
                daily_valid_raw,
                v_daily_cols,
            ) = self._raw_arrays(valid, hourly_raw_cols=self.hourly_raw_cols_)
            v_climates = self._climate_types(v_station_ids)
            v_known = np.isfinite(y_valid_raw)
            if not v_known.any():
                raise ValueError("validation bundle contains no known daily dh targets")
            x_valid = self._encode_seq(
                self._align_columns(x_valid_raw[v_known], v_seq_cols, self.seq_feature_names_),
                v_climates[v_known],
            )
            static_valid = self._encode_static(
                self._align_columns(
                    static_valid_raw[v_known], v_static_cols, self.static_feature_names_
                )
            )
            daily_valid = self._encode_daily(
                self._align_columns(
                    daily_valid_raw[v_known], v_daily_cols, self.daily_feature_names_
                ),
                v_climates[v_known],
            )
            y_valid = torch.from_numpy(y_valid_raw[v_known])
            valid_weights = torch.as_tensor(
                _climate_station_weights(v_station_ids[v_known], v_climates[v_known]),
                dtype=torch.float32,
            )

        dilations = tuple(int(d) for d in self._param("dilations"))
        use_hourly_hurdle = bool(self.flags.get("use_hourly_hurdle", True))
        use_daily_hurdle = bool(self.flags.get("use_daily_hurdle", True))
        use_daily_calibration = bool(self.flags.get("use_daily_calibration", True))

        self.net_ = self._net_class()(
            seq_channels=len(self.seq_feature_names_),
            static_size=len(self.static_feature_names_),
            daily_size=len(self.daily_feature_names_),
            history_hours=int(self._param("history_hours")),
            hidden_channels=int(self._param("hidden_channels")),
            cond_dim=int(self._param("cond_dim")),
            daily_hidden_dim=int(self._param("daily_hidden_dim")),
            kernel_size=int(self._param("kernel_size")),
            dilations=dilations,
            dropout=float(self._param("dropout")),
            max_daily_delta=float(self._param("max_daily_delta")),
            use_hourly_hurdle=use_hourly_hurdle,
            use_daily_hurdle=use_daily_hurdle,
            use_daily_calibration=use_daily_calibration,
        ).to(self.device_)

        max_epochs = int(self._param("max_epochs"))
        optimizer = torch.optim.AdamW(
            self.net_.parameters(),
            lr=float(self._param("learning_rate")),
            weight_decay=float(self._param("weight_decay")),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max_epochs,
            eta_min=float(self._param("min_learning_rate")),
        )

        batch_size = int(self._param("batch_size"))
        grad_clip = float(self._param("grad_clip_norm"))
        daily_w = float(self._param("daily_loss_weight"))
        hourly_sum_w = float(self._param("hourly_sum_loss_weight"))
        hourly_w = float(self._param("hourly_loss_weight"))
        hourly_bce_w = float(self._param("hourly_bce_weight"))
        daily_bce_w = float(self._param("daily_bce_weight"))
        wet_eps = float(self._param("wet_epsilon"))

        prob_threshold = float(self._param("wet_probability_threshold"))
        if not 0.0 <= prob_threshold <= 1.0:
            raise ValueError("wet_probability_threshold must be between 0 and 1")
        tune_threshold = bool(self._param("tune_wet_probability_threshold")) and use_daily_hurdle
        threshold_step = float(self._param("threshold_grid_step"))
        if tune_threshold and valid is None:
            raise ValueError("threshold tuning requires a validation bundle")
        selected_threshold = {"value": prob_threshold}
        last_loss = {"value": float("inf")}

        def weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
            return (values * weights).sum() / weights.sum().clamp_min(MIN_STD)

        def train_one_epoch(epoch: int) -> float:
            order = torch.randperm(len(x_train))
            losses: list[float] = []
            self.net_.train()
            for start in range(0, len(order), batch_size):
                idx = order[start : start + batch_size]
                xb = x_train[idx].to(self.device_)
                sb = static_train[idx].to(self.device_)
                db = daily_train[idx].to(self.device_)
                yb_daily = y_daily[idx].to(self.device_)
                yb_hour = y_hour[idx].to(self.device_)
                mb_hour = y_mask[idx].to(self.device_)
                wb = train_weights[idx].to(self.device_)

                dh_pred, dh_hourly, h_pred, hour_wet_logit, day_wet_logit = self.net_(xb, sb, db)
                members = len(dh_pred) // len(yb_daily)
                if members > 1:  # several predictions per day (yanis_tcn_ensemble)
                    yb_daily, wb = yb_daily.repeat(members), wb.repeat(members)
                    yb_hour, mb_hour = yb_hour.repeat(members, 1), mb_hour.repeat(members, 1)

                loss = daily_w * weighted_mean((dh_pred - yb_daily).abs(), wb)
                if hourly_sum_w > 0.0:
                    loss = loss + hourly_sum_w * weighted_mean((dh_hourly - yb_daily).abs(), wb)

                if mb_hour.any():
                    h_weights = wb[:, None].expand_as(h_pred)[mb_hour]
                    if hourly_w > 0.0:
                        h_err = functional.smooth_l1_loss(
                            h_pred[mb_hour], yb_hour[mb_hour], reduction="none", beta=0.1
                        )
                        loss = loss + hourly_w * weighted_mean(h_err, h_weights)
                    if use_hourly_hurdle and hourly_bce_w > 0.0:
                        h_wet_target = (yb_hour[mb_hour] > wet_eps).to(torch.float32)
                        h_bce = functional.binary_cross_entropy_with_logits(
                            hour_wet_logit[mb_hour], h_wet_target, reduction="none"
                        )
                        loss = loss + hourly_bce_w * weighted_mean(h_bce, h_weights)

                if use_daily_hurdle and daily_bce_w > 0.0:
                    d_wet_target = (yb_daily > wet_eps).to(torch.float32)
                    d_bce = functional.binary_cross_entropy_with_logits(
                        day_wet_logit, d_wet_target, reduction="none"
                    )
                    loss = loss + daily_bce_w * weighted_mean(d_bce, wb)

                optimizer.zero_grad()
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.net_.parameters(), max_norm=grad_clip)
                optimizer.step()
                losses.append(float(loss.item()))

            last_loss["value"] = float(np.mean(losses))
            return last_loss["value"]

        def _predict_batches(
            x_tensor: torch.Tensor, s_tensor: torch.Tensor, d_tensor: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            preds: list[torch.Tensor] = []
            probs: list[torch.Tensor] = []
            eval_bs = max(batch_size * 4, 256)
            self.net_.eval()
            with torch.no_grad():
                for start in range(0, len(x_tensor), eval_bs):
                    xb = x_tensor[start : start + eval_bs].to(self.device_)
                    sb = s_tensor[start : start + eval_bs].to(self.device_)
                    db = d_tensor[start : start + eval_bs].to(self.device_)
                    dh_pred, _, _, _, day_wet_logit = self.net_(xb, sb, db)
                    preds.append(dh_pred.cpu())
                    probs.append(torch.sigmoid(day_wet_logit).cpu())
            return torch.cat(preds, dim=0), torch.cat(probs, dim=0)

        def evaluate() -> float:
            if valid is None:
                return last_loss["value"]
            preds, probs = _predict_batches(x_valid, static_valid, daily_valid)
            if tune_threshold:
                thresholds = torch.arange(
                    0.0, 1.0 + threshold_step / 2.0, threshold_step, dtype=probs.dtype
                ).clamp_max(1.0)
                gated = torch.where(
                    probs.unsqueeze(0) >= thresholds.unsqueeze(1),
                    preds.unsqueeze(0),
                    torch.zeros_like(preds).unsqueeze(0),
                ).clamp(0.0, float(HOURS_PER_DAY))
                errors = (gated - y_valid.unsqueeze(0)).abs()
                weight_sum = valid_weights.sum().clamp_min(MIN_STD)
                scores = (errors * valid_weights.unsqueeze(0)).sum(dim=1) / weight_sum
                best = int(torch.argmin(scores).item())
                selected_threshold["value"] = float(thresholds[best].item())
                return float(scores[best].item())

            if use_daily_hurdle and prob_threshold > 0.0:
                preds = torch.where(
                    probs >= prob_threshold, preds, torch.zeros_like(preds)
                )
            preds = preds.clamp(0.0, float(HOURS_PER_DAY))
            return weighted_mean((preds - y_valid).abs(), valid_weights).item()

        patience = int(self._param("patience")) if valid is not None else max_epochs
        with tempfile.TemporaryDirectory() as scratch:
            result = train_with_checkpoints(
                self.net_,
                optimizer,
                train_one_epoch,
                evaluate,
                max_epochs=max_epochs,
                early_stopping=EarlyStopping(patience=patience),
                checkpointer=Checkpointer(work_dir if work_dir is not None else scratch),
                scheduler=scheduler,
                on_epoch_end=lambda row, history: logger.debug("epoch %s", row),
            )

        self.best_epoch_ = result.best_epoch + 1
        self.epochs_run_ = result.epochs_run
        if valid is not None and tune_threshold:
            evaluate()
        self.wet_threshold_ = selected_threshold["value"]
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Predict daily ``dh`` for every row in ``bundle.daily``."""
        (
            x_raw,
            _,
            _,
            _,
            seq_cols,
            station_ids,
            static_raw,
            static_cols,
            daily_raw,
            daily_cols,
        ) = self._raw_arrays(bundle, hourly_raw_cols=self.hourly_raw_cols_)
        climates = self._climate_types(station_ids)

        x_tensor = self._encode_seq(
            self._align_columns(x_raw, seq_cols, self.seq_feature_names_), climates
        )
        static_tensor = self._encode_static(
            self._align_columns(static_raw, static_cols, self.static_feature_names_)
        )
        daily_tensor = self._encode_daily(
            self._align_columns(daily_raw, daily_cols, self.daily_feature_names_), climates
        )

        eval_bs = max(int(self._param("batch_size")) * 4, 256)
        use_daily_hurdle = bool(self.flags.get("use_daily_hurdle", True))
        preds: list[torch.Tensor] = []
        self.net_.eval()
        with torch.no_grad():
            for start in range(0, len(x_tensor), eval_bs):
                xb = x_tensor[start : start + eval_bs].to(self.device_)
                sb = static_tensor[start : start + eval_bs].to(self.device_)
                db = daily_tensor[start : start + eval_bs].to(self.device_)
                dh_pred, _, _, _, day_wet_logit = self.net_(xb, sb, db)
                if use_daily_hurdle and self.wet_threshold_ > 0.0:
                    prob = torch.sigmoid(day_wet_logit)
                    dh_pred = torch.where(
                        prob >= self.wet_threshold_, dh_pred, torch.zeros_like(dh_pred)
                    )
                preds.append(dh_pred.cpu())

        output = torch.cat(preds, dim=0).numpy().astype(float)
        output = self.fallback_.fill(output, bundle.daily)
        return np.clip(output, 0.0, float(HOURS_PER_DAY))

    def fit_info(self) -> dict[str, Any]:
        """Report training convergence and optional hurdle cutoff."""
        return {
            "best_epoch": self.best_epoch_,
            "epochs_run": self.epochs_run_,
            "wet_probability_threshold": self.wet_threshold_,
        }

    def cost_info(self) -> dict[str, float | int | None]:
        """Estimate trainable parameter count and forward-pass FLOPs per sample."""
        example = torch.zeros(
            1, len(self.seq_feature_names_), self.window_hours_, device=self.device_
        )
        return {
            "n_parameters": count_parameters(self.net_),
            "flops_per_sample": flops_per_sample(self.net_, example),
        }
