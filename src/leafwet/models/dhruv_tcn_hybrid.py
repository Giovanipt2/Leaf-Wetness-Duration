"""Multi-scale FiLM-SE 1D TCN + BiGRU hybrid with D+1 dawn context."""

import math
import os
import tempfile
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from torch import nn

from leafwet.data.bundle import DataBundle
from leafwet.data.calendar import lag_by_date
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
from leafwet.models.dhruv_tcn import (
    CYCLIC_DAILY_HOURS,
    DAILY_MISSING_INDICATORS,
    HOURLY_MISSING_INDICATORS,
    NON_INPUT_DAILY_COLUMNS,
    SKEWED_DAILY_COLUMNS,
    SKEWED_ENGINEERED_COLUMNS,
    SKEWED_HOURLY_COLUMNS,
    InceptionStem1D,
    _contiguous_1h_diff,
    _group_norm,
    _hourly_hours_since_rain,
    _unscaled_channel_indices,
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
    "history_hours": 36,
    "future_hours": 6,
    "hidden_channels": 80,
    "cond_dim": 48,
    "daily_hidden_dim": 80,
    "bigru_hidden": 48,
    "kernel_size": 3,
    "dilations": [1, 2, 4, 8],
    "dropout": 0.25,
    "learning_rate": 1e-3,
    "min_learning_rate": 1e-5,
    "lr_warmup_epochs": 2,
    "lr_t_max": 32,
    "weight_decay": 2e-4,
    "grad_clip_norm": 1.0,
    "daily_loss_weight": 1.0,
    "hourly_sum_loss_weight": 0.25,
    "hourly_loss_weight": 0.15,
    "hourly_bce_weight": 0.1,
    "daily_bce_weight": 0.1,
    "max_daily_delta": 6.0,
    "wet_epsilon": 0.05,
    "wet_probability_threshold": 0.0,
    "batch_size": 128,
    "max_epochs": 50,
    "patience": 10,
    "device": "auto",
    "interpolation_max_gap_hours": 3,
    "other_climate_loss_weight": 0.25,
}
"""Default hyperparameters for the FiLM-SE TCN + BiGRU hybrid."""

EXTRA_LAG_COLUMNS = ("i1n", "etpp", "u4", "tx", "tn")
"""Daily-only variables lagged by 1 day into the daily conditioning branch."""


class _WarmupCosineFactor:
    """Callable multiplier for ``LambdaLR`` with linear warmup and bounded cosine decay."""

    def __init__(self, warmup_epochs: int, t_max: int, min_ratio: float) -> None:
        self.warmup_epochs = max(int(warmup_epochs), 0)
        self.t_max = max(int(t_max), self.warmup_epochs + 1)
        self.min_ratio = float(min_ratio)

    def __call__(self, epoch: int) -> float:
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            return float(epoch + 1) / float(self.warmup_epochs + 1)
        if epoch >= self.t_max:
            return self.min_ratio
        progress = float(epoch - self.warmup_epochs) / float(self.t_max - self.warmup_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_ratio + (1.0 - self.min_ratio) * cosine


class SqueezeExcite1D(nn.Module):
    """Channel-wise Squeeze-and-Excitation gating over temporal feature maps."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        """Initialize bottleneck channel-attention MLP."""
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reweight ``(batch, channels, time)`` channels using temporal global average."""
        scale = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * scale


class DilatedFiLMSEBlock(nn.Module):
    """Symmetric dilated TCN block with static+seasonal FiLM and 1D Squeeze-and-Excitation."""

    def __init__(
        self,
        channels: int,
        cond_dim: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        """Initialize FiLM-conditioned dilated convolutions and SE gating."""
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd for symmetric padding, got {kernel_size}")
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation
        )
        self.norm1 = _group_norm(channels)
        self.film = nn.Linear(cond_dim, 2 * channels)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation
        )
        self.norm2 = _group_norm(channels)
        self.se = SqueezeExcite1D(channels)
        self.drop = nn.Dropout1d(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Apply FiLM modulation, dilated convs, SE channel attention, and residual add."""
        h = self.norm1(self.conv1(x))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        scale = 1.0 + torch.tanh(gamma).unsqueeze(-1)
        h = scale * h + beta.unsqueeze(-1)
        h = self.drop(functional.gelu(h))
        h = self.se(self.norm2(self.conv2(h)))
        h = self.drop(functional.gelu(h))
        return x + h


class TCNHybridNet(nn.Module):
    """Multi-scale FiLM-SE 1D TCN + BiGRU tail with unbiased hourly-daily calibration."""

    def __init__(
        self,
        seq_channels: int,
        static_size: int,
        daily_size: int,
        history_hours: int,
        hidden_channels: int,
        cond_dim: int,
        daily_hidden_dim: int,
        bigru_hidden: int,
        kernel_size: int,
        dilations: tuple[int, ...],
        dropout: float,
        max_daily_delta: float,
        use_bigru_tail: bool,
        use_hourly_hurdle: bool,
        use_daily_hurdle: bool,
        use_daily_calibration: bool,
    ) -> None:
        """Initialize multi-scale conv stem, FiLM-SE TCN stack, BiGRU tail, and heads."""
        super().__init__()
        self.static_size = static_size
        self.daily_size = daily_size
        self.history_hours = history_hours
        self.max_daily_delta = max_daily_delta
        self.use_bigru_tail = use_bigru_tail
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
                DilatedFiLMSEBlock(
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

        if use_bigru_tail:
            self.bigru = nn.GRU(
                input_size=hidden_channels,
                hidden_size=bigru_hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.bigru_proj = nn.Linear(2 * bigru_hidden, hidden_channels)
            self.bigru_norm = _group_norm(hidden_channels)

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
        seq = functional.gelu(self.post_tcn_norm(skip_sum / math.sqrt(len(self.blocks) + 1)))

        if self.use_bigru_tail:
            gru_seq, _ = self.bigru(seq.transpose(1, 2))
            gru_out = self.bigru_proj(gru_seq).transpose(1, 2)
            seq = functional.gelu(self.bigru_norm(seq + gru_out))

        target_seq = seq[:, :, self.history_hours : self.history_hours + HOURS_PER_DAY]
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

        dh_pred = (
            torch.sigmoid(day_wet_logit) * dh_calibrated if self.use_daily_hurdle else dh_calibrated
        )
        return dh_pred, dh_hourly, h_pred, hour_wet_logit, day_wet_logit


@register("dhruv_tcn_hybrid")
class TCNHybridModel(BaseModel):
    """Multi-scale FiLM-SE TCN + BiGRU hybrid with past and D+1 dawn context."""

    def _param(self, key: str) -> Any:
        return self.params.get(key, DEFAULTS[key])

    @staticmethod
    def _climate_types(station_ids: np.ndarray) -> np.ndarray:
        groups = load_station_groups()
        groups.update(TEST_STATION_CLIMATES)
        return np.asarray([groups.get(str(station), "outside") for station in station_ids])

    def _build_hourly_feature_table(
        self, hourly: pd.DataFrame, raw_cols: list[str]
    ) -> tuple[pd.DataFrame, list[str]]:
        """Compute per-hour cleaned, log-transformed, and condensation physics features."""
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
            table["phys_dpd_clip"] = np.clip(dpd, 0.0, 15.0).astype(np.float32)
            table["phys_rh_excess_80"] = np.clip(rh - 80.0, 0.0, 20.0).astype(np.float32)
            table["phys_rh_excess_90"] = np.clip(rh - 90.0, 0.0, 10.0).astype(np.float32)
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
        """Build static+seasonal FiLM descriptors and full daily context features."""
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

            if self.flags.get("extra_daily_lags", True):
                lag_cols = [col for col in EXTRA_LAG_COLUMNS if col in daily.columns]
                if lag_cols:
                    lagged = lag_by_date(daily, lag_cols, days=1).reset_index(drop=True)
                    for col in lagged.columns:
                        arr = lagged[col].to_numpy(dtype=np.float32)
                        base_col = col.removesuffix("_lag1")
                        if use_log and base_col in SKEWED_DAILY_COLUMNS:
                            arr = np.where(
                                np.isfinite(arr), np.log1p(np.clip(arr, 0.0, None)), np.nan
                            )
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
        """Assemble ``(N, history + 24 + future, C)`` sequence tensors without crossing gaps."""
        history_hours = int(self._param("history_hours"))
        future_hours = int(self._param("future_hours"))
        if history_hours < 0 or future_hours < 0:
            raise ValueError("history_hours and future_hours must be >= 0")
        window_hours = history_hours + HOURS_PER_DAY + future_hours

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
            "is_future_day",
        ]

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
        target_end = history_hours + HOURS_PER_DAY
        x[:, history_hours:target_end, :n_hourly_feats] = grid_x[d0_codes]
        present[:, history_hours:target_end] = grid_present[d0_codes]
        y_hour[:, :] = grid_y[d0_codes]

        # Past history slots [0 : history_hours]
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
                win_end = history_hours - (day_offset - 1) * HOURS_PER_DAY
                win_start = max(0, history_hours - day_offset * HOURS_PER_DAY)
                n_take = win_end - win_start
                h_start = HOURS_PER_DAY - n_take
                x[:, win_start:win_end, :n_hourly_feats] = grid_x[dk_codes, h_start:HOURS_PER_DAY]
                present[:, win_start:win_end] = grid_present[dk_codes, h_start:HOURS_PER_DAY]

        # Future dawn slots [history_hours + 24 : window_hours] (calendar-safe, DEC-012)
        if future_hours > 0:
            max_future_offset = (future_hours - 1) // HOURS_PER_DAY + 1
            for day_offset in range(1, max_future_offset + 1):
                shifted_dates = daily_dates + pd.Timedelta(days=day_offset)
                dk_codes = np.asarray(
                    [
                        unique_h_days.get((sid, dt), 0)
                        for sid, dt in zip(station_ids, shifted_dates, strict=True)
                    ],
                    dtype=np.int64,
                )
                win_start = target_end + (day_offset - 1) * HOURS_PER_DAY
                win_end = min(window_hours, win_start + HOURS_PER_DAY)
                n_take = win_end - win_start
                x[:, win_start:win_end, :n_hourly_feats] = grid_x[dk_codes, :n_take]
                present[:, win_start:win_end] = grid_present[dk_codes, :n_take]

        slot_hours = np.empty(window_hours, dtype=np.float32)
        for s in range(history_hours):
            offset = s - history_hours
            slot_hours[s] = float(HOURS_PER_DAY - ((-offset - 1) % HOURS_PER_DAY))
        slot_hours[history_hours:target_end] = np.arange(1, HOURS_PER_DAY + 1, dtype=np.float32)
        for s in range(target_end, window_hours):
            slot_hours[s] = float(((s - target_end) % HOURS_PER_DAY) + 1)

        angle = 2.0 * np.pi * slot_hours / float(HOURS_PER_DAY)
        x[:, :, n_hourly_feats] = np.sin(angle)[None, :]
        x[:, :, n_hourly_feats + 1] = np.cos(angle)[None, :]
        x[:, :, n_hourly_feats + 2] = present.astype(np.float32)
        x[:, :, n_hourly_feats + 3] = 0.0
        x[:, history_hours:target_end, n_hourly_feats + 3] = 1.0
        x[:, :, n_hourly_feats + 4] = 0.0
        x[:, target_end:, n_hourly_feats + 4] = 1.0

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
        """Fit the TCN-BiGRU hybrid with warmup+cosine LR and exact checkpoint restoration."""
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
        seq_unscaled = _unscaled_channel_indices(
            self.seq_feature_names_, ("miss_h_", "is_future_day")
        )
        self.seq_means_[seq_unscaled] = 0.0
        self.seq_stds_[seq_unscaled] = 1.0

        self.static_medians_ = _column_medians(static_train_raw)
        filled_static = np.where(
            np.isfinite(static_train_raw), static_train_raw, self.static_medians_[None, :]
        )
        self.static_means_ = filled_static.mean(axis=0)
        self.static_stds_ = np.maximum(filled_static.std(axis=0), MIN_STD)
        for idx, name in enumerate(self.static_feature_names_):
            if name in ("doy_sin", "doy_cos"):
                self.static_means_[idx] = 0.0
                self.static_stds_[idx] = 1.0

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
        daily_unscaled = _unscaled_channel_indices(self.daily_feature_names_, ("miss_d_",))
        for idx, name in enumerate(self.daily_feature_names_):
            if name.endswith("_sin") or name.endswith("_cos"):
                self.daily_means_[idx] = 0.0
                self.daily_stds_[idx] = 1.0
        self.daily_means_[daily_unscaled] = 0.0
        self.daily_stds_[daily_unscaled] = 1.0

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
        use_bigru_tail = bool(self.flags.get("use_bigru_tail", True))
        use_hourly_hurdle = bool(self.flags.get("use_hourly_hurdle", True))
        use_daily_hurdle = bool(self.flags.get("use_daily_hurdle", False))
        use_daily_calibration = bool(self.flags.get("use_daily_calibration", True))

        self.net_ = TCNHybridNet(
            seq_channels=len(self.seq_feature_names_),
            static_size=len(self.static_feature_names_),
            daily_size=len(self.daily_feature_names_),
            history_hours=int(self._param("history_hours")),
            hidden_channels=int(self._param("hidden_channels")),
            cond_dim=int(self._param("cond_dim")),
            daily_hidden_dim=int(self._param("daily_hidden_dim")),
            bigru_hidden=int(self._param("bigru_hidden")),
            kernel_size=int(self._param("kernel_size")),
            dilations=dilations,
            dropout=float(self._param("dropout")),
            max_daily_delta=float(self._param("max_daily_delta")),
            use_bigru_tail=use_bigru_tail,
            use_hourly_hurdle=use_hourly_hurdle,
            use_daily_hurdle=use_daily_hurdle,
            use_daily_calibration=use_daily_calibration,
        ).to(self.device_)

        max_epochs = int(self._param("max_epochs"))
        lr = float(self._param("learning_rate"))
        min_lr = float(self._param("min_learning_rate"))
        optimizer = torch.optim.AdamW(
            self.net_.parameters(),
            lr=lr,
            weight_decay=float(self._param("weight_decay")),
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=_WarmupCosineFactor(
                warmup_epochs=int(self._param("lr_warmup_epochs")),
                t_max=int(self._param("lr_t_max")),
                min_ratio=min_lr / max(lr, MIN_STD),
            ),
        )

        batch_size = int(self._param("batch_size"))
        grad_clip = float(self._param("grad_clip_norm"))
        daily_w = float(self._param("daily_loss_weight"))
        hourly_sum_w = float(self._param("hourly_sum_loss_weight"))
        hourly_w = float(self._param("hourly_loss_weight"))
        hourly_bce_w = float(self._param("hourly_bce_weight"))
        daily_bce_w = float(self._param("daily_bce_weight"))
        wet_eps = float(self._param("wet_epsilon"))
        self.wet_threshold_ = float(self._param("wet_probability_threshold"))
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

                if daily_bce_w > 0.0:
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

        def evaluate() -> float:
            if valid is None:
                return last_loss["value"]
            preds: list[torch.Tensor] = []
            eval_bs = max(batch_size * 4, 256)
            self.net_.eval()
            with torch.no_grad():
                for start in range(0, len(x_valid), eval_bs):
                    xb = x_valid[start : start + eval_bs].to(self.device_)
                    sb = static_valid[start : start + eval_bs].to(self.device_)
                    db = daily_valid[start : start + eval_bs].to(self.device_)
                    dh_pred, _, _, _, day_wet_logit = self.net_(xb, sb, db)
                    if self.wet_threshold_ > 0.0:
                        prob = torch.sigmoid(day_wet_logit)
                        dh_pred = torch.where(
                            prob >= self.wet_threshold_, dh_pred, torch.zeros_like(dh_pred)
                        )
                    preds.append(dh_pred.cpu())
            pred_tensor = torch.cat(preds, dim=0).clamp(0.0, float(HOURS_PER_DAY))
            return weighted_mean((pred_tensor - y_valid).abs(), valid_weights).item()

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
        preds: list[torch.Tensor] = []
        self.net_.eval()
        with torch.no_grad():
            for start in range(0, len(x_tensor), eval_bs):
                xb = x_tensor[start : start + eval_bs].to(self.device_)
                sb = static_tensor[start : start + eval_bs].to(self.device_)
                db = daily_tensor[start : start + eval_bs].to(self.device_)
                dh_pred, _, _, _, day_wet_logit = self.net_(xb, sb, db)
                if self.wet_threshold_ > 0.0:
                    prob = torch.sigmoid(day_wet_logit)
                    dh_pred = torch.where(
                        prob >= self.wet_threshold_, dh_pred, torch.zeros_like(dh_pred)
                    )
                preds.append(dh_pred.cpu())

        output = torch.cat(preds, dim=0).numpy().astype(float)
        output = self.fallback_.fill(output, bundle.daily)
        return np.clip(output, 0.0, float(HOURS_PER_DAY))

    def fit_info(self) -> dict[str, Any]:
        """Report training convergence."""
        return {
            "best_epoch": self.best_epoch_,
            "epochs_run": self.epochs_run_,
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
