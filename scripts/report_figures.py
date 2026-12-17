"""Generate the report's error-analysis figure from the saved out-of-fold predictions.

Every number comes from the out-of-fold predictions in ``runs/`` (training data only), on the
ranking subset (clean days of years >= 2019). Output (generated, never edited by hand):

* ``report/figures/results/error_analysis.pdf``: calibration of the final model, its error by
  month against the tuned LightGBM and a climatology, and its error by station against the
  station offset.

The report's tables are written by hand from ``runs/*/eval/metrics.json``, ``runs/*/meta.json``
(cost), ``submissions/log.csv`` (public leaderboard) and ``lw compare`` (DEC-066).

Usage::

    uv run python scripts/report_figures.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from leafwet.evaluation.compare import load_oof
from leafwet.evaluation.metrics import main_rows
from leafwet.viz.style import CATEGORICAL, INK_SECONDARY, new_figure, save_figure

LGBM_ANCHOR = "giovani_gbdt_lgbm_s0_best"
"""Tuned LightGBM with the engineered features (public LB 2.690)."""

FINAL = "yanis_ens14_tcn_tft_hybrid"
"""Final model: TCN 6 seeds 0.20 + TFT 5 seeds 0.55 + TCN-BiGRU 3 seeds 0.25 (hand-in weights)."""

TRUTH_BINS = (-0.1, 0.0, 3.0, 8.0, 14.0, 20.0, 23.9, 24.1)
"""Bins of the true ``dh`` (hours) for the conditional-on-truth view."""

PREDICTION_QUANTILES = 12
"""Quantile bins of the prediction for the conditional-on-prediction view."""


def _monthly_mae(oof: pd.DataFrame) -> np.ndarray:
    """MAE of each calendar month (1–12).

    Args:
        oof: Scored OOF rows with ``date``, ``dh_true`` and ``dh_pred``.

    Returns:
        Twelve monthly MAEs.
    """
    month = pd.to_datetime(oof["date"]).dt.month
    return (oof["dh_true"] - oof["dh_pred"]).abs().groupby(month).mean().reindex(range(1, 13))


def error_figure() -> Path:
    """Error analysis of the final model, on the ranking subset (clean days from 2019).

    Panels: (a) calibration in both conditional views; (b) MAE by month of the final model, the
    tuned LightGBM and a monthly-median climatology (no model); (c) MAE of each training station
    against the absolute mean residual of that station (its offset).

    Returns:
        The saved figure path.
    """
    oof = main_rows(load_oof(FINAL)).dropna(subset=["dh_true"])
    lgbm = main_rows(load_oof(LGBM_ANCHOR)).dropna(subset=["dh_true"])
    truth, prediction = oof["dh_true"].to_numpy(), oof["dh_pred"].to_numpy()
    fig, (left, middle, right) = new_figure(width=7.2, height=2.4, ncols=3)
    by_prediction = pd.DataFrame({"t": truth, "p": prediction}).groupby(
        pd.qcut(prediction, PREDICTION_QUANTILES, duplicates="drop"), observed=True
    )
    by_truth = pd.DataFrame({"t": truth, "p": prediction}).groupby(
        pd.cut(truth, TRUTH_BINS), observed=True
    )
    left.plot([0, 24], [0, 24], color=INK_SECONDARY, linewidth=0.8, linestyle="--")
    left.plot(
        by_prediction["p"].median(), by_prediction["t"].median(), marker="o", markersize=4,
        color=CATEGORICAL[0], linewidth=2, label="truth | prediction bin",
    )  # fmt: skip
    left.plot(
        by_truth["p"].median(), by_truth["t"].median(), marker="s", markersize=4,
        color=CATEGORICAL[1], linewidth=2, label="prediction | truth bin",
    )  # fmt: skip
    left.set_xlabel("Predicted dh (h), bin median")
    left.set_ylabel("True dh (h), bin median")
    left.set_title("(a) Calibration", loc="left", fontsize=9)
    left.legend(fontsize=6.5, frameon=False, loc="lower right")

    month = pd.to_datetime(oof["date"]).dt.month
    climatology = oof["dh_true"].groupby(month).transform("median")
    reference = oof.assign(dh_pred=climatology)
    months = range(1, 13)
    middle.plot(months, _monthly_mae(reference), marker="s", markersize=4, color=INK_SECONDARY,
                linewidth=1.5, linestyle="--", label="monthly median (no model)")  # fmt: skip
    middle.plot(months, _monthly_mae(lgbm), marker="^", markersize=4, color=CATEGORICAL[1],
                linewidth=2, label="LightGBM (tuned)")  # fmt: skip
    middle.plot(months, _monthly_mae(oof), marker="o", markersize=4, color=CATEGORICAL[0],
                linewidth=2, label="final ensemble")  # fmt: skip
    middle.set_xticks(months, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    middle.set_xlabel("Month")
    middle.set_ylabel("MAE (h)")
    middle.set_ylim(0, 9.5)
    middle.set_title("(b) Error by month", loc="left", fontsize=9)
    middle.legend(fontsize=6.5, frameon=False, loc="upper center", ncols=1)

    residual = oof["dh_true"] - oof["dh_pred"]
    stations = pd.DataFrame(
        {"offset": residual.groupby(oof["station_id"]).mean().abs(),
         "mae": residual.abs().groupby(oof["station_id"]).mean()}
    )  # fmt: skip
    right.scatter(stations["offset"], stations["mae"], s=18, color=CATEGORICAL[0],
                  edgecolor="white", linewidth=0.8, zorder=3)  # fmt: skip
    correlation = stations["offset"].corr(stations["mae"])
    right.text(0.97, 0.05, f"r = {correlation:.2f}, 39 stations", transform=right.transAxes,
               ha="right", fontsize=7, color=INK_SECONDARY)  # fmt: skip
    right.set_xlabel("Station |mean residual| (h)")
    right.set_ylabel("Station MAE (h)")
    right.set_xlim(left=0)
    right.set_ylim(bottom=0)
    right.set_title("(c) Error by station", loc="left", fontsize=9)
    for axis in (left, middle, right):
        axis.xaxis.label.set_size(8)
        axis.yaxis.label.set_size(8)
        axis.tick_params(labelsize=7)
    fig.tight_layout()
    return save_figure(fig, "error_analysis", topic="results")


def main() -> None:
    """Write the figure."""
    print(f"wrote {error_figure()}")


if __name__ == "__main__":
    main()
