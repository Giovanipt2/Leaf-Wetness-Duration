"""Generate the report's results tables and error-analysis figure from the saved runs.

Every number comes from the out-of-fold predictions in ``runs/`` (training data only), with the
ranking metric (climate-balanced MAE on clean days of years ≥ 2019) of seed-averaged predictions
and the paired station bootstrap of ``lw compare``. Outputs (generated, never edited by hand):

* ``report/tables/main_results.tex``: model progression, each step vs the previous one;
* ``report/tables/negative_results.tex``: ideas tested and rejected, vs their reference;
* ``report/figures/results/error_analysis.pdf``: calibration of the final model, its error by
  month against LightGBM and a climatology, and its error by station against the station offset.

Usage::

    uv run python scripts/report_tables.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from leafwet.data.climate import load_station_groups
from leafwet.evaluation.compare import load_oof, paired_comparison
from leafwet.evaluation.metrics import climate_balanced_mae, main_rows
from leafwet.utils.paths import resolve_repo_path
from leafwet.viz.style import CATEGORICAL, INK_SECONDARY, new_figure, save_figure

TABLE_DIR = Path("report/tables")
"""Folder of the generated tables."""

GRU10 = "+".join(
    [
        "giovani_seq_gru_tune",
        "giovani_seq_gru_seeds12",
        "giovani_seq_gru_seeds34",
        "giovani_seq_gru_seeds59",
    ]
)
"""The 10-seed GRU member."""

GRU_REFERENCE = "giovani_seq_gru_seeds12+giovani_seq_gru_seeds34"
"""Non-selected GRU seeds 1–4: the fair reference of the GRU refinements (DEC-056)."""

PROGRESSION = (
    ("Climate $\\times$ month median", "baseline_median"),
    ("LightGBM, raw daily inputs", "baseline_lightgbm"),
    ("LightGBM + physics features", "giovani_gbdt_lgbm_default"),
    ("\\quad + Optuna (25 trials)", "giovani_gbdt_lgbm_s0_best"),
    ("\\quad + regime indicator, aligned nights, extra physics", "giovani_gbdt_lgbm_s5_combined"),
    ("Hourly bidirectional GRU (10 seeds)", GRU10),
    ("Ensemble GRU + LightGBM (CV weights)", "giovani_ens_e5"),
    ("\\quad + median map (final model)", "giovani_ens_e5_pp_map"),
)
"""(label, run spec) of the model progression, in order."""

PUBLIC_LB = {"giovani_gbdt_lgbm_s0_best": "2.690"}
"""Public leaderboard scores of the submitted configurations (Kaggle, 7 stations)."""

LGBM = "giovani_gbdt_lgbm_s5_combined"
"""Final LightGBM member (reference of the LightGBM refinements)."""

LGBM_ANCHOR = "giovani_gbdt_lgbm_s0_best"
"""Tuned LightGBM before the one-axis refinements (reference of the loss and weight tests)."""

FINAL = "yanis_ens14_tcn_tft_hybrid"
"""Final model: TCN 6 seeds 0.20 + TFT 5 seeds 0.55 + TCN-BiGRU 3 seeds 0.25 (hand-in weights)."""

NEGATIVE = (
    ("LightGBM + next-day inputs", LGBM, "giovani_gbdt_lgbm_s6_lead"),
    ("GRU + 12 h of the next day", GRU_REFERENCE, "giovani_seq_gru_lookahead12"),
    ("GRU window 144 h (vs 96 h)", GRU_REFERENCE, "giovani_seq_gru_r1_window144"),
    ("GRU auxiliary weight 3 (vs 1)", GRU_REFERENCE, "giovani_seq_gru_r1_aux3"),
    (
        "LightGBM + ERA5 daily aggregates",
        "giovani_gbdt_lgbm_s5_combined",
        "giovani_gbdt_lgbm_s7_era5",
    ),
    ("GRU + ERA5 hourly channels", GRU_REFERENCE, "giovani_seq_gru_era5"),
    (
        "CatBoost instead of LightGBM",
        "giovani_gbdt_lgbm_s5_combined",
        "giovani_gbdt_catboost_s5_combined",
    ),
    ("LightGBM Huber loss (vs L1)", LGBM_ANCHOR, "giovani_gbdt_lgbm_s2_huber1"),
    (
        "LightGBM station-balanced weights",
        "giovani_gbdt_lgbm_s0_best",
        "giovani_gbdt_lgbm_s3_w_station",
    ),
    ("Ensemble + Transformer member", "giovani_ens_e5_pp_map", "giovani_ens_e4_pp_map"),
)
"""(label, reference spec, candidate spec) of the rejected ideas."""

TRUTH_BINS = (-0.1, 0.0, 3.0, 8.0, 14.0, 20.0, 23.9, 24.1)
"""Bins of the true ``dh`` (hours) for the conditional-on-truth view."""

PREDICTION_QUANTILES = 12
"""Quantile bins of the prediction for the conditional-on-prediction view."""


def score(spec: str, groups: dict[str, str]) -> tuple[float, pd.DataFrame]:
    """Ranking metric of a configuration and its OOF frame.

    Args:
        spec: Run spec (``experiment`` or ``a+b``).
        groups: Station → climate group.

    Returns:
        ``(cb_mae_main, oof)``.
    """
    oof = load_oof(spec)
    return climate_balanced_mae(main_rows(oof), groups), oof


def interval_text(reference: pd.DataFrame, candidate: pd.DataFrame, groups: dict) -> str:
    """Difference and 90 % interval of candidate − reference, as LaTeX.

    Args:
        reference: OOF of the reference.
        candidate: OOF of the candidate.
        groups: Station → climate group.

    Returns:
        ``−0.012 [−0.020, −0.004]``-style text.
    """
    result = paired_comparison(reference, candidate, groups)
    low, high = result.interval
    return f"${result.difference:+.3f}$ [${low:+.3f}$, ${high:+.3f}$]"


def main_results(groups: dict[str, str]) -> str:
    """LaTeX table of the model progression.

    Args:
        groups: Station → climate group.

    Returns:
        The table.
    """
    lines = [
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Model & CV MAE (h) & $\\Delta$ vs previous row [90\\,\\% CI] & Public LB \\\\",
        "\\midrule",
    ]
    previous = None
    for label, spec in PROGRESSION:
        value, oof = score(spec, groups)
        delta = interval_text(previous, oof, groups) if previous is not None else "---"
        lines.append(f"{label} & {value:.3f} & {delta} & {PUBLIC_LB.get(spec, '---')} \\\\")
        previous = oof
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def negative_results(groups: dict[str, str]) -> str:
    """LaTeX table of the rejected ideas.

    Args:
        groups: Station → climate group.

    Returns:
        The table.
    """
    lines = [
        "\\begin{tabular}{lc}",
        "\\toprule",
        "Change (vs its reference) & $\\Delta$ CV MAE (h) [90\\,\\% CI] \\\\",
        "\\midrule",
    ]
    for label, reference, candidate in NEGATIVE:
        text = interval_text(load_oof(reference), load_oof(candidate), groups)
        lines.append(f"{label} & {text} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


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
                linewidth=2, label="LightGBM + physics")  # fmt: skip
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
    """Write the tables and the figure."""
    groups = load_station_groups()
    folder = resolve_repo_path(TABLE_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "main_results.tex").write_text(main_results(groups), encoding="utf-8")
    (folder / "negative_results.tex").write_text(negative_results(groups), encoding="utf-8")
    print(f"wrote {folder}/main_results.tex, negative_results.tex and {error_figure()}")


if __name__ == "__main__":
    main()
