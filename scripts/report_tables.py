"""Generate the report's results tables and error-analysis figure from the saved runs.

Every number comes from the out-of-fold predictions in ``runs/`` (training data only), with the
ranking metric (climate-balanced MAE on clean days of years ≥ 2019) of seed-averaged predictions
and the paired station bootstrap of ``lw compare``. Outputs (generated, never edited by hand):

* ``report/tables/main_results.tex``: model progression, each step vs the previous one;
* ``report/tables/negative_results.tex``: ideas tested and rejected, vs their reference;
* ``report/figures/results/error_analysis.pdf``: calibration of the final model and monthly error.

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


def error_figure() -> Path:
    """Calibration of the final model (both conditional views) and its error by month.

    Returns:
        The saved figure path.
    """
    oof = main_rows(load_oof("giovani_ens_e5_pp_map")).dropna(subset=["dh_true"])
    truth, prediction = oof["dh_true"].to_numpy(), oof["dh_pred"].to_numpy()
    fig, (left, right) = new_figure(width=7.2, height=2.6, ncols=2)
    by_prediction = pd.DataFrame({"t": truth, "p": prediction}).groupby(
        pd.qcut(prediction, PREDICTION_QUANTILES, duplicates="drop"), observed=True
    )
    by_truth = pd.DataFrame({"t": truth, "p": prediction}).groupby(
        pd.cut(truth, TRUTH_BINS), observed=True
    )
    left.plot([0, 24], [0, 24], color=INK_SECONDARY, linewidth=0.8, linestyle="--")
    left.plot(
        by_prediction["p"].median(), by_prediction["t"].median(), marker="o", markersize=4,
        color=CATEGORICAL[0], linewidth=2, label="median truth | prediction bin",
    )  # fmt: skip
    left.plot(
        by_truth["p"].median(), by_truth["t"].median(), marker="s", markersize=4,
        color=CATEGORICAL[1], linewidth=2, label="median prediction | truth bin",
    )  # fmt: skip
    left.set_xlabel("Predicted dh (h)")
    left.set_ylabel("True dh (h)")
    left.set_title("(a) Calibration", loc="left", fontsize=9)
    left.legend(fontsize=7, frameon=False, loc="upper left")
    month = pd.to_datetime(oof["date"]).dt.month.to_numpy()
    rows = []
    for value in range(1, 13):
        sel = month == value
        dispersion = np.mean(np.abs(truth[sel] - np.median(truth[sel])))
        rows.append((value, np.mean(np.abs(truth[sel] - prediction[sel])), dispersion))
    table = pd.DataFrame(rows, columns=["month", "model", "climatology"])
    right.plot(table["month"], table["climatology"], marker="s", markersize=4,
               color=CATEGORICAL[1], linewidth=2, label="monthly median (no model)")  # fmt: skip
    right.plot(table["month"], table["model"], marker="o", markersize=4,
               color=CATEGORICAL[0], linewidth=2, label="final model")  # fmt: skip
    right.set_xticks(range(1, 13))
    right.set_xlabel("Month")
    right.set_ylabel("MAE (h)")
    right.set_ylim(bottom=0)
    right.set_title("(b) Error by month", loc="left", fontsize=9)
    right.legend(fontsize=7, frameon=False, loc="lower left")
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
