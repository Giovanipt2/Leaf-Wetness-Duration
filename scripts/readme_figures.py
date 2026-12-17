"""Generate the PNG figures of ``README.md`` (GitHub does not render PDF images).

Outputs in ``docs/figures/`` (generated, never edited by hand):

* ``model_progression.png``: cross-validation error from the first baseline to the final ensemble,
  computed from the out-of-fold predictions in ``runs/`` (local files, created by ``lw train``);
* one PNG copy of each report figure of :data:`REPORT_FIGURES` (needs ``pdftocairo``, from Poppler).

Usage::

    uv run python scripts/readme_figures.py
"""

import subprocess
from pathlib import Path

from leafwet.data.climate import load_station_groups
from leafwet.evaluation.compare import load_oof
from leafwet.evaluation.metrics import climate_balanced_mae, main_rows
from leafwet.utils.paths import resolve_repo_path
from leafwet.viz.style import CATEGORICAL, INK, new_figure

OUTPUT_DIR = Path("docs/figures")
"""Folder of the README figures."""

REPORT_FIGURES = (
    Path("report/figures/eda/D11_diurnal_cycle.pdf"),
    Path("report/figures/eda/D9_regime_residual.pdf"),
    Path("report/figures/results/error_analysis.pdf"),
)
"""Report figures shown in the README."""

PROGRESSION = (
    ("Median by climate and month", "baseline_median"),
    ("LightGBM, raw daily inputs", "baseline_lightgbm"),
    ("LightGBM, engineered features, tuned", "giovani_gbdt_lgbm_s0_best"),
    (
        "Hourly GRU (10 seeds)",
        "giovani_seq_gru_tune+giovani_seq_gru_seeds12+giovani_seq_gru_seeds34"
        "+giovani_seq_gru_seeds59",
    ),
    (
        "Hourly TCN (6 seeds)",
        "dhruv_tcn_spatial_v1+dhruv_tcn_spatial_seeds12+yanis_tcn_spatial_seeds345",
    ),
    ("Hourly TFT (5 seeds)", "yanis_tft_spatial+yanis_tft_spatial_seeds34"),
    ("Final ensemble (14 networks)", "giovani_ens_g2"),
)
"""(label, run spec) of the progression. ``giovani_ens_g2`` holds the members of the final ensemble
with weights learned on the other folds, i.e. the honest score quoted in the report."""

PNG_DPI = 160
"""Resolution of the PNG files."""

MUTED = "#a9bccf"
"""Bars of the intermediate models (the final model takes the first categorical hue)."""


def progression_figure() -> Path:
    """Horizontal bars of the ranking metric, from the first baseline to the final model.

    Returns:
        The saved PNG path.
    """
    groups = load_station_groups()
    labels = [label for label, _ in PROGRESSION]
    scores = [climate_balanced_mae(main_rows(load_oof(spec)), groups) for _, spec in PROGRESSION]
    figure, axis = new_figure(width=8.0, height=3.2)
    colors = [MUTED] * (len(scores) - 1) + [CATEGORICAL[0]]
    bars = axis.barh(labels, scores, color=colors, height=0.62)
    axis.bar_label(bars, fmt="%.2f h", padding=4, fontsize=9, color=INK)
    axis.invert_yaxis()
    axis.set_xlim(0, max(scores) * 1.1)
    axis.set_xlabel("MAE on unseen stations, 5-fold cross-validation (h)")
    axis.grid(visible=False, axis="y")
    axis.set_title("Error from the first baseline to the final model", loc="left")
    path = resolve_repo_path(OUTPUT_DIR / "model_progression.png")
    figure.savefig(path, dpi=PNG_DPI)
    for label, value in zip(labels, scores, strict=True):
        print(f"{label:38s} {value:.4f}")
    return path


def copy_as_png(source: Path) -> Path:
    """Render the first page of a PDF figure as PNG.

    Args:
        source: PDF figure, relative to the repository root.

    Returns:
        The PNG path.
    """
    target = resolve_repo_path(OUTPUT_DIR / source.stem)
    command = ["pdftocairo", "-png", "-singlefile", "-r", str(PNG_DPI)]
    subprocess.run([*command, str(resolve_repo_path(source)), str(target)], check=True)
    return target.with_suffix(".png")


def main() -> None:
    """Write every README figure."""
    resolve_repo_path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    paths = [progression_figure(), *(copy_as_png(source) for source in REPORT_FIGURES)]
    print("\n".join(f"wrote {path}" for path in paths))


if __name__ == "__main__":
    main()
