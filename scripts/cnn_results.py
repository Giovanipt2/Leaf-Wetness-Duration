"""Write the results table of the CNN study (results/cnn_ablation.csv and .md).

Run after each experiment (``uv run python scripts/cnn_results.py``); unfinished experiments are
listed as pending. Every row changes one thing with respect to its reference. The difference and
its 90 % interval come from the paired station bootstrap of ``lw compare`` on the same days;
the seed-to-seed noise is not in the interval, hence the row of the reference seeds.
"""

from dataclasses import dataclass

import pandas as pd

from leafwet.data.climate import load_station_groups
from leafwet.evaluation.compare import load_oof, paired_comparison
from leafwet.utils.paths import resolve_repo_path

REFERENCE = "dhruv_tcn_st_v1"
"""Current CNN (seed 0)."""

ENSEMBLE = "yanis_cnn_ens_all"
"""Ensemble built at the end of the queue."""


@dataclass(frozen=True)
class Row:
    """One experiment of the study.

    Attributes:
        experiment: Experiment name (or specification accepted by ``lw compare``).
        change: The one thing that changes.
        reference: Experiment it is compared with.
    """

    experiment: str
    change: str
    reference: str = REFERENCE


ROWS = (
    Row("yanis_cnn_ref_bigru", "our BiGRU, same protocol"),
    Row("yanis_cnn_ref_seeds12:1", "reference CNN, seed 1 (noise)"),
    Row("yanis_cnn_ref_seeds12:2", "reference CNN, seed 2 (noise)"),
    Row(f"{REFERENCE}+yanis_cnn_ref_seeds12", "reference CNN, 3 seeds averaged"),
    Row("yanis_cnn_history48", "48 h of history (72 h window)"),
    Row("yanis_cnn_deep48", "+ fifth dilated block (dilation 16)", "yanis_cnn_history48"),
    Row("yanis_cnn_inception", "InceptionTime blocks"),
    Row("yanis_cnn_tcn_bigru", "BiGRU block after the dilated blocks"),
    Row(f"{REFERENCE}+yanis_cnn_ref_bigru", "average of the CNN and BiGRU predictions"),
    Row("yanis_cnn_hourly_head", "sum of hourly probabilities only"),
    Row("yanis_tcn_ensemble", "4 members inside one TCN"),
    Row("yanis_unet", "1D U-Net instead of the dilated blocks"),
    Row("yanis_tft", "Temporal Fusion Transformer (seeds averaged)"),
    Row("yanis_tft:0", "Temporal Fusion Transformer, seed 0"),
    Row("yanis_tft:1", "Temporal Fusion Transformer, seed 1"),
    Row("yanis_tft:2", "Temporal Fusion Transformer, seed 2"),
    Row("yanis_tft_allyears", "TFT trained on every year (seeds averaged)", "yanis_tft"),
    Row("yanis_lgbm_st", "Giovani's best LightGBM (seeds averaged)"),
    Row("dhruv_tcn_hybrid_st_v1", "Dhruv's TCN + BiGRU (seeds averaged)"),
    Row("dhruv_tcn_hybrid_st_v1:0", "Dhruv's TCN + BiGRU, seed 0"),
    Row("dhruv_tcn_hybrid_st_v1:1", "Dhruv's TCN + BiGRU, seed 1"),
    Row("dhruv_tcn_hybrid_st_v1:2", "Dhruv's TCN + BiGRU, seed 2"),
    Row("yanis_cnn_simulator", "+ leaf wetness simulator outputs"),
    Row("yanis_cnn_net_radiation", "+ estimated net radiation"),
    Row(ENSEMBLE, "weighted ensemble of the runs above"),
)
"""Experiments, in the order of the table."""


def build_table() -> pd.DataFrame:
    """Score every finished experiment against its reference.

    Returns:
        One row per experiment; scores are NaN while it is pending.
    """
    groups = load_station_groups()
    rows: list[dict[str, object]] = []
    for row in (Row(REFERENCE, "current CNN (reference)"), *ROWS):
        entry: dict[str, object] = {
            "experiment": row.experiment,
            "change": row.change,
            "compared_with": "" if row.experiment == REFERENCE else row.reference,
        }
        try:
            result = paired_comparison(load_oof(row.reference), load_oof(row.experiment), groups)
        except ValueError as error:
            rows.append({**entry, "status": "pending"})
            print(f"pending: {row.experiment} ({error})")
            continue
        entry |= {"status": "done", "cb_mae_main": result.metric_b, "n_days": result.n_days}
        if row.experiment != REFERENCE:
            entry |= {
                "difference": result.difference,
                "low_90": result.interval[0],
                "high_90": result.interval[1],
                "share_better": result.share_b_better,
            }
        rows.append(entry)
    columns = [
        "experiment", "change", "compared_with", "status", "cb_mae_main", "difference",
        "low_90", "high_90", "share_better", "n_days",
    ]  # fmt: skip
    return pd.DataFrame(rows).reindex(columns=columns)


def to_markdown(table: pd.DataFrame) -> str:
    """Format the table for the report.

    Args:
        table: Output of :func:`build_table`.

    Returns:
        Markdown text.
    """
    lines = [
        "| Experiment | Change | Compared with | Error (h) | Difference (h) | 90 % interval |",
        "|---|---|---|---|---|---|",
    ]
    for row in table.itertuples():
        score = "pending" if row.status == "pending" else f"{row.cb_mae_main:.4f}"
        known = pd.notna(row.difference)
        difference = f"{row.difference:+.4f}" if known else ""
        interval = f"[{row.low_90:+.3f}, {row.high_90:+.3f}]" if known else ""
        lines.append(
            f"| {row.experiment} | {row.change} | {row.compared_with} | {score} "
            f"| {difference} | {interval} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write both files and print the table."""
    table = build_table()
    folder = resolve_repo_path("results")
    folder.mkdir(exist_ok=True)
    table.to_csv(folder / "cnn_ablation.csv", index=False, float_format="%.4f")
    text = to_markdown(table)
    (folder / "cnn_ablation.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
