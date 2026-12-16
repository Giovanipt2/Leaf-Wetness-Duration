"""Compare averages of model families for the final model (results/final_blend.csv and .md).

Each family is first averaged over its seeds, then the families are averaged with the weights
below, fixed in advance (no weight is fitted). The median correction is the one of
``lw postprocess --method map``, fitted on the other folds. Blends with missing runs are skipped.

Usage: ``uv run python scripts/final_blend.py [--runs-root runs] [--out results]``.
"""

import argparse
from pathlib import Path

import pandas as pd

from leafwet.data.climate import load_station_groups
from leafwet.data.constants import DATE_COLUMN, STATION_COLUMN
from leafwet.evaluation.compare import load_oof, paired_comparison
from leafwet.evaluation.metrics import PRED_COLUMN
from leafwet.evaluation.postprocess import nested_postprocess
from leafwet.utils.paths import resolve_repo_path

KEYS = [STATION_COLUMN, DATE_COLUMN]
"""Station-day key."""

FAMILIES = {
    "TCN": "dhruv_tcn_st_v1+yanis_cnn_ref_seeds12",
    "hybrid": "dhruv_tcn_hybrid_st_v1",
    "TFT": "yanis_tft",
    "TFT all years": "yanis_tft_allyears",
    "BiGRU": "yanis_cnn_ref_bigru",
    "LightGBM": "yanis_lgbm_st",
}
"""Family → its runs (specification of ``lw compare``)."""

REFERENCE = "TCN + hybrid + TFT"
"""Blend the others are compared with."""

BLENDS: dict[str, dict[str, float]] = {
    **{name: {name: 1.0} for name in FAMILIES},
    REFERENCE: {"TCN": 1.0, "hybrid": 1.0, "TFT": 1.0},
    "TCN + hybrid + TFT all years": {"TCN": 1.0, "hybrid": 1.0, "TFT all years": 1.0},
    "TCN + hybrid + both TFT": {"TCN": 1.0, "hybrid": 1.0, "TFT": 0.5, "TFT all years": 0.5},
    "reference + 10 % LightGBM": {"TCN": 3.0, "hybrid": 3.0, "TFT": 3.0, "LightGBM": 1.0},
    "reference + 20 % LightGBM": {"TCN": 4.0, "hybrid": 4.0, "TFT": 4.0, "LightGBM": 3.0},
}
"""Blend → relative weight of each family."""


def blend(families: dict[str, pd.DataFrame], weights: dict[str, float]) -> pd.DataFrame:
    """Weighted average of family predictions.

    Args:
        families: OOF frame of each family.
        weights: Relative weights.

    Returns:
        OOF frame on the days common to the families.
    """
    frames = {name: families[name].set_index(KEYS) for name in weights}
    result = next(iter(frames.values())).copy()
    total = sum(
        weight * frames[name][PRED_COLUMN].reindex(result.index) for name, weight in weights.items()
    )
    result[PRED_COLUMN] = total / sum(weights.values())
    return result.dropna(subset=[PRED_COLUMN]).reset_index()


def main() -> None:
    """Score every available blend, with and without the median correction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    groups = load_station_groups()
    families = {}
    for name, spec in FAMILIES.items():
        try:
            families[name] = load_oof(spec, args.runs_root)
        except ValueError as error:
            print(f"missing: {name} ({error})")
    if not set(BLENDS[REFERENCE]) <= set(families):
        raise SystemExit("the reference blend needs the TCN, the hybrid and the TFT")
    reference = blend(families, BLENDS[REFERENCE])
    rows = []
    for name, weights in BLENDS.items():
        if not set(weights) <= set(families):
            continue
        plain = blend(families, weights)
        result = paired_comparison(reference, plain, groups)
        corrected, _, _ = nested_postprocess(plain, groups, "map")
        rows.append(
            {
                "blend": name,
                "error": result.metric_b,
                "difference": result.difference,
                "low_90": result.interval[0],
                "high_90": result.interval[1],
                "error_with_median_map": paired_comparison(plain, corrected, groups).metric_b,
            }
        )
    table = pd.DataFrame(rows).sort_values("error")
    lines = [
        "| Blend | Error (h) | Against the reference (h) | 90 % interval | + median map (h) |",
        "|---|---|---|---|---|",
        *(
            f"| {r.blend} | {r.error:.4f} | {r.difference:+.4f} "
            f"| [{r.low_90:+.3f}, {r.high_90:+.3f}] | {r.error_with_median_map:.4f} |"
            for r in table.itertuples()
        ),
    ]
    out = resolve_repo_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "final_blend.csv", index=False, float_format="%.4f")
    (out / "final_blend.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
