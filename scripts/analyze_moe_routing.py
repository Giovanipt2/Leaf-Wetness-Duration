"""Diagnose expert routing of a completed ``yanis_bigru_MoE`` run.

For each spatial fold, the script reloads the saved ``best.pt`` checkpoint (with scaling learned
from the fold's training stations only) and runs the router on that fold's validation days. It
reports how many days each routed expert is selected, the effective output-weight share of every
expert (shared expert 0 is always active), router probabilities, diversity metrics, and routing
breakdowns by fold, season, climate and true wetness level. It also checks whether the selected
routed expert actually contributes by comparing the mixed prediction with the shared-expert-only
prediction.

Example::

    uv run python scripts/analyze_moe_routing.py \
        --run runs/yanis_bigru_MoE/yanis_bigru_MoE/seed_0 \
        --out report/moe_routing
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from leafwet.config import ModelConfig, config_hash, load_config, load_data_config
from leafwet.data.constants import (
    DATE_COLUMN,
    MAIN_METRIC_MIN_YEAR,
    STATION_COLUMN,
)
from leafwet.data.loaders import load_train_bundle
from leafwet.data.prepare import prepare_training, strip_targets
from leafwet.data.splits import load_folds
from leafwet.models.yanis_bigru import PREDICT_BATCH
from leafwet.registry.run import RunPaths, read_meta
from leafwet.training.runner import fold_bundles
from leafwet.utils.paths import resolve_repo_path


def _routing_frame(model: Any, bundle: Any, fold: int) -> pd.DataFrame:
    """Run the reloaded MoE network on one validation fold and return per-day routing details.

    Args:
        model: Reloaded fold model (``BiGRUMoEModel``).
        bundle: Validation bundle of the fold.
        fold: Fold index.

    Returns:
        One row per validation station-day with the selected routed expert, active weights,
        full router probabilities, and shared/selected/mixed daily predictions.
    """
    net = model.net_
    if net.top_k != 1:
        raise ValueError(f"this diagnostic expects top_k=1, got {net.top_k}")
    inputs = model._prepare(strip_targets(bundle))
    days, windows, static = inputs
    n_rows = len(bundle.daily)
    rows = torch.arange(n_rows, device=model.device_)
    chunks: dict[str, list[np.ndarray]] = {
        "selected_expert": [],
        "shared_weight": [],
        "routed_weight": [],
        "mixed_pred": [],
        "shared_pred": [],
        "selected_pred": [],
        **{f"router_p{e}": [] for e in range(net.num_experts)},
    }
    with torch.no_grad():
        for batch in torch.split(rows, PREDICT_BATCH):
            states = net._states(days[windows[batch]].flatten(1, 2), static[batch])
            pooled = states.mean(dim=1)
            router_logits = net.router(pooled)
            router_probs = torch.softmax(router_logits, dim=1)
            shared_score = router_logits[:, :1]
            routed_scores = router_logits[:, 1:]
            top_scores, top_index = torch.topk(routed_scores, k=1, dim=1)
            active = torch.softmax(torch.cat([shared_score, top_scores], dim=1), dim=1)
            selected = top_index[:, 0] + 1
            shared_weight, routed_weight = active[:, 0], active[:, 1]

            expert_logits = torch.stack([expert(states) for expert in net.experts], dim=1).squeeze(
                -1
            )  # (B, 8, 24)
            shared_logits = expert_logits[:, 0]
            selected_logits = torch.gather(
                expert_logits,
                1,
                selected.view(-1, 1, 1).expand(-1, 1, 24),
            ).squeeze(1)
            mixed_logits = (
                shared_weight.unsqueeze(1) * shared_logits
                + routed_weight.unsqueeze(1) * selected_logits
            )
            chunks["selected_expert"].append(selected.cpu().numpy())
            chunks["shared_weight"].append(shared_weight.cpu().numpy())
            chunks["routed_weight"].append(routed_weight.cpu().numpy())
            chunks["mixed_pred"].append(mixed_logits.sigmoid().sum(dim=1).cpu().numpy())
            chunks["shared_pred"].append(shared_logits.sigmoid().sum(dim=1).cpu().numpy())
            chunks["selected_pred"].append(selected_logits.sigmoid().sum(dim=1).cpu().numpy())
            for expert in range(net.num_experts):
                chunks[f"router_p{expert}"].append(router_probs[:, expert].cpu().numpy())
    frame = pd.DataFrame(
        {
            STATION_COLUMN: bundle.daily[STATION_COLUMN].to_numpy(),
            DATE_COLUMN: bundle.daily[DATE_COLUMN].to_numpy(),
            "fold": fold,
            **{name: np.concatenate(values) for name, values in chunks.items()},
        }
    )
    return frame


def _usage_table(frame: pd.DataFrame, num_experts: int) -> pd.DataFrame:
    """Mean active-weight share, selection count and router probability per expert."""
    n_days = len(frame)
    rows = []
    for expert in range(num_experts):
        if expert == 0:
            active = frame["shared_weight"]
            selected = np.ones(n_days, dtype=bool)
            role = "shared (always active)"
        else:
            selected = frame["selected_expert"].to_numpy() == expert
            active = np.where(selected, frame["routed_weight"], 0.0)
            role = "routed"
        rows.append(
            {
                "expert": expert,
                "role": role,
                "active_days": int(selected.sum()),
                "routed_selection_share": float(selected.mean()) if expert else np.nan,
                "mean_weight_share": float(active.mean()),
                "mean_weight_when_active": float(active[selected].mean())
                if selected.any()
                else np.nan,
                "mean_router_probability": float(frame[f"router_p{expert}"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _entropy(shares: np.ndarray) -> float:
    """Shannon entropy (base 2) of a probability vector."""
    p = shares[shares > 0]
    return float(-(p * np.log2(p)).sum())


def _diversity_row(frame: pd.DataFrame, num_experts: int, label: str = "") -> dict[str, Any]:
    """Diversity and shared-vs-routed weight summary of a routing frame."""
    counts = (
        frame["selected_expert"]
        .value_counts()
        .reindex(range(1, num_experts), fill_value=0)
        .to_numpy()
    )
    shares = counts / max(len(frame), 1)
    entropy = _entropy(shares)
    max_entropy = float(np.log2(num_experts - 1))
    row: dict[str, Any] = {
        "label": label,
        "n_days": len(frame),
        "shared_weight_mean": float(frame["shared_weight"].mean()),
        "routed_weight_mean": float(frame["routed_weight"].mean()),
        "shared_weight_median": float(frame["shared_weight"].median()),
        "shared_weight_gt_0.5_share": float((frame["shared_weight"] > 0.5).mean()),
        "max_routed_share": float(shares.max()),
        "min_routed_share": float(shares.min()),
        "selection_entropy": entropy,
        "normalized_selection_entropy": entropy / max_entropy if max_entropy else np.nan,
        "effective_routed_experts": float(2**entropy),
        "dead_routed_experts": int((counts == 0).sum()),
    }
    for expert in range(1, num_experts):
        row[f"selected_share_e{expert}"] = float(shares[expert - 1])
    return row


def _breakdown(
    frame: pd.DataFrame,
    group_column: str,
    groups: pd.Series,
    num_experts: int,
) -> pd.DataFrame:
    """Active-weight share and routed-selection share per group value."""
    rows = []
    work = frame.assign(_group=groups.to_numpy())
    for value, group in work.groupby("_group", dropna=False, observed=True):
        counts = (
            group["selected_expert"]
            .value_counts()
            .reindex(range(1, num_experts), fill_value=0)
            .to_numpy()
        )
        shares = counts / max(len(group), 1)
        weights = {}
        for expert in range(num_experts):
            if expert == 0:
                weights[f"weight_e{expert}"] = float(group["shared_weight"].mean())
            else:
                selected = group["selected_expert"].to_numpy() == expert
                weights[f"weight_e{expert}"] = float(
                    group.loc[selected, "routed_weight"].sum() / len(group)
                )
        row: dict[str, Any] = {
            group_column: value,
            "n_days": len(group),
            **weights,
            **{
                f"selected_share_e{expert}": float(shares[expert - 1])
                for expert in range(1, num_experts)
            },
        }
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n_days", ascending=False, ignore_index=True)


def _wetness_bucket(values: pd.Series) -> pd.Series:
    """Bucket true ``dh`` into dry, mixed and fully wet days."""
    bins = [-0.001, 1e-9, 4.0, 12.0, 23.999, 24.001]
    labels = ["0 h", "(0, 4) h", "[4, 12) h", "[12, 24) h", "24 h"]
    cut = pd.cut(values, bins=bins, labels=labels)
    return cut.astype(object).fillna("unknown")


def _season(months: pd.Series) -> pd.Series:
    """Meteorological season from month numbers."""
    mapping = {
        12: "DJF", 1: "DJF", 2: "DJF",
        3: "MAM", 4: "MAM", 5: "MAM",
        6: "JJA", 7: "JJA", 8: "JJA",
        9: "SON", 10: "SON", 11: "SON",
    }  # fmt: skip
    return months.map(mapping)


def _print_table(title: str, table: pd.DataFrame, float_format: str = "{:.4f}") -> None:
    """Print a titled table with compact float formatting."""
    print(f"\n=== {title} ===")
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print(table.to_string(index=False, float_format=lambda v: float_format.format(v)))


def main() -> int:
    """Run the MoE routing diagnosis and optionally write CSV summaries.

    Returns:
        Exit code 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        default=Path("runs/yanis_bigru_MoE/yanis_bigru_MoE/seed_0"),
        help="completed MoE run folder",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="optional folder for the CSV summaries",
    )
    args = parser.parse_args()

    run_paths = RunPaths(resolve_repo_path(args.run))
    meta = read_meta(run_paths)
    if meta is None or meta.get("status") != "completed":
        raise ValueError(f"{run_paths.root}: run is not completed")
    model_config = load_config(ModelConfig, run_paths.config)
    if model_config.name != "yanis_bigru_MoE":
        raise ValueError(f"{run_paths.root}: expected yanis_bigru_MoE, got {model_config.name}")
    if config_hash(model_config) != meta.get("model_config_hash"):
        raise ValueError(f"{run_paths.root}: config hash mismatch")
    data_config = load_data_config()
    if config_hash(data_config) != meta.get("data_config_hash"):
        raise ValueError(f"{run_paths.root}: data config hash mismatch")
    folds = load_folds()
    if folds.fingerprint != meta.get("folds_fingerprint"):
        raise ValueError(f"{run_paths.root}: folds fingerprint mismatch")

    from predict_test_folds import load_fold_model

    out_dir = resolve_repo_path(args.out) if args.out is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    prepared = prepare_training(
        load_train_bundle(resolve_repo_path(data_config.raw_dir)),
        data_config,
        model_config.data,
    )
    num_experts = int(model_config.params.get("num_experts", 8))
    frames = []
    for fold in range(folds.n_folds):
        train_fit, _, valid, _ = fold_bundles(prepared, folds, fold, str(meta["view"]))
        model = load_fold_model(
            model_config,
            meta,
            train_fit,
            run_paths.checkpoints / f"fold_{fold}" / "best.pt",
            str(model_config.params.get("device", "auto")),
        )
        routing = _routing_frame(model, valid, fold)
        oof = pd.read_parquet(run_paths.oof / f"fold_{fold}.parquet")
        merged = routing.merge(
            oof[["station_id", "date", "dh_true", "dh_pred", "flagged"]],
            on=["station_id", "date"],
            how="left",
            validate="one_to_one",
        )
        if len(merged) != len(routing):
            raise ValueError(f"fold {fold}: OOF merge changed the number of rows")
        diff = np.abs(merged["mixed_pred"].to_numpy() - merged["dh_pred"].to_numpy())
        max_diff = float(np.nanmax(diff)) if np.isfinite(diff).any() else float("nan")
        print(
            f"fold {fold}: {len(routing)} validation days, "
            f"reloaded-vs-OOF max|diff| = {max_diff:.2e} h"
        )
        frames.append(merged)
        del model

    frame = pd.concat(frames, ignore_index=True)
    frame["climate"] = frame[STATION_COLUMN].map(folds.groups)
    frame["season"] = _season(frame[DATE_COLUMN].dt.month)
    frame["wetness"] = _wetness_bucket(frame["dh_true"])
    frame["main_subset"] = (frame[DATE_COLUMN].dt.year >= MAIN_METRIC_MIN_YEAR) & (
        ~frame["flagged"].fillna(True)
    )

    usage = _usage_table(frame, num_experts)
    _print_table("Expert usage over all validation days", usage)

    fold_rows = []
    for fold, fold_frame in frame.groupby("fold"):
        fold_rows.append(_diversity_row(fold_frame, num_experts, label=f"fold {fold}"))
    fold_rows.append(_diversity_row(frame, num_experts, label="ALL"))
    fold_summary = pd.DataFrame(fold_rows)
    _print_table("Routing diversity and shared-vs-routed weights", fold_summary)

    for column, title in (
        ("season", "Routing by season"),
        ("climate", "Routing by climate group"),
        ("wetness", "Routing by true wetness level"),
    ):
        table = _breakdown(frame, column, frame[column], num_experts)
        _print_table(title, table)
        if out_dir is not None:
            table.to_csv(out_dir / f"by_{column}.csv", index=False)

    # Effectiveness of the routed expert: compare the mixed output with shared-expert-only.
    present = frame[frame["dh_true"].notna()].copy()
    subsets = (
        ("all days", present),
        ("main subset", present[present["main_subset"]]),
    )
    for subset_name, subset in subsets:
        if subset.empty:
            continue
        target = subset["dh_true"].to_numpy(dtype=float)
        rows = {}
        for name, pred in (
            ("mixed", subset["dh_pred"].to_numpy(dtype=float)),
            ("shared only", subset["shared_pred"].to_numpy(dtype=float)),
            ("selected only", subset["selected_pred"].to_numpy(dtype=float)),
        ):
            rows[name] = float(np.mean(np.abs(pred - target)))
        print(
            f"\n{subset_name} MAE ({len(subset)} days): "
            + ", ".join(f"{name} {value:.4f} h" for name, value in rows.items())
        )
        if subset_name == "main subset":
            for expert in range(1, num_experts):
                sel = subset[subset["selected_expert"] == expert]
                if sel.empty:
                    continue
                mixed_mae = float(np.mean(np.abs(sel["dh_pred"] - sel["dh_true"])))
                shared_mae = float(np.mean(np.abs(sel["shared_pred"] - sel["dh_true"])))
                print(
                    f"  expert {expert}: n={len(sel)}, mixed MAE {mixed_mae:.4f}, "
                    f"shared-only MAE {shared_mae:.4f}, "
                    f"mean routed weight {sel['routed_weight'].mean():.4f}"
                )

    if out_dir is not None:
        usage.to_csv(out_dir / "expert_usage.csv", index=False)
        fold_summary.to_csv(out_dir / "fold_summary.csv", index=False)
        frame.to_parquet(out_dir / "daily_routing.parquet", index=False)
        print(f"\nwrote summary CSVs and daily_routing.parquet to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
