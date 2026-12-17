"""Overnight TCN pipeline (DEC-065): regime, seeds, short Optuna study, final ensemble and kit.

Runs unattended, stage by stage, and can be restarted at any time: ``lw train`` skips completed
runs (and resumes fold by fold), the Optuna study resumes from its storage, and every decision is
recomputed from the saved OOF predictions. Every decision applies the project rule (DEC-055): a
change is adopted only if the whole 90 % interval of the paired station bootstrap is below zero.

Stages (local times are guards: a stage that would end too late is skipped, never the kit):

1. TCN with the regime indicator, seeds 0–2, vs the TCN as delivered (drop_pre), seeds 0–2.
2. Seeds 3–7 of the winning regime (8-seed TCN member; the time goes to Optuna).
3. Optuna study around the winner (learning rate, dropout, history, width) until ``TUNE_END``,
   then its best configuration (seed 0, trained by ``lw tune``).
4. If the study's best beats the default's seed 0, seeds 1–3 of the best, compared with the
   default's seeds 1–3 (the selected seed 0 is optimistic, DEC-056).
5. Candidate ensembles (GRU + LightGBM + TCN, nested weights and median map) vs e5; the final
   model is the best candidate that passes the rule, else e5.
6. Kit of the final model (generated hand-in, kit check on sample/), then its public-LB ablation
   files: full and no-map (one fit), no-physics, no-hourly-model.

Writes ``logs/night_report.md`` (stage results and decisions) and commits the light artefacts.

Usage::

    caffeinate -i uv run python scripts/night_tcn.py
"""

import json
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from leafwet.data.climate import load_station_groups
from leafwet.evaluation.compare import load_oof, paired_comparison
from leafwet.evaluation.metrics import climate_balanced_mae, main_rows
from leafwet.utils.paths import resolve_repo_path

ROOT = resolve_repo_path(".")
"""Repository root."""

REPORT = ROOT / "logs/night_report.md"
"""Stage-by-stage report."""

SPEC_FILE = Path("configs/night_ensemble_spec.json")
"""Composition of the night ensemble (DEC-065, superseded by DEC-066) given to
scripts/build_submission.py."""

GRU10 = (
    "giovani_seq_gru_tune",
    "giovani_seq_gru_seeds12",
    "giovani_seq_gru_seeds34",
    "giovani_seq_gru_seeds59",
)
"""The 10-seed GRU member."""

LGBM = ("giovani_gbdt_lgbm_s5_combined",)
"""The LightGBM member (10 seeds did not help, e7)."""

TCN_DROP = ("dhruv_tcn_spatial_v1", "dhruv_tcn_spatial_seeds12")
"""TCN as delivered (regime drop_pre), seeds 0–2."""

TCN_IND = "dhruv_tcn_spatial_ind"
"""TCN with the regime indicator, seeds 0–2."""

E5_PP = "giovani_ens_e5_pp_map"
"""Current final model (fallback)."""

SEARCH = {
    "params.learning_rate": {"type": "float", "low": 0.0005, "high": 0.002, "log": True},
    "params.dropout": {"type": "float", "low": 0.1, "high": 0.35},
    "params.history_hours": {"type": "categorical", "choices": [12, 24, 36]},
    "params.hidden_channels": {"type": "categorical", "choices": [64, 96]},
    "params.weight_decay": {"type": "float", "low": 0.00003, "high": 0.0003, "log": True},
    "params.kernel_size": {"type": "categorical", "choices": [3, 5]},
}
"""Optuna space: the v2 test (longer, wider) did not help, so the search leans smaller."""


def at(hour: int, minute: int) -> datetime:
    """Next occurrence of a local clock time (tonight or tomorrow morning).

    Args:
        hour: Hour.
        minute: Minute.

    Returns:
        The datetime.
    """
    now = datetime.now()
    moment = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return moment if moment > now - timedelta(hours=12) else moment + timedelta(days=1)


TUNE_END = at(4, 15)
"""The Optuna search stops here (its best configuration then trains, ~30 min)."""

TUNED_SEEDS_LAST_START = at(4, 50)
"""Seeds of the tuned configuration only start before this time (~90 min, ~30 min a seed)."""

DEFAULT_SEEDS = list(range(3, 8))
"""Seeds added to the default TCN member (with seeds 0–2: 8 seeds)."""

TUNED_SEEDS = (1, 2, 3)
"""Seeds of the tuned configuration, compared with the same seeds of the default."""


def log(message: str) -> None:
    """Print and append a line to the report.

    Args:
        message: Line.
    """
    line = f"- {datetime.now():%H:%M} {message}"
    print(line, flush=True)
    with REPORT.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run(command: list[str], log_name: str) -> bool:
    """Run a command with its output in ``logs/<log_name>.log``.

    Args:
        command: Command and arguments.
        log_name: Log file stem.

    Returns:
        True on success.
    """
    with (ROOT / "logs" / f"{log_name}.log").open("a", encoding="utf-8") as handle:
        code = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT).returncode
    if code != 0:
        log(f"**failed** ({code}): `{' '.join(command)}` (logs/{log_name}.log)")
    return code == 0


def write_experiment(name: str, seeds: list[int], regime: str, extra: dict | None = None) -> None:
    """Write a TCN experiment file (spatial view).

    Args:
        name: Experiment name.
        seeds: Seeds.
        regime: Data regime.
        extra: Additional top-level keys (``search``, ``tune``).
    """
    body = {"name": name, "model": "dhruv_tcn", "seeds": seeds, "view": "spatial"}
    if regime != "drop_pre":
        body["overrides"] = {"data": {"regime": regime}}
    body.update(extra or {})
    text = (
        f"# Generated by scripts/night_tcn.py (DEC-065).\n{yaml.safe_dump(body, sort_keys=False)}"
    )
    (ROOT / "configs/experiments" / f"{name}.yaml").write_text(text, encoding="utf-8")


def train(name: str) -> bool:
    """Train (or complete) an experiment.

    Args:
        name: Experiment name.

    Returns:
        True on success.
    """
    return run(["uv", "run", "lw", "train", "--experiment", name], name)


def score(spec: str) -> float:
    """Ranking metric of seed-averaged OOF predictions.

    Args:
        spec: Run spec.

    Returns:
        ``cb_mae_main``.
    """
    return climate_balanced_mae(main_rows(load_oof(spec)), load_station_groups())


def adopted(reference: str, candidate: str, label: str) -> bool:
    """Apply the decision rule and report it.

    Args:
        reference: Reference spec.
        candidate: Candidate spec.
        label: Description for the report.

    Returns:
        True if the whole 90 % interval of candidate − reference is below zero.
    """
    result = paired_comparison(load_oof(reference), load_oof(candidate), load_station_groups())
    low, high = result.interval
    decision = high < 0
    log(
        f"{label}: {result.metric_b:.4f} vs {result.metric_a:.4f}, Δ {result.difference:+.4f} "
        f"[{low:+.4f}, {high:+.4f}] → {'**adopted**' if decision else 'not adopted'}"
    )
    return decision


def ensemble(name: str, members: dict[str, str]) -> str | None:
    """Build a nested-weight ensemble and its median map.

    Args:
        name: Ensemble name.
        members: Member name → run spec.

    Returns:
        The post-processed run name, or None on failure.
    """
    specs = list(members.values())
    ok = run(["uv", "run", "lw", "ensemble", "--name", name, "--members", *specs], name)
    pp = f"{name}_pp_map"
    ok = ok and run(
        ["uv", "run", "lw", "postprocess", "--name", pp, "--input", name, "--method", "map"], pp
    )
    return pp if ok else None


def stage_regime() -> tuple[str, tuple[str, ...]]:
    """Stages 1–2: regime of the TCN and its 8 seeds.

    Returns:
        ``(regime, experiments of the 8-seed member)``.
    """
    write_experiment(TCN_IND, [0, 1, 2], "indicator")
    train(TCN_IND)
    indicator = adopted("+".join(TCN_DROP), TCN_IND, "TCN regime indicator vs drop_pre (3 seeds)")
    regime, first = ("indicator", (TCN_IND,)) if indicator else ("drop_pre", TCN_DROP)
    seeds = f"{first[0]}_seeds39" if indicator else "dhruv_tcn_spatial_seeds39"
    write_experiment(seeds, DEFAULT_SEEDS, regime)
    if train(seeds):
        total = 3 + len(DEFAULT_SEEDS)
        log(f"TCN {total} seeds ({regime}): {score('+'.join((*first, seeds))):.4f}")
        return regime, (*first, seeds)
    return regime, first


def stage_tune(regime: str, member: tuple[str, ...]) -> tuple[str, ...] | None:
    """Stages 3–4: short Optuna study and the seeds of its best configuration.

    Args:
        regime: Winning regime.
        member: Experiments of the default 8-seed member (first one holds seed 0).

    Returns:
        Experiments of the tuned member (seeds 0–3), or None if not adopted.
    """
    minutes = int((TUNE_END - datetime.now()).total_seconds() // 60)
    if minutes < 60:
        log(f"Optuna skipped: only {minutes} min left before {TUNE_END:%H:%M}")
        return None
    name = "dhruv_tcn_tune"
    tune = {"trials": 80, "timeout_minutes": minutes, "prune": True, "seed": 0, "startup_trials": 4}
    write_experiment(name, [0], regime, {"search": SEARCH, "tune": tune})
    if not run(["uv", "run", "lw", "tune", "--experiment", name], name):
        return None
    best = yaml.safe_load((ROOT / "runs" / name / "tuning/best.yaml").read_text(encoding="utf-8"))
    default_seed0 = score(f"{member[0]}:0")
    log(
        f"Optuna: {best['n_trials']} trials, best {best['best_value']:.4f} "
        f"({best['best_params']}) vs default seed 0 {default_seed0:.4f}"
    )
    if best["best_value"] > default_seed0 - 0.005:
        log("tuned configuration not clearly better on seed 0: kept the default")
        return None
    if datetime.now() > TUNED_SEEDS_LAST_START:
        log(f"no time for the tuned seeds (after {TUNED_SEEDS_LAST_START:%H:%M})")
        return None
    seeds = "dhruv_tcn_tuned_seeds13"
    run(
        ["uv", "run", "python", "scripts/experiment_from_best.py", name, seeds,
         "--regime", regime, "--seeds", *map(str, TUNED_SEEDS)],
        seeds,
    )  # fmt: skip
    if not train(seeds):
        return None
    reference = "+".join(f"{experiment}:{seed}" for experiment, seed in default_seeds(member))
    if adopted(reference, seeds, "tuned TCN vs default TCN (seeds 1–3)"):
        return (name, seeds)
    return None


def default_seeds(member: tuple[str, ...]) -> list[tuple[str, int]]:
    """(experiment, seed) of the default member's seeds in ``TUNED_SEEDS``.

    Args:
        member: Experiments of the default member.

    Returns:
        Pairs for those seeds.
    """
    pairs = []
    for experiment in member:
        config = yaml.safe_load(
            (ROOT / "configs/experiments" / f"{experiment}.yaml").read_text(encoding="utf-8")
        )
        pairs += [(experiment, int(seed)) for seed in config["seeds"] if int(seed) in TUNED_SEEDS]
    return pairs


def stage_final(tcn_members: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """Stage 5: candidate ensembles vs e5.

    Args:
        tcn_members: Label → experiments of each TCN member to try.

    Returns:
        Member name → experiments of the final model.
    """
    best, best_score = {"gru": GRU10, "lgbm": LGBM}, score(E5_PP)
    best_run = "giovani_ens_e5"
    for label, experiments in tcn_members.items():
        members = {"gru": GRU10, "lgbm": LGBM, "tcn": experiments}
        name = f"giovani_ens_night_{label}"
        pp = ensemble(name, {k: "+".join(v) for k, v in members.items()})
        if pp and adopted(E5_PP, pp, f"ensemble with TCN {label} vs e5") and score(pp) < best_score:
            best, best_score, best_run = members, score(pp), name
    log(f"final model: {best_run} ({best_score:.4f}), members {list(best)}")
    composition = {"members": {k: list(v) for k, v in best.items()}, "ensemble_run": best_run}
    (ROOT / SPEC_FILE).write_text(json.dumps(composition, indent=2) + "\n", encoding="utf-8")
    return best


ABLATION = ["bash", "scripts/kit_ablation.sh"]
"""Kit run with one contribution disabled."""


def stage_kit() -> None:
    """Stage 6: generated hand-in, kit check and the four ablation files.

    A failed build of the final composition falls back to the e5 hand-in; a failed kit check
    (e.g. no network for the fresh pip install) is reported but does not block the ablation runs,
    which use the project environment.
    """
    build = ["uv", "run", "python", "scripts/build_submission.py"]
    if not run([*build, "--spec", str(SPEC_FILE)], "night_build"):
        log("**final build failed: falling back to the e5 hand-in**")
        if not run(build, "night_build_e5"):
            log("**e5 build failed too: ablation files not produced**")
            return
    if run(["bash", "scripts/check_submission.sh"], "night_check_submission"):
        log("kit checked on sample/ (fresh venv; full model and each ablation)")
    for name, command in (
        ("full+nomap", ["uv", "run", "python", "scripts/kit_full_and_nomap.py"]),
        ("nophysics", [*ABLATION, "nophysics", '{"physics_features": false}']),
        ("nogru", [*ABLATION, "nogru", '{"hourly_sequence_model": false}']),
    ):
        start = time.time()
        if run(command, f"night_kit_{name.replace('+', '_')}"):
            log(f"kit {name}: done in {(time.time() - start) / 60:.0f} min")


def commit() -> None:
    """Commit the light artefacts of the night (never data, OOF or predictions)."""
    paths = ["configs", "runs", "submission", "scripts/night_tcn.py"]
    run(["git", "add", *paths], "night_git")
    message = (
        "Overnight TCN pipeline: regime, seeds, Optuna, final ensemble and kit (DEC-065)\n\n"
        "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
    )
    run(["git", "commit", "-q", "-m", message], "night_git")


def guarded(stage: str, function: Any, *args: Any, default: Any = None) -> Any:
    """Run a stage; on any error, report it and return ``default`` (the night goes on).

    Args:
        stage: Stage name for the report.
        function: Stage function.
        *args: Its arguments.
        default: Value returned on error.

    Returns:
        The stage's result, or ``default``.
    """
    try:
        return function(*args)
    except Exception as error:  # noqa: BLE001 - one failed stage must not stop the kit
        log(f"**{stage} failed** ({type(error).__name__}: {error}); going on")
        return default


def main() -> None:
    """Run every stage in order; the kit stage always runs."""
    REPORT.parent.mkdir(exist_ok=True)
    with REPORT.open("a", encoding="utf-8") as handle:
        handle.write(f"\n## Night run {datetime.now():%Y-%m-%d %H:%M}\n\n")
    log(f"guards: Optuna until {TUNE_END:%H:%M}, tuned seeds start before "
        f"{TUNED_SEEDS_LAST_START:%H:%M}")  # fmt: skip
    regime, member = guarded("regime", stage_regime, default=("drop_pre", TCN_DROP))
    candidates = {"default": member}
    tuned = guarded("tune", stage_tune, regime, member)
    if tuned:
        candidates["tuned"] = tuned
    if guarded("final", stage_final, candidates) is None:
        composition = {"members": {"gru": list(GRU10), "lgbm": list(LGBM)},
                       "ensemble_run": "giovani_ens_e5"}  # fmt: skip
        (ROOT / SPEC_FILE).write_text(json.dumps(composition, indent=2) + "\n", encoding="utf-8")
        log("final decision failed: e5 kept")
    stage_kit()
    guarded("commit", commit)
    log("night pipeline finished")


if __name__ == "__main__":
    main()
