"""Fit the hand-in model once and predict with and without the median map (ablation, DEC-064).

The ``median_map`` contribution only post-processes the combined prediction, so the full model and
its ablation come from the same fitted members: the difference between the two files is exactly
the effect of the map (on our Mac, retraining the GRU is not deterministic). Uses the hand-in
folder exactly as the organisers do (``submission/model.py``), then writes the raw predictions
and the validated Kaggle files ``submissions/kit_full.csv`` and ``submissions/kit_nomap.csv``.

Usage::

    uv run python scripts/kit_full_and_nomap.py
"""

import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

from leafwet.utils.paths import resolve_repo_path

TRAIN_DIR = Path("data/raw/train")
"""Full training folder."""

TEST_DIR = Path("data/raw/test")
"""Full test folder (inputs only)."""

OUTPUTS = {"full": True, "nomap": False}
"""Output name → whether the median map is applied."""


def load_hand_in_model() -> type:
    """Import ``submission/model.py`` the way the kit's ``run.py`` does.

    Returns:
        The ``Model`` class.
    """
    team = resolve_repo_path("submission")
    sys.path.insert(0, str(team))
    spec = importlib.util.spec_from_file_location("team_model", team / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model


def main() -> None:
    """Fit once, predict twice, convert both outputs to Kaggle files."""
    # Resolve every repository path first: importing the hand-in sets LEAFWET_ROOT to submission/.
    train, test = resolve_repo_path(TRAIN_DIR), resolve_repo_path(TEST_DIR)
    converter = resolve_repo_path("scripts/kit_to_kaggle.py")
    outputs = {name: resolve_repo_path(f"submissions/kit_{name}") for name in OUTPUTS}
    root = resolve_repo_path(".")
    model = load_hand_in_model()()
    start = time.time()
    model.fit(str(train))
    print(f"fit: {time.time() - start:.0f} s", flush=True)
    environment = {key: value for key, value in os.environ.items() if key != "LEAFWET_ROOT"}
    for name, mapped in OUTPUTS.items():
        model.model_.median_map = mapped
        raw = outputs[name].with_name(outputs[name].name + "_raw.csv")
        model.predict(str(test)).to_csv(raw, index=False)
        subprocess.run(
            [sys.executable, str(converter), "--input", str(raw),
             "--output", str(outputs[name].with_suffix(".csv"))],
            check=True, cwd=root, env=environment,
        )  # fmt: skip


if __name__ == "__main__":
    main()
