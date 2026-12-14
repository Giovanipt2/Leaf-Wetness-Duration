"""Tests of the cost contract (DEC-029)."""

import pandas as pd
import pytest

from leafwet.evaluation.cost import (
    COST_FIELDS,
    fold_cost,
    model_size_bytes,
    pareto_front,
    summarise_cost,
)


class _Reporting:
    """Stand-in model that reports its parameters only."""

    def cost_info(self) -> dict[str, int]:
        """Report a parameter count.

        Returns:
            ``{"n_parameters": 10}``.
        """
        return {"n_parameters": 10}


def test_fold_cost_measures_and_normalises() -> None:
    """Every field is present; inference time is normalised per 1,000 rows."""
    cost = fold_cost(_Reporting(), fit_time_s=2.0, predict_time_s=0.5, n_rows=2000)
    assert set(cost) == set(COST_FIELDS)
    assert cost["predict_ms_per_1k_rows"] == pytest.approx(250.0)
    assert cost["n_parameters"] == 10 and cost["flops_per_sample"] is None
    assert cost["model_size_bytes"] == model_size_bytes(_Reporting()) > 0


def test_summary_sums_times_and_takes_medians() -> None:
    """Times are summed over folds, sizes are medians; CSV strings and blanks are handled."""
    history = [
        {"fit_time_s": "1.5", "predict_time_s": 0.1, "n_parameters": "100", "flops_per_sample": ""},
        {"fit_time_s": 2.5, "predict_time_s": "0.3", "n_parameters": 300, "flops_per_sample": None},
        {"fit_time_s": 1.0, "predict_time_s": 0.2, "n_parameters": 200},
    ]
    summary = summarise_cost(history)
    assert summary["fit_time_s"] == pytest.approx(5.0)
    assert summary["predict_time_s"] == pytest.approx(0.6)
    assert summary["n_parameters"] == 200.0
    assert summary["flops_per_sample"] is None


def test_pareto_front_keeps_non_dominated_rows() -> None:
    """A row is on the front unless another is at least as good on both axes and better on one."""
    table = pd.DataFrame(
        {
            "cb_mae": [3.5, 3.4, 3.6, 3.4, None],
            "fit_time_s": [10.0, 50.0, 60.0, 50.0, 1.0],
        }
    )
    assert list(pareto_front(table, "cb_mae", "fit_time_s")) == [True, True, False, True, False]
