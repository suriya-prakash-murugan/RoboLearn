"""Grouping seeds, aggregating, plotting, and reading model filenames."""
from pathlib import Path

import pytest

from robolearn.evaluation.engine import ScenarioResult
from robolearn.evaluation.policies import spec_from_model_path
from robolearn.evaluation.report import aggregate, group_of, plot_metric


def fake(policy: str, success: float, distance: float) -> ScenarioResult:
    return ScenarioResult(policy, "nominal", 10, success, distance, 0.1, 0.3, 0.1, 0.2, 0.5, 0.9)


def test_group_strips_seed_and_run_id() -> None:
    assert group_of("sac:sac_dense_sac_seed1_20c5264d") == "sac_dense_sac"
    assert group_of("p_controller") == "p_controller"


def test_aggregate_averages_across_seeds() -> None:
    rows = aggregate([fake("sac:x_sac_seed0_aaaaaaaa", 0.9, 2.0),
                      fake("sac:x_sac_seed1_bbbbbbbb", 1.0, 3.0)])
    assert len(rows) == 1
    assert rows[0]["n_seeds"] == 2
    assert rows[0]["success_mean"] == pytest.approx(0.95)
    assert rows[0]["distance_cm_mean"] == pytest.approx(2.5)


def test_spec_from_model_path() -> None:
    p = Path("models/sac_her_sparse_sac_her_seed2_ded55948.zip")
    assert spec_from_model_path(p) == f"sac_her:{p}"
    with pytest.raises(ValueError):
        spec_from_model_path(Path("models/sac_first.zip"))


def test_plot_writes_png(tmp_path: Path) -> None:
    rows = aggregate([fake("p_controller", 1.0, 0.2)])
    out = tmp_path / "chart.png"
    plot_metric(rows, "success_mean", "success_std", "Success", out)
    assert out.stat().st_size > 0