"""The engine produces sensible metrics for the known-good P-controller."""
from robolearn.evaluation.engine import evaluate_scenario
from robolearn.evaluation.policies import load_policy
from robolearn.evaluation.scenarios import EvalSuiteConfig, Scenario


def test_p_controller_nominal_metrics() -> None:
    suite = EvalSuiteConfig(episodes=10, scenarios=[Scenario(name="nominal")])
    result = evaluate_scenario(load_policy("p_controller"), suite.scenarios[0], suite)
    assert result.success_rate >= 0.9
    assert result.time_to_target_s_mean is not None and result.time_to_target_s_mean < 1.0
    assert result.latency_ms_p95 < 40          # well inside the control budget


def test_unknown_policy_spec_is_rejected() -> None:
    import pytest
    with pytest.raises(ValueError):
        load_policy("dqn:whatever.zip")