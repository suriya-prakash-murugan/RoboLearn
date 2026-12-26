"""The runtime survives every injected failure, logs it, and reacts as designed."""

from pathlib import Path

import pytest

from robolearn.runtime.app import RuntimeConfig, run_runtime
from robolearn.runtime.faults import FaultConfig
from robolearn.runtime.prometheus_telemetry import PrometheusTelemetry


def config(tmp_path: Path, faults: FaultConfig | None = None, **overrides) -> RuntimeConfig:
    settings = {
        "policy": "p_controller",
        "realtime": False,
        "episodes": 1,
        "faults": faults or FaultConfig(),
        "event_log": tmp_path / "events.jsonl",
    }
    settings.update(overrides)  # later values win: episodes=2 replaces episodes=1
    return RuntimeConfig(**settings)


def test_nominal_runtime_succeeds(tmp_path: Path) -> None:
    summary = run_runtime(config(tmp_path, episodes=2))
    assert summary.successes == 2 and summary.final_state == "running"
    assert not any(
        k in summary.events for k in ("observation_invalid", "action_invalid", "inference_timeout")
    )
    assert (tmp_path / "events.jsonl").read_text().count("episode_end") == 2


@pytest.mark.parametrize(
    ("faults", "expected_event"),
    [
        (FaultConfig(nan_obs_at=[5]), "observation_invalid"),
        (FaultConfig(wrong_obs_shape_at=[5]), "observation_invalid"),
        (FaultConfig(nan_action_at=[5]), "action_invalid"),
        (FaultConfig(slow_inference_at=[5], slow_inference_ms=40), "inference_timeout"),
    ],
)
def test_single_fault_is_survived(tmp_path: Path, faults: FaultConfig, expected_event: str) -> None:
    summary = run_runtime(config(tmp_path, faults))
    assert summary.events[expected_event] >= 1
    assert summary.episodes == 1  # finished the episode anyway
    assert summary.final_state == "running"  # recovered after one clean step


def test_repeated_faults_escalate_to_safe_stop(tmp_path: Path) -> None:
    summary = run_runtime(config(tmp_path, FaultConfig(nan_obs_at=list(range(5, 15)))))
    assert summary.final_state == "safe_stop"
    assert summary.events["safety_intervention"] >= 1


def test_disconnect_triggers_safe_stop(tmp_path: Path) -> None:
    summary = run_runtime(config(tmp_path, FaultConfig(disconnect_at=10)))
    assert summary.final_state == "safe_stop"
    assert summary.events["robot_disconnected"] == 1


def test_missing_champion_falls_back_to_p_controller(tmp_path: Path) -> None:
    gates = tmp_path / "gates.yaml"
    gates.write_text(
        f"checks:\n  - scenario: nominal\n    min_success: 0.9\n"
        f"tracking_uri: sqlite:///{tmp_path / 'empty.db'}\nmodel_name: nothing-here\n"
    )
    summary = run_runtime(config(tmp_path, policy="champion", gates_config=gates))
    assert summary.events["policy_load_failed"] == 1
    assert summary.model == "fallback:p_controller" and summary.successes == 1


def test_runtime_exports_prometheus_metrics(tmp_path):
    tel = PrometheusTelemetry()
    run_runtime(config(tmp_path), telemetry=tel)
    reg = tel.registry
    assert reg.get_sample_value("robolearn_episodes_total", {"result": "success"}) == 1.0
    assert reg.get_sample_value("robolearn_inference_latency_ms_count") >= 50  # one per step
    assert reg.get_sample_value("robolearn_last_tick_timestamp_seconds") > 0


def test_safe_stop_is_exported_to_prometheus(tmp_path):
    tel = PrometheusTelemetry()
    run_runtime(config(tmp_path, faults=FaultConfig(disconnect_at=5)), telemetry=tel)
    reg = tel.registry
    assert reg.get_sample_value("robolearn_robot_connected") == 0.0
    assert reg.get_sample_value("robolearn_supervisor_state") == 2.0  # fails today: still 0.0
