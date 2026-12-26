import pytest
from prometheus_client import generate_latest

from robolearn.runtime.prometheus_telemetry import PrometheusTelemetry


@pytest.fixture
def tel() -> PrometheusTelemetry:
    return PrometheusTelemetry()


def value(t: PrometheusTelemetry, metric: str, /, **labels: str) -> float | None:
    return t.registry.get_sample_value(metric, labels or None)


def test_counter_counts(tel):
    tel.deadline_miss()
    tel.deadline_miss()
    assert value(tel, "robolearn_deadline_misses_total") == 2.0


def test_latency_histogram_buckets(tel):
    tel.inference_latency(0.3)
    tel.inference_latency(3.0)
    assert value(tel, "robolearn_inference_latency_ms_count") == 2.0
    assert value(tel, "robolearn_inference_latency_ms_sum") == pytest.approx(3.3)
    assert (
        value(tel, "robolearn_inference_latency_ms_bucket", le="0.5") == 1.0
    )  # only 0.3 is <= 0.5


def test_state_codes(tel):
    tel.state("degraded")
    assert value(tel, "robolearn_supervisor_state") == 1.0
    tel.state("something_new")
    assert value(tel, "robolearn_supervisor_state") == -1.0


def test_disconnect_event(tel):
    assert value(tel, "robolearn_robot_connected") == 1.0
    tel.event("robot_disconnected")
    assert value(tel, "robolearn_robot_connected") == 0.0
    assert value(tel, "robolearn_events_total", event="robot_disconnected") == 1.0


def test_episode_results(tel):
    tel.episode(True, 1.0, 2.0)
    tel.episode(False, 12.0, 2.0)
    assert value(tel, "robolearn_episodes_total", result="success") == 1.0
    assert value(tel, "robolearn_episodes_total", result="failure") == 1.0


def test_model_switch_keeps_one_label(tel):
    tel.model_version("p_controller")
    tel.model_version("ppo:/tmp/x/ppo_dense_ppo_seed0_47e3080b.zip")
    assert value(tel, "robolearn_model_info", kind="p_controller", name="p_controller") is None
    assert (
        value(tel, "robolearn_model_info", kind="ppo", name="ppo_dense_ppo_seed0_47e3080b") == 1.0
    )


def test_instances_have_separate_registries():
    a, b = PrometheusTelemetry(), PrometheusTelemetry()  # would raise with the global registry
    a.deadline_miss()
    assert value(b, "robolearn_deadline_misses_total") == 0.0


def test_text_exposition(tel):
    tel.deadline_miss()
    text = generate_latest(tel.registry).decode()
    assert "# TYPE robolearn_deadline_misses_total counter" in text
