import numpy as np

from robolearn.runtime.supervisor import SafetyConfig, SafetySupervisor, SupervisorState

CENTER = np.array([1.34, 0.75, 0.53])    # well inside the workspace box


def test_clip() -> None:
    sup = SafetySupervisor(SafetyConfig(max_action_delta=2.0))
    decision = sup.filter(np.array([3.0, 0, 0, 0]), CENTER)
    assert decision.action[0] == 1.0 and "clip" in decision.interventions


def test_rate_limit() -> None:
    sup = SafetySupervisor(SafetyConfig(max_action_delta=0.5))
    decision = sup.filter(np.array([1.0, 0, 0, 0]), CENTER)      # previous action was 0
    assert decision.action[0] == 0.5 and "rate_limit" in decision.interventions


def test_workspace_blocks_outward_motion_only() -> None:
    sup = SafetySupervisor(SafetyConfig(max_action_delta=2.0))
    at_wall = CENTER.copy()
    at_wall[0] = 1.65                                            # at the +x limit
    decision = sup.filter(np.array([0.3, 0.2, 0, 0]), at_wall)
    assert decision.action[0] == 0.0 and decision.action[1] == 0.2
    assert "workspace" in decision.interventions


def test_faults_escalate_and_recover() -> None:
    sup = SafetySupervisor(SafetyConfig(max_consecutive_faults=3))
    sup.record_fault()
    assert sup.state is SupervisorState.DEGRADED
    sup.record_ok()
    assert sup.state is SupervisorState.RUNNING
    for _ in range(3):
        sup.record_fault()
    assert sup.state is SupervisorState.SAFE_STOP
    sup.record_ok()                                              # SAFE_STOP is sticky within an episode
    assert sup.state is SupervisorState.SAFE_STOP


def test_safe_stop_holds_still() -> None:
    sup = SafetySupervisor(SafetyConfig())
    sup.force_safe_stop()
    decision = sup.filter(np.array([1.0, 1.0, 1.0, 0]), CENTER)
    assert np.all(decision.action == 0) and decision.interventions == ["safe_stop_hold"]