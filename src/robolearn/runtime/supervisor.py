"""Safety supervisor: every action passes through here before it reaches the robot."""

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from pydantic import Field

from robolearn.training.config import StrictModel


class SafetyConfig(StrictModel):
    max_action_delta: float = Field(default=0.5, gt=0, le=2)  # max change per axis per step
    workspace_min: tuple[float, float, float] = (
        1.05,
        0.40,
        0.35,
    )  # metres; illustrative cell limits
    workspace_max: tuple[float, float, float] = (1.65, 1.10, 0.95)
    inference_timeout_ms: float = Field(default=20.0, gt=0)
    max_consecutive_faults: int = Field(default=5, ge=1)


class SupervisorState(StrEnum):
    RUNNING = "running"
    DEGRADED = "degraded"
    SAFE_STOP = "safe_stop"


HOLD = np.zeros(4, dtype=np.float32)


@dataclass
class SafetyDecision:
    action: np.ndarray
    interventions: list[str] = field(default_factory=list)


class SafetySupervisor:
    def __init__(self, config: SafetyConfig) -> None:
        self.config = config
        self.lo, self.hi = np.array(config.workspace_min), np.array(config.workspace_max)
        self.reset()

    def reset(self) -> None:
        """Start of an episode (an operator restart): back to RUNNING, no motion history."""
        self.state = SupervisorState.RUNNING
        self._faults = 0
        self._previous = HOLD.copy()

    def record_fault(self) -> None:
        self._faults += 1
        self.state = (
            SupervisorState.SAFE_STOP
            if self._faults >= self.config.max_consecutive_faults
            else SupervisorState.DEGRADED
        )

    def record_ok(self) -> None:
        if self.state is not SupervisorState.SAFE_STOP:
            self._faults = 0
            self.state = SupervisorState.RUNNING

    def force_safe_stop(self) -> None:
        self.state = SupervisorState.SAFE_STOP

    def filter(self, action: np.ndarray, gripper_position: np.ndarray) -> SafetyDecision:
        if self.state is SupervisorState.SAFE_STOP:
            self._previous = HOLD.copy()
            return SafetyDecision(HOLD.copy(), ["safe_stop_hold"])
        a, interventions = action.astype(np.float32).copy(), []
        if np.any(np.abs(a) > 1.0):
            a = np.clip(a, -1.0, 1.0)
            interventions.append("clip")
        change = a[:3] - self._previous[:3]
        limited = np.clip(change, -self.config.max_action_delta, self.config.max_action_delta)
        if not np.allclose(change, limited):
            a[:3] = self._previous[:3] + limited
            interventions.append("rate_limit")
        outward = ((gripper_position <= self.lo) & (a[:3] < 0)) | (
            (gripper_position >= self.hi) & (a[:3] > 0)
        )
        if np.any(outward):
            a[:3][outward] = 0.0
            interventions.append("workspace")
        self._previous = a.copy()
        return SafetyDecision(a, interventions)
