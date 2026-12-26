"""Failure injection: decorators that break things on purpose at chosen control steps."""

import time

import numpy as np
from pydantic import Field

from robolearn.controllers.base import Observation, Policy
from robolearn.runtime.interface import RobotDisconnected, RobotInterface
from robolearn.training.config import StrictModel


class FaultConfig(StrictModel):
    nan_obs_at: list[int] = Field(default_factory=list)
    wrong_obs_shape_at: list[int] = Field(default_factory=list)
    nan_action_at: list[int] = Field(default_factory=list)
    slow_inference_at: list[int] = Field(default_factory=list)
    slow_inference_ms: float = Field(default=60.0, gt=0)
    disconnect_at: int | None = None

    def any(self) -> bool:
        return bool(
            self.nan_obs_at
            or self.wrong_obs_shape_at
            or self.nan_action_at
            or self.slow_inference_at
            or self.disconnect_at is not None
        )


class FaultClock:
    """Shared step counter, so robot and policy faults use the same step numbers."""

    def __init__(self) -> None:
        self.step = 0


class FaultyRobot(RobotInterface):
    def __init__(self, robot: RobotInterface, faults: FaultConfig, clock: FaultClock) -> None:
        self._robot, self._faults, self._clock = robot, faults, clock

    def reset(self, seed: int) -> Observation:
        return self._corrupt(self._robot.reset(seed))

    def step(self, action: np.ndarray) -> tuple[Observation, bool, dict]:
        self._clock.step += 1
        if (
            self._faults.disconnect_at is not None
            and self._clock.step >= self._faults.disconnect_at
        ):
            raise RobotDisconnected(f"simulated disconnect at step {self._clock.step}")
        obs, done, info = self._robot.step(action)
        return self._corrupt(obs), done, info

    def _corrupt(self, obs: Observation) -> Observation:
        if self._clock.step in self._faults.nan_obs_at:
            obs = {k: v.copy() for k, v in obs.items()}
            obs["observation"][0] = np.nan
        if self._clock.step in self._faults.wrong_obs_shape_at:
            obs = {**obs, "observation": obs["observation"][:7]}
        return obs

    def gripper_position(self) -> np.ndarray:
        return self._robot.gripper_position()

    def close(self) -> None:
        self._robot.close()


class FaultyPolicy(Policy):
    def __init__(self, policy: Policy, faults: FaultConfig, clock: FaultClock) -> None:
        self._policy, self._faults, self._clock = policy, faults, clock
        self.name = f"faulty({policy.name})"

    def reset(self) -> None:
        self._policy.reset()

    def predict(self, obs: Observation) -> np.ndarray:
        if self._clock.step in self._faults.slow_inference_at:
            time.sleep(self._faults.slow_inference_ms / 1000)
        if self._clock.step in self._faults.nan_action_at:
            return np.full(4, np.nan, dtype=np.float32)
        return self._policy.predict(obs)
