"""Baseline 2: move the gripper straight toward the goal (P-controller)."""
import numpy as np

from robolearn.controllers.base import Observation, Policy


class ProportionalController(Policy):
    """action = clip(gain * (goal - gripper) / max_step, -1, 1)."""

    name = "p_controller"
    MAX_STEP_M = 0.05  # one action unit moves the gripper target 5 cm

    def __init__(self, gain: float = 1.0) -> None:
        if gain <= 0:
            raise ValueError(f"gain must be positive, got {gain}")
        self.gain = gain

    def predict(self, obs: Observation) -> np.ndarray:
        error = obs["desired_goal"] - obs["achieved_goal"]        # metres, shape (3,)
        xyz = np.clip(self.gain * error / self.MAX_STEP_M, -1.0, 1.0)
        return np.append(xyz, 0.0).astype(np.float32)             # 4th value: gripper, unused