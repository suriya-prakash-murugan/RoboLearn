"""Baseline 1: choose a completely random action every step."""

import numpy as np

from robolearn.controllers.base import Observation, Policy


class RandomPolicy(Policy):
    """Ignores the observation. Shows what 'no intelligence at all' scores."""

    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def predict(self, obs: Observation) -> np.ndarray:
        return self._rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
