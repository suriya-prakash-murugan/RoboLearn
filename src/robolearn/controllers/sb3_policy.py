"""Adapter: make any Stable-Baselines3 model usable as a Policy."""

import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm

from robolearn.controllers.base import Observation, Policy


class SB3Policy(Policy):
    """Wraps an SB3 model so it has our predict(obs) -> action interface."""

    def __init__(self, model: BaseAlgorithm, name: str = "sb3") -> None:
        self._model = model
        self.name = name

    def predict(self, obs: Observation) -> np.ndarray:
        action, _ = self._model.predict(obs, deterministic=True)  # no exploration noise
        return np.asarray(action, dtype=np.float32)
