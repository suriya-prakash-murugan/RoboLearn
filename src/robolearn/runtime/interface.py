"""The runtime talks to a robot ONLY through this interface: simulator now, real arm later."""
from abc import ABC, abstractmethod

import numpy as np

from robolearn.envs.factory import EnvConfig, make_env
from robolearn.evaluation.wrappers import true_distance

Observation = dict[str, np.ndarray]


class RobotDisconnected(RuntimeError):
    """The robot stopped responding."""


class RobotInterface(ABC):
    @abstractmethod
    def reset(self, seed: int) -> Observation: ...

    @abstractmethod
    def step(self, action: np.ndarray) -> tuple[Observation, bool, dict]:
        """Apply one action; return (observation, episode_done, info)."""

    @abstractmethod
    def gripper_position(self) -> np.ndarray: ...

    def close(self) -> None:
        pass


class SimFetchRobot(RobotInterface):
    def __init__(self, env_config: EnvConfig) -> None:
        self._env = make_env(env_config)

    def reset(self, seed: int) -> Observation:
        obs, _ = self._env.reset(seed=seed)
        return obs

    def step(self, action: np.ndarray) -> tuple[Observation, bool, dict]:
        obs, _, terminated, truncated, info = self._env.step(action)
        return obs, terminated or truncated, {"is_success": bool(info["is_success"]),
                                              "distance_cm": true_distance(self._env) * 100}

    def gripper_position(self) -> np.ndarray:
        return self._env.unwrapped.data.site("robot0:grip").xpos.copy()

    def close(self) -> None:
        self._env.close()