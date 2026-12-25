"""Environment wrappers that imitate real-world imperfections."""
from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np


class ObservationNoise(gym.ObservationWrapper):
    """Gaussian noise on the gripper position the POLICY sees (not on the true state)."""

    def __init__(self, env: gym.Env, std_m: float) -> None:
        super().__init__(env)
        self.std_m = std_m
        self._rng = np.random.default_rng(0)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed + 10_000)   # noise repeatable per episode
        return super().reset(seed=seed, options=options)

    def observation(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        noise = self._rng.normal(0.0, self.std_m, size=3)
        noisy = {k: v.copy() for k, v in obs.items()}
        noisy["achieved_goal"] = noisy["achieved_goal"] + noise
        noisy["observation"][:3] = noisy["observation"][:3] + noise   # same sensor, same error
        return noisy                                                    # desired_goal untouched


class ActionDelay(gym.Wrapper):
    """Apply each action `steps` control steps late (40 ms each)."""

    def __init__(self, env: gym.Env, steps: int) -> None:
        super().__init__(env)
        self.steps = steps
        self._queue: deque[np.ndarray] = deque()

    def reset(self, **kwargs: Any):
        zero = np.zeros(self.action_space.shape, dtype=np.float32)
        self._queue = deque([zero] * self.steps)
        return self.env.reset(**kwargs)

    def step(self, action: np.ndarray):
        self._queue.append(np.asarray(action, dtype=np.float32))
        return self.env.step(self._queue.popleft())


class DampingScale(gym.Wrapper):
    """Multiply every joint's damping, as if the arm were stiffer or worn."""

    def __init__(self, env: gym.Env, scale: float) -> None:
        super().__init__(env)
        model = env.unwrapped.model
        self._original = model.dof_damping.copy()
        model.dof_damping[:] = self._original * scale

    def close(self) -> None:
        self.env.unwrapped.model.dof_damping[:] = self._original   # restore shared model
        super().close()


class GoalRange(gym.Wrapper):
    """Sample goals within +/- `range_m` of the start (training used 0.15 m)."""

    def __init__(self, env: gym.Env, range_m: float) -> None:
        super().__init__(env)
        env.unwrapped.target_range = range_m


def true_distance(env: gym.Env) -> float:
    """Distance between the REAL gripper position and the goal, ignoring any sensor noise."""
    u = env.unwrapped
    return float(np.linalg.norm(u.data.site("robot0:grip").xpos - u.goal))