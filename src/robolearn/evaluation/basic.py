"""The standard exam: the same goals for every policy."""

from dataclasses import dataclass

import numpy as np

from robolearn.controllers.base import Policy
from robolearn.envs.factory import EnvConfig, make_env


@dataclass(frozen=True)
class EvalResult:
    success_rate: float
    mean_final_distance_cm: float
    episodes: int


def evaluate_policy(policy: Policy, env_config: EnvConfig, episodes: int = 100) -> EvalResult:
    """Run `episodes` episodes on seeds 0..episodes-1 and summarise."""
    env = make_env(env_config)
    successes, distances = 0, []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=episode)
            policy.reset()
            done = False
            while not done:
                obs, _, terminated, truncated, info = env.step(policy.predict(obs))
                done = terminated or truncated
            successes += int(info["is_success"])
            distances.append(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
    finally:
        env.close()
    return EvalResult(successes / episodes, float(np.mean(distances) * 100), episodes)
