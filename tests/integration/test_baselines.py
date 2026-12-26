"""Integration tests: baselines running in the real FetchReach simulator."""

from robolearn.controllers.base import Policy
from robolearn.controllers.proportional import ProportionalController
from robolearn.controllers.random_policy import RandomPolicy
from robolearn.envs.factory import EnvConfig, make_env


def success_rate(policy: Policy, episodes: int = 20) -> float:
    env = make_env(EnvConfig())
    successes = 0
    for episode in range(episodes):
        obs, _ = env.reset(seed=episode)
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(policy.predict(obs))
            done = terminated or truncated
        successes += int(info["is_success"])
    env.close()
    return successes / episodes


def test_p_controller_solves_fetch_reach() -> None:
    """Environment sanity check: if this fails, the env or wrapper is broken."""
    assert success_rate(ProportionalController(gain=1.0)) >= 0.95


def test_random_policy_mostly_fails() -> None:
    """If random succeeds often, the task or success check is broken."""
    assert success_rate(RandomPolicy(seed=0)) <= 0.2
