"""Scenario definitions and how to build each scenario's environment."""
from pydantic import BaseModel, ConfigDict, Field

import gymnasium as gym

from robolearn.envs.factory import EnvConfig, make_env
from robolearn.evaluation.wrappers import ActionDelay, DampingScale, GoalRange, ObservationNoise


class Scenario(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str = Field(min_length=1)
    obs_noise_std: float = Field(default=0.0, ge=0, le=0.1)    # metres
    action_delay_steps: int = Field(default=0, ge=0, le=10)
    damping_scale: float = Field(default=1.0, gt=0, le=20)
    target_range: float | None = Field(default=None, gt=0, le=0.4)


class EvalSuiteConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    episodes: int = Field(default=100, gt=0)
    env: EnvConfig = Field(default_factory=EnvConfig)
    scenarios: list[Scenario] = Field(min_length=1)


def make_scenario_env(scenario: Scenario, env_config: EnvConfig) -> gym.Env:
    env = make_env(env_config)
    if scenario.target_range is not None:
        env = GoalRange(env, scenario.target_range)
    if scenario.damping_scale != 1.0:
        env = DampingScale(env, scenario.damping_scale)
    if scenario.action_delay_steps > 0:
        env = ActionDelay(env, scenario.action_delay_steps)
    if scenario.obs_noise_std > 0:
        env = ObservationNoise(env, scenario.obs_noise_std)
    return env