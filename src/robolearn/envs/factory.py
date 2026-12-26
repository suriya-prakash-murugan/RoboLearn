"""Environment settings and the single function that creates environments."""

from typing import Literal

import gymnasium as gym
import gymnasium_robotics
from pydantic import BaseModel, ConfigDict, Field

# Tell Gymnasium about the robotics environments (FetchReach etc.)
gym.register_envs(gymnasium_robotics)


class EnvConfig(BaseModel):
    """The only settings an environment is allowed to have."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    env_id: Literal["FetchReach-v4", "FetchReachDense-v4"] = "FetchReach-v4"
    max_episode_steps: int = Field(default=50, gt=0, le=1000)
    render_mode: Literal["human", "rgb_array"] | None = None


def make_env(config: EnvConfig) -> gym.Env:
    """Create the robot environment from validated settings.

    This is the ONLY place in the project that calls gym.make.
    Training, evaluation and the live runtime all call this function.
    """
    return gym.make(
        config.env_id,
        max_episode_steps=config.max_episode_steps,
        render_mode=config.render_mode,
    )
