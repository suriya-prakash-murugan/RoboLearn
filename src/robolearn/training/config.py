"""Validated settings for one training run."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from robolearn.envs.factory import EnvConfig


class StrictModel(BaseModel):
    """Base for all configs: unknown keys rejected, values read-only."""
    model_config = ConfigDict(frozen=True, extra="forbid")


class SACConfig(StrictModel):
    learning_rate: float = Field(default=3e-4, gt=0, lt=1)
    buffer_size: int = Field(default=1_000_000, gt=0)
    batch_size: int = Field(default=256, gt=0)
    gamma: float = Field(default=0.99, gt=0, le=1)      # discount: how much the future counts
    tau: float = Field(default=0.005, gt=0, le=1)       # how fast target critics follow
    learning_starts: int = Field(default=100, ge=0)     # steps of pure exploration before learning


class PPOConfig(StrictModel):
    learning_rate: float = Field(default=3e-4, gt=0, lt=1)
    n_steps: int = Field(default=2048, gt=0)          # steps collected PER ENV before each update
    batch_size: int = Field(default=64, gt=0)          # mini-batch size during the update
    n_epochs: int = Field(default=10, gt=0)            # how many times each batch is studied
    gamma: float = Field(default=0.99, gt=0, le=1)
    gae_lambda: float = Field(default=0.95, gt=0, le=1)  # how the advantage is estimated
    clip_range: float = Field(default=0.2, gt=0, lt=1)   # max policy change per update (~20%)
    ent_coef: float = Field(default=0.0, ge=0)            # fixed exploration bonus (SAC tunes its own)


class HERConfig(StrictModel):
    n_sampled_goal: int = Field(default=4, ge=1, le=16)    # relabelled copies per real experience
    goal_selection_strategy: Literal["future", "final", "episode"] = "future"


class EvalConfig(StrictModel):
    episodes: int = Field(default=100, gt=0)


class TrackingConfig(StrictModel):
    experiment: str = "fetch_reach_sac"
    tracking_uri: str = "sqlite:///mlflow.db"
    tensorboard_dir: str = "runs/tensorboard"
    model_dir: str = "models"


class CheckpointConfig(StrictModel):
    every_steps: int = Field(default=5000, gt=0)      # save every N environment steps
    keep_last: int = Field(default=2, ge=1)           # how many checkpoints to keep on disk
    save_replay_buffer: bool = True                   # off-policy only (SAC); large on disk


class TrainConfig(StrictModel):
    run_name: str = Field(min_length=1)
    algo: Literal["sac", "ppo", "sac_her"] = "sac"
    seed: int = Field(ge=0)
    total_timesteps: int = Field(gt=0)
    n_envs: int = Field(default=1, ge=1, le=32)        # parallel simulators
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    env: EnvConfig
    sac: SACConfig = Field(default_factory=SACConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    her: HERConfig = Field(default_factory=HERConfig)
    evaluation: EvalConfig = Field(default_factory=EvalConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)