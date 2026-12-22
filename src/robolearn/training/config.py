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


class EvalConfig(StrictModel):
    episodes: int = Field(default=100, gt=0)


class TrackingConfig(StrictModel):
    experiment: str = "fetch_reach_sac"
    tracking_uri: str = "sqlite:///mlflow.db"
    tensorboard_dir: str = "runs/tensorboard"
    model_dir: str = "models"


class TrainConfig(StrictModel):
    run_name: str = Field(min_length=1)
    seed: int = Field(ge=0)
    total_timesteps: int = Field(gt=0)
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    env: EnvConfig
    sac: SACConfig = Field(default_factory=SACConfig)
    evaluation: EvalConfig = Field(default_factory=EvalConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)