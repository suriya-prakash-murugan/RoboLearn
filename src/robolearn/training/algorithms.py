"""Build the right SB3 algorithm from a TrainConfig."""
from typing import Callable

from gymnasium import Env
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecEnv

from robolearn.training.config import TrainConfig


def _build_sac(config: TrainConfig, env: Env | VecEnv) -> BaseAlgorithm:
    return SAC("MultiInputPolicy", env, seed=config.seed, device=config.device, verbose=1,
               tensorboard_log=config.tracking.tensorboard_dir, **config.sac.model_dump())


def _build_ppo(config: TrainConfig, env: Env | VecEnv) -> BaseAlgorithm:
    return PPO("MultiInputPolicy", env, seed=config.seed, device=config.device, verbose=1,
               tensorboard_log=config.tracking.tensorboard_dir, **config.ppo.model_dump())


ALGORITHMS: dict[str, Callable[[TrainConfig, Env | VecEnv], BaseAlgorithm]] = {
    "sac": _build_sac,
    "ppo": _build_ppo,
}


def build_model(config: TrainConfig, env: Env | VecEnv) -> BaseAlgorithm:
    """Look up the builder for config.algo and call it."""
    return ALGORITHMS[config.algo](config, env)