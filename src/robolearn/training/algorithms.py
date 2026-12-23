"""Build the right SB3 algorithm from a TrainConfig."""
from typing import Callable

from gymnasium import Env
from stable_baselines3 import PPO, SAC, HerReplayBuffer
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecEnv

from robolearn.training.config import TrainConfig


def _build_sac(config: TrainConfig, env: Env | VecEnv) -> BaseAlgorithm:
    return SAC("MultiInputPolicy", env, seed=config.seed, device=config.device, verbose=1,
               tensorboard_log=config.tracking.tensorboard_dir, **config.sac.model_dump())


def _build_ppo(config: TrainConfig, env: Env | VecEnv) -> BaseAlgorithm:
    return PPO("MultiInputPolicy", env, seed=config.seed, device=config.device, verbose=1,
               tensorboard_log=config.tracking.tensorboard_dir, **config.ppo.model_dump())


def _build_sac_her(config: TrainConfig, env: Env | VecEnv) -> BaseAlgorithm:
    return SAC("MultiInputPolicy", env, seed=config.seed, device=config.device, verbose=1,
               tensorboard_log=config.tracking.tensorboard_dir,
               replay_buffer_class=HerReplayBuffer,                 # swap in HER's buffer
               replay_buffer_kwargs=config.her.model_dump(),        # n_sampled_goal, strategy
               **config.sac.model_dump())

ALGORITHMS: dict[str, Callable[[TrainConfig, Env | VecEnv], BaseAlgorithm]] = {
    "sac": _build_sac,
    "ppo": _build_ppo,
    "sac_her": _build_sac_her,
}

LOG_INTERVAL: dict[str, int] = {
    "sac": 10,   # every 10 episodes
    "ppo": 1,    # every session (8,192 steps with 4 envs)
    "sac_her": 10
}

UNUSED_SECTIONS: dict[str, set[str]] = {
    "sac": {"ppo", "her"},
    "ppo": {"sac", "her"},
    "sac_her": {"ppo"},
}


def build_model(config: TrainConfig, env: Env | VecEnv) -> BaseAlgorithm:
    """Look up the builder for config.algo and call it."""
    return ALGORITHMS[config.algo](config, env)