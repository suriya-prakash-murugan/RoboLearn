"""Turn a short string into a Policy: 'random', 'p_controller', 'sac:path.zip', 'ppo:path.zip'."""

import re
from pathlib import Path

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.base_class import BaseAlgorithm

from robolearn.controllers.base import Policy
from robolearn.controllers.proportional import ProportionalController
from robolearn.controllers.random_policy import RandomPolicy
from robolearn.controllers.sb3_policy import SB3Policy
from robolearn.envs.factory import EnvConfig, make_env

SB3_CLASSES: dict[str, type[BaseAlgorithm]] = {"sac": SAC, "sac_her": SAC, "ppo": PPO}
MODEL_NAME = re.compile(r"_(?P<algo>sac_her|sac|ppo)_seed\d+_[0-9a-f]{8}\.zip$")


def load_policy(spec: str) -> Policy:
    if spec == "random":
        return RandomPolicy(seed=0)
    if spec == "p_controller":
        return ProportionalController(gain=1.0)
    algo, _, path = spec.partition(":")
    if algo not in SB3_CLASSES or not path:
        raise ValueError(
            f"unknown policy spec {spec!r}; use random, p_controller or <algo>:<path.zip>"
        )
    model = SB3_CLASSES[algo].load(Path(path), env=make_env(EnvConfig()), device="cpu")
    return SB3Policy(model, name=f"{algo}:{Path(path).stem}")


def spec_from_model_path(path: Path) -> str:
    """'models/ppo_dense_ppo_seed1_c609939f.zip' -> 'ppo:models/ppo_dense_ppo_seed1_c609939f.zip'."""
    match = MODEL_NAME.search(path.name)
    if match is None:
        raise ValueError(f"cannot tell the algorithm from model filename: {path.name}")
    return f"{match['algo']}:{path}"
