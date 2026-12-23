"""The algorithm factory builds what the config asks for."""
import pytest
from stable_baselines3 import PPO, SAC, HerReplayBuffer

from robolearn.envs.factory import EnvConfig, make_env
from robolearn.training.algorithms import build_model
from robolearn.training.config import PPOConfig, SACConfig, TrainConfig


def tiny(algo: str) -> TrainConfig:
    return TrainConfig(run_name="t", algo=algo, seed=0, total_timesteps=100,
                       env=EnvConfig(env_id="FetchReach-v4"),
                       sac=SACConfig(buffer_size=1_000),
                       ppo=PPOConfig(n_steps=64, batch_size=32))


@pytest.mark.parametrize(("algo", "expected_class"),
                         [("sac", SAC), ("ppo", PPO), ("sac_her", SAC)])
def test_factory_builds_requested_algorithm(algo: str, expected_class: type) -> None:
    config = tiny(algo)
    env = make_env(config.env)
    assert isinstance(build_model(config, env), expected_class)
    env.close()


def test_sac_her_uses_her_buffer() -> None:
    config = tiny("sac_her")
    env = make_env(config.env)
    model = build_model(config, env)
    assert isinstance(model.replay_buffer, HerReplayBuffer)
    env.close()