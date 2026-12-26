"""Tests for EnvConfig and make_env."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from robolearn.envs.factory import EnvConfig, make_env

# Path to configs/env/fetch_reach.yaml, built from this test file's location
CONFIG_PATH = Path(__file__).parents[2] / "configs" / "env" / "fetch_reach.yaml"


# ---------- Tests for EnvConfig (the settings checker) ----------


def test_yaml_file_is_valid() -> None:
    """The real settings file must load into a valid EnvConfig."""
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    config = EnvConfig.model_validate(raw)
    assert config.env_id == "FetchReach-v4"
    assert config.max_episode_steps == 50


def test_typo_is_rejected() -> None:
    """A misspelled setting must cause an error, not be silently ignored."""
    with pytest.raises(ValidationError):
        EnvConfig.model_validate({"max_episod_steps": 50})


def test_bad_values_are_rejected() -> None:
    """Zero steps and unknown tasks must cause errors."""
    with pytest.raises(ValidationError):
        EnvConfig(max_episode_steps=0)
    with pytest.raises(ValidationError):
        EnvConfig(env_id="CartPole-v1")


# ---------- Tests for make_env (the environment builder) ----------


def test_env_has_expected_shapes() -> None:
    """The environment must give the observation and action sizes we rely on."""
    env = make_env(EnvConfig())
    obs, _ = env.reset(seed=0)
    assert obs["observation"].shape == (10,)
    assert obs["achieved_goal"].shape == (3,)
    assert obs["desired_goal"].shape == (3,)
    assert env.action_space.shape == (4,)
    env.close()


def test_episode_ends_at_configured_length() -> None:
    """Steps 1-9 must continue; step 10 must end by truncation, not termination."""
    env = make_env(EnvConfig(max_episode_steps=10))
    env.reset(seed=0)
    for step in range(1, 11):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if step < 10:
            assert not (terminated or truncated), f"episode ended early at step {step}"
    assert truncated is True
    assert terminated is False
    env.close()
