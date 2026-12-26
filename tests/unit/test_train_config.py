"""Tests for TrainConfig and the YAML loader."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from robolearn.config.loader import load_config
from robolearn.training.config import TrainConfig

ROOT = Path(__file__).parents[2]
SAC_YAML = ROOT / "configs" / "train" / "sac_dense.yaml"


def minimal() -> dict:
    """The smallest valid training config, used as a base for edits."""
    return {
        "run_name": "t",
        "seed": 0,
        "total_timesteps": 100,
        "env": {"env_id": "FetchReachDense-v4"},
    }


def test_real_yaml_loads() -> None:
    cfg = load_config(SAC_YAML, TrainConfig)
    assert cfg.env.env_id == "FetchReachDense-v4"
    assert cfg.sac.batch_size == 256
    assert cfg.evaluation.episodes == 100


def test_missing_sections_get_defaults() -> None:
    cfg = TrainConfig.model_validate(minimal())
    assert cfg.sac.learning_rate == pytest.approx(3e-4)
    assert cfg.tracking.experiment == "fetch_reach_sac"


def test_typo_inside_nested_section_is_rejected() -> None:
    raw = minimal()
    raw["sac"] = {"learning_rat": 0.001}  # typo
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(raw)


def test_bad_values_are_rejected() -> None:
    for section, bad in [("sac", {"gamma": 1.5}), ("sac", {"batch_size": 0})]:
        raw = minimal()
        raw[section] = bad
        with pytest.raises(ValidationError):
            TrainConfig.model_validate(raw)


def test_missing_required_field_is_rejected() -> None:
    raw = minimal()
    del raw["seed"]
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(raw)


def test_missing_file_gives_clear_error() -> None:
    with pytest.raises(FileNotFoundError):
        load_config(ROOT / "configs" / "does_not_exist.yaml", TrainConfig)


def test_ppo_config_loads() -> None:
    cfg = load_config(ROOT / "configs" / "train" / "ppo_dense.yaml", TrainConfig)
    assert cfg.algo == "ppo"
    assert cfg.n_envs == 4
    assert cfg.ppo.clip_range == pytest.approx(0.2)


def test_unknown_algo_is_rejected() -> None:
    raw = minimal()
    raw["algo"] = "dqn"
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(raw)


def test_sac_her_config_loads() -> None:
    cfg = load_config(ROOT / "configs" / "train" / "sac_her_sparse.yaml", TrainConfig)
    assert cfg.algo == "sac_her"
    assert cfg.her.n_sampled_goal == 4
    assert cfg.env.env_id == "FetchReach-v4"


def test_unknown_goal_strategy_is_rejected() -> None:
    raw = minimal()
    raw["her"] = {"goal_selection_strategy": "random"}
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(raw)
