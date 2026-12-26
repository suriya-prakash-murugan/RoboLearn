"""Checkpoint saving, pruning and corruption handling (failure injection)."""

from pathlib import Path

import pytest

from robolearn.envs.factory import EnvConfig, make_env
from robolearn.training.algorithms import build_model
from robolearn.training.checkpoints import CheckpointError, CheckpointManager
from robolearn.training.config import PPOConfig, SACConfig, TrainConfig


def tiny_model(algo: str):
    config = TrainConfig(
        run_name="t",
        algo=algo,
        seed=0,
        total_timesteps=100,
        env=EnvConfig(env_id="FetchReach-v4"),
        sac=SACConfig(buffer_size=1_000),
        ppo=PPOConfig(n_steps=64, batch_size=32),
    )
    env = make_env(config.env)
    return build_model(config, env), env


def test_save_keeps_only_last_n(tmp_path: Path) -> None:
    model, env = tiny_model("sac")
    manager = CheckpointManager(tmp_path, keep_last=2, save_replay_buffer=True)
    for step in (100, 200, 300, 400):
        manager.save(model, step)
    names = [p.name for p in manager.checkpoints()]
    assert names == ["step_000000300.zip", "step_000000400.zip"]
    assert (tmp_path / "step_000000400_replay.pkl").is_file()
    assert not (tmp_path / "step_000000100_replay.pkl").exists()  # pruned together
    env.close()


def test_ppo_checkpoint_has_no_replay_buffer(tmp_path: Path) -> None:
    model, env = tiny_model("ppo")
    CheckpointManager(tmp_path, keep_last=2, save_replay_buffer=True).save(model, 100)
    assert not list(tmp_path.glob("*_replay.pkl"))
    env.close()


def test_corrupted_newest_checkpoint_is_skipped(tmp_path: Path) -> None:
    model, env = tiny_model("sac")
    manager = CheckpointManager(tmp_path, keep_last=5, save_replay_buffer=False)
    good = manager.save(model, 100)
    (tmp_path / "step_000000200.zip").write_bytes(b"half-written garbage")  # inject failure
    assert manager.latest_valid() == good
    env.close()


def test_validate_rejects_missing_and_garbage_files(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError):
        CheckpointManager.validate(tmp_path / "nope.zip")
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip")
    with pytest.raises(CheckpointError):
        CheckpointManager.validate(bad)


def test_empty_folder_has_no_checkpoint(tmp_path: Path) -> None:
    assert CheckpointManager(tmp_path, keep_last=2, save_replay_buffer=False).latest_valid() is None
