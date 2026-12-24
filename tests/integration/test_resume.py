"""Resume: continue an interrupted run, refuse bad checkpoints and mismatched configs."""
from pathlib import Path

import pytest

from robolearn.envs.factory import EnvConfig
from robolearn.training.checkpoints import CheckpointError
from robolearn.training.config import (CheckpointConfig, EvalConfig, SACConfig,
                                       TrackingConfig, TrainConfig)
from robolearn.training.pipeline import train


def tiny_config(tmp_path: Path, total: int, algo: str = "sac") -> TrainConfig:
    return TrainConfig(
        run_name="resume", algo=algo, seed=0, total_timesteps=total,
        env=EnvConfig(env_id="FetchReachDense-v4"),
        sac=SACConfig(buffer_size=1_000, batch_size=32, learning_starts=50),
        evaluation=EvalConfig(episodes=2),
        checkpoint=CheckpointConfig(every_steps=100, keep_last=2),
        tracking=TrackingConfig(experiment="resume_test", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
                                tensorboard_dir=str(tmp_path / "tb"), model_dir=str(tmp_path / "models")),
    )


def checkpoint_dir_of(tmp_path: Path) -> Path:
    (folder,) = (tmp_path / "models" / "checkpoints").iterdir()   # exactly one run folder
    return folder


def test_resume_continues_same_run_to_new_total(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    first = train(tiny_config(tmp_path, total=200))                  # "interrupted" at 200
    folder = checkpoint_dir_of(tmp_path)

    resumed = train(tiny_config(tmp_path, total=300), resume_from=folder)

    assert resumed.run_id == first.run_id                             # same MLflow record
    assert resumed.total_timesteps >= 300                             # counted on from 200
    assert (folder / "step_000000300.zip").is_file()                  # kept checkpointing


def test_resume_from_empty_folder_fails_clearly(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(CheckpointError, match="no valid checkpoint"):
        train(tiny_config(tmp_path, total=300), resume_from=empty)


def test_resume_with_wrong_algorithm_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    train(tiny_config(tmp_path, total=200, algo="sac"))
    with pytest.raises(CheckpointError, match="algo"):
        train(tiny_config(tmp_path, total=300, algo="ppo"), resume_from=checkpoint_dir_of(tmp_path))