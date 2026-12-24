"""Smoke test: the full pipeline (train -> save -> evaluate -> MLflow) runs end to end."""
from pathlib import Path

import mlflow
import pytest

from robolearn.envs.factory import EnvConfig
from robolearn.training.config import EvalConfig, SACConfig, PPOConfig, TrackingConfig, TrainConfig, CheckpointConfig
from robolearn.training.pipeline import train


def test_tiny_training_run_completes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)                 # any stray files (e.g. ./mlruns) land in a temp folder
    db = tmp_path / "mlflow.db"
    config = TrainConfig(
        run_name="smoke",
        seed=0,
        total_timesteps=300,                    # tiny: only checks that it RUNS, not that it learns
        env=EnvConfig(env_id="FetchReachDense-v4"),
        sac=SACConfig(buffer_size=1_000, batch_size=32, learning_starts=50),
        evaluation=EvalConfig(episodes=2),
        tracking=TrackingConfig(
            experiment="smoke_test",
            tracking_uri=f"sqlite:///{db}",
            tensorboard_dir=str(tmp_path / "tb"),
            model_dir=str(tmp_path / "models"),
        ),
        checkpoint=CheckpointConfig(every_steps=100),
    )

    result = train(config)

    assert result.model_path.is_file()
    assert 0.0 <= result.evaluation.success_rate <= 1.0
    run = mlflow.MlflowClient(tracking_uri=f"sqlite:///{db}").get_run(result.run_id)
    assert "eval_success_rate" in run.data.metrics
    assert run.data.params["seed"] == "0"
    assert "git_commit" in run.data.tags

    run_tags = run.data.tags
    checkpoint_dir = Path(run_tags["checkpoint_dir"])
    assert len(list(checkpoint_dir.glob("step_*.zip"))) == 2    # 300 steps, every 100, keep_last 2

def test_tiny_ppo_run_completes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "mlflow.db"
    config = TrainConfig(
        run_name="smoke",
        algo="ppo",
        seed=0,
        total_timesteps=256,
        n_envs=2,                                          # exercises the parallel-env path
        env=EnvConfig(env_id="FetchReachDense-v4"),
        ppo=PPOConfig(n_steps=64, batch_size=32, n_epochs=2),
        evaluation=EvalConfig(episodes=2),
        tracking=TrackingConfig(experiment="smoke_test", tracking_uri=f"sqlite:///{db}",
                                tensorboard_dir=str(tmp_path / "tb"),
                                model_dir=str(tmp_path / "models")),
    )
    result = train(config)
    assert result.model_path.is_file()
    run = mlflow.MlflowClient(tracking_uri=f"sqlite:///{db}").get_run(result.run_id)
    assert run.data.params["algo"] == "ppo"
    assert "sac.batch_size" not in run.data.params       # only the chosen algo's settings logged

def test_tiny_sac_her_run_completes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "mlflow.db"
    config = TrainConfig(
        run_name="smoke", algo="sac_her", seed=0, total_timesteps=300,   # 6 episodes
        env=EnvConfig(env_id="FetchReach-v4"),
        sac=SACConfig(buffer_size=1_000, batch_size=32, learning_starts=100),
        evaluation=EvalConfig(episodes=2),
        tracking=TrackingConfig(experiment="smoke_test", tracking_uri=f"sqlite:///{db}",
                                tensorboard_dir=str(tmp_path / "tb"),
                                model_dir=str(tmp_path / "models")),
    )
    result = train(config)
    run = mlflow.MlflowClient(tracking_uri=f"sqlite:///{db}").get_run(result.run_id)
    assert run.data.params["algo"] == "sac_her"
    assert run.data.params["her.n_sampled_goal"] == "4"
    assert "ppo.n_steps" not in run.data.params