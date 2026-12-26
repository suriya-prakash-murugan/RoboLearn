"""Train one policy from a TrainConfig and record everything in MLflow."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.type_aliases import GymEnv

from robolearn.controllers.sb3_policy import SB3Policy
from robolearn.envs.factory import EnvConfig, make_env
from robolearn.evaluation.basic import EvalResult, evaluate_policy
from robolearn.training.algorithms import LOG_INTERVAL, UNUSED_SECTIONS, build_model, load_model
from robolearn.training.checkpoints import (
    RUN_ID_FILE,
    CheckpointError,
    CheckpointManager,
    PeriodicCheckpoint,
)
from robolearn.training.config import TrainConfig
from robolearn.training.lineage import git_state, package_versions


@dataclass(frozen=True)
class TrainResult:
    run_id: str
    model_path: Path
    evaluation: EvalResult
    train_seconds: float
    total_timesteps: int  # NEW: steps the model has trained in total


def flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """{'sac': {'gamma': 0.99}} -> {'sac.gamma': 0.99}, so MLflow can store it as params."""
    flat: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def train(config: TrainConfig, resume_from: Path | None = None) -> TrainResult:
    run_name = f"{config.run_name}_{config.algo}_seed{config.seed}"
    mlflow.set_tracking_uri(config.tracking.tracking_uri)
    mlflow.set_experiment(config.tracking.experiment)
    model_dir = Path(config.tracking.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    # --- resuming? find a valid checkpoint and its MLflow run BEFORE starting anything ---
    resume_checkpoint, run_id = None, None
    if resume_from is not None:
        resume_checkpoint = CheckpointManager(
            resume_from, config.checkpoint.keep_last, config.checkpoint.save_replay_buffer
        ).latest_valid()
        if resume_checkpoint is None:
            raise CheckpointError(f"no valid checkpoint found in {resume_from}")
        run_id = (resume_from / RUN_ID_FILE).read_text().strip()
        saved_algo = mlflow.get_run(run_id).data.params.get("algo")
        if saved_algo != config.algo:
            raise CheckpointError(
                f"checkpoint was trained with algo={saved_algo!r}, but config says {config.algo!r}"
            )

    with mlflow.start_run(run_id=run_id, run_name=None if run_id else run_name) as run:
        git = git_state()
        if resume_checkpoint is None:
            # 1. lineage + inputs (fresh runs only; a resumed run already has them)
            mlflow.set_tags({"git_commit": git.commit, "git_dirty": str(git.is_dirty)})
            if git.is_dirty:
                mlflow.log_text("\n".join(git.dirty_files), "git_dirty_files.txt")
            mlflow.log_params(flatten(config.model_dump(exclude=UNUSED_SECTIONS[config.algo])))
            mlflow.log_params(package_versions())
            mlflow.log_dict(config.model_dump(), "train_config.json")
        else:
            mlflow.set_tags(
                {"resumed_from": str(resume_checkpoint), "resume_git_commit": git.commit}
            )

        checkpoint_dir = (
            resume_from or model_dir / "checkpoints" / f"{run_name}_{run.info.run_id[:8]}"
        )
        checkpoints = CheckpointManager(
            checkpoint_dir, config.checkpoint.keep_last, config.checkpoint.save_replay_buffer
        )
        (checkpoint_dir / RUN_ID_FILE).write_text(run.info.run_id)
        mlflow.set_tag("checkpoint_dir", str(checkpoint_dir))

        # 2. train (fresh, or continue from the checkpoint)
        train_env: GymEnv
        if config.n_envs == 1:
            train_env = make_env(config.env)
        else:
            train_env = make_vec_env(
                lambda: make_env(config.env), n_envs=config.n_envs, seed=config.seed
            )
        try:
            if resume_checkpoint is None:
                model = build_model(config, train_env)
            else:
                model = load_model(config, resume_checkpoint, train_env)
            remaining = config.total_timesteps - model.num_timesteps
            start = time.perf_counter()
            if remaining > 0:
                model.learn(
                    total_timesteps=remaining,
                    log_interval=LOG_INTERVAL[config.algo],
                    tb_log_name=run_name,
                    reset_num_timesteps=resume_checkpoint is None,  # keep counting when resuming
                    callback=PeriodicCheckpoint(
                        checkpoints, config.checkpoint.every_steps, start_step=model.num_timesteps
                    ),
                )
            train_seconds = time.perf_counter() - start
        finally:
            train_env.close()

        # 3. save
        model_path = model_dir / f"{run_name}_{run.info.run_id[:8]}.zip"
        model.save(model_path)

        # 4. evaluate
        eval_env = EnvConfig(env_id="FetchReach-v4", max_episode_steps=config.env.max_episode_steps)
        result = evaluate_policy(
            SB3Policy(model, name=run_name), eval_env, config.evaluation.episodes
        )

        # 5. outputs + files
        mlflow.log_metrics(
            {
                "eval_success_rate": result.success_rate,
                "eval_mean_final_distance_cm": result.mean_final_distance_cm,
                "train_wall_clock_s": train_seconds,
                "total_timesteps_trained": model.num_timesteps,
            }
        )
        mlflow.log_artifact(str(model_path), artifact_path="model")
        if model.logger is not None and remaining > 0:
            tb_dir = model.logger.get_dir()
            if tb_dir is not None:
                mlflow.log_artifacts(tb_dir, artifact_path="tensorboard")

    return TrainResult(run.info.run_id, model_path, result, train_seconds, model.num_timesteps)
