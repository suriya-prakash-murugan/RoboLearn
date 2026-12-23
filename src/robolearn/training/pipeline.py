"""Train one policy from a TrainConfig and record everything in MLflow."""
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow

from robolearn.controllers.sb3_policy import SB3Policy
from robolearn.envs.factory import EnvConfig, make_env
from robolearn.evaluation.basic import EvalResult, evaluate_policy
from robolearn.training.config import TrainConfig
from robolearn.training.lineage import git_state, package_versions
from stable_baselines3.common.env_util import make_vec_env
from robolearn.training.algorithms import LOG_INTERVAL, UNUSED_SECTIONS, build_model


@dataclass(frozen=True)
class TrainResult:
    run_id: str
    model_path: Path
    evaluation: EvalResult
    train_seconds: float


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


def train(config: TrainConfig) -> TrainResult:
    run_name = f"{config.run_name}_{config.algo}_seed{config.seed}"
    mlflow.set_tracking_uri(config.tracking.tracking_uri)
    mlflow.set_experiment(config.tracking.experiment)
    model_dir = Path(config.tracking.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name=run_name) as run:
        # 1. lineage + inputs
        git = git_state()
        mlflow.set_tags({"git_commit": git.commit, "git_dirty": str(git.is_dirty)})
        if git.is_dirty:
            mlflow.log_text("\n".join(git.dirty_files), "git_dirty_files.txt")
        mlflow.log_params(flatten(config.model_dump(exclude=UNUSED_SECTIONS[config.algo])))
        mlflow.log_params(package_versions())
        mlflow.log_dict(config.model_dump(), "train_config.json")

        # 2. train
        if config.n_envs == 1:
            train_env = make_env(config.env)        # identical to before -> SAC results unchanged
        else:
            train_env = make_vec_env(lambda: make_env(config.env),
                                     n_envs=config.n_envs, seed=config.seed)
        try:
            model = build_model(config, train_env)
            start = time.perf_counter()
            model.learn(total_timesteps=config.total_timesteps, log_interval=LOG_INTERVAL[config.algo],
                        tb_log_name=run_name)
            train_seconds = time.perf_counter() - start
        finally:
            train_env.close()

        # 3. save (run id in the filename -> never overwrites another run's model)
        model_path = model_dir / f"{run_name}_{run.info.run_id[:8]}.zip"
        model.save(model_path)

        # 4. evaluate: same exam as the baselines (sparse env, same success rule)
        eval_env = EnvConfig(env_id="FetchReach-v4", max_episode_steps=config.env.max_episode_steps)
        result = evaluate_policy(SB3Policy(model, name=run_name), eval_env,
                                 config.evaluation.episodes)

        # 5. outputs + files
        mlflow.log_metrics({
            "eval_success_rate": result.success_rate,
            "eval_mean_final_distance_cm": result.mean_final_distance_cm,
            "train_wall_clock_s": train_seconds,
        })
        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifacts(model.logger.get_dir(), artifact_path="tensorboard")

    return TrainResult(run.info.run_id, model_path, result, train_seconds)