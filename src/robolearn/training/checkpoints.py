"""Save training progress periodically, and find a valid checkpoint to resume from."""
import logging
import zipfile
from pathlib import Path

from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.off_policy_algorithm import OffPolicyAlgorithm

logger = logging.getLogger(__name__)

REQUIRED_ZIP_MEMBERS = {"data", "policy.pth"}   # files SB3 always puts inside a saved model
RUN_ID_FILE = "mlflow_run_id.txt"   # links a checkpoint folder to its MLflow run

class CheckpointError(Exception):
    """A checkpoint is missing, unreadable or incomplete."""


class CheckpointManager:
    """Owns one run's checkpoint folder: save, prune, validate, find latest."""

    def __init__(self, directory: Path, keep_last: int, save_replay_buffer: bool) -> None:
        self.directory = directory
        self.keep_last = keep_last
        self.save_replay_buffer = save_replay_buffer
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, model: BaseAlgorithm, step: int) -> Path:
        path = self.directory / f"step_{step:09d}.zip"     # zero-padded: sorts correctly
        model.save(path)
        if self.save_replay_buffer and isinstance(model, OffPolicyAlgorithm):
            model.save_replay_buffer(self.replay_path(path))
        logger.info("checkpoint saved: %s", path)
        self._prune()
        return path

    def checkpoints(self) -> list[Path]:
        """All checkpoint zips, oldest first."""
        return sorted(self.directory.glob("step_*.zip"))

    @staticmethod
    def validate(path: Path) -> None:
        """Raise CheckpointError unless `path` looks like a complete SB3 model file."""
        if not path.is_file():
            raise CheckpointError(f"checkpoint not found: {path}")
        if not zipfile.is_zipfile(path):
            raise CheckpointError(f"checkpoint is not a valid zip (corrupted?): {path}")
        with zipfile.ZipFile(path) as archive:
            missing = REQUIRED_ZIP_MEMBERS - set(archive.namelist())
        if missing:
            raise CheckpointError(f"checkpoint incomplete, missing {missing}: {path}")

    def latest_valid(self) -> Path | None:
        """Newest checkpoint that passes validation; skips corrupted ones."""
        for path in reversed(self.checkpoints()):
            try:
                self.validate(path)
                return path
            except CheckpointError as error:
                logger.warning("skipping bad checkpoint: %s", error)
        return None

    @staticmethod
    def replay_path(model_path: Path) -> Path:
        return model_path.with_name(model_path.stem + "_replay.pkl")

    def _prune(self) -> None:
        for old in self.checkpoints()[:-self.keep_last]:
            old.unlink()
            self.replay_path(old).unlink(missing_ok=True)


class PeriodicCheckpoint(BaseCallback):
    """SB3 callback: ask the manager to save every `every_steps` environment steps."""

    def __init__(self, manager: CheckpointManager, every_steps: int, start_step: int = 0) -> None:
        super().__init__()
        self.manager = manager
        self.every_steps = every_steps
        self._last_saved = start_step      # when resuming, count from the checkpoint's step

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_saved >= self.every_steps:
            self.manager.save(self.model, self.num_timesteps)
            self._last_saved = self.num_timesteps
        return True   # True = keep training; False would stop training