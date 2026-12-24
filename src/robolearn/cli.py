"""Command-line entry point:  robolearn train --config <yaml> [--seed N] [--timesteps N]"""
import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from robolearn.config.loader import load_config
from robolearn.training.config import TrainConfig

from robolearn.training.pipeline import train   # imported here: see note below
from robolearn.training.checkpoints import CheckpointError

EXIT_OK = 0
EXIT_BAD_CONFIG = 2
EXIT_BAD_CHECKPOINT = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="robolearn", description="RoboLearn RL platform")
    commands = parser.add_subparsers(dest="command", required=True)

    train_cmd = commands.add_parser("train", help="Train a policy from a YAML config")
    train_cmd.add_argument("--config", type=Path, required=True, help="Path to a training YAML")
    train_cmd.add_argument("--seed", type=int, help="Override the config's seed")
    train_cmd.add_argument("--timesteps", type=int, help="Override total_timesteps")
    train_cmd.add_argument("--resume", type=Path, help="Checkpoint folder to continue training from")
    return parser


def load_train_config(args: argparse.Namespace) -> TrainConfig:
    """Load the YAML, apply command-line overrides, and validate the result."""
    config = load_config(args.config, TrainConfig)
    overrides = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.timesteps is not None:
        overrides["total_timesteps"] = args.timesteps
    # Re-validate: overrides get the same checks as the YAML (e.g. seed must be >= 0)
    return TrainConfig.model_validate({**config.model_dump(), **overrides})


def cmd_train(args: argparse.Namespace) -> int:
    try:
        config = load_train_config(args)
    except (FileNotFoundError, ValidationError) as error:
        print(f"Invalid training config:\n{error}", file=sys.stderr)
        return EXIT_BAD_CONFIG

    try:
        result = train(config, resume_from=args.resume)
    except CheckpointError as error:
        print(f"Cannot resume: {error}", file=sys.stderr)
        return EXIT_BAD_CHECKPOINT
    print(f"\nRun {result.run_id}: success={result.evaluation.success_rate:.2f}  "
          f"distance={result.evaluation.mean_final_distance_cm:.2f} cm  "
          f"steps={result.total_timesteps}  time={result.train_seconds / 60:.1f} min  "
          f"model={result.model_path}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        return cmd_train(args)
    return EXIT_BAD_CONFIG


if __name__ == "__main__":
    sys.exit(main())