"""CLI behaviour that must never break: bad input gives exit code 2, overrides are validated."""

import argparse
from pathlib import Path

from robolearn.cli import COMMANDS, EXIT_BAD_CONFIG, build_parser, load_train_config, main

SAC_YAML = Path(__file__).parents[2] / "configs" / "train" / "sac_dense.yaml"


def test_missing_config_file_returns_exit_code_2() -> None:
    assert main(["train", "--config", "does_not_exist.yaml"]) == EXIT_BAD_CONFIG


def test_invalid_override_returns_exit_code_2() -> None:
    assert main(["train", "--config", str(SAC_YAML), "--seed", "-1"]) == EXIT_BAD_CONFIG


def test_overrides_are_applied() -> None:
    args = argparse.Namespace(config=SAC_YAML, seed=7, timesteps=500, resume=None)
    config = load_train_config(args)
    assert config.seed == 7
    assert config.total_timesteps == 500


def test_every_cli_command_has_a_handler() -> None:
    parser = build_parser()
    subparsers = next(a for a in parser._actions if a.dest == "command")
    assert set(subparsers.choices) == set(COMMANDS)
