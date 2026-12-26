"""Command-line entry point:  robolearn train --config <yaml> [--seed N] [--timesteps N]"""

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from robolearn.config.loader import load_config
from robolearn.registry.gates import GateConfig
from robolearn.registry.registry import ModelRegistry
from robolearn.training.checkpoints import CheckpointError
from robolearn.training.config import TrainConfig
from robolearn.training.pipeline import train  # imported here: see note below

EXIT_OK = 0
EXIT_BAD_CONFIG = 2
EXIT_BAD_CHECKPOINT = 3
EXIT_GATE_FAILED = 4
EXIT_REGISTRY = 5
EXIT_SAFE_STOP = 6


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="robolearn", description="RoboLearn RL platform")
    commands = parser.add_subparsers(dest="command", required=True)

    train_cmd = commands.add_parser("train", help="Train a policy from a YAML config")
    train_cmd.add_argument("--config", type=Path, required=True, help="Path to a training YAML")
    train_cmd.add_argument("--seed", type=int, help="Override the config's seed")
    train_cmd.add_argument("--timesteps", type=int, help="Override total_timesteps")
    train_cmd.add_argument(
        "--resume", type=Path, help="Checkpoint folder to continue training from"
    )

    eval_cmd = commands.add_parser("evaluate", help="Run policies through robustness scenarios")
    eval_cmd.add_argument("--suite", type=Path, default=Path("configs/eval/standard.yaml"))
    eval_cmd.add_argument(
        "--baselines", action="store_true", help="Include random and p_controller"
    )
    eval_cmd.add_argument(
        "--models", nargs="*", type=Path, default=[], help="Trained model .zip files"
    )
    eval_cmd.add_argument("--episodes", type=int, help="Override episodes per scenario")
    eval_cmd.add_argument("--out", type=Path, default=Path("reports/latest"))

    gate_cmd = commands.add_parser("gate", help="Check a trained run against acceptance gates")
    gate_cmd.add_argument("--run-id", required=True)
    gate_cmd.add_argument("--config", type=Path, default=Path("configs/gates/default.yaml"))
    gate_cmd.add_argument(
        "--register", action="store_true", help="If all gates pass, register as challenger"
    )

    for name, help_text in [
        ("promote", "Make a registered version the champion"),
        ("rollback", "Restore the previous champion"),
        ("registry", "Show registered versions and aliases"),
    ]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--config", type=Path, default=Path("configs/gates/default.yaml"))
        if name == "promote":
            cmd.add_argument("--version", help="Version to promote (default: the challenger)")

    serve_cmd = commands.add_parser("serve", help="Run a policy in the real-time control loop")
    serve_cmd.add_argument("--config", type=Path, default=Path("configs/runtime/sim.yaml"))
    serve_cmd.add_argument("--episodes", type=int)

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
    print(
        f"\nRun {result.run_id}: success={result.evaluation.success_rate:.2f}  "
        f"distance={result.evaluation.mean_final_distance_cm:.2f} cm  "
        f"steps={result.total_timesteps}  time={result.train_seconds / 60:.1f} min  "
        f"model={result.model_path}"
    )
    return EXIT_OK


def cmd_evaluate(args: argparse.Namespace) -> int:
    from robolearn.evaluation.policies import spec_from_model_path
    from robolearn.evaluation.scenarios import EvalSuiteConfig

    try:
        suite = load_config(args.suite, EvalSuiteConfig)
        if args.episodes is not None:
            suite = EvalSuiteConfig.model_validate(
                {**suite.model_dump(), "episodes": args.episodes}
            )
        specs = ["random", "p_controller"] if args.baselines else []
        specs += [spec_from_model_path(p) for p in args.models]
        if not specs:
            raise ValueError("nothing to evaluate: pass --baselines and/or --models")
    except (FileNotFoundError, ValidationError, ValueError) as error:
        print(f"Invalid evaluation request:\n{error}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    from robolearn.evaluation.report import run_report

    out = run_report(specs, suite, args.out, args.suite)
    print(f"\nReport written to {out}")
    return EXIT_OK


def _registry(config_path: Path) -> tuple[GateConfig, ModelRegistry]:
    config = load_config(config_path, GateConfig)
    return config, ModelRegistry(config.tracking_uri, config.model_name)


def cmd_gate(args: argparse.Namespace) -> int:
    from robolearn.registry.gates import run_gates

    try:
        config, registry = _registry(args.config)
    except (FileNotFoundError, ValidationError) as error:
        print(f"Invalid gate config:\n{error}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    report = run_gates(args.run_id, config, champion_nominal=registry.champion_nominal())
    for check in report.checks:
        print(
            f"  {'PASS' if check.passed else 'FAIL'}  {check.name:28s} {check.value:>8s}   (needs {check.threshold})"
        )
    print(
        f"\nGATES {'PASSED' if report.passed else 'FAILED'}: run {args.run_id[:8]} ({report.algo})"
    )
    if not report.passed:
        return EXIT_GATE_FAILED
    if args.register:
        print(f"Registered as version {registry.register(report)} with alias 'challenger'")
    return EXIT_OK


def cmd_promote(args: argparse.Namespace) -> int:
    from robolearn.registry.registry import RegistryError

    _, registry = _registry(args.config)
    try:
        print(f"Version {registry.promote(args.version)} is now the champion")
    except RegistryError as error:
        print(f"Cannot promote: {error}", file=sys.stderr)
        return EXIT_REGISTRY
    return EXIT_OK


def cmd_rollback(args: argparse.Namespace) -> int:
    from robolearn.registry.registry import RegistryError

    _, registry = _registry(args.config)
    try:
        print(f"Rolled back: version {registry.rollback()} is the champion again")
    except RegistryError as error:
        print(f"Cannot roll back: {error}", file=sys.stderr)
        return EXIT_REGISTRY
    return EXIT_OK


def cmd_registry(args: argparse.Namespace) -> int:
    _, registry = _registry(args.config)
    rows = registry.status()
    if not rows:
        print("No registered versions yet.")
    for r in rows:
        print(
            f"  v{r['version']:<3} {r['aliases']:<28} algo={r['algo']:<8} nominal={r['nominal']:<6} run={r['run']}"
        )
    return EXIT_OK


def cmd_serve(args: argparse.Namespace) -> int:
    from robolearn.runtime.app import RuntimeConfig, run_runtime

    try:
        config = load_config(args.config, RuntimeConfig)
        if args.episodes is not None:
            config = RuntimeConfig.model_validate(
                {**config.model_dump(), "episodes": args.episodes}
            )
    except (FileNotFoundError, ValidationError) as error:
        print(f"Invalid runtime config:\n{error}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    summary = run_runtime(config)
    print(summary.report())
    return EXIT_SAFE_STOP if summary.final_state == "safe_stop" else EXIT_OK


COMMANDS = {
    "train": cmd_train,
    "evaluate": cmd_evaluate,
    "gate": cmd_gate,
    "promote": cmd_promote,
    "rollback": cmd_rollback,
    "registry": cmd_registry,
    "serve": cmd_serve,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
