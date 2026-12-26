"""Acceptance gates: the evidence a model must show before it may be registered."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from pydantic import Field

from robolearn.config.loader import load_config
from robolearn.evaluation.engine import evaluate_scenario
from robolearn.evaluation.policies import load_policy
from robolearn.evaluation.scenarios import EvalSuiteConfig
from robolearn.training.config import StrictModel


class GateCheck(StrictModel):
    scenario: str = Field(min_length=1)
    min_success: float = Field(ge=0, le=1)


class GateConfig(StrictModel):
    suite: Path = Path("configs/eval/standard.yaml")
    episodes: int = Field(default=100, gt=0)
    checks: list[GateCheck] = Field(min_length=1)
    max_latency_ms_p95: float = Field(default=10.0, gt=0)
    require_clean_git: bool = True
    max_regression_vs_champion: float = Field(default=0.02, ge=0, le=1)
    tracking_uri: str = "sqlite:///mlflow.db"
    model_name: str = "fetchreach-policy"


@dataclass(frozen=True)
class CheckResult:
    name: str
    value: str
    threshold: str
    passed: bool


@dataclass(frozen=True)
class GateReport:
    run_id: str
    algo: str
    model_path: Path
    nominal_success: float | None
    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def to_json(self) -> str:
        return json.dumps(
            {
                "run_id": self.run_id,
                "algo": self.algo,
                "passed": self.passed,
                "nominal_success": self.nominal_success,
                "checks": [asdict(c) for c in self.checks],
            },
            indent=2,
        )


def download_model(run_id: str, tracking_uri: str) -> Path:
    """Fetch the run's model artifact to a local folder and return the .zip inside."""
    local = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="model", tracking_uri=tracking_uri
    )
    zips = sorted(Path(local).glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"run {run_id} has no model .zip artifact")
    return zips[0]


def run_gates(run_id: str, config: GateConfig, champion_nominal: float | None = None) -> GateReport:
    client = MlflowClient(tracking_uri=config.tracking_uri)
    run = client.get_run(run_id)
    algo = run.data.params["algo"]
    checks: list[CheckResult] = []

    # 1. lineage: was it trained from committed code?
    dirty = run.data.tags.get("git_dirty", "True") == "True"
    if config.require_clean_git:
        checks.append(CheckResult("clean_git", "dirty" if dirty else "clean", "clean", not dirty))

    # 2. scenario evidence (re-evaluated now, from the run's OWN artifact)
    suite = load_config(config.suite, EvalSuiteConfig)
    suite = EvalSuiteConfig.model_validate({**suite.model_dump(), "episodes": config.episodes})
    scenarios = {s.name: s for s in suite.scenarios}
    unknown = [c.scenario for c in config.checks if c.scenario not in scenarios]
    if unknown:
        raise ValueError(f"gates refer to scenarios not in {config.suite}: {unknown}")

    model_path = download_model(run_id, config.tracking_uri)
    policy = load_policy(f"{algo}:{model_path}")
    nominal, latencies = None, []
    for check in config.checks:
        result = evaluate_scenario(policy, scenarios[check.scenario], suite)
        checks.append(
            CheckResult(
                f"success[{check.scenario}]",
                f"{result.success_rate:.3f}",
                f">= {check.min_success}",
                result.success_rate >= check.min_success,
            )
        )
        latencies.append(result.latency_ms_p95)
        if check.scenario == "nominal":
            nominal = result.success_rate

    # 3. deployment budget
    p95 = max(latencies)
    checks.append(
        CheckResult(
            "latency_ms_p95",
            f"{p95:.3f}",
            f"< {config.max_latency_ms_p95}",
            p95 < config.max_latency_ms_p95,
        )
    )

    # 4. never worse than what is live now
    if champion_nominal is not None and nominal is not None:
        floor = champion_nominal - config.max_regression_vs_champion
        checks.append(
            CheckResult(
                "no_regression_vs_champion", f"{nominal:.3f}", f">= {floor:.3f}", nominal >= floor
            )
        )

    report = GateReport(run_id, algo, model_path, nominal, tuple(checks))
    client.log_text(run_id, report.to_json(), "gate_report.json")  # evidence attached to the run
    client.set_tag(run_id, "gate_passed", str(report.passed))
    return report
