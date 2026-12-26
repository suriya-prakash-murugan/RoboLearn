"""Build the runtime from config: load the champion (or fall back), wire everything, run."""

import time
from pathlib import Path

from pydantic import Field

from robolearn.config.loader import load_config
from robolearn.controllers.base import Policy
from robolearn.envs.factory import EnvConfig
from robolearn.evaluation.policies import load_policy
from robolearn.registry.gates import GateConfig
from robolearn.registry.registry import ModelRegistry
from robolearn.runtime.events import EventLog
from robolearn.runtime.faults import FaultClock, FaultConfig, FaultyPolicy, FaultyRobot
from robolearn.runtime.interface import RobotInterface, SimFetchRobot
from robolearn.runtime.loop import ControlLoop, RuntimeSummary
from robolearn.runtime.prometheus_telemetry import PrometheusTelemetry
from robolearn.runtime.supervisor import SafetyConfig, SafetySupervisor
from robolearn.runtime.telemetry import Telemetry
from robolearn.training.config import StrictModel


class RuntimeConfig(StrictModel):
    policy: str = "champion"  # "champion" or a spec like "ppo:models/x.zip"
    fallback: str = "p_controller"
    gates_config: Path = Path("configs/gates/default.yaml")
    control_hz: float = Field(default=25.0, gt=0, le=1000)
    realtime: bool = True
    episodes: int = Field(default=5, gt=0)
    seed: int = Field(default=1000, ge=0)  # goals unseen in evaluation (seeds 0-99)
    env: EnvConfig = Field(default_factory=EnvConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    faults: FaultConfig = Field(default_factory=FaultConfig)
    event_log: Path | None = Path("logs/runtime_events.jsonl")
    metrics_port: int | None = None  # None = metrics off (null Telemetry)
    linger_s: float = Field(0.0, ge=0)  # keep /metrics up after the loop ends


def resolve_spec(config: RuntimeConfig) -> str:
    if config.policy != "champion":
        return config.policy
    gates = load_config(config.gates_config, GateConfig)
    return ModelRegistry(gates.tracking_uri, gates.model_name).champion_spec()


def run_runtime(config: RuntimeConfig, telemetry: Telemetry | None = None) -> RuntimeSummary:
    if telemetry is None:
        if config.metrics_port is not None:
            prom = PrometheusTelemetry()
            prom.serve(config.metrics_port)
            telemetry = prom
        else:
            telemetry = Telemetry()

    events = EventLog(config.event_log)
    fallback = load_policy(config.fallback)
    try:
        spec = resolve_spec(config)
        primary: Policy = load_policy(spec)
        events.emit("policy_loaded", spec=spec)
    except Exception as error:  # missing champion, corrupted file, bad spec...
        spec, primary = f"fallback:{config.fallback}", fallback
        events.emit("policy_load_failed", error=str(error))
    telemetry.model_version(spec)

    robot: RobotInterface = SimFetchRobot(config.env)
    if config.faults.any():
        clock = FaultClock()
        robot, primary = (
            FaultyRobot(robot, config.faults, clock),
            FaultyPolicy(primary, config.faults, clock),
        )
        events.emit("fault_injection_enabled", faults=config.faults.model_dump())

    loop = ControlLoop(
        robot,
        primary,
        fallback,
        SafetySupervisor(config.safety),
        events,
        telemetry,
        config.control_hz,
        config.realtime,
    )
    try:
        summary = loop.run(config.episodes, config.seed)
    finally:
        robot.close()
        events.close()
    summary.model = spec
    summary.events = events.counts

    if config.linger_s:
        time.sleep(config.linger_s)  # let Prometheus scrape the final state (e.g. safe_stop)

    return summary
