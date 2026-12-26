"""The fixed-rate control loop: observe → decide → supervise → act → wait for the next tick."""

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from robolearn.controllers.base import Observation, Policy
from robolearn.runtime.events import EventLog
from robolearn.runtime.interface import RobotDisconnected, RobotInterface
from robolearn.runtime.supervisor import HOLD, SafetySupervisor, SupervisorState
from robolearn.runtime.telemetry import Telemetry
from robolearn.runtime.validators import (
    ActionError,
    ObservationError,
    validate_action,
    validate_observation,
)


@dataclass
class RuntimeSummary:
    model: str = ""
    episodes: int = 0
    successes: int = 0
    steps: int = 0
    deadline_misses: int = 0
    final_state: str = SupervisorState.RUNNING.value
    final_distances_cm: list[float] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)
    events: Counter = field(default_factory=Counter)

    def report(self) -> str:
        lat = np.array(self.latencies_ms) if self.latencies_ms else np.zeros(1)
        dist = np.mean(self.final_distances_cm) if self.final_distances_cm else float("nan")
        lines = [
            f"model           : {self.model}",
            f"episodes        : {self.episodes}   success {self.successes}/{self.episodes}",
            f"final distance  : {dist:.2f} cm (mean)",
            f"inference ms    : p50 {np.percentile(lat, 50):.2f}  p95 {np.percentile(lat, 95):.2f}"
            f"  p99 {np.percentile(lat, 99):.2f}",
            f"deadline misses : {self.deadline_misses}/{self.steps} steps",
            f"final state     : {self.final_state}",
        ]
        if self.events:
            lines.append(
                "events          : " + ", ".join(f"{k}={v}" for k, v in sorted(self.events.items()))
            )
        return "\n".join(lines)


class ControlLoop:
    def __init__(
        self,
        robot: RobotInterface,
        policy: Policy,
        fallback: Policy,
        supervisor: SafetySupervisor,
        events: EventLog,
        telemetry: Telemetry,
        control_hz: float,
        realtime: bool,
    ) -> None:
        self.robot, self.policy, self.fallback = robot, policy, fallback
        self.supervisor, self.events, self.telemetry = supervisor, events, telemetry
        self.period = 1.0 / control_hz
        self.realtime = realtime
        self.timeout_ms = supervisor.config.inference_timeout_ms

    def run(self, episodes: int, seed: int) -> RuntimeSummary:
        summary = RuntimeSummary()
        for episode in range(episodes):
            self.supervisor.reset()
            self.policy.reset()
            self.fallback.reset()
            obs, done = self.robot.reset(seed + episode), False
            info: dict[str, Any] = {}
            started = time.perf_counter()
            while not done:
                tick = time.perf_counter()
                previous_state = self.supervisor.state
                action = self._decide(obs, summary)
                decision = self.supervisor.filter(action, self.robot.gripper_position())
                for kind in decision.interventions:
                    self._event("safety_intervention", kind=kind)
                if self.supervisor.state is not previous_state:
                    self._event(
                        "supervisor_state",
                        old=previous_state.value,
                        new=self.supervisor.state.value,
                    )
                try:
                    obs, done, info = self.robot.step(decision.action)
                except RobotDisconnected as error:
                    self._event("robot_disconnected", error=str(error))
                    self.supervisor.force_safe_stop()
                    summary.final_state = self.supervisor.state.value
                    self.telemetry.state(self.supervisor.state.value)
                    return summary
                summary.steps += 1
                elapsed = time.perf_counter() - tick
                if elapsed > self.period:
                    summary.deadline_misses += 1
                    self.telemetry.deadline_miss()
                if self.realtime and elapsed < self.period:
                    time.sleep(self.period - elapsed)
                self.telemetry.loop_period(time.perf_counter() - tick)
                self.telemetry.state(self.supervisor.state.value)

            duration = time.perf_counter() - started
            summary.episodes += 1
            summary.successes += int(info["is_success"])
            summary.final_distances_cm.append(info["distance_cm"])
            self.telemetry.episode(info["is_success"], info["distance_cm"], duration)
            self._event(
                "episode_end",
                success=info["is_success"],
                distance_cm=round(info["distance_cm"], 2),
                duration_s=round(duration, 2),
            )
        summary.final_state = self.supervisor.state.value
        return summary

    def _decide(self, obs: Observation, summary: RuntimeSummary) -> np.ndarray:
        try:
            validate_observation(obs)
        except ObservationError as error:
            self._fault("observation_invalid", error)
            return HOLD.copy()  # nothing trustworthy to act on
        policy = self.fallback if self.supervisor.state is SupervisorState.DEGRADED else self.policy
        start = time.perf_counter()
        try:
            action = validate_action(policy.predict(obs))
        except ActionError as error:
            self._fault("action_invalid", error)
            return validate_action(self.fallback.predict(obs))
        except Exception as error:  # the policy itself crashed
            self._fault("policy_error", error)
            return validate_action(self.fallback.predict(obs))
        latency_ms = (time.perf_counter() - start) * 1000
        summary.latencies_ms.append(latency_ms)
        self.telemetry.inference_latency(latency_ms)
        if latency_ms > self.timeout_ms:
            self._fault("inference_timeout", f"{latency_ms:.1f} ms > {self.timeout_ms} ms")
            return validate_action(
                self.fallback.predict(obs)
            )  # the late answer is stale: don't use it
        self.supervisor.record_ok()
        return action

    def _fault(self, name: str, error: object) -> None:
        self.supervisor.record_fault()
        self._event(name, error=str(error), state=self.supervisor.state.value)

    def _event(self, name: str, **fields: object) -> None:
        self.events.emit(name, **fields)
        self.telemetry.event(name)
