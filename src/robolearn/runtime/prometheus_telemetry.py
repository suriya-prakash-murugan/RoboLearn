"""Prometheus implementation of the Telemetry hooks: serves metrics at http://host:port/metrics."""

from __future__ import annotations

import os
import time
from pathlib import Path

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    PlatformCollector,
    ProcessCollector,
    start_http_server,
)

from robolearn.runtime.telemetry import Telemetry

os.environ.setdefault("PROMETHEUS_DISABLE_CREATED_SERIES", "True")

STATE_CODES = {"running": 0, "degraded": 1, "safe_stop": 2}
LATENCY_BUCKETS_MS = (0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 5, 10, 20, 50, 100)
PERIOD_BUCKETS_S = (0.030, 0.038, 0.040, 0.042, 0.045, 0.050, 0.080, 0.120)


class PrometheusTelemetry(Telemetry):
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = r = registry or CollectorRegistry()
        ProcessCollector(registry=r)  # process_cpu_seconds_total, process_resident_memory_bytes
        PlatformCollector(registry=r)  # python version info

        self._model = Gauge(
            "robolearn_model_info",
            "Active policy (value is always 1)",
            ["kind", "name"],
            registry=r,
        )
        self._latency = Histogram(
            "robolearn_inference_latency_ms",
            "Policy inference time in ms",
            buckets=LATENCY_BUCKETS_MS,
            registry=r,
        )
        self._period = Histogram(
            "robolearn_loop_period_seconds",
            "Time between consecutive ticks",
            buckets=PERIOD_BUCKETS_S,
            registry=r,
        )
        self._last_tick = Gauge(
            "robolearn_last_tick_timestamp_seconds", "Unix time of the latest tick", registry=r
        )
        self._misses = Counter(
            "robolearn_deadline_misses", "Ticks that overran their deadline", registry=r
        )
        self._events = Counter("robolearn_events", "Runtime events by name", ["event"], registry=r)
        self._state = Gauge(
            "robolearn_supervisor_state", "0=running 1=degraded 2=safe_stop -1=unknown", registry=r
        )
        self._connected = Gauge(
            "robolearn_robot_connected", "1 while the robot link is up", registry=r
        )
        self._episodes = Counter("robolearn_episodes", "Finished episodes", ["result"], registry=r)
        self._distance = Histogram(
            "robolearn_episode_final_distance_cm",
            "Final distance to goal",
            buckets=(0.5, 1, 1.5, 2, 3, 5, 10, 20),
            registry=r,
        )
        self._duration = Histogram(
            "robolearn_episode_duration_seconds",
            "Wall-clock episode time",
            buckets=(0.5, 1, 2, 3, 5, 10),
            registry=r,
        )
        self._prev_tick: float | None = None
        self._connected.set(1)
        self._state.set(STATE_CODES["running"])

        for result in ("success", "failure"):
            self._episodes.labels(result=result)  # exports 0 from the start
        for name in (
            "safety_intervention",
            "observation_invalid",
            "action_invalid",
            "inference_timeout",
            "robot_disconnected",
            "episode_end",
        ):
            self._events.labels(event=name)

    def serve(self, port: int) -> None:
        """Start the /metrics HTTP server in a background daemon thread."""
        start_http_server(port, registry=self.registry)

    # ---- Telemetry hooks -------------------------------------------------
    def model_version(self, spec: str) -> None:
        kind, _, path = spec.partition(":")  # "ppo:/tmp/x/ppo_dense_..zip" -> "ppo", path
        self._model.clear()  # only one active model at a time
        self._model.labels(kind=kind, name=Path(path).stem if path else kind).set(1)

    def inference_latency(self, ms: float) -> None:
        self._latency.observe(ms)

    def loop_period(self, seconds: float) -> None:
        # Measure tick-to-tick ourselves, so the result is the real control period
        # wherever the loop calls this hook (before or after its sleep).
        now = time.perf_counter()
        if self._prev_tick is not None:
            self._period.observe(now - self._prev_tick)
        self._prev_tick = now
        self._last_tick.set_to_current_time()

    def deadline_miss(self) -> None:
        self._misses.inc()

    def event(self, name: str) -> None:
        self._events.labels(event=name).inc()
        if name == "robot_disconnected":
            self._connected.set(0)

    def state(self, state: str) -> None:
        self._state.set(STATE_CODES.get(state, -1))

    def episode(self, success: bool, distance_cm: float, duration_s: float) -> None:
        self._episodes.labels(result="success" if success else "failure").inc()
        self._distance.observe(distance_cm)
        self._duration.observe(duration_s)
