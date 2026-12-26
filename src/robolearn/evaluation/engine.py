"""Run every policy through every scenario and compute deployment-relevant metrics."""

import time
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np

from robolearn.controllers.base import Policy
from robolearn.evaluation.scenarios import EvalSuiteConfig, Scenario, make_scenario_env
from robolearn.evaluation.wrappers import true_distance

SUCCESS_M = 0.05
CONTROL_DT_S = 0.04


@dataclass(frozen=True)
class EpisodeMetrics:
    success: bool
    final_distance_cm: float
    time_to_target_s: float | None  # None = never reached
    smoothness: float  # mean |a_t - a_{t-1}| over xyz
    saturation_rate: float  # share of xyz action values at |a| >= 0.99
    latency_ms: list[float]


@dataclass(frozen=True)
class ScenarioResult:
    policy: str
    scenario: str
    episodes: int
    success_rate: float
    final_distance_cm_mean: float
    final_distance_cm_std: float
    time_to_target_s_mean: float | None
    smoothness_mean: float
    saturation_rate_mean: float
    latency_ms_p50: float
    latency_ms_p95: float

    def as_row(self) -> dict:
        return asdict(self)


def run_episode(policy: Policy, env: gym.Env, seed: int) -> EpisodeMetrics:
    obs, _ = env.reset(seed=seed)
    policy.reset()
    previous, deltas, saturated, latencies, reached_at = None, [], [], [], None
    done, step = False, 0
    while not done:
        start = time.perf_counter()
        action = policy.predict(obs)
        latencies.append((time.perf_counter() - start) * 1000)
        xyz = action[:3]
        saturated.append(float(np.mean(np.abs(xyz) >= 0.99)))
        if previous is not None:
            deltas.append(float(np.linalg.norm(xyz - previous)))
        previous = xyz
        obs, _, terminated, truncated, _ = env.step(action)
        step += 1
        if reached_at is None and true_distance(env) < SUCCESS_M:
            reached_at = step * CONTROL_DT_S
        done = terminated or truncated
    final = true_distance(env)
    return EpisodeMetrics(
        final < SUCCESS_M,
        final * 100,
        reached_at,
        float(np.mean(deltas)) if deltas else 0.0,
        float(np.mean(saturated)),
        latencies,
    )


def evaluate_scenario(policy: Policy, scenario: Scenario, suite: EvalSuiteConfig) -> ScenarioResult:
    env = make_scenario_env(scenario, suite.env)
    try:
        episodes = [run_episode(policy, env, seed) for seed in range(suite.episodes)]
    finally:
        env.close()
    times = [e.time_to_target_s for e in episodes if e.time_to_target_s is not None]
    latencies = np.concatenate([e.latency_ms for e in episodes])
    distances = np.array([e.final_distance_cm for e in episodes])
    return ScenarioResult(
        policy=policy.name,
        scenario=scenario.name,
        episodes=len(episodes),
        success_rate=float(np.mean([e.success for e in episodes])),
        final_distance_cm_mean=float(distances.mean()),
        final_distance_cm_std=float(distances.std()),
        time_to_target_s_mean=float(np.mean(times)) if times else None,
        smoothness_mean=float(np.mean([e.smoothness for e in episodes])),
        saturation_rate_mean=float(np.mean([e.saturation_rate for e in episodes])),
        latency_ms_p50=float(np.percentile(latencies, 50)),
        latency_ms_p95=float(np.percentile(latencies, 95)),
    )


def evaluate_suite(policies: list[Policy], suite: EvalSuiteConfig) -> list[ScenarioResult]:
    return [evaluate_scenario(p, s, suite) for p in policies for s in suite.scenarios]
