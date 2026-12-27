<div align="center">

# RoboLearn

### A Production-Oriented Reinforcement Learning Platform for Robotic Manipulation

**From a trained robot policy to one you can trust in deployment.**

Training · sim-to-real stress testing · gated releases · safety-supervised serving · live monitoring

![CI](https://github.com/suriya-prakash-murugan/RoboLearn/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![MuJoCo](https://img.shields.io/badge/sim-MuJoCo-orange)
![Tests](https://img.shields.io/badge/tests-85%20passing-brightgreen)

![Demo: Grafana dashboard during a fault-injection run](assets/demo.gif)

</div>

---

## The problem

Training a robot policy that succeeds in simulation is the easy part. Deploying it is where things go wrong: sensors get noisy, commands arrive late, the model sees goals it never trained on, inference stalls, the robot disconnects. Most RL projects stop at a reward curve. **Sim2Ship covers what comes after:** proving a policy is robust, deciding whether it is safe to release, running it under a safety layer, and watching it live.

## At a glance

- **Trains** goal-conditioned reaching policies (PPO, SAC, SAC + Hindsight Experience Replay) for a simulated Fetch robot arm in MuJoCo, fully reproducible and tracked in MLflow.
- **Stress-tests** every model against 7 sim-to-real scenarios, and found the failure that matters most: **an 80 ms actuation delay drops every policy below 50% success**.
- **Gates releases**: a model reaches the registry only if it clears robustness thresholds, a latency budget, a clean git lineage and a no-regression check against the current champion. Promotion and rollback are one command each.
- **Serves** the champion in a 25 Hz control loop behind a safety supervisor. Injected faults (NaN sensors, malformed data, stalled inference, robot disconnect) are caught, handled by a fallback controller, and recovered within one control tick, or end in a safe stop.
- **Monitors** everything live in Grafana, with 9 Prometheus alert rules, including one that flags rising safety interventions as an early sign of sim-to-real drift.
- **Ships** as a container, with CI running lint, type checks, 85 tests and an end-to-end smoke test on every push.

| 100 / 100 | 0.29 ms | 0 / 5,000 | 85 |
|:---:|:---:|:---:|:---:|
| success on unseen goals | p99 inference latency | missed control deadlines | automated tests |

---

## What this project demonstrates

| Area | In this repository |
|---|---|
| **Reinforcement learning** | PPO vs SAC vs SAC + HER on dense and sparse rewards; diagnosed why sparse PPO fails (0%) while its training metrics look healthy |
| **Robotics simulation** | MuJoCo Fetch arm via Gymnasium-Robotics; control timing (2 ms physics, 40 ms control step); found and pinned around a MuJoCo version bug |
| **Sim-to-real evaluation** | Observation noise, action delay, dynamics changes and out-of-distribution goals as reusable environment wrappers; success, precision, smoothness, saturation and latency per scenario |
| **MLOps** | Pydantic-validated configs, MLflow tracking with git lineage, checkpoint/resume, model registry with champion / challenger / rollback |
| **Safety engineering** | Input/output validation, action clipping and rate limiting, workspace limits, fallback controller, degraded and safe-stop states, fault injection tests |
| **Observability** | Prometheus metrics (counters, gauges, histograms), Grafana dashboard as code, alert rules with pending/firing semantics |
| **Software engineering** | Typed Python (mypy clean), ruff, pytest (unit + integration), GitHub Actions CI, Docker, uv lockfile |

---

## Architecture

```mermaid
flowchart TB
    C["YAML configs<br/>validated with Pydantic"]:::train
    T["robolearn train<br/>PPO · SAC · SAC+HER"]:::train
    M[("MLflow<br/>runs + git lineage")]:::train
    E["robolearn evaluate<br/>7 sim-to-real scenarios"]:::eval
    G{"robolearn gate<br/>robustness · latency ·<br/>clean git · no regression"}:::gate
    R[("Model registry<br/>challenger")]:::gate
    CH["Champion"]:::gate
    S["robolearn serve<br/>25 Hz control loop"]:::run
    SV["Safety supervisor"]:::run
    RB["Robot interface<br/>MuJoCo Fetch"]:::run
    P[/"metrics :8000"/]:::obs
    PR["Prometheus<br/>9 alert rules"]:::obs
    GF["Grafana"]:::obs
 
    C --> T --> M --> E --> G
    G -- pass --> R
    R -- "promote / rollback" --> CH
    CH --> S --> SV --> RB
    S --> P --> PR --> GF
 
    classDef train fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef eval fill:#FAEEDA,stroke:#854F0B,color:#412402
    classDef gate fill:#FAECE7,stroke:#993C1D,color:#4A1B0C
    classDef run fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    classDef obs fill:#FBEAF0,stroke:#993556,color:#4B1528
```
 
Every stage runs in CI (GitHub Actions) and the runtime ships as a Docker image. The robot sits behind a `RobotInterface`, so the same loop, supervisor and monitoring can drive a different simulator or real hardware by adding one adapter.

## Results

### Which algorithm, and why

| Policy | Reward | Success | Final distance |
|---|---|---|---|
| Random | — | 2% | 22.6 cm |
| P-controller (analytical baseline) | — | 100% | 0.2 cm |
| SAC | dense | 98 ± 2% | 2.5 ± 0.3 cm |
| **SAC + HER** | **sparse** | **100%** | 1.3 ± 0.2 cm |
| **PPO** | dense | **100%** | **1.2 ± 0.1 cm** |
| SAC, no HER | sparse | ~34% (training) | — |
| PPO | sparse | 0% | — |

*3 seeds, 100 evaluation episodes each.* With a sparse reward, PPO never reached the goal, while its value function reported a near-perfect fit (explained variance 0.997): it was accurately predicting failure. Hindsight Experience Replay, which relabels failed attempts as successes for the goal actually reached, took sparse SAC from ~34% to ~100%.

### What breaks a policy

![Success rate by scenario](assets/robustness_success.png)

| Scenario | P-controller | SAC dense | SAC + HER | PPO |
|---|---|---|---|---|
| Nominal | 100% | 98% | 100% | 100% |
| **Actuation delay, 80 ms** | 49% | 35% | 29% | 35% |
| Out-of-distribution goals | 87% | 72% | 86% | 86% |

- **Latency is the dominant failure mode.** Two control steps of delay collapse every policy, learned or analytical; PPO's actions saturate 13× more often (3% → 39%) as it overcorrects.
- **Sensor noise keeps success but costs smoothness**: commanded motion becomes ~30× more jittery at 2 cm noise, which on hardware means wear and vibration.
- **Generalization**: SAC with a dense reward degrades most on goals outside its training range.

### Release decisions

| Candidate | Gate | Why |
|---|---|---|
| SAC dense | ❌ rejected | trained from uncommitted code; 66% on far goals (needs 80%) |
| SAC + HER | ✅ v1 | passed, but only 3 points above the delay threshold |
| PPO dense | ✅ v2 → **champion** | passed every check; p95 latency 0.36 ms |

### In operation

| | |
|---|---|
| Success on unseen goals | 100 / 100 |
| Inference p50 / p95 / p99 | 0.21 / 0.25 / 0.29 ms |
| Missed deadlines at 25 Hz | 0 of 5,000 steps |
| Injected faults handled | NaN observation · malformed observation · NaN action · 60 ms inference stall · robot disconnect |

---

## Things that broke, and how I found them

- **A simulator bug that wasn't mine.** Environment resets crashed on newer MuJoCo releases. A minimal diagnostic script showed an asymmetric enum comparison (`np.int32(2) == mjJNT_SLIDE` is true; the reverse is false), so I pinned the version range and recorded the decision.
- **Monitoring that lied during an emergency.** On robot disconnect, the control loop returned early and skipped exporting its state, so the dashboard showed RUNNING while the robot was in SAFE_STOP. A fault-injection test exposed it; I reproduced it with a failing test and fixed it with `try/finally`.
- **Every run marked "dirty".** The release gate rejected all runs for uncommitted code. The cause was two `.gitignore` lines merged into one (`models/logs/`), so a log file was always untracked. Per-run lineage (commit + list of dirty files) made it a one-minute diagnosis.
- **Latency that looked 3× worse in production.** Two controlled experiments split the effect: CPU power-saving states raised the median under real-time pacing, and a small sample plus warm-up inflated the tail. At 5,000 samples, p99 matched the benchmark.
- **A dashboard overstating p99.** Prometheus estimates percentiles inside histogram buckets; with most values in one coarse bucket, p99 read 2.0 ms instead of ~1.6 ms. I refined the buckets around the observed range.

---

## Quick start

Requires Python 3.11, [uv](https://docs.astral.sh/uv/) and Docker. The Python package and CLI are named `robolearn`.

```bash
uv sync
uv run pytest tests -q                                       # 85 tests

uv run robolearn train --config configs/train/ppo_dense.yaml
uv run robolearn evaluate --suite configs/eval/standard.yaml --baselines
uv run robolearn gate --run-id <RUN_ID> --register
uv run robolearn promote --version <N>
uv run robolearn serve                                       # 25 Hz, metrics on :8000

cd monitoring && docker compose up -d                        # Prometheus :9090 · Grafana :3000
```

Full stack in containers:

```bash
docker build -t robolearn:local .
cd monitoring && docker compose --profile runtime up -d
```

<details>
<summary>Exit codes and repository layout</summary>

| Code | Meaning |
|---|---|
| 0 | OK |
| 2 | Invalid configuration |
| 3 | Invalid or missing checkpoint |
| 4 | Gate failed |
| 5 | Registry error |
| 6 | Runtime ended in safe stop |

```
src/robolearn/
  envs/          environment factory
  controllers/   Policy interface, random, P-controller, SB3 adapter
  training/      configs, algorithm factory, pipeline, checkpoints, lineage
  evaluation/    scenario wrappers, evaluation engine, reports
  registry/      gates, model registry
  runtime/       robot interface, validators, safety supervisor, control loop,
                 fault injection, event log, Prometheus telemetry
configs/         env, train, eval, gates, runtime
monitoring/      Prometheus (scrape + alerts), Grafana (provisioned dashboard)
tests/           unit and integration
```

</details>

---

## Honest limitations

- A software safety supervisor is not certified safety; real hardware needs a physical emergency stop.
- The dynamics-perturbation scenario (3× damping) had no measurable effect, because the simulator's mocap weld dominates arm dynamics; a mass or weld-strength perturbation would be a better test.
- Python cannot pre-empt a running inference call; a hard deadline needs a separate inference process.
- Stopping the container does not command a safe stop first (no SIGTERM handling yet).

## Next

Joint-space reaching on a real **SO-101 arm** with domain randomization, reusing the registry, runtime, safety supervisor and monitoring unchanged.

---

<div align="center">

**Suriya Prakash Murugan** · Robotics & Physical AI · [LinkedIn](https://www.linkedin.com/in/YOUR-PROFILE) · [Email](mailto:YOUR-EMAIL)

MuJoCo · Gymnasium-Robotics · Stable-Baselines3 · PyTorch · MLflow · Prometheus · Grafana · Docker · GitHub Actions

</div>