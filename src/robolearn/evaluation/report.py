"""Evaluate many policies, group seeds, write CSV + plots, log everything to MLflow."""

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt
import mlflow
import numpy as np

from robolearn.evaluation.engine import ScenarioResult, evaluate_scenario
from robolearn.evaluation.policies import load_policy
from robolearn.evaluation.scenarios import EvalSuiteConfig

SEED_SUFFIX = re.compile(r"_seed\d+_[0-9a-f]{8}$")
# Fixed colour order; a group keeps its colour in every chart.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def group_of(policy_name: str) -> str:
    """'sac:sac_dense_sac_seed1_20c5264d' -> 'sac_dense_sac'; baselines stay as they are."""
    return SEED_SUFFIX.sub("", policy_name.split(":", 1)[-1])


def aggregate(results: list[ScenarioResult]) -> list[dict]:
    """One row per (group, scenario): mean and spread across that group's seeds."""
    buckets: dict[tuple[str, str], list[ScenarioResult]] = {}
    for r in results:
        buckets.setdefault((group_of(r.policy), r.scenario), []).append(r)
    rows = []
    for (group, scenario), rs in buckets.items():
        success = np.array([r.success_rate for r in rs])
        distance = np.array([r.final_distance_cm_mean for r in rs])
        times = [r.time_to_target_s_mean for r in rs if r.time_to_target_s_mean is not None]
        rows.append(
            {
                "group": group,
                "scenario": scenario,
                "n_seeds": len(rs),
                "success_mean": float(success.mean()),
                "success_std": float(success.std()),
                "distance_cm_mean": float(distance.mean()),
                "distance_cm_std": float(distance.std()),
                "time_to_target_s_mean": float(np.mean(times)) if times else None,
                "smoothness_mean": float(np.mean([r.smoothness_mean for r in rs])),
                "saturation_mean": float(np.mean([r.saturation_rate_mean for r in rs])),
                "latency_ms_p95_max": float(max(r.latency_ms_p95 for r in rs)),
            }
        )
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_metric(
    rows: list[dict],
    metric: str,
    spread: str,
    ylabel: str,
    path: Path,
    ylim: tuple[float, float] | None = None,
) -> None:
    """Grouped bars: one cluster per scenario, one bar per policy group, error bar = std across seeds."""
    groups = list(dict.fromkeys(r["group"] for r in rows))
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    if len(groups) > len(COLORS):
        raise ValueError(
            f"{len(groups)} groups but only {len(COLORS)} distinct colours; split the chart"
        )
    cell = {(r["group"], r["scenario"]): r for r in rows}
    x = np.arange(len(scenarios))
    width = 0.8 / len(groups)

    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=150)
    for i, group in enumerate(groups):
        offset = (i - (len(groups) - 1) / 2) * width
        ax.bar(
            x + offset,
            [cell[(group, s)][metric] for s in scenarios],
            width * 0.92,
            yerr=[cell[(group, s)][spread] for s in scenarios],
            color=COLORS[i],
            label=group,
            error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#555555"},
        )
    ax.set_xticks(x, scenarios, rotation=15, color="#333333")
    ax.set_ylabel(ylabel, color="#333333")
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, ncol=len(groups), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_report(
    specs: list[str],
    suite: EvalSuiteConfig,
    out_dir: Path,
    suite_path: Path,
    tracking_uri: str = "sqlite:///mlflow.db",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("fetch_reach_evaluation")
    with mlflow.start_run(run_name=out_dir.name):
        mlflow.log_params(
            {
                "suite": str(suite_path),
                "episodes": suite.episodes,
                "n_policies": len(specs),
                "n_scenarios": len(suite.scenarios),
            }
        )
        mlflow.log_text("\n".join(specs), "policies.txt")
        results = []
        for spec in specs:
            policy = load_policy(spec)
            for scenario in suite.scenarios:
                r = evaluate_scenario(policy, scenario, suite)
                results.append(r)
                print(
                    f"{r.policy:45s} {r.scenario:16s} success={r.success_rate:.2f} "
                    f"dist={r.final_distance_cm_mean:.2f}cm",
                    flush=True,
                )
        write_csv([r.as_row() for r in results], out_dir / "results_per_model.csv")
        grouped = aggregate(results)
        write_csv(grouped, out_dir / "results_by_group.csv")
        plot_metric(
            grouped,
            "success_mean",
            "success_std",
            "Success rate",
            out_dir / "success_by_scenario.png",
            ylim=(0, 1.05),
        )
        plot_metric(
            grouped,
            "distance_cm_mean",
            "distance_cm_std",
            "Final distance (cm)",
            out_dir / "distance_by_scenario.png",
        )
        mlflow.log_artifacts(str(out_dir), artifact_path="report")
    return out_dir
