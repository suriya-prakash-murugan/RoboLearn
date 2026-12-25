"""Gates decide; the registry enforces: register only passes, promote, rollback."""
from pathlib import Path

import pytest

from robolearn.envs.factory import EnvConfig
from robolearn.registry.gates import GateCheck, GateConfig, run_gates
from robolearn.registry.registry import ModelRegistry, RegistryError
from robolearn.training.config import EvalConfig, SACConfig, TrackingConfig, TrainConfig
from robolearn.training.pipeline import train

ROOT = Path(__file__).parents[2]


def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_latency: float = 1000.0):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    gates = GateConfig(suite=ROOT / "configs" / "eval" / "standard.yaml", episodes=2,
                       checks=[GateCheck(scenario="nominal", min_success=0.0)],
                       max_latency_ms_p95=max_latency, require_clean_git=False,
                       tracking_uri=uri, model_name="test-policy")
    return gates, ModelRegistry(uri, "test-policy")


def tiny_run(tmp_path: Path, seed: int) -> str:
    config = TrainConfig(run_name="reg", seed=seed, total_timesteps=300,
                         env=EnvConfig(env_id="FetchReachDense-v4"),
                         sac=SACConfig(buffer_size=1_000, batch_size=32, learning_starts=50),
                         evaluation=EvalConfig(episodes=2),
                         tracking=TrackingConfig(experiment="reg", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
                                                 tensorboard_dir=str(tmp_path / "tb"),
                                                 model_dir=str(tmp_path / "models")))
    return train(config).run_id


def test_failed_gate_cannot_be_registered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gates, registry = setup(tmp_path, monkeypatch, max_latency=1e-6)   # impossible latency budget
    report = run_gates(tiny_run(tmp_path, 0), gates)
    assert not report.passed
    with pytest.raises(RegistryError):
        registry.register(report)


def test_register_promote_rollback_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gates, registry = setup(tmp_path, monkeypatch)
    v1 = registry.register(run_gates(tiny_run(tmp_path, 0), gates))
    assert registry.promote() == v1                                     # challenger → champion
    v2 = registry.register(run_gates(tiny_run(tmp_path, 1), gates, registry.champion_nominal()))
    assert registry.promote() == v2                                     # v1 becomes previous
    assert registry.rollback() == v1                                    # instant switch back
    rows = {r["version"]: r["aliases"] for r in registry.status()}
    assert "champion" in rows[str(v1)] and "previous_champion" in rows[str(v2)]
    assert registry.champion_spec().startswith("sac:")
    assert Path(registry.champion_spec().split(":", 1)[1]).is_file()


def test_rollback_without_history_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, registry = setup(tmp_path, monkeypatch)
    with pytest.raises(RegistryError):
        registry.rollback()