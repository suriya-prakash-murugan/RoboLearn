"""MLflow Model Registry: register gate-approved models, promote, roll back."""

from datetime import UTC, datetime

from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from robolearn.registry.gates import GateReport, download_model

CHAMPION, CHALLENGER, PREVIOUS = "champion", "challenger", "previous_champion"


class RegistryError(Exception):
    """A registry action is not allowed or not possible."""


class ModelRegistry:
    def __init__(self, tracking_uri: str, model_name: str) -> None:
        self.tracking_uri = tracking_uri
        self.name = model_name
        self.client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)

    def _alias(self, alias: str) -> ModelVersion | None:
        try:
            return self.client.get_model_version_by_alias(self.name, alias)
        except MlflowException:
            return None

    def champion_nominal(self) -> float | None:
        champion = self._alias(CHAMPION)
        return float(champion.tags["gate_nominal_success"]) if champion else None

    def register(self, report: GateReport) -> str:
        if not report.passed:
            raise RegistryError(f"run {report.run_id} failed its gates and cannot be registered")
        try:
            self.client.get_registered_model(self.name)
        except MlflowException:
            self.client.create_registered_model(
                self.name, description="Gate-approved FetchReach policies"
            )
        run = self.client.get_run(report.run_id)
        version = self.client.create_model_version(
            name=self.name,
            source=f"{run.info.artifact_uri}/model",
            run_id=report.run_id,
            tags={
                "algo": report.algo,
                "gate_passed": "true",
                "gate_nominal_success": str(report.nominal_success),
                "model_file": report.model_path.name,
            },
        )
        self.client.set_registered_model_alias(self.name, CHALLENGER, version.version)
        return version.version

    def promote(self, version: str | None = None) -> str:
        target = (
            self.client.get_model_version(self.name, version)
            if version
            else self._alias(CHALLENGER)
        )
        if target is None:
            raise RegistryError("no challenger to promote; register a gate-approved model first")
        if target.tags.get("gate_passed") != "true":
            raise RegistryError(f"version {target.version} has no passing gate record")
        current = self._alias(CHAMPION)
        if current and current.version == target.version:
            return target.version
        if current:
            self.client.set_registered_model_alias(self.name, PREVIOUS, current.version)
        self.client.set_registered_model_alias(self.name, CHAMPION, target.version)
        self.client.set_model_version_tag(
            self.name, target.version, "promoted_at", datetime.now(UTC).isoformat()
        )
        return target.version

    def rollback(self) -> str:
        previous, current = self._alias(PREVIOUS), self._alias(CHAMPION)
        if previous is None:
            raise RegistryError("no previous champion to roll back to")
        self.client.set_registered_model_alias(self.name, CHAMPION, previous.version)
        if current:
            self.client.set_registered_model_alias(self.name, PREVIOUS, current.version)
        return previous.version

    def champion_spec(self) -> str:
        """'<algo>:<local path>' for the live model; used by the runtime in Phase 5."""
        champion = self._alias(CHAMPION)
        if champion is None:
            raise RegistryError("no champion model; promote one first")
        if champion.run_id is None:
            raise RegistryError(
                f"champion v{champion.version} has no source run; cannot download it"
            )
        return f"{champion.tags['algo']}:{download_model(champion.run_id, self.tracking_uri)}"

    def status(self) -> list[dict[str, str]]:
        try:
            versions = self.client.search_model_versions(f"name='{self.name}'")
        except MlflowException:
            return []
        labels: dict[str, list[str]] = {}
        for alias in (CHAMPION, CHALLENGER, PREVIOUS):  # ask MLflow directly per alias
            version = self._alias(alias)
            if version is not None:
                labels.setdefault(str(version.version), []).append(alias)
        return [
            {
                "version": str(v.version),
                "aliases": ",".join(labels.get(str(v.version), [])) or "-",
                "algo": v.tags.get("algo", "?"),
                "nominal": v.tags.get("gate_nominal_success", "?"),
                "run": (v.run_id or "-")[:8],
            }
            for v in sorted(versions, key=lambda v: int(v.version))
        ]
