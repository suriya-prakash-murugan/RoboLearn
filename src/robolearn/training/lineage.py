"""Record which code and libraries produced a run."""

import subprocess
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version

TRACKED_PACKAGES = ("stable-baselines3", "torch", "mujoco", "gymnasium", "gymnasium-robotics")


@dataclass(frozen=True)
class GitState:
    commit: str
    dirty_files: tuple[str, ...]

    @property
    def is_dirty(self) -> bool:
        return bool(self.dirty_files)


def _git(*args: str) -> str:
    """Run a git command; return '' if git is unavailable or fails."""
    try:
        result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def git_state() -> GitState:
    commit = _git("rev-parse", "--short", "HEAD") or "unknown"
    status = _git("status", "--porcelain")
    return GitState(commit, tuple(line for line in status.splitlines() if line))


def package_versions() -> dict[str, str]:
    versions = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[f"version_{package}"] = version(package)
        except PackageNotFoundError:
            versions[f"version_{package}"] = "not-installed"
    return versions
