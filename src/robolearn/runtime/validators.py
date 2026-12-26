"""Reject observations and actions the controller must never act on."""

import numpy as np

OBS_SCHEMA = {"observation": (10,), "achieved_goal": (3,), "desired_goal": (3,)}
ACTION_SHAPE = (4,)


class ObservationError(ValueError):
    pass


class ActionError(ValueError):
    pass


def validate_observation(obs: object) -> None:
    if not isinstance(obs, dict):
        raise ObservationError(f"expected a dict, got {type(obs).__name__}")
    missing = OBS_SCHEMA.keys() - obs.keys()
    if missing:
        raise ObservationError(f"missing keys {sorted(missing)}")
    for key, shape in OBS_SCHEMA.items():
        value = np.asarray(obs[key])
        if value.shape != shape:
            raise ObservationError(f"{key} has shape {value.shape}, expected {shape}")
        if not np.all(np.isfinite(value)):
            raise ObservationError(f"{key} contains NaN or inf")


def validate_action(action: object) -> np.ndarray:
    a = np.asarray(action, dtype=np.float32)
    if a.shape != ACTION_SHAPE:
        raise ActionError(f"action has shape {a.shape}, expected {ACTION_SHAPE}")
    if not np.all(np.isfinite(a)):
        raise ActionError("action contains NaN or inf")
    return a
