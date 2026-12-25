import numpy as np
import pytest

from robolearn.runtime.validators import (ActionError, ObservationError, validate_action,
                                          validate_observation)


def good_obs() -> dict:
    return {"observation": np.zeros(10), "achieved_goal": np.zeros(3), "desired_goal": np.zeros(3)}


def test_valid_observation_passes() -> None:
    validate_observation(good_obs())


def test_missing_key_rejected() -> None:
    obs = good_obs()
    del obs["desired_goal"]
    with pytest.raises(ObservationError, match="missing"):
        validate_observation(obs)


def test_wrong_shape_rejected() -> None:
    obs = good_obs()
    obs["observation"] = np.zeros(7)
    with pytest.raises(ObservationError, match="shape"):
        validate_observation(obs)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_rejected(bad: float) -> None:
    obs = good_obs()
    obs["achieved_goal"][1] = bad
    with pytest.raises(ObservationError, match="NaN or inf"):
        validate_observation(obs)


def test_bad_actions_rejected() -> None:
    with pytest.raises(ActionError):
        validate_action(np.array([0.1, np.nan, 0, 0]))
    with pytest.raises(ActionError):
        validate_action(np.zeros(3))