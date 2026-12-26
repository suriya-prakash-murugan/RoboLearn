"""Unit tests for the Policy interface and the two baselines (no simulator needed)."""

import numpy as np
import pytest

from robolearn.controllers.base import Policy
from robolearn.controllers.proportional import ProportionalController
from robolearn.controllers.random_policy import RandomPolicy


def make_obs(gripper: list[float], goal: list[float]) -> dict[str, np.ndarray]:
    """Build a fake FetchReach observation with only the parts the policies use."""
    return {
        "observation": np.zeros(10),
        "achieved_goal": np.array(gripper, dtype=np.float64),
        "desired_goal": np.array(goal, dtype=np.float64),
    }


def test_policy_interface_cannot_be_created_directly() -> None:
    with pytest.raises(TypeError):
        Policy()  # abstract class: must be subclassed


# ---------- RandomPolicy ----------


def test_random_action_has_valid_shape_type_and_range() -> None:
    action = RandomPolicy(seed=0).predict(make_obs([0, 0, 0], [0, 0, 0]))
    assert action.shape == (4,)
    assert action.dtype == np.float32
    assert np.all(action >= -1.0) and np.all(action <= 1.0)


def test_random_is_repeatable_with_same_seed() -> None:
    obs = make_obs([0, 0, 0], [0, 0, 0])
    a1 = RandomPolicy(seed=42).predict(obs)
    a2 = RandomPolicy(seed=42).predict(obs)
    np.testing.assert_array_equal(a1, a2)


# ---------- ProportionalController ----------


def test_p_controller_moves_toward_goal() -> None:
    # goal is 2 cm in +x  ->  action x = 1.0 * 0.02 / 0.05 = 0.4
    action = ProportionalController(gain=1.0).predict(make_obs([0, 0, 0], [0.02, 0, 0]))
    np.testing.assert_allclose(action, [0.4, 0.0, 0.0, 0.0], atol=1e-6)


def test_p_controller_is_still_at_goal() -> None:
    action = ProportionalController().predict(make_obs([0.1, 0.2, 0.3], [0.1, 0.2, 0.3]))
    np.testing.assert_allclose(action, np.zeros(4), atol=1e-6)


def test_p_controller_clips_far_goals() -> None:
    # goal 1 m away in -z  ->  raw action -20, must be clipped to -1
    action = ProportionalController().predict(make_obs([0, 0, 0], [0, 0, -1.0]))
    assert action[2] == pytest.approx(-1.0)


def test_p_controller_rejects_bad_gain() -> None:
    with pytest.raises(ValueError):
        ProportionalController(gain=0)
