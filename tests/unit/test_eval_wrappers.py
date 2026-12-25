"""Each wrapper changes exactly what it claims to, and nothing else."""
import numpy as np

from robolearn.envs.factory import EnvConfig, make_env
from robolearn.evaluation.wrappers import (ActionDelay, DampingScale, GoalRange,
                                           ObservationNoise, true_distance)


def test_noise_changes_seen_position_but_not_goal_or_truth() -> None:
    clean, noisy = make_env(EnvConfig()), ObservationNoise(make_env(EnvConfig()), std_m=0.02)
    obs_clean, _ = clean.reset(seed=0)
    obs_noisy, _ = noisy.reset(seed=0)
    assert not np.allclose(obs_clean["achieved_goal"], obs_noisy["achieved_goal"])
    np.testing.assert_allclose(obs_clean["desired_goal"], obs_noisy["desired_goal"])
    assert abs(true_distance(clean) - true_distance(noisy)) < 1e-9
    clean.close(); noisy.close()


def test_delay_applies_zero_action_first() -> None:
    push = np.array([1, 0, 0, 0], dtype=np.float32)
    zero = np.zeros(4, dtype=np.float32)

    reference = make_env(EnvConfig())                      # no delay, given a zero action
    reference.reset(seed=0)
    reference.step(zero)

    delayed = ActionDelay(make_env(EnvConfig()), steps=1)  # delay 1, given the push
    delayed.reset(seed=0)
    delayed.step(push)

    # step 1: the push is still queued, so the delayed env behaves exactly like a zero action
    np.testing.assert_allclose(delayed.unwrapped.data.mocap_pos[0],
                               reference.unwrapped.data.mocap_pos[0], atol=1e-9)

    # step 2: the push finally arrives (5 cm further in +x than the reference)
    delayed.step(zero)
    reference.step(zero)
    gap = delayed.unwrapped.data.mocap_pos[0][0] - reference.unwrapped.data.mocap_pos[0][0]
    assert gap > 0.04

    delayed.close()
    reference.close()


def test_damping_scaled_and_restored() -> None:
    base = make_env(EnvConfig())
    original = base.unwrapped.model.dof_damping.copy()
    env = DampingScale(base, scale=3.0)
    np.testing.assert_allclose(env.unwrapped.model.dof_damping, original * 3.0)
    env.close()
    np.testing.assert_allclose(base.unwrapped.model.dof_damping, original)


def test_goal_range_widens_goals() -> None:
    env = GoalRange(make_env(EnvConfig()), range_m=0.22)
    assert env.unwrapped.target_range == 0.22
    env.close()