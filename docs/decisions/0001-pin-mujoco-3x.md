# 0001: Pin MuJoCo to >=3.2,<3.4
- Context: gymnasium-robotics 1.4.2 `set_joint_qpos` asserts
  `joint_type in (mjJNT_HINGE, mjJNT_SLIDE)`. Under mujoco 3.17.0 (and 4.2.0),
  `np.int32(2) == mjJNT_SLIDE` is True but `mjJNT_SLIDE == np.int32(2)` is False
  (enum __eq__ returns False instead of NotImplemented), so tuple membership fails.
  Verified with scripts/diagnose_joint_types.py; passes on mujoco 3.3.7, same numpy.
- Decision: constrain `mujoco>=3.2,<3.4`; `requires-python = ">=3.11,<3.12"`.
- Revisit: when gymnasium-robotics casts joint_type to int (upstream fix candidate).