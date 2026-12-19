"""Inspect Fetch joint types directly in MuJoCo, bypassing gym.make."""
from pathlib import Path

import gymnasium_robotics
import mujoco


def main() -> None:
    xml = Path(gymnasium_robotics.__file__).parent / "envs" / "assets" / "fetch" / "reach.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    slide = mujoco.mjtJoint.mjJNT_SLIDE
    print("mujoco", mujoco.__version__)
    print("SLIDE enum:", repr(slide), "| type:", type(slide).__mro__)
    for name in ("robot0:slide0", "robot0:slide1", "robot0:slide2"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        jt = model.jnt_type[jid]
        print(f"{name}: id={jid} jnt_type={jt!r} ({type(jt).__name__}) "
              f"== SLIDE? {jt == slide} | in tuple? {jt in (mujoco.mjtJoint.mjJNT_HINGE, slide)}")


if __name__ == "__main__":
    main()