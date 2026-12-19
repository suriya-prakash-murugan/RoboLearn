"""Verify the simulation/RL stack resolves and FetchReach-v4 behaves as documented."""
import time

import gymnasium as gym
import gymnasium_robotics
import mujoco
import stable_baselines3
import torch


def main() -> None:
    gym.register_envs(gymnasium_robotics)
    print(f"gymnasium={gym.__version__} robotics={gymnasium_robotics.__version__} "
          f"mujoco={mujoco.__version__} sb3={stable_baselines3.__version__} torch={torch.__version__}")
    print("CUDA available:", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    env = gym.make("FetchReach-v4")
    obs, _ = env.reset(seed=0)
    print("observation space:", env.observation_space)
    print("action space:", env.action_space)
    print("obs shapes:", {k: v.shape for k, v in obs.items()})
    print("control dt (s):", env.unwrapped.dt, "->", round(1 / env.unwrapped.dt), "Hz")

    steps, t0 = 0, time.perf_counter()
    terminated = truncated = False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        steps += 1
    elapsed = time.perf_counter() - t0
    print(f"episode: {steps} steps, terminated={terminated}, truncated={truncated}, "
          f"last reward={reward}, is_success={info['is_success']}")
    print(f"sim speed: {steps / elapsed:.0f} steps/s (real-time would be 25)")
    env.close()


if __name__ == "__main__":
    main()