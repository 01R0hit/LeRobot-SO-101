import gymnasium as gym
import time
import numpy as np

print("Initializing Unitree G1 Environment...")

# Create the environment matching your compiled configuration
env = gym.make(
    "lerobot/unitree-g1-mujoco",
    end_effector="dex1",
    publish_images=False,
    onscreen=True
)

obs, info = env.reset()
print("Simulation environment loaded successfully!")
print("Sending a continuous forward walk command sequence...")

try:
    # Run the simulation for 1000 physics steps
    for step in range(1000):
        # Sample a default zero action baseline
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)

        # LeRobot/Unitree G1 uses standard index mapping for the WBC controller.
        # We inject a minor forward velocity bias directly into the locomotion walk registers.
        if len(action) > 0:
            action[0] = 0.3  # Command forward speed velocity (x-axis linear velocity)

        obs, reward, terminated, truncated, info = env.step(action)

        # Match physics execution time (approx 50 Hz loop)
        time.sleep(0.02)

finally:
    env.close()
    print("Simulation execution finished safely.")
