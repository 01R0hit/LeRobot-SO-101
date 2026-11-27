import os
import glob
import sys
import time
import torch
import importlib.util
import mujoco
import mujoco.viewer  # Forces native desktop window rendering

print("Scanning local Hugging Face cache for raw SO-101 source modules...")

cache_base = os.path.expanduser("~/.cache/huggingface/hub/models--lerobot--so101-tabletop-mujoco/snapshots")
snapshot_dirs = glob.glob(os.path.join(cache_base, "*"))

if not snapshot_dirs:
    raise RuntimeError("Could not find the cached SO-101 files.")

# CRITICAL FIX: Extract the string out of the glob results list container
snapshot_path = snapshot_dirs[0]

sys.path.append(snapshot_path)
os.chdir(snapshot_path)

env_script_path = os.path.join(snapshot_path, "env.py")
spec = importlib.util.spec_from_file_location("so101_env_module", env_script_path)
so101_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(so101_module)

if __name__ == "__main__":
    print("Initializing native SO-101 Tabletop Environment...")
    env = so101_module.SO101Env()
    env.reset()

    # Target our verified private properties
    mj_model = env._world.model
    mj_data = env._world.data

    print("✓ Core physics layout extracted successfully.")
    print("✓ Launching native MuJoCo window canvas player... Watch your screen!")

    # Launch the interactive physics visualizer directly onto your laptop display
    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        print("✓ Window is active! Press Ctrl+C in this terminal window to close it.")

        try:
            while viewer.is_running():
                step_start = time.time()

                # Step the environment forward with a baseline zero action vector
                action = torch.zeros(env.action_space.shape, dtype=torch.float32)
                env.step(action)

                # Force sync the frames directly onto your monitor app canvas
                viewer.sync()

                # Maintain stable display rate matching physics updates (approx 30 FPS)
                time_until_next_step = (1.0 / 30.0) - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
        except KeyboardInterrupt:
            print("\nShutting down by user request...")
        finally:
            env.close()
            print("Workspace closed cleanly.")
