import os
import glob
import sys
import time
import torch
import importlib.util
import mujoco
import mujoco.viewer
import curses

print("Scanning local Hugging Face cache for raw SO-101 source modules...")

cache_base = os.path.expanduser("~/.cache/huggingface/hub/models--lerobot--so101-tabletop-mujoco/snapshots")
snapshot_dirs = glob.glob(os.path.join(cache_base, "*"))

if not snapshot_dirs:
    raise RuntimeError("Could not find the cached SO-101 files.")

snapshot_path = snapshot_dirs[0]

sys.path.append(snapshot_path)
os.chdir(snapshot_path)

env_script_path = os.path.join(snapshot_path, "env.py")
spec = importlib.util.spec_from_file_location("so101_env_module", env_script_path)
so101_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(so101_module)

def keyboard_control_loop(stdscr):
    stdscr.nodelay(True)
    stdscr.keypad(True)
    curses.noecho()
    curses.cbreak()

    print("\nInitializing native SO-101 Tabletop Environment...")
    env = so101_module.SO101Env()
    env.reset()

    mj_model = env._world.model
    mj_data = env._world.data

    # Real-time state mapping variables
    current_joints = [0.0, 0.0, 45.0, 0.0, 0.0, 0.0]

    JOINT_STEP = 2.0
    GRIPPER_STEP = 5.0

    print("✓ Launching responsive keyboard panel. Watch the 3D window!")

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        try:
            while viewer.is_running():
                step_start = time.time()
                char = stdscr.getch()

                # ⌨️ KEYBOARD TRACKING MAP:
                if char == curses.KEY_UP:
                    current_joints[1] = min(90.0, current_joints[1] + JOINT_STEP)   # Shoulder Up
                elif char == curses.KEY_DOWN:
                    current_joints[1] = max(-90.0, current_joints[1] - JOINT_STEP) # Shoulder Down
                elif char == curses.KEY_LEFT:
                    current_joints[0] = min(90.0, current_joints[0] + JOINT_STEP)   # Base Left
                elif char == curses.KEY_RIGHT:
                    current_joints[0] = max(-90.0, current_joints[0] - JOINT_STEP) # Base Right
                elif char == ord('w') or char == ord('W'):
                    current_joints[2] = min(150.0, current_joints[2] + JOINT_STEP)  # Elbow Up
                elif char == ord('s') or char == ord('S'):
                    current_joints[2] = max(0.0, current_joints[2] - JOINT_STEP)    # Elbow Down
                elif char == ord('a') or char == ord('A'):
                    current_joints[3] = min(90.0, current_joints[3] + JOINT_STEP)   # Wrist Roll L
                elif char == ord('d') or char == ord('D'):
                    current_joints[3] = max(-90.0, current_joints[3] - JOINT_STEP) # Wrist Roll R
                elif char == ord('q') or char == ord('Q'):
                    current_joints[4] = min(90.0, current_joints[4] + JOINT_STEP)   # Wrist Pitch Up
                elif char == ord('e') or char == ord('E'):
                    current_joints[4] = max(-90.0, current_joints[4] - JOINT_STEP) # Wrist Pitch Down
                elif char == ord('o') or char == ord('O'):
                    current_joints[5] = max(0.0, current_joints[5] - GRIPPER_STEP)   # Open Claws
                elif char == ord('c') or char == ord('C'):
                    current_joints[5] = min(100.0, current_joints[5] + GRIPPER_STEP) # Close Claws
                elif char == 27:  # ESC Key
                    break

                # Step simulation with bounded action arrays
                action = torch.tensor(current_joints, dtype=torch.float32)
                env.step(action)
                viewer.sync()

                # Render Clean Data Panel Overlay
                stdscr.clear()
                stdscr.addstr(0, 0, "=== SO-101 ROBOT ARM KEYBOARD CONTROL DASHBOARD ===")
                stdscr.addstr(2, 0, f"Base Position   (Left/Right Keys) : {current_joints[0]:.1f}°  [Limit: ±90°]")
                stdscr.addstr(3, 0, f"Shoulder Pitch  (Up/Down Keys)    : {current_joints[1]:.1f}°  [Limit: ±90°]")
                stdscr.addstr(4, 0, f"Elbow Pitch     (W/S Keys)        : {current_joints[2]:.1f}°  [Limit: 0° to 150°]")
                stdscr.addstr(5, 0, f"Wrist Roll      (A/D Keys)        : {current_joints[3]:.1f}°  [Limit: ±90°]")
                stdscr.addstr(6, 0, f"Wrist Pitch     (Q/E Keys)        : {current_joints[4]:.1f}°  [Limit: ±90°]")
                stdscr.addstr(7, 0, f"Gripper State   (O=Open / C=Close): {current_joints[5]:.1f}%  [Limit: 0-100%]")
                stdscr.addstr(9, 0, "Press ESC to safely shut down the simulation workspace.")
                stdscr.refresh()

                time_until_next_step = (1.0 / 30.0) - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
        finally:
            env.close()

if __name__ == "__main__":
    curses.wrapper(keyboard_control_loop)
    print("\nWorkspace shut down cleanly.")
