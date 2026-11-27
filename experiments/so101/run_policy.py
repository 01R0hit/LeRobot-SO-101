from pathlib import Path
import importlib.util
import threading
import time
import traceback

import mujoco.viewer
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy
from lerobot.processor import PolicyProcessorPipeline


CHECKPOINT = (
    Path.home()
    / "outputs/train/so101_diffusion_10k/checkpoints/010000/pretrained_model"
)

ENV_FILE = (
    Path.home()
    / ".cache/huggingface/hub/models--lerobot--so101-tabletop-mujoco/"
      "snapshots/12e504e860c369aad1a9a9eab3fdfbac658ed6dd/env.py"
)

MAX_STEPS = 40
MAX_JOINT_CHANGE_DEG = 1.0
MAX_GRIPPER_CHANGE = 2.0


def load_environment_module():
    spec = importlib.util.spec_from_file_location("so101_module", ENV_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load environment module: {ENV_FILE}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_policy_observation(obs):
    """Convert the simulator observation into the policy's expected format."""
    batch = {
        "observation.state": torch.as_tensor(
            np.asarray(obs["agent_pos"]).copy(),
            dtype=torch.float32,
        )
    }

    for camera_key in ("up", "side"):
        image = np.asarray(obs["pixels"][camera_key])

        if image.shape != (480, 640, 3):
            raise ValueError(
                f"Unexpected {camera_key} image shape: {image.shape}"
            )

        batch[f"observation.images.{camera_key}"] = (
            torch.from_numpy(image.copy())
            .permute(2, 0, 1)
            .contiguous()
            .float()
            / 255.0
        )

    return batch


def main():
    if not CHECKPOINT.is_dir():
        raise FileNotFoundError(f"Checkpoint directory missing: {CHECKPOINT}")

    print("Loading simulator...")
    module = load_environment_module()

    print("Loading dataset metadata...")
    metadata = LeRobotDatasetMetadata("lerobot/svla_so101_pickplace")

    print("Loading trained policy...")
    cfg = PreTrainedConfig.from_pretrained(CHECKPOINT)
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"

    policy = make_policy(cfg, ds_meta=metadata)
    policy.eval()

    print("Loading saved processors...")
    preprocessor = PolicyProcessorPipeline.from_pretrained(
        CHECKPOINT,
        config_filename="policy_preprocessor.json",
    )
    postprocessor = PolicyProcessorPipeline.from_pretrained(
        CHECKPOINT,
        config_filename="policy_postprocessor.json",
    )

    print("Creating simulation...")
    env = module.SO101Env(
        cameras={"up": "top", "side": "front"},
        instruction="Pick up the object and place it in the target area.",
    )

    stop_requested = threading.Event()

    def wait_for_stop():
        while not stop_requested.is_set():
            try:
                command = input(
                    "\nType q then Enter to stop the policy: "
                ).strip().lower()
                if command == "q":
                    stop_requested.set()
                    return
                print("Enter q to stop.")
            except EOFError:
                return

    try:
        obs, info = env.reset()
        policy.reset()

        world = env._world
        if world is None:
            raise RuntimeError("MuJoCo world was not initialized by reset().")

        current = np.asarray(obs["agent_pos"], dtype=np.float32).copy()

        print("\nInitial joint state:", np.round(current, 2))
        print("Device:", cfg.device)
        print(f"Maximum simulation steps: {MAX_STEPS}")
        print("Target increments are limited. This is not a collision guarantee.")
        print("\nOpening MuJoCo viewer...")

        input_thread = threading.Thread(
            target=wait_for_stop,
            daemon=True,
        )
        input_thread.start()

        with mujoco.viewer.launch_passive(
            world.model, world.data
        ) as viewer:
            for step in range(MAX_STEPS):
                if not viewer.is_running():
                    print("Viewer closed by user.")
                    break

                # Build the observation and apply the checkpoint's preprocessing.
                batch = make_policy_observation(obs)
                processed = preprocessor(batch)

                # select_action manages the model's observation and action queues.
                with torch.inference_mode():
                    raw_action = policy.select_action(processed)

                # The saved postprocessor converts the normalized action back
                # to the dataset's joint units: degrees and gripper 0-100.
                result = postprocessor({"action": raw_action})
                predicted = (
                    result["action"]
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )

                if predicted.shape != (6,):
                    raise ValueError(
                        f"Expected six action values; got {predicted.shape}"
                    )

                if not np.isfinite(predicted).all():
                    raise ValueError(
                        f"Non-finite policy action at step {step}: {predicted}"
                    )

                # Conservative target-rate limiting.
                delta = predicted - current
                delta[:5] = np.clip(
                    delta[:5],
                    -MAX_JOINT_CHANGE_DEG,
                    MAX_JOINT_CHANGE_DEG,
                )
                delta[5] = np.clip(
                    delta[5],
                    -MAX_GRIPPER_CHANGE,
                    MAX_GRIPPER_CHANGE,
                )
                target = current + delta

                # Re-check stop status before applying the target.
                if stop_requested.is_set() or not viewer.is_running():
                    break

                obs, reward, terminated, truncated, info = env.step(target)
                current = np.asarray(
                    obs["agent_pos"], dtype=np.float32
                ).copy()

                viewer.sync()

                print(
                    f"Step {step + 1:02d}/{MAX_STEPS} | "
                    f"predicted={np.round(predicted, 1)} | "
                    f"target={np.round(target, 1)} | "
                    f"reward={reward:.3f} | "
                    f"success={info.get('is_success', False)}"
                )

                if terminated or truncated:
                    print("Environment ended the episode.")
                    break

                # Keep the control loop near the environment's 30 Hz rate.
                time.sleep(1.0 / 30.0)

        print("\nTrial finished.")
        print("Final joint state:", np.round(current, 2))
        print("Final environment info:", info)
        print("The viewer will close when the simulation context exits.")

    finally:
        stop_requested.set()
        close = getattr(env, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\nPolicy run failed:")
        traceback.print_exc()
        raise
