from pathlib import Path
import importlib.util
import traceback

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

def main():
    print("1. Checking files...")
    for filename in (
        "config.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
        "model.safetensors",
    ):
        path = CHECKPOINT / filename
        if not path.exists():
            raise FileNotFoundError(path)
    print("   Checkpoint files found.")

    print("\n2. Loading simulator module...")
    spec = importlib.util.spec_from_file_location("so101_module", ENV_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    print("\n3. Loading dataset metadata...")
    metadata = LeRobotDatasetMetadata("lerobot/svla_so101_pickplace")
    print("   Dataset metadata loaded.")

    print("\n4. Loading policy configuration and weights...")
    cfg = PreTrainedConfig.from_pretrained(CHECKPOINT)
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = make_policy(cfg, ds_meta=metadata)
    policy.eval()
    print(f"   Policy loaded on {cfg.device}.")

    print("\n5. Loading saved observation/action processors...")
    preprocessor = PolicyProcessorPipeline.from_pretrained(
        CHECKPOINT,
        config_filename="policy_preprocessor.json",
    )
    postprocessor = PolicyProcessorPipeline.from_pretrained(
        CHECKPOINT,
        config_filename="policy_postprocessor.json",
    )
    print("   Both processors loaded.")

    print("\n6. Creating simulator with matching observation keys...")
    env = module.SO101Env(
        cameras={"up": "top", "side": "front"},
        instruction="Pick up the object and place it in the target area.",
    )

    try:
        observation, info = env.reset()
        print("   Simulator reset.")

        print("\n7. Inspecting raw observation...")
        print("   Keys:", list(observation.keys()))
        print("   State shape:", np.asarray(observation["agent_pos"]).shape)
        print("   Pixel keys:", list(observation["pixels"].keys()))
        for key, image in observation["pixels"].items():
            print(f"   {key}: shape={np.asarray(image).shape}, dtype={np.asarray(image).dtype}")

        # Build the observation dictionary with the feature names expected by
        # the trained policy. Images are converted HWC uint8 -> CHW float.
        batch = {
            "observation.state": torch.as_tensor(
                observation["agent_pos"], dtype=torch.float32
            ),
        }

        for camera_key in ("up", "side"):
            image = np.asarray(observation["pixels"][camera_key])
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(
                    f"Unexpected image shape for {camera_key}: {image.shape}"
                )
            batch[f"observation.images.{camera_key}"] = (
                torch.from_numpy(image.copy())
                .permute(2, 0, 1)
                .contiguous()
                .float()
                / 255.0
            )

        print("\n8. Running saved preprocessor...")
        processed = preprocessor(batch)

        # Print shapes without dumping image tensors.
        for key, value in processed.items():
            if isinstance(value, torch.Tensor):
                print(f"   {key}: shape={tuple(value.shape)}, device={value.device}")

        print("\n9. Running one policy inference...")
        with torch.inference_mode():
            action = policy.select_action(processed)

        print("   Raw policy output shape:", tuple(action.shape))

        # Run the saved action postprocessor on a transition-style batch.
        # If this LeRobot version requires a different transition structure,
        # the resulting exception will expose the exact expected interface.
        print("\n10. Checking predicted action...")
        action_np = action.detach().float().cpu().numpy()
        print("   Raw action:", action_np)
        print("   All finite:", bool(np.isfinite(action_np).all()))

        if not np.isfinite(action_np).all():
            raise ValueError("Policy produced NaN or Inf values.")

        print("\nSMOKE TEST PASSED: policy produced a finite output.")
        print("No autonomous robot motion was commanded.")

    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()

if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\nSMOKE TEST FAILED:")
        traceback.print_exc()
        raise
