from pathlib import Path
import importlib.util

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy
from lerobot.processor import PolicyProcessorPipeline

checkpoint = (
    Path.home()
    / "outputs/train/so101_diffusion_10k/checkpoints/010000/pretrained_model"
)
env_file = (
    Path.home()
    / ".cache/huggingface/hub/models--lerobot--so101-tabletop-mujoco/"
      "snapshots/12e504e860c369aad1a9a9eab3fdfbac658ed6dd/env.py"
)

spec = importlib.util.spec_from_file_location("so101_module", env_file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

metadata = LeRobotDatasetMetadata("lerobot/svla_so101_pickplace")
cfg = PreTrainedConfig.from_pretrained(checkpoint)
cfg.device = "cuda" if torch.cuda.is_available() else "cpu"

policy = make_policy(cfg, ds_meta=metadata)
policy.eval()

preprocessor = PolicyProcessorPipeline.from_pretrained(
    checkpoint, config_filename="policy_preprocessor.json"
)
postprocessor = PolicyProcessorPipeline.from_pretrained(
    checkpoint, config_filename="policy_postprocessor.json"
)

env = module.SO101Env(cameras={"up": "top", "side": "front"})

try:
    observation, _ = env.reset()

    batch = {
        "observation.state": torch.as_tensor(
            observation["agent_pos"], dtype=torch.float32
        ),
    }

    for key in ("up", "side"):
        image = np.asarray(observation["pixels"][key])
        batch[f"observation.images.{key}"] = (
            torch.from_numpy(image.copy())
            .permute(2, 0, 1)
            .contiguous()
            .float()
            / 255.0
        )

    processed = preprocessor(batch)

    with torch.inference_mode():
        raw_action = policy.select_action(processed)

    result = postprocessor({"action": raw_action})
    physical_action = result["action"]

    print("Current joint state:")
    print(np.asarray(observation["agent_pos"]).round(3))

    print("\nPolicy output before postprocessing:")
    print(raw_action.detach().float().cpu().numpy().round(4))

    print("\nAction after saved postprocessing:")
    action_np = physical_action.detach().float().cpu().numpy()
    print(action_np.round(4))

    print("\nAction shape:", action_np.shape)
    print("All values finite:", bool(np.isfinite(action_np).all()))

    if action_np.shape[-1] != 6:
        raise ValueError(f"Expected 6 action values, got {action_np.shape}")

    if not np.isfinite(action_np).all():
        raise ValueError("Postprocessed action contains NaN or Inf")

    print("\nPOSTPROCESSING TEST PASSED")
    print("No predicted action was sent to the simulator.")

finally:
    close = getattr(env, "close", None)
    if callable(close):
        close()
