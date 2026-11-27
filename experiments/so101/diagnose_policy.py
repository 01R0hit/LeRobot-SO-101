from pathlib import Path
import importlib.util

import numpy as np
import torch
from PIL import Image

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy
from lerobot.processor import PolicyProcessorPipeline

CHECKPOINT = (
    Path.home()
    / "outputs/train/so101_diffusion_10k/checkpoints/010000/pretrained_model"
)


def main():
    print("1. Checking checkpoint...", flush=True)
    assert CHECKPOINT.is_dir(), f"Checkpoint missing: {CHECKPOINT}"

    print("2. Loading environment source...", flush=True)
    cache = (
        Path.home()
        / ".cache/huggingface/hub/models--lerobot--so101-tabletop-mujoco/snapshots"
    )
    snapshot = next(p for p in cache.iterdir() if (p / "env.py").exists())

    spec = importlib.util.spec_from_file_location(
        "so101_module", snapshot / "env.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    print("3. Loading dataset metadata...", flush=True)
    metadata = LeRobotDatasetMetadata("lerobot/svla_so101_pickplace")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"4. Loading checkpoint on {device}...", flush=True)

    cfg = PreTrainedConfig.from_pretrained(CHECKPOINT)
    cfg.device = device
    policy = make_policy(cfg, ds_meta=metadata)
    policy.eval()

    print("5. Loading saved processors...", flush=True)
    preprocessor = PolicyProcessorPipeline.from_pretrained(
        CHECKPOINT, config_filename="policy_preprocessor.json"
    )
    postprocessor = PolicyProcessorPipeline.from_pretrained(
        CHECKPOINT, config_filename="policy_postprocessor.json"
    )

    print("6. Creating simulation...", flush=True)
    env = module.SO101Env(
        scene=Path(__file__).with_name("so101_tabletop_custom.xml"),
        cameras={"up": "top", "side": "front"},
    )

    try:
        obs, _ = env.reset()
        policy.reset()

        batch = {
            "observation.state": torch.as_tensor(
                np.asarray(obs["agent_pos"]).copy(),
                dtype=torch.float32,
            )
        }

        for key in ("up", "side"):
            image = np.asarray(obs["pixels"][key])

            print(
                f"Camera {key}: shape={image.shape}, "
                f"range=({image.min()}, {image.max()})",
                flush=True,
            )

            # Save the original camera image for visual comparison.
            Image.fromarray(image).save(f"/tmp/policy_{key}.png")

            batch[f"observation.images.{key}"] = (
                torch.from_numpy(image.copy())
                .permute(2, 0, 1)
                .contiguous()
                .float()
                / 255.0
            )

        print("Saved camera images to /tmp/policy_up.png and /tmp/policy_side.png")

        print("7. Running preprocessing...", flush=True)
        processed = preprocessor(batch)

        for key, value in processed.items():
            if torch.is_tensor(value):
                x = value.detach().float()
                print(
                    f"{key}: shape={tuple(x.shape)}, "
                    f"range=({x.min().item():.4f}, {x.max().item():.4f}), "
                    f"finite={torch.isfinite(x).all().item()}",
                    flush=True,
                )

        print("8. Predicting without moving the robot...", flush=True)
        with torch.inference_mode():
            raw = policy.select_action(processed)
            result = postprocessor({"action": raw})
            action = result["action"].detach().float().cpu().numpy()

        print(
            "Normalized action:",
            raw.detach().float().cpu().numpy(),
            flush=True,
        )
        print("Action in dataset units:", action, flush=True)
        print("Diagnostic finished.", flush=True)

    finally:
        env.close()


if __name__ == "__main__":
    main()
