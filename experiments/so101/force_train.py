import os
import sys
import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

sys.argv = [
    "lerobot-train",
    "--dataset.repo_id=lerobot/svla_so101_pickplace",
    "--policy.type=diffusion",
    "--output_dir=~/outputs/train/so101_diffusion",
    "--job_name=so101_diffusion_sorting"
]

from lerobot.configs.parser import DatasetConfig
from lerobot.scripts.lerobot_train import train

if __name__ == "__main__":
    print("\n========================================================")
    print("LAUNCHING PROGRAMMATIC LOW-VRAM SO-101 TRAINER ENGINE")
    print("========================================================\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Instantiate dataset attributes explicitly
    dataset_cfg = DatasetConfig(repo_id="lerobot/svla_so101_pickplace")
    dataset_cfg.batch_size = 16
    dataset_cfg.workers = 1

    from lerobot.configs.train import TrainPipelineConfig

    # Passing dataset into the main constructor to fix class initialization issues
    cfg = TrainPipelineConfig(dataset=dataset_cfg)

    cfg.policy.type = "diffusion"
    cfg.policy.device = device
    cfg.policy.push_to_hub = False
    cfg.steps = 5000
    cfg.output_dir = os.path.expanduser("~/outputs/train/so101_diffusion")

    print(f"✓ Configuration Compiled: Batch Size pinned to [{cfg.dataset.batch_size}]")

    train(cfg)
