import os
import torch
from pathlib import Path

# Enforce explicit PyTorch memory allocator options to prevent fragmentation dropouts
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Import LeRobot's native Hydra configuration utility and training engine
from lerobot.configs.parser import HydraConfig
from lerobot.scripts.lerobot_train import train

if __name__ == "__main__":
    print("\n========================================================")
    print("STARTING PROGRAMMATIC SO-101 DIFFUSION POLICY TRAINING")
    print("========================================================\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Target hardware pipeline resource active: [{device.upper()}]")

    # Define the precise path where your custom YAML options file resides
    yaml_config_path = Path("~/so101_vram_config.yaml").expanduser()

    print(f"✓ Parsing configuration matrix from: {yaml_config_path}")

    # Safely load and convert the YAML profile straight into the required TrainPipelineConfig object structure
    cfg = HydraConfig.load_from_yaml(str(yaml_config_path))

    # Explicitly double-check the processing device alignment variables
    cfg.policy.device = device

    print("✓ Configurations successfully loaded inside programmatic runtime engine.")
    print("✓ Starting training loop now...")

    # Launch the behavior cloning training optimization loop
    train(cfg)
