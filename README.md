# Local LeRobot experiments

- `unitree_g1_smoke.py` is a desktop simulation smoke script for the Unitree G1.
- `so101/` contains MuJoCo simulation and camera experiments, diffusion training drafts, and policy rollout and diagnostic scripts.
- `so101/diffusion_10k_train_config.json` records the completed 10,000-step SO-101 diffusion run on the public `lerobot/svla_so101_pickplace` dataset. The output directory has been made relative for sharing.

The SO-101 scripts assume a local copy of the EnvHub environment and, for rollout and policy diagnostics, a trained checkpoint. The two training wrappers are drafts. Use the saved training configuration as the record of the completed run. The scene texture comes from the Apache-2.0 [SO-101 tabletop environment](https://huggingface.co/lerobot/so101-tabletop-mujoco/tree/12e504e860c369aad1a9a9eab3fdfbac658ed6dd).

These experiments were developed against [LeRobot revision `3991580a`](https://github.com/huggingface/lerobot/tree/3991580a5673f5f0219a4e8835a5f973eeccf9a7). The two scene XML files are modified versions of the EnvHub scene. Its license is in `experiments/so101/LICENSE`.

## Project timeline

The October dates come from local source files and training artifacts.

- **October 20, 2026** — Explored Unitree G1 locomotion in simulation and wrote SO-101 MuJoCo scripts for interactive control and object spawning.
- **October 28, 2026** — Drafted a training script for the SO-101 diffusion policy.
- **October 29, 2026** — Saved the 10,000-step SO-101 diffusion checkpoint, worked on policy rollout and diagnostics, and edited two tabletop scene variants.
- **November 27, 2026** — Published the experiment scripts, scene files, and saved training configuration on GitHub.
