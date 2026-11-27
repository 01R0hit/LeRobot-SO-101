from pathlib import Path
import importlib.util

from PIL import Image

home = Path.home()
cache = home / ".cache/huggingface/hub/models--lerobot--so101-tabletop-mujoco/snapshots"
snapshot = next(p for p in cache.iterdir() if (p / "env.py").exists())

spec = importlib.util.spec_from_file_location("so101_module", snapshot / "env.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

env = module.SO101Env(cameras={"up": "top", "side": "front"})

try:
    obs, _ = env.reset()
    out = home / "sim_policy_images"
    out.mkdir(exist_ok=True)

    for key in ("up", "side"):
        path = out / f"{key}.png"
        Image.fromarray(obs["pixels"][key]).save(path)
        print(f"Saved {key} camera: {path}")
finally:
    env.close()
