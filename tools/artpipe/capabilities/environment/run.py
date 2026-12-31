import shutil
import subprocess

from PIL import Image
from paths import runtime_home
import spatial
from .projection import FACES


def run(step, dest, resolve, render):
    step = dict(step)
    if "input" in step:
        step["input"] = str(resolve(step["input"]))
    if "brackets" in step:
        from .brackets import stitch
        import numpy as np
        panorama, step["capture"] = stitch(step, dest, resolve)
        np.save(dest / "linear.npy", panorama)
    spatial.write_json(dest / "request.json", step)
    spatial.run_blender(dest, "capabilities/environment/scene.py")
    if "brackets" in step:
        (dest / "linear.npy").unlink()
    raw = dest / "preview.raw"
    width = step["width"]
    Image.frombytes("RGB", (width, width//2), raw.read_bytes()).save(dest / "preview.png")
    raw.unlink()
    if step["ktx2"]:
        ktx = shutil.which(str(runtime_home / "packages/ktx/bin/ktx")) or shutil.which("ktx")
        if not ktx:
            raise RuntimeError("Install KTX Tools or disable ktx2")
        faces = [dest / "cube" / (name + ".exr") for name in FACES]
        out = dest / "cube.ktx2"
        subprocess.run([ktx, "create", "--cubemap", "--format", "R32G32B32A32_SFLOAT",
                        *faces, out], check=True)
        subprocess.run([ktx, "validate", out], check=True)
    return dest / "environment.exr"
