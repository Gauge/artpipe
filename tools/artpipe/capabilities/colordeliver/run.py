import json
import shutil
import sys

import numpy as np
from PIL import Image

from paths import runtime_path
from step_cache import sha
from vid2sheet import png_sequence


def processor(step):
    sys.path.insert(0, str(runtime_path("packages/delivery")))
    try:
        import PyOpenColorIO as ocio
    finally:
        sys.path.pop(0)
    config = ocio.Config.CreateFromBuiltinConfig(step["config"])
    working = step["working"]
    if not config.getColorSpace(working) or config.getColorSpace(working).isData():
        raise ValueError("Expected a working colour space")
    if "master" in step and config.getColorSpace(working).getEncoding() != "scene-linear":
        raise ValueError("The EXR master needs a scene-linear working space")
    to_working = config.getProcessor(step["source"], working).getDefaultCPUProcessor()
    to_display = config.getProcessor(working, step["display"], step["view"],
                                     ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()

    def transform(rgb, capture=None):
        to_working.applyRGB(rgb)
        if capture is not None:
            capture(rgb)
        rgb *= 2.0 ** step["exposure"]
        to_display.applyRGB(rgb)
        if not np.isfinite(rgb).all():
            raise ValueError("Non-finite colour result")
        return rgb

    return transform, ocio.__version__


def cube(path, n, transform):
    axis = np.linspace(0, 1, n, dtype=np.float32)
    with path.open("w", encoding="ascii") as f:
        f.write(f"LUT_3D_SIZE {n}\n")
        g, r = np.meshgrid(axis, axis, indexing="ij")
        for b in axis:
            slab = np.stack((r, g, np.full_like(r, b)), axis=-1)
            np.savetxt(f, transform(slab).reshape(-1, 3), fmt="%.8g")


def frame(path, out, transform, preview, step=None):
    from . import precision

    step = step or {}
    rgb, a, dtype = precision.read(path, step.get("alpha", "straight"))

    def codes(data):
        if a is not None:
            data = np.concatenate((data, a), axis=2)
        return np.rint(data * 255)

    before = codes(rgb).clip(0, 255).astype(np.uint8) if preview else None
    master = {}
    if "master" in step:
        target = out.parent.parent / "masters" / (out.stem + ".exr")
        def capture(linear):
            master.update(precision.save(target, linear, a, step["master"]))
        rgb = transform(rgb, capture)
    else:
        rgb = transform(rgb)
    # Count only samples where clamping changes the delivered 8-bit code.
    rounded = codes(rgb)
    low, high = rounded[:, :, :3] < 0, rounded[:, :, :3] > 255
    rgba = rounded.clip(0, 255).astype(np.uint8)
    Image.fromarray(rgba).save(out)
    if preview:
        Image.fromarray(np.concatenate((before, rgba), axis=1)).save(preview)
    return dict(file=out.name, source_type=dtype, master=master, pixels=rgb.shape[0]*rgb.shape[1],
                below_zero=low.sum((0, 1)).tolist(), above_one=high.sum((0, 1)).tolist(),
                clipped_pixels=int((low | high).any(axis=2).sum()))


def run(step, dest, resolve, render):
    transform, version = processor(step)
    src = resolve(step["input"])
    files = png_sequence(src) if src.is_dir() else [src]
    frames = dest / "frames"
    frames.mkdir()
    if "master" in step:
        (dest / "masters").mkdir()
    if "print" in step and len(files) != 1:
        raise ValueError("Print needs a single artwork")
    results = [frame(path, frames / f"{i:06}.png", transform,
                     None if i else dest / "comparison.png", step) for i, path in enumerate(files)]
    if "print" in step:
        from .press import deliver
        deliver(step["print"], frames / "000000.png", dest, resolve(step["icc"]) if "icc" in step else None)
    cube(dest / "look.cube", step["cube_size"], transform)
    maps = []
    if "maps" in step:
        (dest / "maps").mkdir()
        for i, ref in enumerate(step["maps"]):
            source = resolve(ref)
            out = dest / "maps" / f"{i:04}-{source.name}"
            shutil.copyfile(source, out)
            maps.append(dict(file=out.name, sha256=sha(source)))
    report = {k: step[k] for k in ("config", "source", "working", "display", "view", "exposure", "cube_size")}
    report.update(ocio=version, source_alpha=step.get("alpha", "straight"), frames=results, maps=maps)
    (dest / "clipping.json").write_text(json.dumps(report, allow_nan=False))
    return frames


def measure(step, path):
    maps = json.loads((path.parent / "clipping.json").read_text())["maps"]
    return {"bypass": len(maps) == len(step.get("maps", [])) and
            all(sha(path.parent / "maps" / m["file"]) == m["sha256"] for m in maps)}
