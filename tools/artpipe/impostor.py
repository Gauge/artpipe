"""Octahedral and cylindrical view grids. Keep planning independent of Blender and NumPy."""
import json
import math


MODES = ("hemi", "full", "cylindrical")
PASSES = ("albedo", "normal", "depth", "orm", "emissive")
DEFAULTS = {"mode": "hemi", "grid": 8, "size": 128, "padding": 2,
            "passes": list(PASSES[:3]), "samples": 4}
RANGES = {"grid": (3, 32), "size": (8, 2048), "padding": (0, 32), "samples": (1, 256)}


def validate(job):
    opts = {**DEFAULTS, **job}
    if opts["mode"] not in MODES:
        raise ValueError(f"choose mode from {list(MODES)}")
    for key, (low, high) in RANGES.items():
        if type(opts[key]) is not int or not low <= opts[key] <= high:
            raise ValueError(f"{key} must be an integer in {low}..{high}")
    if opts["size"] - 2 * opts["padding"] < 4:
        raise ValueError("padding must leave at least four pixels inside each tile")
    if opts["grid"] * opts["size"] > 8192:
        raise ValueError("grid times size exceeds 8192 pixels")
    passes = opts["passes"]
    if (not isinstance(passes, list) or not passes or any(p not in PASSES for p in passes)
            or len(passes) != len(set(passes))):
        raise ValueError(f"passes must be a nonempty list of distinct names from {list(PASSES)}")


def companions(job):
    return {p + ".png": "image" for p in job.get("passes", DEFAULTS["passes"])}


def _fold(x, z):
    return ((1 - abs(z)) * (-1 if x < 0 else 1),
            (1 - abs(x)) * (-1 if z < 0 else 1))


def direction(mode, grid, col, row):
    """Cell to unit vector from sphere center to eye in glTF axes (+Y up)."""
    if mode == "cylindrical":
        angle = math.tau * col / grid
        return [math.sin(angle), 0., math.cos(angle)]
    u, v = (2 * k / (grid - 1) - 1 for k in (col, row))
    # Rotate the upper diamond onto the whole square for the hemisphere.
    x, z = ((u + v) / 2, (v - u) / 2) if mode == "hemi" else (u, v)
    y = 1 - abs(x) - abs(z)
    if y < 0 and mode == "full":
        x, z = _fold(x, z)
    elif mode == "hemi":
        y = max(0, y)
    length = math.hypot(x, y, z)
    return [x / length, y / length, z / length]


def coordinates(mode, grid, view):
    """Reference shader lookup, fractional cell coordinates measured from top left."""
    x, y, z = view
    if mode == "cylindrical":
        return (math.atan2(x, z) / math.tau % 1) * grid, 0.
    if mode == "hemi":
        y = max(0, y)
    norm = abs(x) + abs(y) + abs(z)
    if not norm:
        return 0., grid - 1.
    x, z = x / norm, z / norm
    if y < 0:
        x, z = _fold(x, z)
    if mode == "hemi":
        x, z = x - z, x + z
    return (x + 1) * (grid - 1) / 2, (z + 1) * (grid - 1) / 2


def bake(job, dest, source):
    import numpy as np
    from PIL import Image
    import capacity
    from spatial import run_blender, write_json

    validate(job)
    opts = {**DEFAULTS, "seed": 42, **job}
    grid, mode, size = opts["grid"], opts["mode"], opts["size"]
    rows = 1 if mode == "cylindrical" else grid
    frames = [{"cell": [i, j], "direction": direction(mode, grid, i, j)}
              for j in range(rows) for i in range(grid)]
    write_json(dest / "bake.json", {**opts, "input": str(source), "threads": capacity.threads(12),
                                    "frames": frames, "rows": rows})
    # As in spatial.bake this is CPU-only, independent of the shared GPU queue.
    run_blender(dest, "impostor_scene.py")
    meta = json.loads((dest / "impostor.json").read_text())
    for name in opts["passes"]:
        path = dest / (name + ".npy")
        pixels = np.load(path, allow_pickle=False)
        if pixels.shape != (rows * size, grid * size, 4) or pixels.dtype != np.uint8:
            raise ValueError(f"Unexpected {name} atlas dimensions or format")
        if not pixels[:, :, 3].any():
            raise ValueError("Fully transparent impostor. Check GLB visibility and materials")
        Image.fromarray(pixels).save(path.with_suffix(".png"))
        del pixels
        path.unlink()
    result = dest / "impostor.json"
    write_json(result, {
        **meta, "mode": mode, "grid": grid, "columns": grid, "rows": rows,
        "size": size, "padding": opts["padding"], "atlas_size": [grid * size, rows * size],
        "axes": "glTF +Y up, direction from center to camera", "origin": "top-left",
        "passes": {p: p + ".png" for p in opts["passes"]},
        "format": "RGBA8 straight alpha, sRGB albedo/emissive, linear data",
        "normal": "view right/up/toward camera, XYZ = 2 * RGB - 1",
        "depth": "linear R, near 0 to far 1 across bounding sphere diameter",
        "orm": "occlusion, roughness, metallic", "frames": frames,
    })
    return result
