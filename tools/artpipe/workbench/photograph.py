"""The twelve views of a model from one command, all at one scale, with cameras and light written down beside them.

    python photograph.py MODEL.glb FOLDER [--size 1024] [--samples 48] [--extra YAW,PITCH ...]
    python photograph.py MODEL.glb FOLDER --views VIEWS.json        instead from given cameras, with optional reference photos

Choose a new FOLDER. Eight round, top, bottom and two raised by 40 degrees. FOLDER/views.json is a registered sheet for the checks. `contact.png`
shows all views together. With --views, `compare.png` puts each given picture beside the model.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image

from capabilities.retexture.raster import Camera
from depth_map import eight_bit
from paths import distinct_entry_names, publish_new
from step_cache import digest
from workbench import closed, sheet_render
from workbench.posed import Model
from workbench.sight import Sight, from_glb, named_views, to_glb

ROUND = [(f"{yaw:03}", yaw, 0) for yaw in range(0, 360, 45)] + [("top", 0, 90), ("bottom", 0, -90)]
RAISED = [("raised_045", 45, 40), ("raised_225", 225, 40)]
LIGHT = {"camera_axes": ["right", "up", "toward_camera"],
         "sun": {"direction_camera": [.5, .49673, .7094], "strength_watts_per_square_metre": 2.2, "angular_diameter_radians": .2},
         "environment": {"type": "constant", "linear_rgb": [.8, .85, .9], "strength": .75},
         "exposure_stops": 0, "tone_curve": "Blender Standard", "look": "None", "gamma": 1, "display": "sRGB", "transparent_background": True,
         "image_mapping": {"views": "standard"},
         "render": {"integrator": "Blender Cycles", "samples": 48, "seed": 17, "denoise": True, "max_bounces": 12,
                    "diffuse_bounces": 4, "glossy_bounces": 4, "transmission_bounces": 12}}
PAPER = 232


def plan(points, directions, size, margin=.05):
    """One scale for all: the object keeps its size from picture to picture, and its middle is in the middle."""
    low, high = points.min(0), points.max(0)
    middle, views = (low + high) / 2, []
    for name, yaw, pitch in directions:
        cam = Camera(yaw, pitch, points, size)
        views.append({"name": name, "image": f"{name}.png", "yaw": yaw, "pitch": pitch, "size": size, "centre": [float(middle @ cam.right), float(middle @ cam.up)],
                      "reach": float(max(np.abs((points - middle) @ cam.right).max(), np.abs((points - middle) @ cam.up).max()))})
    scale = size * (1 - 2 * margin) / 2 / max(v.pop("reach") for v in views)
    return {"schema": "artpipe.views/1", "unit": "metres, Y up, the front looks towards +Z", "height": float(high[1] - low[1]), "low": low.tolist(), "high": high.tolist(),
            "views": [{**v, "scale": scale} for v in views]}


def camera_axes(view):
    camera = Sight.read(view)
    if camera.distance or "at" in view or view.get("fov"):
        raise ValueError("Capture centres require an orthographic view with a centre")
    return to_glb([camera.right, camera.up]) * 1000


def capture_in_frame(capture, template, ratio, shift):
    """Preserve the capture projection in an object frame scaled by ratio and shifted in metres."""
    axes = camera_axes(template)
    captured_axes = camera_axes(capture)
    if not np.allclose(axes, captured_axes, rtol=0, atol=1e-8) or Sight.read(template).size != Sight.read(capture).size:
        raise ValueError(f"{template['name']} does not match its capture direction and size")
    centre = ratio * np.asarray(capture["centre"]) + axes @ shift
    return {**template, "centre": centre.tolist(), "scale": capture["scale"] / ratio}


def register_captures(captures, existing, extra=()):
    """Publish original and additional captures in one frame inferred from the existing views."""
    by_name = {view["name"]: view for view in captures}
    if not existing:
        return [*captures, *extra], 0.
    ratios = np.array([by_name[view["name"]]["scale"] / view["scale"] for view in existing])
    ratio = ratios[0]
    if ratio <= 0 or not np.allclose(ratios, ratio, rtol=1e-8, atol=0):
        raise ValueError("Capture cameras must use one common scale conversion")
    axes = np.concatenate([camera_axes(view) for view in existing])
    offsets = np.concatenate([
        np.asarray(view["centre"]) - capture_in_frame(by_name[view["name"]], view, ratio, np.zeros(3))["centre"]
        for view in existing
    ])
    # Fit the shared origin once. Reporting the residual exposes independently rounded centres.
    shift = np.linalg.lstsq(axes, offsets, rcond=None)[0]
    error = (axes @ shift - offsets).reshape(-1, 2)
    residual = float(np.max(np.abs(error) * np.array([view["scale"] for view in existing])[:, None]))
    views = [capture_in_frame(by_name[view["name"]], view, ratio, shift) for view in existing]
    views.extend(capture_in_frame(view, view, ratio, shift) for view in extra)
    return views, residual


def take(model, folder, directions=ROUND, size=1024, samples=None, threads=4, cameras=None, light=None):
    """Pictures of `directions`, or of the `cameras` of a views file with their own `lighting` if they record one."""
    model, folder = Path(model).resolve(), Path(folder)
    if folder.exists() or folder.is_symlink():
        raise ValueError(f"{folder} already exists. Choose a new output folder.")
    points = np.concatenate([v for v, _ in Model(model).parts.values()])
    views = dict(cameras or plan(points, directions, size))
    views["views"] = list(named_views(views["views"]).values())
    distinct_entry_names((v["name"] for v in views["views"]), "camera")
    distinct_entry_names(["views.json", "contact.png", "compare.png", *(v["image"] for v in views["views"])], "picture")
    views["lighting"] = views.get("lighting") or light or LIGHT
    groups = {}
    millimetres = from_glb(points)
    for view in views["views"]:
        recipe = sheet_render.recipe_for(views, view)
        if samples:
            recipe = {**recipe, "render": {**recipe["render"], "samples": samples}}
            if "lighting" in view:
                view["lighting"] = recipe
        direction = sheet_render.sun_for(recipe, view.get("lighting_role", "views"))
        _, jobs = groups.setdefault(digest(recipe), (recipe, []))
        jobs.append(sheet_render.camera_for(Sight.read(view), millimetres, view["name"], direction))
    if samples:
        light = views["lighting"]
        views["lighting"] = {**light, "render": {**light["render"], "samples": samples}}
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".photograph-", dir=folder.parent) as temp:
        work = Path(temp)
        seconds, peak = _render(model, groups, work, threads)
        sheet = work / "sheet"
        sheet.mkdir()
        for v in views["views"]:
            (work / f"{v['name']}.png").rename(sheet / v["image"])
        (sheet / "views.json").write_text(json.dumps(views, indent=1))
        publish_new(sheet, folder)
    protection = {"protection": closed.WINDOWS_PROTECTION} if sys.platform == "win32" else {}
    return {"folder": str(folder), "views": len(views["views"]), "seconds": seconds, "peak_mib": peak, **protection}


def _render(model, groups, work, threads):
    seconds, peak = 0., 0
    empty = []
    for recipe, jobs in groups.values():
        done = sheet_render.shoot(model, recipe, jobs, work, threads=threads, seconds=1800)
        if not done["ok"]:
            raise ValueError(f"The pictures failed: {done['error']['what']}")
        seconds += done["seconds"]
        peak = max(peak, done["peak_mib"])
        for job in jobs:
            with Image.open(work / f"{job['name']}.png") as image:
                if image.mode == "RGBA" and not image.getchannel("A").getbbox():
                    empty.append(job["name"])
    if empty:
        raise ValueError(f"nothing of the model is in the pictures {', '.join(empty)}: check the camera, the unit and the zero point")
    return seconds, peak


def on_paper(path, size=None):
    with Image.open(path) as image:
        image = eight_bit(image).convert("RGBA")
    paper = Image.new("RGBA", image.size, (PAPER,) * 3 + (255,))
    paper.alpha_composite(image)
    return paper.convert("RGB").resize(size, Image.Resampling.LANCZOS) if size else paper.convert("RGB")


def contact(folder, views, px=360, across=4):
    """All views on one page, in the order of the sheet."""
    page = Image.new("RGB", (px * min(across, len(views)), px * -(-len(views) // across)), (PAPER,) * 3)
    for i, v in enumerate(views):
        page.paste(on_paper(Path(folder) / v["image"], (px, px)), (px * (i % across), px * (i // across)))
    with (Path(folder) / "contact.png").open("xb") as file:
        page.save(file, format="PNG")


def beside(pictures, folder):
    """Each given picture beside the model from the same camera, in colour and below in grey."""
    rows = []
    for given, taken in pictures:
        a, b = on_paper(given), on_paper(taken)
        with Image.open(taken) as image:
            box = image.getchannel("A").getbbox() or (0, 0, *a.size)
        pad = round(.03 * max(a.size))
        box = (max(0, box[0] - pad), max(0, box[1] - pad), min(a.width, box[2] + pad), min(a.height, box[3] + pad))
        for make in (lambda i: i, lambda i: i.convert("L").convert("RGB")):
            rows.append((make(a).crop(box), make(b).crop(box)))
    page = Image.new("RGB", (max(2 * a.width + 12 for a, _ in rows), sum(a.height + 12 for a, _ in rows)), (255,) * 3)
    y = 0
    for a, b in rows:
        page.paste(a, (0, y))
        page.paste(b, (a.width + 12, y))
        y += a.height + 12
    with (Path(folder) / "compare.png").open("xb") as file:
        page.save(file, format="PNG")


def given_cameras(path):
    """Read cameras with sizes or with images that provide their sizes."""
    path = Path(path)
    return reference_views(json.loads(path.read_text()), path.parent)


def reference_views(doc, folder):
    rows, pictures = [], []
    for v in doc["views"]:
        picture = None
        if "image" in v:
            picture = folder / v["image"]
            with Image.open(picture) as image:
                Sight.read(v, image.size)
            name = v.get("name", picture.stem)
        else:
            if "size" not in v:
                raise ValueError("a camera without a reference image needs size")
            Sight.read(v)
            name = v["name"]
        rows.append({**v, "name": name, "image": f"{name}_model.png"})
        pictures.append(picture)
    return {**{k: v for k, v in doc.items() if k != "details"}, "views": rows}, pictures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("folder")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--extra", nargs="*", default=[])
    parser.add_argument("--views")
    parser.add_argument("--light", help="a views file whose recorded light is used, such as the one frompicture.py writes")
    argv = [" " + a if a[:1] == "-" and a[1:2].isdigit() else a for a in (sys.argv[1:] if argv is None else argv)]
    args = parser.parse_args(argv)
    try:
        if args.views:
            cameras, pictures = given_cameras(args.views)
            out = take(args.model, args.folder, samples=args.samples, threads=args.threads, cameras=cameras)
            pairs = [(p, Path(args.folder) / v["image"]) for p, v in zip(pictures, cameras["views"], strict=True)
                     if p is not None]
            if pairs:
                beside(pairs, args.folder)
                out["look_at"] = str(Path(args.folder) / "compare.png")
            if len(pairs) != len(pictures):
                contact(Path(args.folder), cameras["views"])
                if not pairs:
                    out["look_at"] = str(Path(args.folder) / "contact.png")
        else:
            extra = [(f"y{y:g}_p{p:g}", y, p) for y, p in (map(float, e.split(",")) for e in args.extra)]
            out = take(args.model, args.folder, ROUND + RAISED + extra, args.size, args.samples, args.threads,
                       light=json.loads(Path(args.light).read_text())["lighting"] if args.light else None)
            contact(args.folder, json.loads((Path(args.folder) / "views.json").read_text())["views"])
            out["look_at"] = str(Path(args.folder) / "contact.png")
        print(json.dumps({"ok": True, **out}))
        return 0
    except (OSError, ValueError, KeyError) as error:
        result = {"ok": False, "error": f"{error} is missing" if isinstance(error, KeyError) else str(error)}
        if sys.platform == "win32":
            result["protection"] = closed.WINDOWS_PROTECTION
        print(json.dumps(result))
        return 1


if __name__ == "__main__":
    sys.exit(main())
