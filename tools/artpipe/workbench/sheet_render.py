"""Render a GLB with the recorded Cycles cameras and lights of a reference sheet."""
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image

from step_cache import digest
from workbench import closed, round_cache
from workbench.check_surface import scaled_camera


def recipe_for(doc, entry=None):
    light = entry.get("lighting", doc.get("lighting")) if entry is not None else doc.get("lighting")
    if light is None:
        raise ValueError("the sheet does not record its lighting")
    if (light["camera_axes"] != ["right", "up", "toward_camera"] or
            light["render"]["integrator"] != "Blender Cycles" or
            light["tone_curve"] != "Blender Standard" or light["display"] != "sRGB" or
            light["environment"]["type"] != "constant"):
        raise ValueError("the recorded renderer, camera axes, environment or display is unsupported")
    sun, world, render = light["sun"], light["environment"], light["render"]
    for key in ("exposure_stops", "gamma"):
        if not np.isfinite(float(light[key])):
            raise ValueError(f"the lighting recipe has an invalid {key}")
    if light["gamma"] <= 0 or not isinstance(light["transparent_background"], bool) or not light["look"]:
        raise ValueError("the lighting recipe needs gamma, look and background settings")
    rgb = np.asarray(world["linear_rgb"], float)
    levels = np.asarray([sun["strength_watts_per_square_metre"], sun["angular_diameter_radians"],
                         world["strength"]], float)
    if rgb.shape != (3,) or not np.isfinite(np.r_[rgb, levels]).all() or (np.r_[rgb, levels] < 0).any():
        raise ValueError("the lighting recipe has invalid light levels")
    if not isinstance(render["denoise"], bool) or int(render["samples"]) < 1:
        raise ValueError("the lighting recipe needs positive samples and a denoising setting")
    for key in ("seed", "max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces"):
        if not isinstance(render[key], int) or render[key] < 0:
            raise ValueError(f"the lighting recipe has an invalid {key}")
    return light


def sun_for(recipe, role):
    variant = recipe["image_mapping"].get(role)
    if variant == "standard":
        direction = recipe["sun"]["direction_camera"]
    elif variant == "low_side_override":
        direction = recipe["low_side_override"]["sun_direction_camera"]
    else:
        raise ValueError(f"the sheet does not record a light for {role}")
    out = np.asarray(direction, float)
    if out.shape != (3,) or not np.isfinite(out).all() or not np.isclose(np.linalg.norm(out), 1., atol=1e-5):
        raise ValueError(f"the recorded sun direction for {role} must be a unit vector")
    return out.tolist()


def camera_for(cam, points, name, sun_direction):
    """Translate Sight's millimetre camera into Blender Z-up metres."""
    width, height = cam.size
    basis = np.stack((cam.right, cam.up, cam.back))
    relative = (points - cam.at) @ cam.back
    reach = max(10., np.ptp(relative))
    settings = {}
    if cam.distance:
        distance = cam.distance
        if distance <= relative.max():
            raise ValueError("some model triangles lie behind the registered perspective eye")
        eye = cam.at + cam.back * distance
        settings.update(camera_type="PERSP", focal_px=cam.scale * distance,
                        shift=[(.5 * width - cam.pixel[0]) / width, (cam.pixel[1] - .5 * height) / width])
    else:
        distance = max(4 * reach, relative.max() + reach)
        eye = (cam.at + cam.back * distance + cam.right * ((.5 * width - cam.pixel[0]) / cam.scale)
               + cam.up * ((cam.pixel[1] - .5 * height) / cam.scale))
        settings.update(camera_type="ORTHO", ortho_scale=width / (1000 * cam.scale))
    return {"name": name, "basis": basis.tolist(), "eye": (eye / 1000).tolist(), "size": cam.size,
            "clip_start": (distance - relative.max()) / 2000,
            "clip_end": (distance - relative.min() + reach) / 1000, "sun_direction_camera": sun_direction, **settings}


def shoot(path, recipe, jobs, work, *, samples=None, threads=4, seconds=300, diffuse_probe=None):
    """Render the requested camera jobs, sharing only identical views."""
    work = Path(work)
    snapshot = work / "model.glb"
    if Path(path).resolve() != snapshot.resolve():
        shutil.copyfile(path, snapshot)
    if samples:
        recipe = {**recipe, "render": {**recipe["render"], "samples": samples}}
    job = {"model": "/work/model.glb", "lighting": recipe}
    if diffuse_probe is not None:
        if not 0 < diffuse_probe <= 1:
            raise ValueError("diffuse probe must have positive linear reflectance at most one")
        job["diffuse_probe"] = diffuse_probe
    return draw_registered(job, jobs, work, seconds, threads)


def draw_registered(job, jobs, work, seconds, threads):
    names = [str(row["name"]) for row in jobs]
    if any(not name or Path(name).name != name or name in (".", "..") for name in names):
        raise ValueError("render camera names must be plain filenames")
    # Invalidate every requested name, including aliases and ungrouped views.
    for name in set(names):
        (work / f"{name}.png").unlink(missing_ok=True)
    if len(set(names)) != len(names):
        return draw(job, jobs, work, seconds, threads)
    cache, source = round_cache.content_key("renders", {"model": work / "model.glb"}, ("render.py", "job_paths.py"), job, threads)
    with round_cache.locked(cache, source) as cache:
        return render_views(job, jobs, work, seconds, threads, cache, source)


def render_views(job, jobs, work, seconds, threads, cache, source):
    groups = {}
    for row in jobs:
        signature = view_signature(row)
        groups.setdefault(signature, []).append(row)
    pending, cached = [], set()
    for signature, rows in groups.items():
        output = work / (rows[0]["name"] + ".png")
        if cache is not None and round_cache.restore(cache, digest((source, signature)), {"view.png": output}):
            cached.add(signature)
        else:
            pending.append(rows[0])
    result = draw(job, pending, work, seconds, threads) if pending else {"ok": True, "seconds": 0., "peak_mib": 0}
    for signature, rows in groups.items():
        output = work / (rows[0]["name"] + ".png")
        if not output.is_file():
            continue
        if cache is not None and signature not in cached:
            try:
                with Image.open(output) as image:
                    image.verify()
            except OSError:
                continue
            round_cache.publish(cache, digest((source, signature)), {"view.png": output})
        for row in rows[1:]:
            shutil.copyfile(output, work / (row["name"] + ".png"))
    return result


def view_signature(row):
    settings = {name: value for name, value in row.items() if name != "name"}
    # These fields go directly into Blender's float32 vectors or camera
    # properties. Surface and photograph may compute them at different
    # precision but pass exactly the same values to the renderer.
    for name in ("eye", "basis", "sun_direction_camera", "ortho_scale", "clip_end"):
        if name in settings:
            settings[name] = np.asarray(settings[name], dtype=np.float32).tolist()
    return digest(settings)


def draw(job, views, work, seconds, threads):
    (work / "render.json").write_text(json.dumps(job | {"views": views}))
    return closed.run("blender", closed.INSIDE / "render.py", work, seconds=seconds, memory=6144, threads=threads)


def matched_renders(path, surface, doc, folder, entries, size, threads, *, diffuse_probe=None):
    """Return finished RGBA pixels keyed by entry and honest reasons for unsupported views."""
    groups, missing = {}, {}
    points = surface.position.reshape(-1, 3)
    for i, entry in enumerate(entries):
        try:
            recipe = recipe_for(doc, entry)
            with Image.open(Path(folder) / entry["image"]) as image:
                cam = scaled_camera(entry, image.size, size)
            direction = sun_for(recipe, entry.get("lighting_role", "views"))
            camera = camera_for(cam, points, f"view_{i}", direction)
            _, jobs = groups.setdefault(digest(recipe), (recipe, {}))
            jobs[i] = camera
        except (KeyError, TypeError, ValueError, OSError) as error:
            missing[i] = str(error)
    if not groups:
        return {}, missing
    with tempfile.TemporaryDirectory(prefix=".finish-check-", dir=Path(path).resolve().parent) as temp:
        work = Path(temp)
        snapshot = work / "model.glb"
        shutil.copyfile(path, snapshot)
        job_base = {"model": "/work/model.glb"}
        if diffuse_probe is not None:
            if not 0 < diffuse_probe <= 1:
                raise ValueError("diffuse probe must have positive linear reflectance at most one")
            job_base["diffuse_probe"] = diffuse_probe
        renders, pending = {}, list(reversed(groups.values()))
        while pending:
            recipe, batch = pending.pop()
            job = {**job_base, "lighting": recipe}
            try:
                result = draw_registered(job, list(batch.values()), work, 300, threads)
            except (ValueError, OSError) as error:
                result = {"ok": False, "error": {"what": str(error)}}
            done = {}
            for index, row in batch.items():
                output = work / (row["name"] + ".png")
                try:
                    with Image.open(output) as source:
                        done[index] = np.asarray(source.convert("RGBA"))
                except OSError:
                    output.unlink(missing_ok=True)
            renders.update(done)
            remaining = {index: row for index, row in batch.items() if index not in done}
            if not remaining:
                continue
            stopped = result.get("stopped") or ""
            if stopped.startswith("time"):
                if done:
                    pending.append((recipe, remaining))
                    continue
                if len(remaining) > 1:
                    views = list(remaining.items())
                    half = len(views) // 2
                    pending.extend(((recipe, dict(views[half:])), (recipe, dict(views[:half]))))
                    continue
            why = result.get("error", {}).get("what") or stopped or "the matched renderer did not write this view"
            missing.update(dict.fromkeys(remaining, why))
    return renders, missing
