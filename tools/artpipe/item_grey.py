"""A grey proof and calibrated edge overlay with no paint pass."""

from pathlib import Path
import json
import numpy as np
import trimesh as tm
from PIL import Image, ImageDraw
from item_loft import crop
from capabilities.retexture.raster import fill
from capabilities.garmentextract.projection import project
from capabilities.objectfit.wrap_module.grown_field import rotation


def proof(case, size=1500):
    dest = Path(case["dest"])
    root = Path(case["root"])
    report = json.loads((dest / "shape.json").read_text())
    camera = json.loads((root / "1-sheet/camera.json").read_text())
    scene = tm.load_scene(dest / "surface.glb", process=False)
    mesh = scene.to_geometry()
    rows = []
    for a in (0, 45, 90, 180):
        image = crop(root, a)
        if image is None or str(a) not in camera["views"]:
            continue
        view = camera["views"][str(a)]
        for sign, location in report["places"].items():
            key = f"{sign}_{a:03}"
            if key not in report["views"] and (
                sign != next(iter(report["places"])) or a != 45
            ):
                continue
            center = np.array(location["center"])
            xyz = (
                (mesh.vertices * 1000 - report["origin"]) @ location["axes"] + center
            ) * 0.001
            pix, z = project(xyz, camera, view)
            pivot = project(center[None] * 0.001, camera, view)[0][0]
            data = report["views"].get(key)
            roll = 0 if not data else np.radians(data["roll_deg"])
            pos = (
                (pix - pivot) @ rotation(roll) + pivot + (data["shift"] if data else 0)
            )
            mid = (pos.min(0) + pos.max(0)) / 2
            xy = (pos - mid) * (0.91 * size / np.ptp(pos, axis=0).max()) + size / 2
            idx, b, _, _ = fill(xy[mesh.faces], (size, size), -z[mesh.faces])
            mask = idx >= 0
            yaw, tilt = np.radians([view["turn"], view["tilt_down_degrees"]])
            c, s = np.cos(yaw), np.sin(yaw)
            frame = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array(
                [
                    [1, 0, 0],
                    [0, np.cos(tilt), np.sin(tilt)],
                    [0, -np.sin(tilt), np.cos(tilt)],
                ]
            )
            normal = mesh.vertex_normals @ location["axes"] @ frame
            normal[:, :2] = normal[:, :2] @ rotation(-roll)
            n = (normal[mesh.faces[idx[mask]]] * b[mask, :, None]).sum(1)
            n /= np.maximum(1.0e-7, np.linalg.norm(n, axis=1, keepdims=True))
            grey = np.full((size, size), 223, np.uint8)
            grey[mask] = np.clip(
                111
                + 60 * (n @ [-0.42, 0.55, 0.72])
                + 70 * np.maximum(0, n @ [-0.32, 0.31, 0.895]) ** 32,
                0,
                255,
            )
            if data:
                overlay = Image.open(dest / (key + ".png"))
                label = f"{data['p95_mm']:.2f} mm p95"
            else:
                overlay = Image.fromarray(image).crop(
                    tuple(np.r_[pos.min(0) - 20, pos.max(0) + 20])
                )
                label = "No registered mark"
            overlay = overlay.resize(
                tuple(round(x * size / max(overlay.size)) for x in overlay.size)
            )
            row = Image.new("RGB", (size * 2, size + 54), (223, 223, 223))
            row.paste(Image.fromarray(grey), (0, 54))
            row.paste(
                overlay,
                (size + (size - overlay.width) // 2, 54 + (size - overlay.height) // 2),
            )
            ImageDraw.Draw(row).text(
                (20, 6),
                f"{case['layer']}   {a:03}   side {sign}      {label}",
                font_size=32,
                fill="black",
            )
            rows.append(row)
    if not rows:
        raise ValueError("No registered views to render.")
    result = Image.new("RGB", (size * 2, len(rows) * (size + 54)))
    for j, im in enumerate(rows):
        result.paste(im, (0, j * (size + 54)))
    result.save(dest / "grey.jpg", quality=95)
    result.thumbnail((650, 2100))
    result.save(dest / "small.jpg", quality=92)
