"""A plain grey adult drawn from four sides, with the cameras of its sheet. The figure comes from the seed in the camera file."""

import json
import random

import numpy as np
from PIL import Image


def sheet_camera(options, r, out):
    distance, tall = r.uniform(4.5, 5.5), r.uniform(1.62, 1.85)
    view = {
        "focal_pixels": 1080 / tall * distance,
        "axis_column": 416,
        "tilt_down_degrees": 0,
        "middle_row": 608,
    }
    sheet = {
        "picture_size": [832, 1216],
        "distance_m": distance,
        "height_m": tall / 2,
        "views": {str(a): {**view, "turn": a} for a in range(0, 360, 45)},
        "figure": {"seed": r.randrange(10**6), "tall": tall},
    }
    path = out / "camera.json"
    path.write_text(json.dumps(sheet, indent=1), encoding="utf-8")
    return path


def base_view(options, r, out):
    from capabilities.basemesh.common import common
    from capabilities.basemesh.face import meshes
    from capabilities.basemesh.view import Camera, draw

    with open(options["on"], encoding="utf-8") as f:
        sheet = json.load(f)
    points, camera = person(**sheet["figure"]), Camera(sheet, options["angle"])
    width, height = camera.size
    look = (0.5, (100, 70, 40))
    # One matte grey all over, like a shop dummy. Only the eyes have a colour.
    picture, face = draw(meshes(common(), points, look), camera, (0, 0, *camera.size), width)
    solid = (face >= 0).reshape(height, 2, width, 2).mean((1, 3))
    path = out / "cut.png"
    Image.fromarray(np.dstack([picture, (solid * 255).astype(np.uint8)])).save(path)
    return path


def person(seed, tall):
    """The common skin of a made-up adult: its own proportions and its own face, both sides alike."""
    from capabilities.basemesh.common import POINTS, common
    from capabilities.charbase import body, dummy

    r, shared = random.Random(seed), common()
    names, _ = shared.sliders
    face = {
        n[:-1]: r.uniform(-0.5, 0.5)
        for n in names
        if n.endswith("+") and n[:-1] + "-" in names and n.startswith(("nose", "chin", "mouth"))
    }
    shape = {
        "gender": r.uniform(0.7, 1),
        "age": r.uniform(0.5, 0.7),
        "weight": r.uniform(0.4, 0.6),
        "muscle": r.uniform(0.4, 0.7),
    }
    figure = body.Body(shared.base, shape, face, tall)
    points = shared.even(dummy.smoother(shared.base, dummy.PLAIN)(figure.a_verts)[:POINTS])
    return points - [0, points[:, 1].min(), 0]
