"""Runtime execution and structural verification for Building Block 6 (`repaint`)."""

import json

from PIL import Image, ImageOps

import repaint


def run(step, dest, resolve, render):
    with Image.open(resolve(step["input"])) as image:
        if image.getexif().get(274, 1) != 1:
            # Masks, boxes and the outline sheet count the pixels of the photo as it is shown.
            upright, given = dest / "input-upright.png", resolve
            ImageOps.exif_transpose(image).convert("RGBA").save(upright)

            def resolve(value):
                return upright if value == step["input"] else given(value)
    return repaint.run_repaint(step, dest, resolve, render)


def measure(step, path):
    del step
    paste_doc = json.loads((path.parent / "paste.json").read_text(encoding="utf-8"))
    return {
        "outside_unchanged": paste_doc["outside_changed"] == 0 and paste_doc["outside_max"] == 0,
        "alpha_preserved": paste_doc["alpha_max"] == 0,
    }
