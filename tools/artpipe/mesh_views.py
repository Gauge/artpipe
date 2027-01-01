"""Front, left, back and right pictures on a common upright turntable."""
from pathlib import Path

NAMES = ("front", "left", "back", "right")
SINGLE_VIEW_WARNING = (
    "Only a front picture was given, so the back is a guess (colours and clothing on unseen sides may be wrong). "
    "Check all sides in preview.png or supply front with back/left/right views for Pixal3D."
)


def pictures(job):
    return {name: job[name] for name in NAMES if name in job}


def single_view_warning(step):
    """Warn when a mesh step has only one front/input picture and no side or back views."""
    if step.get("kind") != "mesh":
        return None
    if any(step.get(name) for name in ("left", "back", "right")):
        return None
    if step.get("loading") == "lean":
        return "Only a front picture was given, so unseen surfaces are guessed. Inspect the GLB from all sides."
    return SINGLE_VIEW_WARNING


def prepare(paths, dest=None):
    """Check the original scale and ground before applying one transform to all views."""
    from PIL import Image, ImageOps
    rows = {}
    for name, path in paths.items():
        with Image.open(path) as image:
            im = ImageOps.exif_transpose(image).convert("RGBA")
        alpha = im.getchannel("A")
        if alpha.getextrema()[0] >= 128:
            if any(max(im.getpixel(xy)[:3]) > 8 for xy in
                   [(0, 0), (im.width-1, 0), (0, im.height-1), (im.width-1, im.height-1)]):
                raise ValueError(f"mesh {name} needs transparency or a black background. Use cutout first.")
            alpha = im.convert("L").point(lambda x: 255 if x > 8 else 0)
            im.putalpha(alpha)
        box = alpha.point(lambda x: 255 if x > 127 else 0).getbbox()
        if not box:
            raise ValueError(f"mesh {name} has no visible subject")
        rows[name] = im, box
    if not rows:
        return
    first, (_, top, _, bottom) = next(iter(rows.values()))
    height = bottom - top
    for name, (im, box) in rows.items():
        if im.size != first.size:
            raise ValueError(f"mesh {name} needs the same canvas size as the other views")
        if abs(box[3] - box[1] - height) > height * .08:
            raise ValueError(f"mesh {name} has a different subject height. Match the scale across views.")
        if abs(box[3] - bottom) > height * .04:
            raise ValueError(f"mesh {name} has a different ground line. Align the feet across views.")
    if dest is None:
        return
    # Keep the camera axis. A separate crop per silhouette moves off-centre arms and bags.
    top = min(box[1] for _, box in rows.values())
    bottom = max(box[3] for _, box in rows.values())
    margin = min(min(box[0], first.width - box[2]) for _, box in rows.values())
    side = max(1, round(1.1 * max(first.width - 2 * margin, bottom - top)))
    result = {}
    for name, (im, _) in rows.items():
        square = Image.new("RGBA", (side, side))
        square.alpha_composite(im, (round((side-im.width)/2), round((side-top-bottom)/2)))
        square = square.resize((1024, 1024), Image.Resampling.LANCZOS)
        flat = Image.new("RGB", square.size)
        flat.paste(square, mask=square.getchannel("A"))
        flat.putalpha(square.getchannel("A"))
        path = Path(dest) / f"subject-{name}.png"
        flat.save(path)
        result[name] = str(path)
    return result


def scores(job, pos, faces, front):
    """Project onto each camera's horizontal axis. glTF is Y up, with front at +Z."""
    import numpy as np
    from PIL import Image
    import mesh_plate
    result = {"front": front}
    for name, column, sign in (("left", 2, -1), ("back", 0, -1), ("right", 2, 1)):
        if name in job:
            with Image.open(job[name]) as view:
                mask = np.asarray(view.getchannel("A")) > 127
            xy = np.column_stack((sign * pos[:, column], pos[:, 1]))
            result[name] = mesh_plate.front_outline(xy, faces, mask)["front_iou"]
    return result
