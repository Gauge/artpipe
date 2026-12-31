"""Eight matched angles for the neutral body and each fitted dressing state."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

from capabilities.garmentextract.marks import rendered


ANGLES = tuple(range(0, 360, 45))
BACKGROUND = (231, 228, 222)
INK = (40, 40, 38)
CAMERA_FIELDS = ("axis_column", "focal_pixels", "tilt_down_degrees", "middle_row")


def _orbit(camera):
    config = dict(camera)
    size = camera.get("image_size",camera.get("picture_size"))
    if size is None or len(size) != 2:
        raise ValueError("The review camera needs its calibrated image size")
    config["image_size"] = tuple(size)
    views = {int(key):dict(value) for key,value in camera["views"].items()}
    if not all(angle in views for angle in range(0,360,90)):
        raise ValueError("The review needs calibrated front, back and both side cameras")
    for view in views.values():
        if "middle_row" not in view:
            view["middle_row"] = camera["middle_row"]
    for angle in ANGLES:
        if angle in views:
            continue
        low = angle-angle%90
        high = (low+90)%360
        delta = [(views[n]["turn"]-n+180)%360-180 for n in (low,high)]
        views[angle] = {name:(views[low][name]+views[high][name])/2 for name in CAMERA_FIELDS}
        views[angle]["turn"] = angle + sum(delta)/2
    return config,views


def _coloured(mesh):
    visual = mesh.visual
    if isinstance(visual, trimesh.visual.TextureVisuals):
        converted = visual.to_color()
        colors = converted.vertex_colors if converted.defined else visual.material.main_color
    elif visual.defined:
        return mesh
    else:
        colors = [166, 158, 146, 255]
    copy = mesh.copy()
    colors = np.broadcast_to(np.asarray(colors, dtype=np.uint8), (len(copy.vertices), 4)).copy()
    copy.visual = trimesh.visual.ColorVisuals(mesh=copy, vertex_colors=colors)
    return copy


def render_states(path, layers, base, camera, *, order=None, complete=True, angles=ANGLES, size=(164,231)):
    """Write a row per state, from base to dressed, using the same eight cameras.

    Layer keys are stable IDs. Each layer maps exported node names to already
    fitted neutral meshes. Specify order from the base outwards; with ordered
    input the mapping's iteration order is also accepted.
    """
    order = list(layers if order is None else order)
    if len(order) != len(layers) or set(order) != set(layers):
        raise ValueError("The order must name each supplied layer once")
    if any(not layers[key] for key in order):
        raise ValueError("Each fitted layer needs at least one named piece")
    config,views = _orbit(camera)
    width,height = size
    label_width = 145
    header = 53
    font = ImageFont.load_default(size=16)
    small = ImageFont.load_default(size=14)
    image = Image.new("RGB",(label_width+len(angles)*width,header+(len(order)+1)*height),BACKGROUND)
    labels = ImageDraw.Draw(image)
    labels.text((12,12),"Dressing states",font=font,fill=INK)
    for column,angle in enumerate(angles):
        labels.text((label_width+column*width+width//2,29),f"{angle}°",font=small,fill=INK,anchor="mm")
    active = [_coloured(base)]
    for row in range(len(order)+1):
        if row:
            layer = order[row-1]
            active.extend(_coloured(p) for p in layers[layer].values())
            readable = layer.replace("_"," ").replace("-"," ").capitalize()
            if row == len(order) and complete:
                label = f"Dressed\n+ {readable}"
            else:
                label = f"+ {readable}"
        else:
            label = "Base"
        y = header + row*height
        # Break long IDs at word boundaries without truncating the layer name.
        lines = []
        for paragraph in label.splitlines():
            for word in paragraph.split():
                if lines and font.getlength(lines[-1]+" "+word) <= label_width-24:
                    lines[-1] += " "+word
                else:
                    lines.append(word)
        labels.multiline_text((12,y+height//2-len(lines)*9),"\n".join(lines),font=font,fill=INK,spacing=3)
        model = trimesh.util.concatenate(active) if len(active)>1 else active[0]
        for column,angle in enumerate(angles):
            view = views[angle]
            tile = rendered(model,config | {"middle_row":view["middle_row"]},view,(width,height),smooth=True)
            image.paste(tile,(label_width+column*width,y))
    path = Path(path)
    image.save(path)
    return path
