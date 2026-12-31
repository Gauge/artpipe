"""Compare final raster ownership with the accepted turns, including refined skin."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def counts(folder, stem):
    source = folder/"owners"/stem
    names = json.loads(source.with_suffix(".json").read_text())
    with Image.open(source.with_suffix(".png")) as image:
        owners = np.asarray(image)
    with Image.open(folder/f"{stem}.png") as image:
        rgb = np.asarray(image.convert("RGB"))
    pieces = Counter()
    for name, count in zip(names, np.bincount(owners.ravel(), minlength=len(names))):
        if name != "background":
            pieces[name.split(" ")[0].split(".")[0]] += int(count)
    # The unpainted donor has neutral or slightly cool grey albedo. Exclude
    # the warm painted skin, highlights and white sclera at the hairline.
    grey = (np.ptp(rgb, axis=2) <= 6) & (rgb[:,:,2] >= rgb[:,:,0]) & (rgb[:,:,0] >= 48)
    grey &= (rgb[:,:,0] < 195) & np.isin(owners, [i for i,n in enumerate(names) if n=="skin"])
    y,x = np.where(grey)
    bounds = [int(x.min()),int(y.min()),int(x.max()),int(y.max())] if x.size else None
    return dict(grey=int(x.size), bounds=bounds, pixels=dict(pieces))


def drawn_pixels(layers, angle, piece, size):
    if layers is None:
        return None
    path = Path(layers)/"_work/00-dressed/labels"/angle/(piece+".png")
    if not path.is_file():
        return None
    with Image.open(path) as image:
        if image.size != size:
            return None
        return int(np.count_nonzero(np.asarray(image.convert("L"))>127))


def compare(proof, accepted=None, layers=None):
    proof = Path(proof)
    rows, faults, losses = {}, [], []
    for path in sorted((proof/"owners").glob("*.png")):
        key = path.stem
        row = rows[key] = counts(proof, key)
        if not key.startswith(("turn_", "pose_rest_", "pose_standing_")):
            continue
        if row["grey"]:
            faults.append(dict(piece="skin", view=key, grey=row["grey"], limit=0))
        if accepted is None or not key.startswith("turn_"):
            continue
        prior = counts(Path(accepted), key)
        row["grey_change"] = row["grey"]-prior["grey"]
        with Image.open(proof/f"{key}.png") as image:
            size = image.size
        for piece, old in prior["pixels"].items():
            current = row["pixels"].get(piece,0)
            if old>=100 and 100*current < 97*old:
                target = drawn_pixels(layers,key[-3:],piece,size)
                if target is None or abs(current-target)<=abs(old-target):
                    continue
                losses.append(dict(piece=piece, view=key, previous=old, pixels=current, drawing=target,
                                   loss_percent=round(100*(old-current)/old,2)))
    return dict(faults=faults+losses, views=rows, measured=bool(rows))


def hem_width(mask):
    """Widest occupied row of the final tenth of the hanging panel."""
    y = np.flatnonzero(mask.any(axis=1))
    if not len(y):
        return None
    rows = mask[max(0,y[-1]-round(.1*np.ptp(y))):y[-1]+1]
    occupied = rows[rows.any(axis=1)]
    return int((rows.shape[1]-occupied.argmax(axis=1)-occupied[:,::-1].argmax(axis=1)).max())


def check_hem(proof, layers, rows):
    """Use the standing front for each long garment with an authored hem."""
    source = proof/"owners/turn_000.png"
    if not source.exists():
        return {}
    labels = json.loads(source.with_suffix(".json").read_text())
    with Image.open(source) as image:
        owners = np.asarray(image)
    result = {}
    for name,row in rows.items():
        if "hem" not in row.get("trim",{}).values():
            continue
        path = layers/name/"object_000.png"
        if not path.is_file() or name not in labels:
            result[name] = {"status":"not measured"}
            continue
        with Image.open(path) as image:
            mask = np.asarray(image.convert("RGBA"))[:,:,3]>127
        expected = hem_width(mask)
        observed = hem_width(owners==labels.index(name))
        if not expected or not observed or owners.shape!=mask.shape:
            result[name] = {"status":"not measured"}
            continue
        difference = abs(observed/expected-1)
        result[name] = dict(draw_px=expected,visible_px=observed,limit_percent=5,
                            difference_percent=round(100*difference,2),status="retry" if difference>.05 else "pass")
    return result
