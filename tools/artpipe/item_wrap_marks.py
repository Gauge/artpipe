"""Registered evidence for fitting cloth. Work in the camera of the peel."""
import json
import re

import cv2 as cv
import numpy as np

import item_profile
from mask_distance import precise_distance

SKIN_LABELS = ("face","neck","skin","arm","forearm","hand","hand_left","hand_right","feet")


def exclude_dressed_skin(visible, skin):
    """Keep exposed skin out of a registered clothing ownership mask."""
    clean = visible & ~skin
    # Removing a hand can leave islands of mislabelled pixels at fingers.
    count,groups,stats,_ = cv.connectedComponentsWithStats(clean.astype(np.uint8))
    if count>2:
        largest = int(stats[1:,cv.CC_STAT_AREA].max())
        scraps = (stats[:,cv.CC_STAT_AREA]<max(12,.003*largest))&(np.arange(count)>0)
        clean &= ~scraps[groups]
    return clean


def dressed_skin(folder,angle,shape):
    """Read independent bare-skin labels from the dressed figure camera."""
    dressed = folder.parent/"_work/00-dressed/labels"/angle
    anatomy = np.zeros(shape,bool)
    for name in SKIN_LABELS:
        part = binary(dressed/f"{name}.png")
        if part is not None and part.shape==shape:
            anatomy |= part
    return anatomy


def binary(path):
    if not path.is_file():
        return None
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return (image if image.ndim == 2 else image[..., -1]) > 127


def inputs(folder, row, angle):
    base = folder.parent/row["_before"]/"labels"/angle
    dressed = folder.parent/"_work/00-dressed/labels"/angle
    sources = list(base.glob("*.png"))+list((folder/"labels"/angle).glob("*.png"))
    sources.extend(path for name in SKIN_LABELS if (path:=dressed/f"{name}.png").is_file())
    return sorted(set(sources))


def evidence(folder, row, angle, alpha):
    """Use the stage immediately before removal. The peel can erase several
    part labels together, while the difference mask includes painted shadows.
    """
    before = folder.parent/row["_before"]/"labels"/angle
    labels = {p.stem: binary(p) for p in before.glob("*.png")}
    if any(v.shape != alpha.shape for v in labels.values()):
        raise ValueError(f"{angle}: wrap labels do not share the drawing camera")
    seen = binary(folder/f"seen_{angle}.png")
    covered = binary(folder/f"covered_{angle}.png")
    after = {p.stem for p in (folder/"labels"/angle).glob("*.png")}
    parts = {row["id"], *row.get("take_off", {}).get("parts", {})}
    body = {"figure", "hand", "arm", "forearm", "hair", "beard", "face", "feet", "skin", "neck"}
    if after:
        parts.update(labels.keys() - after - body - set(row.get("_layers", ())))
    empty = np.zeros_like(alpha)
    visible = empty.copy()
    for name in parts:
        visible |= labels.get(name, empty)
    if not visible.any() and seen is not None and row["id"] not in labels:
        visible = seen.copy()
    # A completed shoulder shell or a band defines its own perimeter.
    shell = row.get("lies")=="hangs" or row.get("hangs") is True
    if row.get("form") == "band" or shell or (not labels and seen is None):
        return alpha, empty, labels
    if not visible.any():
        return visible, alpha, labels
    figure = labels.get("figure", alpha)
    unassigned = figure.copy()
    for name, mask in labels.items():
        if name != "figure":
            unassigned &= ~mask
    distance = precise_distance(visible)
    lower = item_profile.legs(row) or row.get("_lower_panel")
    # A previous hem can leave the label cut off while the peel exposes
    # the waistband. Only bridge regions supported by the removal and
    # bounded by the fitted cloth, never labelled feet or another piece.
    if lower and seen is not None:
        missing = seen & unassigned & alpha & (distance >= len(alpha)*.048)
        # Fill up to the actual peel boundary when the waist is clipped.
        if missing.any():
            visible |= seen & unassigned & alpha
    # Ignore disconnected background gaps beyond the local fitting region.
    unit = len(alpha)/1216
    unknown = unassigned & (distance < 58*unit)
    top = np.flatnonzero(visible.any(1))[0]
    unknown |= labels.get("hair", empty) & (np.arange(len(alpha))[:, None] >= top)
    reach = 40 if lower else 90
    for name in ("arm", "hand", "forearm"):
        unknown |= labels.get(name, empty) & (distance < reach*unit)
    if covered is not None:
        # A positive identity wins over a speculative hole. Explicit
        # cover farther away from the label still hides a sleeve.
        unknown |= covered & figure & (unassigned | labels.get("hand", empty) |
                                       labels.get("hair", empty))
    if lower:
        # Single pixels between the fabric and the background are
        # antialiasing gaps. Keep larger occlusions.
        _, ids, stats, _ = cv.connectedComponentsWithStats(unknown.astype("uint8"))
        fringe = (ids > 0) & (stats[ids, cv.CC_STAT_AREA] < 16*unit**2)
        visible |= fringe & unassigned
    if row.get("kind")=="cloth" and row.get("form","object")=="object":
        anatomy = dressed_skin(folder,angle,alpha.shape)
        if anatomy.any():
            visible = exclude_dressed_skin(visible,anatomy)
    return visible, unknown & ~visible, labels


def woven_metal(image, alpha):
    """Dense, repeated changes in both directions distinguish mesh from
    smooth dark cloth, long folds and piping of the same hue.
    """
    gray = cv.cvtColor(image[..., :3], cv.COLOR_BGR2GRAY).astype(np.float32)
    light = cv.GaussianBlur(gray, (0, 0), 2)
    residual = (gray-light)/np.maximum(light, 24)
    fine = []
    for axis in (0, 1):
        diff = np.diff(residual, axis=axis, prepend=np.take(residual, [0], axis=axis))
        turns = (diff*np.roll(diff, 1, axis=axis) < 0) & (np.abs(diff) > .055)
        fine.append(cv.blur(turns.astype(np.float32), (11, 11)))
    mesh = (np.minimum(*fine) > .12) & alpha
    return cv.morphologyEx(mesh.astype("uint8"), cv.MORPH_OPEN,
                           cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))).astype(bool)


def textiles(image, row, labels):
    words = (row.get("material") or "").lower()
    alpha = image[..., 3] > 127
    masks = {}
    remaining = alpha.copy()
    mesh = next((labels[k] for k in ("mail", "chainmail", "maille") if k in labels), None)
    if mesh is not None or re.search(r"\b(mail|chainmail|chain mail|maille)\b", words):
        masks["mail"] = woven_metal(image, alpha) if mesh is None else mesh
        remaining &= ~masks["mail"]
    if "leather" in words or "leather" in labels or "mail" in masks:
        trim = labels.get("leather", labels.get("trim"))
        if trim is None and ("mail" in masks or re.search(r"cloth|cotton|linen|wool|fabric|trim", words)):
            lab = cv.cvtColor(image[..., :3], cv.COLOR_BGR2LAB)
            warm = (lab[..., 1] > 131) & (lab[..., 2] > 133) & remaining
            trim = cv.morphologyEx(warm.astype("uint8"), cv.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        masks["leather"] = remaining.copy() if trim is None else trim & remaining
        remaining &= ~masks["leather"]
    if "clasp" in words:
        import item_materials
        clasp = item_materials.front_clasp(image)
        if clasp is not None:
            masks["metal"] = clasp & remaining
            remaining &= ~clasp
    masks["cloth"] = remaining
    return masks


def write(folder, row, destination=None):
    destination = destination or folder
    files = []
    for angle in ("000", "090", "180", "270"):
        path = folder/f"object_{angle}.png"
        if not path.exists():
            continue
        image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
        if image.dtype == np.uint16:
            image = (image//257).astype(np.uint8)
        mask, unknown, labels = evidence(folder, row, angle, image[..., 3] > 127)
        if angle in row.get("_registered_wrap",{}):
            mask,unknown = row["_registered_wrap"][angle]
        outputs = {"mask": mask, "unknown": unknown}
        if row.get("form", "object") == "object" and row["kind"] == "cloth":
            for name, area in textiles(image, row, labels).items():
                outputs["material_"+name] = area
        for stem, area in outputs.items():
            target = destination/f"{stem}_{angle}.png"
            if stem.startswith("material_") and not area.any():
                target.unlink(missing_ok=True)
                continue
            if not cv.imwrite(str(target), area.astype(np.uint8)*255):
                raise OSError(target)
            files.append(target.name)
    return files


def layer(root, key):
    metadata = {}
    for rel in ("2-layers/_work/layers.json", "2-layers/step.json", "character.json"):
        path = root/rel
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        rows = data if isinstance(data, list) else data["layers"]
        for row in rows:
            metadata.setdefault(row["id"], {}).update({k:v for k,v in row.items() if v is not None})
    if key in metadata:
        rows = list(metadata.values())
        previous = "_work/00-dressed"
        for row in rows:
            if row["id"] == key:
                spec = dict(row, _before=previous, _layers=[r["id"] for r in rows])
                return dict(spec,**item_profile.construction(root/"2-layers"/key,spec))
            if not row.get("with"):
                previous = row["id"]
    raise ValueError(f"No inventory row for {key}")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("key")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    from owned_paths import check_tree, component, unlinked
    component(args.key)
    unlinked(args.root)
    check_tree(args.root / "2-layers")
    cv.setNumThreads(1)
    spec = layer(args.root, args.key)
    if args.out:
        from owned_paths import empty_folder
        empty_folder(args.out)
    names = write(args.root/"2-layers"/args.key, spec, args.out)
    print(json.dumps(dict(ok=bool(names), files=names)))
