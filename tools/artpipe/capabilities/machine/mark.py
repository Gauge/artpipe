"""Visible part ownership, unresolved areas and numbered inspection images."""

from collections import Counter, defaultdict
from colorsys import hsv_to_rgb
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def read_masks(parts, folder, subject):
    """Gate masks by source alpha and their own observed bounds. Reject unrelated matches."""
    accepted = {}
    for p in parts:
        path = Path(folder)/f"{p['id']}.png"
        if not path.is_file():
            continue
        with Image.open(path) as im:
            mask = np.asarray(im.convert("L")) > 127
        if mask.shape != subject.shape:
            raise ValueError(f"{p['id']} needs a mask with the front picture dimensions")
        l, t, r, b = p["box"]
        if not mask[t:b, l:r].any():
            continue
        dx, dy = max(3, round(.12*(r-l))), max(3, round(.12*(b-t)))
        # SAM can return the whole group even for an individual box.
        inside = np.zeros_like(subject)
        inside[max(0, t-dy):b+dy, max(0, l-dx):r+dx] = True
        own = mask & subject & inside
        if own.sum() >= max(8, .001*(b-t)*(r-l)):
            accepted[p["id"]] = own
    return accepted


def ownership(parts, masks, subject):
    """Front-most wins. Smaller segments own detail on the same layer."""
    labels = np.zeros(subject.shape, np.int32)
    sizes = {k: m.sum() for k, m in masks.items()}
    order = sorted(enumerate(parts, 1), key=lambda row: (row[1]["front"], -sizes.get(row[1]["id"], 0)))
    for i, p in order:
        mask = masks.get(p["id"])
        if mask is not None:
            labels[mask & subject] = i
    return labels


def outliers(parts, masks):
    """Flag a fragment masquerading as a member of a repeated, compact group."""
    groups = defaultdict(list)
    for p in parts:
        if p["count"] < 3 or p["id"] not in masks or not masks[p["id"]].any():
            continue
        mask = masks[p["id"]].astype("uint8")
        _, _, w, h = cv2.boundingRect(mask)
        groups[p["kind"], p["count"]].append((p["id"], mask.sum()/(w*h), min(w, h)/max(w, h)))
    rejected = set()
    for group in groups.values():
        if len(group) < 3:
            continue
        density, aspect = np.median([row[1:] for row in group], axis=0)
        if density < .65 or aspect < .75:
            continue
        for key, fill, ratio in group:
            if fill < .75*density and ratio < .73*aspect:
                rejected.add(key)
    return rejected


def repeats(parts, masks):
    """A second look can repeat a known part with a different box or name."""
    known = {}
    redundant = set()
    for p in parts:
        mask = masks.get(p["id"])
        if mask is None:
            continue
        if p.get("recheck") and p["kind"] in known:
            if np.count_nonzero(mask & known[p["kind"]]) >= .5*mask.sum():
                redundant.add(p["id"])
                continue
        if p["kind"] not in known:
            known[p["kind"]] = mask.copy()
        else:
            known[p["kind"]] |= mask
    return redundant


def fringe(labels, subject):
    """Recover a narrow sampling gap at a segment boundary, never cross the cutout."""
    if not labels.any():
        return labels
    distance, nearest = cv2.distanceTransformWithLabels(
        (labels == 0).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    reach = max(1, .003*min(subject.shape))
    # A neighbouring island across an empty gap cannot claim this edge.
    _, islands = cv2.connectedComponents(subject.astype("uint8"))
    mapped = np.flatnonzero(labels)
    rows = np.zeros(len(mapped)+1, dtype=np.intp)
    rows[nearest.flat[mapped]] = mapped
    gap = np.flatnonzero(subject & (labels == 0) & (distance <= reach))
    sources = rows[nearest.flat[gap]]
    keep = islands.flat[gap] == islands.flat[sources]
    result = labels.copy()
    result.flat[gap[keep]] = labels.flat[sources[keep]]
    return result


def gaps(subject, labels):
    """Group the unexplained foreground into named bounding boxes for a second look."""
    missing = (subject & (labels == 0)).astype("uint8")
    size = max(3, int(.012*min(subject.shape)) | 1)
    n, components, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(missing, cv2.MORPH_CLOSE, np.ones((size, size), "uint8")))
    rows = []
    for i in range(1, n):
        left, top, width, height = map(int, stats[i, :4])
        area = np.s_[top:top+height, left:left+width]
        region = (components[area] == i) & (missing[area] > 0)
        if not region.any():
            continue
        x, y, w, h = cv2.boundingRect(region.astype("uint8"))
        x, y = x+left, y+top
        horizontal = ("left", "centre", "right")[int(3*(x+w/2)/subject.shape[1])]
        vertical = ("upper", "middle", "lower")[int(3*(y+h/2)/subject.shape[0])]
        rows.append(dict(name=f"unresolved {vertical} {horizontal}", box=[x, y, x+w, y+h], pixels=int(region.sum())))
    return sorted(rows, key=lambda item: -item["pixels"])


def color(i):
    return tuple(round(c*255) for c in hsv_to_rgb((i*.618034+.54) % 1, .74, .95))


def review(image, subject, parts, masks, dest, *, extend=True):
    dest = Path(dest)
    (dest/"masks").mkdir(parents=True, exist_ok=True)
    repeated = repeats(parts, masks)
    rejected = outliers(parts, masks) | repeated
    initial = ownership(parts, {k: v for k, v in masks.items() if k not in rejected}, subject)
    labels = fringe(initial, subject) if extend else initial
    if not subject.any():
        raise ValueError("empty cutout, review the front with ./art inspect IMAGE")
    share = float(np.count_nonzero(labels)/np.count_nonzero(subject))
    rgb = np.array(image.convert("RGB"))
    rgb[~subject] = [234, 235, 237]
    rgb[subject & (labels == 0)] = [210, 28, 38]
    valid, missing = [], []
    for i, p in enumerate(parts, 1):
        mask = labels == i
        if not mask.any():
            reason = ("repeat of a known mask" if p["id"] in repeated
                      else "fragment unlike the repeated group" if p["id"] in rejected
                      else "no visible mask survived overlap")
            missing.append(dict(p, reason=reason))
            continue
        rgb[mask] = .28*rgb[mask] + .72*np.array(color(i))
        path = f"masks/{p['id']}.png"
        Image.fromarray(mask.astype("uint8")*255).save(dest/path)
        x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
        valid.append(dict(p, mask=path, pixels=int(mask.sum()), visible_box=[x, y, x+w, y+h], number=i))
    canvas = Image.fromarray(rgb)
    per_column = max(1, (canvas.height-100)//29)
    columns = max(1, (len(valid)+per_column-1)//per_column)
    page = Image.new("RGB", (canvas.width+350*columns, max(canvas.height, 129)), "#EAEBED")
    page.paste(canvas, (0, 0))
    pen = ImageDraw.Draw(page)
    for j, p in enumerate(valid):
        i = p["number"]
        sites = cv2.distanceTransform((labels == i).astype("uint8"), cv2.DIST_L2, 5)
        y, x = np.unravel_index(sites.argmax(), sites.shape)
        pen.text((int(x), int(y)), str(i), fill="white", stroke_width=2, stroke_fill="black", anchor="mm", font_size=16)
        u, v = canvas.width+350*(j//per_column), 52+j%per_column*29
        pen.rectangle((u+8, v, u+24, v+16), fill=color(i))
        pen.text((u+34, v), f"{i}   {p['name'][:31]}", fill="#23242C", font_size=16)
    pen.text((canvas.width+8, 12), f"{len(valid)} parts    {100*share:.2f}% covered", fill="#242731", font_size=20)
    pen.text((canvas.width+8, min(len(valid), per_column)*29+55), "Red pixels remain unassigned", fill="#A02D2B", font_size=15)
    page.save(dest/"numbered.png")
    Image.fromarray((subject & (labels == 0)).astype("uint8")*255).save(dest/"unassigned.png")
    result = dict(coverage=round(share, 6), coverage_pass=share >= .97,
                  counts=dict(Counter(p["kind"] for p in valid)),
                  review="Check numbered.png against the front, especially merged shapes and red gaps.",
                  boundary_pixels=int(np.count_nonzero(labels != initial)), parts=valid, missing=missing,
                  unassigned=gaps(subject, labels))
    (dest/"parts.json").write_text(json.dumps(result, indent=2)+"\n")
    return result
