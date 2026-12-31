"""Obtain a conservative machine inventory from independent front-image readings."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

KINDS = ("plate", "block", "column", "rod", "wheel", "disc", "gear", "screw thread", "bolt/nut",
         "spring", "chain", "dish", "lever/handle", "hinge", "housing", "free")


def question(extra=False):
    detail = (
        "Previously explained areas have been faded to light grey. List ONLY the visible "
        "components in full colour, including any base, frame or backing surface in colour. "
        "One image only. Give positions relative to THIS crop. Return an empty list if none. "
        if extra else
        "Images 2 to 5 are enlarged overlapping top-left, top-right, bottom-left and bottom-right details. "
        "Give ALL positions in the FULL FIRST IMAGE, never a crop. ")
    return ("List separate visible mechanical parts in image 1, a straight front view. " + detail +
            "Return only JSON {\"parts\":[{\"name\":\"short plain noun\",\"kind\":\"plate\",\"count\":1,"
            "\"held_by\":\"ground\",\"front\":0,\"boxes\":[[100,200,300,400]]}]}. "
            "Box format [left,top,right,bottom], 0 to 1000 from upper left, x and y scaled separately. "
            "Allowed kind values: " + ", ".join(KINDS) + ". "
            "Use one row per group of identical parts, one tight bounding box PER INSTANCE in boxes. "
            "count is the visible number. held_by is the name of its supporting part, ground, or unknown. "
            "front is 0 at the back and increases for parts covering others. "
            "Include thin connecting elements, fasteners and supports. A chain counts as one. "
            "Exclude shadows, the background, hidden parts and the machine as a whole.")


def views(image):
    w, h = image.size
    pictures = [image]
    for y in (0, .42):
        for x in (0, .42):
            crop = image.crop((round(x*w), round(y*h), round((x+.58)*w), round((y+.58)*h)))
            pictures.append(crop.resize((2*crop.width, 2*crop.height), Image.Resampling.LANCZOS))
    return pictures


def ask(image, dest, seed=17):
    import vlm_client
    if not vlm_client.configured():
        raise ValueError("no picture model for the inventory, set a vision role with ./art config")
    pictures = views(image)
    replies = []
    for i in range(3):
        reply = vlm_client.ask_json(question(), pictures, max_tokens=3500, seed=seed+i, temperature=.2)
        replies.append(reply)
        (Path(dest)/f"pass-{i+1}.json").write_text(json.dumps(reply, indent=2)+"\n")
    return replies


def _rows(reply, size, offset=(0, 0)):
    if isinstance(reply, dict):
        reply = reply.get("parts", [])
    if not isinstance(reply, list):
        return
    for row in reply:
        if not isinstance(row, dict) or row.get("kind") not in KINDS or not row.get("name"):
            continue
        boxes = row.get("boxes")
        if not isinstance(boxes, list):
            continue
        if len(boxes) == 4 and isinstance(boxes[0], (int, float)):
            boxes = [boxes]
        for box in boxes:
            if (not isinstance(box, list) or len(box) != 4 or
                    not all(isinstance(x, (int, float)) and np.isfinite(x) for x in box)):
                continue
            pixels = np.clip(box, 0, 1000) * np.tile(size, 2)/1000 + np.tile(offset, 2)
            if min(pixels[2:]-pixels[:2]) < 3:
                continue
            yield dict(name=str(row["name"]).strip()[:64], kind=row["kind"], box=pixels,
                       parent=str(row.get("held_by", "unknown"))[:64],
                       front=row.get("front", 0) if isinstance(row.get("front"), int) else 0,
                       count=row.get("count", len(boxes)) if isinstance(row.get("count"), int) else len(boxes))


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    shared = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
    return shared / ((a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod()-shared)


def vote(replies, size, allow_empty=False):
    """One vote per pass and instance. Match by geometry and vocabulary, never by name."""
    clusters = []
    for reply in replies:
        rows = list(_rows(reply, size))
        pairs = []
        for i, row in enumerate(rows):
            for j, pool in enumerate(clusters):
                best = max(iou(row["box"], p["box"]) for p in pool)
                compatible = any(row["kind"] == p["kind"] for p in pool)
                if best > (.23 if compatible else .62):
                    pairs.append((best+.1*compatible, i, j))
        paired, used = set(), set()
        for _, i, j in sorted(pairs, reverse=True):
            if i not in paired and j not in used:
                clusters[j].append(rows[i])
                paired.add(i)
                used.add(j)
        clusters.extend([p] for i, p in enumerate(rows) if i not in paired)
    parts = []
    for pool in clusters:
        if len(pool) < 2:
            continue
        kind, n = Counter(p["kind"] for p in pool).most_common(1)[0]
        if n < 2:
            continue
        choose = lambda key: Counter(p[key] for p in pool).most_common(1)[0][0]
        box = np.rint(np.median([p["box"] for p in pool], axis=0)).astype(int).tolist()
        parts.append(dict(id=f"p{len(parts):03d}", kind=kind, name=choose("name"),
                          front=int(np.median([p["front"] for p in pool])), box=box,
                          held_by=choose("parent"), count=choose("count"), votes=n))
    if not parts and not allow_empty:
        raise ValueError("no part agreed in two of three passes, check the front or the vision responses")
    return parts


def prompts(parts):
    return {p["id"]: dict(prompt=p["name"], box=p["box"], layer=p["front"]) for p in parts}


def revisit(image, unseen, parts, dest, seed=17):
    """Recheck the unexplained foreground in one enlarged crop, voting as before."""
    import vlm_client

    y, x = np.nonzero(unseen)
    if not len(y):
        return []
    margin = round(min(image.size) * .02)
    x0, y0 = max(0, x.min()-margin), max(0, y.min()-margin)
    x1, y1 = min(image.width, x.max()+margin+1), min(image.height, y.max()+margin+1)
    rgb = np.array(image.convert("RGB"))[y0:y1, x0:x1]
    known = ~unseen[y0:y1, x0:x1]
    rgb[known] = np.rint(.23*rgb[known] + .77*225)
    crop = Image.fromarray(rgb).resize((2*(x1-x0), 2*(y1-y0)), Image.Resampling.LANCZOS)
    dest = Path(dest)
    crop.save(dest/"detail.png")
    replies = []
    prompt = question(extra=True)
    for i in range(3):
        reply = vlm_client.ask_json(prompt, [crop], max_tokens=3000, seed=seed+3+i, temperature=.2)
        replies.append(reply)
        (dest/f"detail-{i+1}.json").write_text(json.dumps(reply, indent=2)+"\n")
    return additions(replies, unseen, parts, (x0, y0, x1, y1))


def additions(replies, unseen, parts, bounds):
    """A proposal to split an existing part needs visible evidence in the gap."""
    x0, y0, x1, y1 = bounds
    more = []
    for part in vote(replies, (x1-x0, y1-y0), allow_empty=True):
        box = np.add(part["box"], [x0, y0, x0, y0]).tolist()
        l, t, r, b = box
        if unseen[t:b, l:r].sum() < max(8, .04*(r-l)*(b-t)):
            continue
        if any(p["kind"] == part["kind"] and iou(box, p["box"]) > .67 for p in parts):
            continue
        more.append(dict(part, box=box, id=f"p{len(parts)+len(more):03d}", recheck=True))
    return more


def query_large(image, inventory, dest, seed=17):
    """Check each unusually large segment for seams that could conceal a separate part."""
    import vlm_client

    visible = sum(p["pixels"] for p in inventory["parts"])/max(inventory["coverage"], .001)
    result = {}
    for p in inventory["parts"]:
        if p["pixels"] <= .25*visible:
            continue
        x, y, u, v = p["visible_box"]
        area = image.crop((x, y, u, v))
        crop = area.resize((area.width*2, area.height*2), Image.Resampling.LANCZOS)
        prompt = (
            "This is a detail of a machine. The large part of kind " + p["kind"] + " fills the crop. "
            "Does it contain a seam, step, gap, pin or joint dividing members that were made separately "
            "or could move relative to each other? Ignore surface paint, highlights, shadows and bolts. "
            "Use only these descriptions: none, step, split, inset, hinge, ring. If a seam runs across the "
            "width or height give its direction as horizontal or vertical. For a closed seam use closed. "
            "A step is a change of level within one casting. A split divides separate pieces. "
            'Return only JSON {"seams":[{"type":"step","direction":"closed","box":[0,0,1000,1000]}]}. '
            "Each box bounds only the seam or its enclosed area, [left,top,right,bottom], normalized "
            "to 0..1000 in this crop. Use an empty list when there is no real seam.")
        reply = vlm_client.ask_json(prompt, [crop], max_tokens=800, seed=seed+9, temperature=.2)
        result[p["id"]] = reply
    (Path(dest)/"seams.json").write_text(json.dumps(result, indent=2)+"\n")
    return result
