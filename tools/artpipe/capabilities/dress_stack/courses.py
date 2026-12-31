"""Measure registered attachment paths before any dependent fitting."""
import re

import numpy as np
from PIL import Image

from band_measure import FREE_ENDS, measure


def labels_for(folder, key):
    if not re.fullmatch("[a-z0-9_-]{1,48}", key):
        raise ValueError("Use a valid layer ID and rerun.")
    masks = {}
    for path in sorted(folder.glob(f"[0-9][0-9][0-9]/{key}.png")):
        with Image.open(path) as im:
            mask = np.asarray(im.convert("L")) > 127
        if mask.any():
            masks[path.parent.name] = mask
    return masks


def translate_supports(rows):
    """Preserve wardrobe lists. The fitter takes one support per individual path."""
    for row in rows:
        over = row.get("over")
        if isinstance(over,list):
            row["supports"] = list(over)
            row.pop("over")
            surfaces = [key for key in over if key!="body"]
            if len(surfaces)==1:
                row["over"] = surfaces[0]


def arrange(rows, labels, fault=None):
    """Older rows can carry the two returns and rear tie in the parent label. fault(id, why): one band that cannot be measured does not stop the others."""
    upper = next((r["id"] for r in rows if r.get("coverage")=="upper" and r.get("form")=="wrap"), None)
    ids = {r["id"] for r in rows}
    for row in list(rows):
        key = row["id"]
        if row.get("form")=="band" and row.get("courses"):
            if row.get("lies")=="round" or any(
                    e.get("piece")=="itself" for c in row["courses"] for e in c.get("ends",[])):
                # A self-closing course uses the existing circular fitter.
                row.pop("courses")
                row.update(trunk=True, fitted=True)
                continue
            if not row.get("over") and row.get("supports")==["body"]:
                row["over"]="body"
            if not all("width_px" in c and all("xy" in e and "overlap_px" in e for e in c["ends"])
                       for c in row["courses"]):
                targets = {e["piece"] for c in row["courses"] for e in c["ends"]}-set(FREE_ENDS)|set(row.get("supports") or ())-{"body"}
                try:
                    row.update(measure(row, labels_for(labels,key),
                                       attachments={n:labels_for(labels,n) for n in targets}))
                except ValueError as exc:
                    if fault is None:
                        raise
                    fault(key,str(exc))
                    continue
            row.update(trunk=False, fitted=True)
            continue
        if row.get("form")!="object" or row.get("pair") or row.get("surface_mount"):
            continue
        over = row.get("supports",row.get("over") or upper)
        if not over or over==key:
            continue
        measured = measure(dict(row,over=over),labels_for(labels,key),
                           attachments={n:labels_for(labels,n) for n in row.get("supports",[])})
        paths = measured.get("courses")
        if not paths or not measured.get("waist_anchor"):
            continue
        over = paths[0]["over"]
        target = key+"-bands"
        if target in ids or len(target)>48:
            raise ValueError(f"{key}: choose a shorter unique layer ID for its attached bands and rerun.")
        row.update(form="grown_panel", over=over, thickness_mm=1000*measured["thickness"],
                   grown_panel=dict(coverage="front_panel",binding=row.get("binding","soft")),
                   waist_anchor=measured["waist_anchor"], hangs=True)
        rows.insert(rows.index(row),dict(id=target, form="band",kind="hard",label_source=key,
                                         courses=paths,over=over,trunk=False,fitted=True))
        ids.add(target)


def build_courses(root, row, supports):
    from band_back import build

    key = row["id"]
    dest = root/"6-objects"/key
    paths = {p.parent.name:p for p in supports}
    paths["body"] = root/"5-rig/rig.glb"
    build(root,row,paths,dest)
    folder = root/"2-layers"/key
    folder.mkdir(exist_ok=True)
    (folder/"line.json").write_bytes((dest/"line.json").read_bytes())
