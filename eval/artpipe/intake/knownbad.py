"""Accuracy of reference intake: every extraction measured on a known-bad copy first, then for real.

    python eval/artpipe/intake/knownbad.py BRIEF_DIR OUT_DIR [--sheets SHEET.png ...] [--expect JSON]
                                           [--review] [--only CASE ...]

Generic: it reads roles, items and views from the brief. Known-bad copies are made from the brief's
own prepared views (colour cast, stretched legs, blur, downscale, crop, covered feet, watermark,
offset face crop, swapped item labels). `--sheets` adds multi-view sheets for split checks, with
`--expect` giving the expected view count per sheet file name. `--review` sends face crops and
item masks to the configured vision reviewer (vlm_client; one request at a time): one fresh
review, a second only when the first passes, and one swapped-label control per batch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image, ImageDraw

import refbrief
import refbrief_image as ri
import refbrief_steps as rs


NO_GPU = False
MEDIAN_TOL = 0.025   # chosen after the first sheet (post hoc); refuted on the second sheet (stretched 0.0249)
RATIO_TOL = 0.10     # edge split ratios: true views 0.067 and 0.043, 15% leg stretch 0.215 and 0.144 (two sheets)
ASK = False


def rgba(path):
    return np.asarray(Image.open(path).convert("RGBA"))


def mini_brief(folder, image, rid, roles, note="known-bad copy"):
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    refbrief.init(folder, name=rid)
    refbrief.add(folder, image, ref_id=rid, note=note, roles=roles)
    return folder


def find_target(doc, role, ref=None):
    return next(((k, t) for k, t in doc["targets"].items() if t["role"] == role and (ref is None or t["ref"] == ref)),
                (None, None))


def view_file(home, doc, ref, view):
    return home / doc["references"][ref]["views"][view]["file"]


# ---------------------------------------------------------------- cases


def case_cast(home, doc, out):
    """A warm-cast copy moves the skin swatch and is flagged; an expression-only copy is corrected."""
    tid, t = find_target(doc, "skin_tone")
    res = {"check": "colour cast flag and skin swatch"}
    if t is None:
        return {**res, "skipped": "no skin_tone target"}
    src = rgba(view_file(home, doc, t["ref"], t["view"]))
    mask = np.asarray(Image.open(home / t["files"]["mask"]).convert("L")) > 127
    warm = src.astype(float)
    warm[..., 0] *= 1.06
    warm[..., 2] *= 0.90
    warm = np.clip(warm, 0, 255).astype(np.uint8)
    path = out / "cast" / "warm_copy.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(warm).save(path)
    clean_sw = ri.swatches(src[..., :3], mask)[0]
    warm_sw = ri.swatches(warm[..., :3], mask)[0]
    moved = float(ri.delta_e(clean_sw["lab"], warm_sw["lab"]))
    folder = mini_brief(out / "cast" / "brief", path, "warm", ["skin_tone"])
    rs.prepare(folder, pose=False, upscalers=[])
    flags = [f for f in refbrief.load(folder)["references"]["warm"]["flags"] if f["kind"] == "colour_cast"]
    clean_cast = ri.colour_cast(src, src[..., 3] >= 128)
    res.update(clean_skin=clean_sw["hex"], warm_skin=warm_sw["hex"], skin_moved_de=round(moved, 1),
               warm_flagged=bool(flags), warm_corrected=bool(flags and flags[0]["corrected"]),
               warm_magnitude=flags[0]["magnitude"] if flags else None, clean_magnitude=clean_cast.get("magnitude"),
               clean_flagged=bool(clean_cast.get("magnitude") and clean_cast["magnitude"] > 5.0))
    # An image no colour role reads is corrected; the correction must bring neutrals back.
    et, e = find_target(doc, "expression")
    if e is not None:
        esrc = rgba(view_file(home, doc, e["ref"], e["view"]))
        ewarm = esrc.astype(float)
        ewarm[..., 0] *= 1.06
        ewarm[..., 2] *= 0.90
        p2 = out / "cast" / "warm_expression.png"
        Image.fromarray(np.clip(ewarm, 0, 255).astype(np.uint8)).save(p2)
        f2 = mini_brief(out / "cast" / "brief2", p2, "warmexpr", ["expression"])
        rs.prepare(f2, pose=False, upscalers=[])
        d2 = refbrief.load(f2)
        fl = [f for f in d2["references"]["warmexpr"]["flags"] if f["kind"] == "colour_cast"]
        v = next(iter(d2["references"]["warmexpr"]["views"].values()))
        fixed = rgba(f2 / v["file"])
        after = ri.colour_cast(fixed, fixed[..., 3] >= 128)
        res.update(expression_copy_flagged=bool(fl), expression_copy_corrected=bool(fl and fl[0]["corrected"]),
                   expression_cast_before=fl[0]["magnitude"] if fl else None, expression_cast_after=after.get("magnitude"))
    res["pass"] = bool(res["warm_flagged"] and not res["warm_corrected"] and moved > 2.0
                       and res.get("expression_copy_corrected", True)
                       and (res.get("expression_cast_after") or 0) < 2.0)
    return res


def case_split(sheets, expect, out):
    """Auto split against the expected view count; thirds, over-joined and no-pose splits must fail."""
    rows = []
    for sheet in sheets:
        name = Path(sheet).name
        folder = mini_brief(out / "split" / Path(sheet).stem, sheet, "sheet", [], note="split check")
        r = rs.prepare(folder, upscalers=[])["references"]["sheet"]
        doc = refbrief.load(folder)
        views = doc["references"]["sheet"]["views"]
        a = rgba(sheet)
        mask, _ = ri.foreground(a)
        h, w = mask.shape
        n = expect.get(name, len(views))
        thirds = [[int(w * i / n), 0, int(w * (i + 1) / n), h] for i in range(n)]
        bad_thirds = [p["check"] for p in ri.split_checks(mask, ri.box_masks(mask, thirds))]
        joined = ri.split_figures(mask, join=0.03)
        bad_join = [p["check"] for p in ri.split_checks(mask, [f["mask"] for f in joined["figures"]])]
        nopose = ri.split_figures(mask)
        bad_nopose = [p["check"] for p in ri.split_checks(mask, [f["mask"] for f in nopose["figures"]])]
        shutil.copy(folder / "prepared" / "sheet" / "split.png", out / "split" / f"{Path(sheet).stem}_split.png")
        rows.append({"sheet": name, "expected_views": n, "views": {k: v.get("label") for k, v in views.items()},
                     "count_ok": len(views) == n, "split_problems": r["split_problems"],
                     "known_bad": {"equal_columns": bad_thirds, "joined": {"views": len(joined["figures"]), "problems": bad_join},
                                   "no_pose_filter": {"views": len(nopose["figures"]), "problems": bad_nopose}},
                     "caught": {"equal_columns": bool(bad_thirds),
                                "joined": bool(bad_join) or len(joined["figures"]) == n,
                                "no_pose_filter": bool(bad_nopose) or len(nopose["figures"]) == n}})
    return {"check": "sheet split", "sheets": rows,
            "pass": all(r["count_ok"] and not r["split_problems"] and all(r["caught"].values()) for r in rows)}


def _stretch_legs(a, hip_frac, box, factor=1.15):
    """Make the legs `factor` longer: rows below the hip are stretched, the canvas grows."""
    x0, y0, x1, y1 = box
    cut = int(y0 + hip_frac * (y1 - y0))
    top, bottom = a[:cut], a[cut:]
    nb = Image.fromarray(bottom).resize((bottom.shape[1], int(bottom.shape[0] * factor)), Image.BICUBIC)
    return np.concatenate([top, np.asarray(nb)], 0)


def case_proportions(home, doc, out, tol=0.03, item_tol=0.015):
    """Landmark heights of the proportions view against the held-out answer key; stretched legs must fail."""
    tid, t = find_target(doc, "proportions")
    if t is None or not doc["answer_keys"]:
        return {"check": "proportions vs answer key", "skipped": "no proportions target or answer key"}
    key = doc["answer_keys"][0]
    ref = doc["references"][key["ref"]]
    kview = key.get("view") or next(iter(ref["views"]))
    measures = {}
    front = rgba(view_file(home, doc, t["ref"], t["view"]))
    stretched = _stretch_legs(front, t["values"]["landmarks"]["hip"], _box_of(front))
    sp = out / "proportions" / "stretched_legs.png"
    sp.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(stretched).save(sp)
    for name, path in (("target", view_file(home, doc, t["ref"], t["view"])), ("stretched", sp),
                       ("answer_key", view_file(home, doc, key["ref"], kview))):
        a = rgba(path)
        m = a[..., 3] >= 128
        p = rs.pose_on_view(a, m)
        measures[name] = rs.landmarks(p["points"], ri.bbox(m))
    common = [k for k in ("shoulder", "hip", "knee", "ankle") if all(k in m for m in measures.values())]
    diff = {n: {k: round(measures[n][k] - measures["answer_key"][k], 4) for k in common} for n in ("target", "stretched")}
    worst = {n: max((abs(v) for v in d.values()), default=None) for n, d in diff.items()}
    pose_res = {"method": "DWPose landmark heights", "tolerance": tol, "landmarks": measures, "difference": diff,
                "worst": worst, "target_ok": worst["target"] is not None and worst["target"] <= tol,
                "stretched_caught": worst["stretched"] is not None and worst["stretched"] > tol}
    # Item edges (hem, boot top, sleeve ends) from SAM 3 on the same three images.
    items = sorted({i for r in doc["roles"] if r["ref"] == t["ref"] and r.get("view") == t["view"]
                    and r["role"] == "outfit" for i in r.get("items", [])})
    item_res = None
    if items and not NO_GPU:
        jobs = {("pk", n): (p, {i: [i] for i in items}) for n, p in
                (("target", view_file(home, doc, t["ref"], t["view"])), ("stretched", sp),
                 ("answer_key", view_file(home, doc, key["ref"], kview)))}
        masks = rs.run_masks(jobs, out / "proportions")
        rows = {}
        for (_, n), (p, _) in jobs.items():
            a = rgba(p)
            rows[n] = rs.item_rows(masks.get(("pk", n), {}), ri.bbox(a[..., 3] >= 128))
        edges = {}
        for n in ("target", "stretched"):
            edges[n] = {}
            for item in rows[n]:
                if item in rows["answer_key"]:
                    for j, edge in enumerate(("top", "bottom")):
                        edges[n][f"{item} {edge}"] = round(rows[n][item][j] - rows["answer_key"][item][j], 4)
        iw = {n: max((abs(v) for v in e.values()), default=None) for n, e in edges.items()}
        med = {n: (round(float(np.median([abs(v) for v in e.values()])), 4) if e else None) for n, e in edges.items()}
        ratio = {n: rs.edge_ratio_difference(rows[n], rows["answer_key"]) for n in ("target", "stretched")}
        item_res = {"method": "SAM 3 item edges", "tolerance": item_tol, "rows": rows, "difference": edges, "worst": iw,
                    "ratio": ratio, "ratio_tolerance": RATIO_TOL,
                    "ratio_target_ok": ratio["target"]["median"] is not None and ratio["target"]["median"] <= RATIO_TOL,
                    "ratio_stretched_caught": (ratio["stretched"]["median"] or 0) > RATIO_TOL,
                    "median": med, "median_tolerance": MEDIAN_TOL,
                    "median_target_ok": med["target"] is not None and med["target"] <= MEDIAN_TOL,
                    "median_stretched_caught": med["stretched"] is not None and med["stretched"] > MEDIAN_TOL,
                    "target_ok": iw["target"] is not None and iw["target"] <= item_tol,
                    "stretched_caught": iw["stretched"] is not None and iw["stretched"] > item_tol}
    passed = (bool(item_res["ratio_target_ok"] and item_res["ratio_stretched_caught"]) if item_res
              else bool(pose_res["target_ok"] and pose_res["stretched_caught"]))
    return {"check": "proportions vs answer key", "answer_key": f"{key['ref']}/{kview}", "pose": pose_res,
            "items": item_res, "pass": passed}


def edge_pair(target, key, items, out, tag="pair"):
    """Item-edge differences of `target` and a leg-stretched copy against `key` (any two views of one design)."""
    a = rgba(target)
    pose = rs.pose_on_view(a, a[..., 3] >= 128)
    hip = rs.landmarks(pose["points"], _box_of(a)).get("hip", 0.5)
    sp = out / "proportions" / f"{tag}_stretched.png"
    sp.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_stretch_legs(a, hip, _box_of(a))).save(sp)
    jobs = {(tag, n): (p, {i: [i] for i in items}) for n, p in (("target", Path(target)), ("stretched", sp),
                                                                 ("answer_key", Path(key)))}
    masks = rs.run_masks(jobs, out / "proportions" / tag)
    rows = {n: rs.item_rows(masks.get((tag, n), {}), _box_of(rgba(p))) for (_, n), (p, _) in jobs.items()}
    diff = {n: {f"{i} {e}": round(rows[n][i][j] - rows["answer_key"][i][j], 4) for i in rows[n] if i in rows["answer_key"]
                for j, e in enumerate(("top", "bottom"))} for n in ("target", "stretched")}
    med = {n: round(float(np.median([abs(v) for v in d.values()])), 4) if d else None for n, d in diff.items()}
    ratio = {n: rs.edge_ratio_difference(rows[n], rows["answer_key"]) for n in ("target", "stretched")}
    return {"rows": rows, "difference": diff, "median": med, "tolerance": MEDIAN_TOL, "ratio": ratio,
            "ratio_target_ok": (ratio["target"]["median"] or 1) <= RATIO_TOL,
            "ratio_stretched_caught": (ratio["stretched"]["median"] or 0) > RATIO_TOL,
            "target_ok": med["target"] is not None and med["target"] <= MEDIAN_TOL,
            "stretched_caught": med["stretched"] is not None and med["stretched"] > MEDIAN_TOL}


def _box_of(a):
    return ri.bbox(a[..., 3] >= 128)


def case_flags(home, doc, out):
    """Blur, small size, cut-off legs, covered feet and a watermark over the figure."""
    tid, t = find_target(doc, "proportions")
    src_path = view_file(home, doc, t["ref"], t["view"])
    a = rgba(src_path)
    m = a[..., 3] >= 128
    box = ri.bbox(m)
    lm = t["values"]["landmarks"]
    import cv2

    copies = {}
    blur = a.copy()
    blur[..., :3] = cv2.GaussianBlur(a[..., :3], (0, 0), 1.5)
    copies["blurred"] = blur
    small = np.asarray(Image.fromarray(a).resize((a.shape[1] * 4 // 10, a.shape[0] * 4 // 10), Image.LANCZOS))
    copies["small"] = small
    copies["cut_at_knees"] = a[: int(box[1] + (lm["knee"] + 0.02) * (box[3] - box[1]))]
    covered = Image.fromarray(a.copy())
    d = ImageDraw.Draw(covered)
    knee = box[1] + lm["knee"] * (box[3] - box[1])
    skirt = tuple(int(v) for v in np.median(a[int(knee) - 5:int(knee), box[0]:box[2], :3][m[int(knee) - 5:int(knee), box[0]:box[2]]], 0))
    cx, half = (box[0] + box[2]) / 2, 0.16 * (box[3] - box[1])
    d.polygon([(cx - half * 0.6, knee - 0.12 * (box[3] - box[1])), (cx + half * 0.6, knee - 0.12 * (box[3] - box[1])),
               (cx + half, box[3]), (cx - half, box[3])], fill=(40, 40, 46, 255))
    copies["feet_covered"] = np.asarray(covered)
    wm = Image.fromarray(a.copy())
    d = ImageDraw.Draw(wm)
    from sheet import font

    f = font(max(18, a.shape[0] // 18))
    for k in range(3):
        d.text((box[0] + 10, box[1] + (0.3 + 0.2 * k) * (box[3] - box[1])), "SAMPLE", fill=(255, 255, 255, 255), font=f,
               stroke_width=2, stroke_fill=(90, 90, 90, 255))
    copies["watermark"] = np.asarray(wm)
    rows = {}
    for name, img in list(copies.items()) + [("original", a)]:
        p = out / "flags" / f"{name}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(p)
        folder = mini_brief(out / "flags" / f"brief_{name}", p, "v", ["proportions", "outfit"])
        rs.prepare(folder, upscalers=None, ask=ASK)
        d2 = refbrief.load(folder)
        fl = d2["references"]["v"]["flags"]
        rows[name] = {"flags": sorted({f["kind"] + (":" + f["part"] if f.get("part") else "") for f in fl
                                       if f["severity"] == "warn"}),
                      "details": [f["detail"] for f in fl if f["severity"] == "warn"],
                      "gaps": [g["what"] for g in rs.gaps(d2) if ":" in g["what"]]}
    expect = {"blurred": "soft", "small": "small", "cut_at_knees": "cut_off", "feet_covered": "hidden:feet",
              "watermark": "text"}
    asked = {k: [v.get("asked") for v in refbrief.load(out / "flags" / f"brief_{k}")["references"]["v"]["views"].values()]
             for k in rows}
    caught = {k: any(f.startswith(v) for f in rows[k]["flags"]) for k, v in expect.items()}
    return {"check": "prepare flags", "asked_reviewer": ASK, "answers": asked, "cases": rows, "caught": caught,
            "original_clean": not rows["original"]["flags"],
            "pass": all(caught.values()) and not rows["original"]["flags"]}


def case_roles_apart(doc):
    """Single-role references contribute nothing else; style roles come from one image."""
    out = {}
    for rid in doc["references"]:
        roles = {t["role"] for t in doc["targets"].values() if t["ref"] == rid}
        out[rid] = sorted(roles)
    palette_from = {v["from"].split("-")[0] for v in (doc.get("merged") or {}).get("palette", {}).values()}
    style = (doc.get("merged") or {}).get("style_from", [])
    single = [rid for rid in doc["references"] if len({r["role"] for r in doc["roles"] if r["ref"] == rid}) == 1]
    leaks = {rid: sorted(set(out[rid]) - {r["role"] for r in doc["roles"] if r["ref"] == rid}) for rid in single}
    return {"check": "roles kept apart", "targets_by_reference": out, "palette_sources": sorted(palette_from),
            "style_from": style, "single_role_refs": single, "leaks": leaks,
            "pass": len(style) == 1 and not any(leaks.values())
            and not any(rid in palette_from for rid in single if "colours" not in out[rid])}


# ---------------------------------------------------------------- reviewer cases


def _ask(prompt, images, max_tokens=None):
    import vlm_client

    err = "no JSON in the reply"
    for attempt in range(3):
        try:
            answer = vlm_client.ask_json(prompt, images, max_tokens=max_tokens)
            if answer:     # an empty or unparsable reply is not a verdict: ask again
                return answer
        except Exception as exc:   # transient endpoint errors: retry, then record
            err = str(exc)
        time.sleep(5)
    return {"verdict": "error", "reason": err[:200]}


ITEM_Q = ("Image 1 is a character view. Image 2 is the same view with one region kept in its original colours, "
          "outlined in red, and everything else darkened to grey. Image 3 zooms into that region. Is the region exactly the {item}: all of the {item} visible in image 1 and nothing that is "
          "not the {item}? Small edge slop is fine. Reply with JSON only: {{\"verdict\": \"pass\" or \"fail\", "
          "\"reason\": \"<15 words\"}}")
FACE_Q = ("Is this image a crop of exactly one character face, with both eyes, the nose, the mouth and the chin fully "
          "inside the frame and the face roughly centred? Hair may be cut off. Reply with JSON only: "
          "{\"verdict\": \"pass\" or \"fail\", \"reason\": \"<15 words\"}")
TEXT_Q = ("Does this image contain any text, logo, signature or watermark that is NOT part of the character's own "
          "costume design (printed numbers or panels on clothing count as design)? Reply with JSON only: "
          "{\"text\": true or false, \"what\": \"<10 words\"}")


def highlight(view, mask):
    """The region at full colour, everything else dark grey, with a red outline.

    Fading the rest towards light grey (the first version) hid pale skin and grey cloth: the
    reviewer then saw only nail polish and rejected a correct skin mask."""
    import cv2

    a = view.astype(float)
    flat = np.where(a[..., 3:4] > 0, a[..., :3], 255.0)
    grey = flat.mean(-1, keepdims=True) * 0.25 + 30
    out = np.where(mask[..., None], flat, grey).clip(0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (255, 0, 0), max(2, view.shape[0] // 300))
    return Image.fromarray(out)


def zoom(view, mask, pad=0.15):
    box = ri.bbox(mask)
    x0, y0, x1, y1 = box
    p = int(pad * max(x1 - x0, y1 - y0)) + 4
    h, w = mask.shape
    return highlight(view, mask).crop((max(0, x0 - p), max(0, y0 - p), min(w, x1 + p), min(h, y1 + p)))


def review_twice(prompt, images):
    first = _ask(prompt, images)
    rec = {"first": first}
    if (first or {}).get("verdict") == "pass":
        rec["second"] = _ask(prompt, images)
    rec["accepted"] = (first or {}).get("verdict") == "pass" and (rec.get("second") or {}).get("verdict") == "pass"
    return rec


def case_items_review(home, doc, out):
    rows, tmp = [], out / "review"
    tmp.mkdir(parents=True, exist_ok=True)
    masks = []
    for tid, t in doc["targets"].items():
        if t["role"] in ("outfit", "accessories", "hair", "skin_tone"):
            for key, f in t["files"].items():
                if (key.startswith("mask:") or key == "mask") and f:
                    item = key.split(":", 1)[1] if ":" in key else ("hair" if t["role"] == "hair" else "bare skin")
                    masks.append((t["ref"], t["view"], item, home / f))
    for t in [t for t in doc["targets"].values() if t["role"] in ("outfit", "accessories")]:
        for item, rec in (t["values"].get("items") or {}).items():
            if not rec.get("found"):
                rows.append({"ref": t["ref"], "view": t["view"], "item": item, "gate": "fail: not found", "reviewed": False})
    for ref, view, item, mpath in masks:
        v = rgba(view_file(home, doc, ref, view))
        m = np.asarray(Image.open(mpath).convert("L")) > 127
        hp = tmp / f"{ref}_{view}_{rs._safe(item)}.png"
        zp = tmp / f"{ref}_{view}_{rs._safe(item)}_zoom.png"
        highlight(v, m).save(hp)
        zoom(v, m).save(zp)
        rec = review_twice(ITEM_Q.format(item=item), [view_file(home, doc, ref, view), hp, zp])
        rows.append({"ref": ref, "view": view, "item": item, "image": str(hp), **rec, "reviewed": True})
        print(json.dumps({"item": item, "view": view, "accepted": rec["accepted"]}), flush=True)
    # Known-bad control: the largest garment mask shown under another item's name.
    outfit = [x for x in masks if x[2] not in ("hair", "bare skin")]
    control = None
    if len(outfit) >= 2:
        ref, view, item, mpath = outfit[0]
        wrong = next(x[2] for x in outfit if x[2] != item and x[1] == view)
        v = rgba(view_file(home, doc, ref, view))
        m = np.asarray(Image.open(mpath).convert("L")) > 127
        hp = tmp / "control_swapped.png"
        zp = tmp / "control_swapped_zoom.png"
        highlight(v, m).save(hp)
        zoom(v, m).save(zp)
        first = _ask(ITEM_Q.format(item=wrong), [view_file(home, doc, ref, view), hp, zp])
        control = {"shown": item, "asked_as": wrong, "verdict": first, "caught": (first or {}).get("verdict") == "fail"}
    reviewed = [r for r in rows if r.get("reviewed")]
    return {"check": "item masks judged by the vision reviewer", "control": control, "items": rows,
            "accepted": sum(r["accepted"] for r in reviewed), "reviewed": len(reviewed),
            "gate_fail": sum(not r.get("reviewed") for r in rows),
            "pass": bool(control and control["caught"])}


def case_face_review(home, doc, out):
    rows = []
    for tid, t in doc["targets"].items():
        if t["role"] in ("face", "expression") and t["files"].get("face"):
            rows.append({"target": tid, "image": str(home / t["files"]["face"]),
                         **review_twice(FACE_Q, [home / t["files"]["face"]])})
    control = None
    tid, t = find_target(doc, "face")
    if t is not None:
        v = rgba(view_file(home, doc, t["ref"], t["view"]))
        x0, y0, x1, y1 = t["values"]["face_box"]
        dx, dy = int(0.55 * (x1 - x0)), int(0.45 * (y1 - y0))
        bad = v[max(0, y0 + dy):y1 + dy, max(0, x0 + dx):x1 + dx]
        bp = out / "review" / "control_face_offset.png"
        bp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(bad).save(bp)
        first = _ask(FACE_Q, [bp])
        control = {"image": str(bp), "verdict": first, "caught": (first or {}).get("verdict") == "fail"}
    return {"check": "face crops judged by the vision reviewer", "control": control, "crops": rows,
            "accepted": sum(r["accepted"] for r in rows), "pass": bool(control and control["caught"])
            and all(r["accepted"] for r in rows)}


def case_text_review(out):
    """The reviewer question for text over the figure, on the watermark copy and the original."""
    rows = {}
    for name in ("watermark", "original"):
        p = out / "flags" / f"{name}.png"
        if p.is_file():
            rows[name] = _ask(TEXT_Q, [p])
    caught = (rows.get("watermark") or {}).get("text") is True
    clean = (rows.get("original") or {}).get("text") is False
    return {"check": "text or watermark over the figure (vision reviewer)", "answers": rows,
            "watermark_caught": caught, "original_clean": clean, "pass": caught and clean}


BOARD_Q = ("You are rating a review board for its use case only. Use case: before any image generation, the owner "
           "checks which parts of each reference image will be used (marked regions with labels), the measured colours, "
           "proportions and crops, the conflicts between references and the list of gaps, and then approves or "
           "corrects them. Image 1 is the whole board; the others are zoomed parts of it. Rate 1-10 how well the "
           "board supports that decision and list up to 5 concrete defects (unreadable text, wrong or missing "
           "labels, wrong regions, confusing layout). Reply with JSON only: {\"score\": N, \"defects\": [\"...\"]}")


def case_board_review(board, out):
    """A blind usability rating of the board (whole board plus zoomed quarters), two fresh reviews."""
    im = Image.open(board).convert("RGB")
    w, h = im.size
    parts = []
    for k, (x0, y0, x1, y1) in enumerate(((0, 0, w // 2, h // 2), (w // 2, 0, w, h // 2), (0, h // 2, w // 2, h),
                                          (w // 2, h // 2, w, h))):
        p = out / "review" / f"board_part{k}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        im.crop((x0, y0, x1, y1)).save(p)
        parts.append(p)
    whole = out / "review" / "board_whole.png"
    im.save(whole)
    # Five images: the reviewer reasons longer, and 6000 tokens ran out before the answer.
    reviews = [_ask(BOARD_Q, [whole, *parts]) for _ in range(2)]
    return {"check": "board usability (blind, vision reviewer)", "reviews": reviews,
            "scores": [(r or {}).get("score") for r in reviews]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("brief")
    ap.add_argument("out")
    ap.add_argument("--sheets", nargs="*", default=[])
    ap.add_argument("--expect", default="{}", help="JSON {sheet file name: expected view count}")
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-gpu", action="store_true", help="skip SAM 3 item-edge proportions")
    ap.add_argument("--board", help="board PNG for a blind usability rating (with --review)")
    ap.add_argument("--edge-pair", nargs=2, metavar=("TARGET", "KEY"), help="only run the item-edge check on two views")
    ap.add_argument("--items", nargs="*", default=[])
    args = ap.parse_args(argv)
    global NO_GPU, ASK
    NO_GPU, ASK = args.no_gpu, args.review
    if args.edge_pair:
        out = Path(args.out).resolve()
        res = edge_pair(args.edge_pair[0], args.edge_pair[1], args.items, out, tag=Path(args.edge_pair[0]).stem)
        (out / f"edge_pair_{Path(args.edge_pair[0]).parent.parent.parent.name}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({k: res[k] for k in ("median", "target_ok", "stretched_caught")}))
        return
    home = refbrief.brief_path(args.brief).parent
    doc = refbrief.load(args.brief)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    results = json.loads(results_path.read_text()) if results_path.is_file() else {}
    cases = {
        "cast": lambda: case_cast(home, doc, out),
        "split": lambda: case_split(args.sheets, json.loads(args.expect), out),
        "proportions": lambda: case_proportions(home, doc, out),
        "flags": lambda: case_flags(home, doc, out),
        "roles": lambda: case_roles_apart(doc),
    }
    if args.review:
        cases.update({"faces": lambda: case_face_review(home, doc, out),
                      "items": lambda: case_items_review(home, doc, out),
                      "text": lambda: case_text_review(out)})
        if args.board:
            cases["board"] = lambda: case_board_review(args.board, out)
    for name, fn in cases.items():
        if args.only and name not in args.only:
            continue
        t0 = time.time()
        results[name] = {**fn(), "seconds": round(time.time() - t0, 1)}
        results_path.write_text(json.dumps(results, indent=1, default=str) + "\n")
        print(json.dumps({name: results[name].get("pass"), "seconds": results[name]["seconds"]}), flush=True)
    print(json.dumps({k: v.get("pass") for k, v in results.items()}))


if __name__ == "__main__":
    main()
