"""prepare, extract and merge for `./art brief` (see refbrief.py and docs/artpipe/REFERENCES.md).

Model-backed parts are injectable so tests run without weights: `pose_fn(rgb) -> points` and the
SAM 3 `predictor` of element_masks.run_sam3_batch.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

import refbrief
import refbrief_image as ri

# Minimum pixels per role for the region it reads (figure height, or face height for face roles).
MIN_PX = {"face": 128, "expression": 128, "art_style": 768, "render_look": 768, "outfit": 512, "accessories": 512,
          "proportions": 384, "body_shape": 384, "pose": 256, "colours": 64, "skin_tone": 64, "hair": 256,
          "lighting": 256, "notes": 0}
FIGURE_SCORE = 0.35   # mean DWPose body confidence on a grey canvas: figures 0.52-0.77, a device callout 0.10
POSE_BG = 128
HAIR_PHRASES = ["hair", "long hair"]
BODY_ROWS = ("shoulder", "chest", "waist", "hip", "thigh", "knee", "calf", "ankle")
# COCO-WholeBody indices (refpose.BODY plus face and hands).
FACE = range(23, 91)
L_HAND, R_HAND = range(91, 112), range(112, 133)


def _home(folder) -> Path:
    return refbrief.brief_path(folder).parent


def _rgba(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def _save(arr, path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return str(path)


# ---------------------------------------------------------------- pose


_DETECTOR = None


def dwpose_points(rgb, detector=None):
    """All 133 DWPose points [(x, y, conf)] for the figure filling `rgb` (fallback box = figure box).
    detector: a loaded refpose.DWPose to share (default: one loaded here once)."""
    global _DETECTOR
    import refpose

    if detector is None:
        if _DETECTOR is None:
            _DETECTOR = refpose.DWPose()
        detector = _DETECTOR
    h, w = rgb.shape[:2]
    found = detector.people(rgb)
    box = (max(found, key=lambda f: float(np.prod(f[0][2:] - f[0][:2])))[0] if found
           else np.array([0, 0, w, h], np.float32))
    pts, conf = detector.keypoints(rgb, box)
    return {"points": [[round(float(p[0]), 1), round(float(p[1]), 1), round(float(c), 3)] for p, c in zip(pts, conf)],
            "people": len(found)}


def pose_on_view(rgba, mask, pose_fn=None) -> dict:
    """Pose points for one cut-out view on a flat grey canvas, in view pixel coordinates."""
    pose_fn = pose_fn or dwpose_points
    box = ri.bbox(mask)
    if box is None:
        return {"points": [], "people": 0}
    x0, y0, x1, y1 = box
    pad = int(0.08 * (y1 - y0)) + 4
    canvas = np.full((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad, 3), POSE_BG, np.uint8)
    sub = rgba[y0:y1, x0:x1, :3].copy()
    sub[~mask[y0:y1, x0:x1]] = POSE_BG
    canvas[pad:pad + y1 - y0, pad:pad + x1 - x0] = sub
    res = pose_fn(canvas)
    res["points"] = [[p[0] - pad + x0, p[1] - pad + y0, p[2]] for p in res["points"]]
    return res


def _pt(points, name):
    import refpose

    i = refpose.BODY[name]
    return points[i] if i < len(points) else None


def pose_summary(points, box) -> dict:
    """Figure score, facing label and estimated yaw from pose points (all proposed)."""
    if not points:
        return {"figure_score": 0.0, "label": "unknown"}
    c = lambda n: _pt(points, n)[2]
    body = ["l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
    score = float(np.mean([c(n) for n in body]))
    face = float(np.mean([c(n) for n in ("nose", "l_eye", "r_eye")]))
    ears = float(np.mean([c(n) for n in ("l_ear", "r_ear")]))
    height = max(1, box[3] - box[1])
    ls, rs, nose = _pt(points, "l_shoulder"), _pt(points, "r_shoulder"), _pt(points, "nose")
    sw = abs(ls[0] - rs[0])
    mid = (ls[0] + rs[0]) / 2
    out = {"figure_score": round(score, 3), "face_conf": round(face, 3), "ear_conf": round(ears, 3),
           "shoulder_width": round(sw / height, 3)}
    if face >= 0.6:
        offset = (nose[0] - mid) / max(sw, 1)
        if sw / height < 0.08:
            # In profile the shoulders overlap; the nose sits on the facing side of the visible ear.
            ear = max((_pt(points, "l_ear"), _pt(points, "r_ear")), key=lambda q: q[2])
            left = nose[0] < ear[0]
            out.update(label="side", faces="image-left" if left else "image-right", yaw=90 if left else 270)
        elif abs(offset) > 0.25:
            out.update(label="three-quarter", faces="image-left" if offset < 0 else "image-right",
                       yaw=45 if offset < 0 else 315)
        else:
            out.update(label="front", yaw=0)
    elif ears > face or face < 0.5:
        out.update(label="back", yaw=180)
    else:
        out.update(label="unknown")
    return out


def visible_parts(points, *, conf: float = 0.4) -> dict:
    """Which body parts the pose detector sees (feet, hands, knees, face)."""
    if not points:
        return {}
    c = lambda n: _pt(points, n)[2]
    hand = lambda idx: float(np.mean([points[i][2] for i in idx])) if len(points) > max(idx) else 0.0
    return {"face": c("nose") >= conf and (c("l_eye") >= conf or c("r_eye") >= conf),
            "feet": min(c("l_ankle"), c("r_ankle")) >= conf,
            "knees": min(c("l_knee"), c("r_knee")) >= conf,
            "hands": max(hand(L_HAND), hand(R_HAND)) >= conf,
            "conf": {"ankles": round(min(c("l_ankle"), c("r_ankle")), 3), "knees": round(min(c("l_knee"), c("r_knee")), 3),
                     "hands": round(max(hand(L_HAND), hand(R_HAND)), 3)}}


# ---------------------------------------------------------------- prepare


def staged_upscalers(home: Path | None = None) -> list[str]:
    """Upscale model files ComfyUI can load (names only)."""
    import paths

    base = Path(home or paths.runtime_home)
    roots = [base / "comfyui/models/upscale_models", base / "models/upscale_models"]
    for extra in os.environ.get("ARTPIPE_EXTRA_MODELS", "").split(os.pathsep):
        if extra:
            roots.append(Path(extra) / "upscale_models")
    found = set()
    for r in roots:
        if r.is_dir():
            found.update(p.name for p in r.iterdir() if p.suffix in (".safetensors", ".pth", ".pt"))
    return sorted(found)


# Measured suitability (docs/artpipe/REFERENCES.md): which staged upscalers keep flat or cel line art.
UPSCALER_SUITS = {}


def _roles_of(doc, rid, view=None):
    return [r for r in doc["roles"] if r["ref"] == rid and r["status"] != "rejected"
            and (view is None or r.get("view") in (None, view))]


ASK = ("This is one character view from a reference image. Answer about the pixels only. Reply with JSON only: "
       "{\"text\": true or false (any text, logo, signature or watermark that is NOT part of the character's own "
       "costume design; printed numbers or panels on clothing count as design), \"text_what\": \"<10 words\", "
       "\"feet_visible\": true or false (at least one foot or shoe can be seen), \"hands_visible\": true or false "
       "(at least one hand can be seen)}")


def ask_view(path, ask_fn=None) -> dict:
    """The vision reviewer's answer on text over the figure and visible feet and hands (or {} when unset)."""
    import vlm_client

    if ask_fn is None:
        if not vlm_client.configured("describe"):
            return {}

        def ask_fn(prompt, images):
            with vlm_client.use_role("describe"):
                return vlm_client.ask_json(prompt, images)
    try:
        return ask_fn(ASK, [path]) or {}
    except Exception as exc:
        return {"error": str(exc)[:200]}


def prepare(folder, refs=(), *, pose=True, min_figure_px=512, max_cast=5.0, min_sharpness=0.14,
            pose_fn=None, upscalers=None, ask=False, ask_fn=None) -> dict:
    doc = refbrief.load(folder)
    home = _home(folder)
    summary = {}
    for rid, ref in doc["references"].items():
        if refs and rid not in refs:
            continue
        summary[rid] = _prepare_ref(doc, home, rid, ref, pose=pose, pose_fn=pose_fn, min_figure_px=min_figure_px,
                                    max_cast=max_cast, min_sharpness=min_sharpness, upscalers=upscalers,
                                    ask=ask, ask_fn=ask_fn)
    refbrief.save(folder, doc)
    return {"ok": all(s["split_ok"] for s in summary.values()), "references": summary}


def _prepare_ref(doc, home, rid, ref, *, pose, pose_fn, min_figure_px, max_cast, min_sharpness, upscalers,
                 ask=False, ask_fn=None):
    rgba = _rgba(home / ref["file"])
    h, w = rgba.shape[:2]
    flags = []
    mask, background = ri.foreground(rgba)
    if mask is None:
        mask = np.ones((h, w), bool)
        flags.append({"kind": "background", "severity": "warn",
                      "detail": "background is not flat; matte it first (./art make cutout) and add the cut-out"})
    kept = {k: v for k, v in (ref.get("views") or {}).items() if v.get("status") in ("approved", "corrected")}
    if kept:
        names = list(kept)
        view_masks = ri.box_masks(mask, [kept[n]["box"] for n in names])
        others = []
        split = {"method": "kept", "figures": len(names)}
    else:
        parts = ri.split_figures(mask)
        figs, others = parts["figures"], parts["others"]
        names, view_masks = None, [f["mask"] for f in figs]
        split = {"method": "auto", "figures": len(figs)}
    poses = []
    if pose:
        for m in view_masks:
            p = pose_on_view(rgba, m, pose_fn)
            p.update(pose_summary(p["points"], ri.bbox(m)))
            poses.append(p)
        if not kept:
            # A tall callout (a device, a boot drawing) is not a figure: the pose finds no body in it.
            # Only on a sheet, and only far below the best figure: a lone figure with its legs covered
            # once scored 0.34 and must stay a view.
            best = max((p["figure_score"] for p in poses), default=0.0)
            keep = [i for i, p in enumerate(poses)
                    if len(poses) == 1 or p["figure_score"] >= FIGURE_SCORE or p["figure_score"] >= 0.5 * best]
            for i in sorted(set(range(len(poses))) - set(keep)):
                others.append({"box": ri.bbox(view_masks[i]), "area": int(view_masks[i].sum()), "no_body": True,
                               "figure_score": poses[i]["figure_score"]})
            view_masks = [view_masks[i] for i in keep]
            poses = [poses[i] for i in keep]
    problems = ri.split_checks(mask, view_masks)
    split["problems"] = problems
    for o in others:
        t = ri.text_like(mask, o["box"])
        kind = "callout" if o.get("no_body") else ("text_or_logo" if t["text"] else "callout")
        flags.append({"kind": kind, "severity": "info", "box": o["box"],
                      "detail": ("no body found (pose %.2f); " % o["figure_score"] if o.get("no_body") else "")
                      + ("text or logo; excluded from every view" if kind == "text_or_logo"
                         else "separate drawing outside the figures; excluded from every view")})
    if not names:
        labels = [p.get("label", "view") for p in poses] if poses else ["view"] * len(view_masks)
        if len(view_masks) == 1:
            names = ["main"]
        else:
            names, seen = [], {}
            for lab in labels:
                lab = "view" if lab == "unknown" else lab.replace("-", "_")
                seen[lab] = seen.get(lab, 0) + 1
                names.append(lab if seen[lab] == 1 else f"{lab}{seen[lab]}")
    views = {}
    out_dir = home / "prepared" / rid
    for i, (name, m) in enumerate(zip(names, view_masks)):
        box = ri.bbox(m)
        x0, y0, x1, y1 = box
        pad = max(2, int(0.02 * (y1 - y0)))
        cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        crop = rgba[cy0:cy1, cx0:cx1].copy()
        cm = m[cy0:cy1, cx0:cx1]
        crop[..., 3] = np.where(cm, crop[..., 3], 0)
        v = {"box": box, "offset": [cx0, cy0], "status": (kept.get(name, {}).get("status") or "proposed"),
             "height_px": y1 - y0}
        if poses:
            p = poses[i]
            v.update({k: p[k] for k in ("label", "yaw", "faces", "figure_score", "face_conf", "ear_conf") if k in p})
            if p["figure_score"] < FIGURE_SCORE:
                flags.append({"kind": "low_pose", "view": name, "severity": "warn", "value": p["figure_score"],
                              "detail": "the pose detector finds little of a body (%.2f): legs or arms may be "
                                        "covered, or this is not a figure" % p["figure_score"]})
            pts = [[q[0] - cx0, q[1] - cy0, q[2]] for q in p["points"]]
            v["parts"] = visible_parts(pts)
            fb = face_box(pts)
            if fb is not None:
                v["face_px"] = int(round(fb[3] - fb[1]))
            (out_dir).mkdir(parents=True, exist_ok=True)
            (out_dir / f"{name}.pose.json").write_text(json.dumps({"points": pts, "people": p.get("people")}) + "\n")
        flags += _view_flags(doc, rid, name, crop, cm, rgba, m, box, v, max_cast=max_cast, min_sharpness=min_sharpness,
                             min_figure_px=min_figure_px, upscalers=upscalers)
        corrected = next((f for f in flags if f.get("view") == name and f["kind"] == "colour_cast" and f.get("corrected")), None)
        if corrected:
            crop = ri.correct_cast(crop, cm, corrected["cast"])
        v["file"] = str(Path(_save(crop, out_dir / f"{name}.png")).relative_to(home))
        if ask:
            flags += _ask_flags(name, home / v["file"], v, ri.cut_off(m), ask_fn,
                                sorted({r["role"] for r in _roles_of(doc, rid, name)}))
        views[name] = v
    ref["views"] = views
    ref["flags"] = flags
    ref["prepare"] = {"background": background, "split": split, "size": [w, h]}
    _split_preview(rgba, views, flags, out_dir / "split.png")
    return {"views": {n: {k: v.get(k) for k in ("label", "box", "figure_score")} for n, v in views.items()},
            "split_ok": not problems, "split_problems": problems,
            "flags": [f["kind"] + (":" + f["view"] if f.get("view") else "") for f in flags if f["severity"] != "info"]}


def _view_flags(doc, rid, name, crop, cm, rgba, m, box, v, *, max_cast, min_sharpness, min_figure_px, upscalers):
    flags = []
    roles = _roles_of(doc, rid, name)
    role_names = sorted({r["role"] for r in roles})
    edges = ri.cut_off(m)
    if edges:
        parts = {"bottom": "feet and lower legs", "top": "top of the head", "left": "the left side",
                 "right": "the right side"}
        needs = [r for r in role_names if r in ("proportions", "body_shape", "pose", "outfit", "accessories")]
        flags.append({"kind": "cut_off", "view": name, "edges": edges, "severity": "warn" if needs else "info",
                      "detail": "figure runs off the image at the %s: %s not shown" % (
                          ", ".join(edges), ", ".join(parts[e] for e in edges))
                      + (f"; roles that need the whole figure: {', '.join(needs)}" if needs else "; no role here needs them")})
    vis = v.get("parts") or {}
    needs = [r for r in role_names if r in WHOLE_FIGURE]
    if vis and not edges:
        for part, label in (("feet", "feet"), ("hands", "hands")):
            if not vis.get(part):
                flags.append({"kind": "hidden", "view": name, "part": part, "severity": "warn" if needs else "info",
                              "detail": f"{label} not found by the pose detector (confidence {vis['conf'][part if part != 'feet' else 'ankles']}); "
                                        "hidden (behind a skirt, hair or object) or not drawn"})
    cast = ri.colour_cast(crop, cm)
    if cast.get("cast") is not None and cast["magnitude"] > max_cast:
        readers = [r for r in role_names if r in refbrief.COLOUR_ROLES]
        flags.append({"kind": "colour_cast", "view": name, "cast": cast["cast"], "magnitude": cast["magnitude"],
                      "severity": "warn", "corrected": not readers,
                      "detail": "neutral pixels sit at a*=%.1f b*=%.1f" % tuple(cast["cast"])
                      + (f"; not corrected because {', '.join(readers)} read colour from it" if readers
                         else "; corrected (no colour role uses this image)")})
    sharp = ri.sharpness(crop, cm)
    v["sharpness"] = sharp["ratio"]
    if sharp["ratio"] is not None and sharp["ratio"] < min_sharpness:
        flags.append({"kind": "soft", "view": name, "value": sharp["ratio"], "limit": min_sharpness, "severity": "warn",
                      "detail": "little detail at pixel scale: blurred or enlarged from a smaller image"})
    height = box[3] - box[1]
    for r in roles:
        need = MIN_PX.get(r["role"], 0)
        have = height
        if r["role"] in ("face", "expression"):
            have = v.get("face_px") or height
        if isinstance(r.get("region"), list):
            have = min(r["region"][2] - r["region"][0], r["region"][3] - r["region"][1])
        if r["role"] in ("proportions", "body_shape", "pose", "outfit", "accessories"):
            need = max(need, min_figure_px)
        if have < need:
            ups = upscalers if upscalers is not None else staged_upscalers()
            style = doc["references"][rid].get("style", "")
            suitable = [u for u in ups if style and style in UPSCALER_SUITS.get(u, ())]
            flags.append({"kind": "small", "view": name, "role": r["id"], "have_px": int(have), "need_px": need,
                          "severity": "warn", "scale": round(need / max(have, 1), 2),
                          "upscalers": ups, "suitable": suitable,
                          "detail": f"{r['role']} needs {need} px, region has {int(have)} px; "
                          + (f"enlarge x{need / max(have, 1):.1f} with {suitable[0]}" if suitable else
                             ("no upscaler measured as suitable for this style; staged: " + ", ".join(ups) if ups
                              else "no upscaler staged"))})
    return flags


WHOLE_FIGURE = ("proportions", "body_shape", "pose", "outfit", "accessories")


def _ask_flags(name, path, v, edges, ask_fn, role_names=()):
    ans = ask_view(path, ask_fn)
    v["asked"] = ans
    out = []
    if ans.get("text") is True:
        out.append({"kind": "text", "view": name, "severity": "warn",
                    "detail": f"vision reviewer sees text or a watermark: {ans.get('text_what', '')}"})
    needs = [r for r in role_names if r in WHOLE_FIGURE]
    for part, key in (("feet", "feet_visible"), ("hands", "hands_visible")):
        if ans.get(key) is False and not edges:
            out.append({"kind": "hidden", "view": name, "part": part, "severity": "warn" if needs else "info",
                        "by": "vision reviewer",
                        "detail": f"vision reviewer: {part} not visible (hidden behind clothing, hair or an object)"
                        + (f"; needed by {', '.join(needs)}" if needs else "; no role here needs them")})
    return out


def _split_preview(rgba, views, flags, path):
    from PIL import ImageDraw

    im = Image.fromarray(rgba).convert("RGBA")
    flat = Image.new("RGBA", im.size, (255, 255, 255, 255))
    flat.alpha_composite(im)
    d = ImageDraw.Draw(flat)
    lw = max(2, im.size[1] // 300)
    for name, v in views.items():
        d.rectangle(v["box"], outline=(20, 110, 220), width=lw)
        d.text((v["box"][0] + lw, v["box"][1] + lw), name, fill=(20, 110, 220))
    for f in flags:
        if "box" in f:
            d.rectangle(f["box"], outline=(220, 60, 40), width=lw)
            d.text((f["box"][0] + lw, f["box"][1] + lw), f["kind"], fill=(220, 60, 40))
    path.parent.mkdir(parents=True, exist_ok=True)
    flat.convert("RGB").save(path)


# ---------------------------------------------------------------- extract


def _view_of(doc, role):
    ref = doc["references"][role["ref"]]
    views = ref.get("views") or {}
    if not views:
        raise ValueError(f"Reference {role['ref']} is not prepared; run ./art brief prepare first")
    name = role.get("view")
    if name is None:
        if len(views) != 1:
            raise ValueError(f"Role {role['id']}: {role['ref']} has views {', '.join(views)}; set the role's view")
        name = next(iter(views))
    return name, views[name]


def _phrases(role) -> dict:
    """SAM 3 phrases a role needs: {element name: [phrases]}."""
    kind, items = role["role"], role.get("items") or []
    ignore = set(role.get("ignore") or [])
    out = {}
    if kind in ("hair", "colours", "body_shape", "art_style", "render_look"):
        out["hair"] = HAIR_PHRASES + (items if kind == "hair" else [])
    if kind in ("skin_tone", "colours", "lighting"):
        out["skin"] = ["skin"]
    if kind in ("face", "expression", "art_style", "render_look", "lighting"):
        out["face"] = ["face"]
    if kind in ("outfit", "accessories", "colours"):
        extra = role.get("item_phrases") or {}
        for it in items:
            if kind != "colours" or it not in ("hair", "skin"):
                out[it] = [it] + [p for p in extra.get(it, []) if p != it]
    return {k: v for k, v in out.items() if k not in ignore}


def run_masks(jobs: dict, home: Path, predictor=None, scores: dict | None = None) -> dict:
    """One `segment` batch for every view: {(ref, view): {element: mask bool array}}.

    With `scores`, also fills {(ref, view): {element: best score}}."""
    import segment

    return segment.segment_phrase_map(
        jobs,
        lambda key: home / "extract" / key[0] / key[1] / "sam3",
        engine="sam3",
        threshold=0.5,  # the detection threshold these checks were calibrated with
        predictor=predictor,
        scores=scores,
        priority=1,
    )


def extract(folder, refs=(), *, masks="sam3", pose=True, describe=False, predictor=None, pose_fn=None,
            describe_fn=None, element_masks=None) -> dict:
    """Targets per role. `element_masks` ({(ref, view): {element: mask}}) reuses an earlier SAM 3 batch."""
    doc = refbrief.load(folder)
    home = _home(folder)
    roles = [r for r in doc["roles"] if r["status"] != "rejected" and (not refs or r["ref"] in refs)]
    jobs = {}
    for r in roles:
        name, v = _view_of(doc, r)
        key = (r["ref"], name)
        image, els = jobs.setdefault(key, (home / v["file"], {}))
        for k, ph in _phrases(r).items():
            els.setdefault(k, [])
            els[k] += [p for p in ph if p not in els[k]]
    if element_masks is None:
        element_masks = run_masks(jobs, home, predictor) if masks == "sam3" else {}
    targets = doc.setdefault("targets", {})
    for r in roles:
        name, v = _view_of(doc, r)
        rgba = _rgba(home / v["file"])
        fg = rgba[..., 3] >= 128
        region = _region_mask(r, v, fg)
        els = {k: m & region for k, m in element_masks.get((r["ref"], name), {}).items()}
        for item, box in (r.get("item_regions") or {}).items():
            # A marked box limits an item's mask (SAM 3 merged it with a neighbour), or stands in
            # for it on the figure when SAM 3 found nothing.
            inside = _region_mask({"region": box}, v, fg)
            seg = els.get(item)
            els[item] = (seg if seg is not None and (seg & inside).any() else fg) & inside
        pts = _load_pose(home, r["ref"], name) if pose else []
        out_dir = home / "extract" / r["ref"] / name / r["id"]
        t = {"role": r["role"], "ref": r["ref"], "view": name, "status": "proposed", "priority": r["priority"],
             "files": {}, "values": {}}
        _extract_role(r, rgba, region, els, pts, out_dir, t, home)
        prev = ((targets.get(r["id"]) or {}).get("values") or {}).get("description")
        keep = prev and (not describe or prev.get("status") in ("approved", "corrected"))
        if keep:   # a corrected description survives re-extraction; --describe does not overwrite it
            t["values"]["description"] = prev
        elif describe and r["role"] in ("art_style", "render_look", "expression", "lighting"):
            t["values"]["description"] = _describe(r["role"], t, home, describe_fn)
        for item in r.get("item_regions") or {}:
            rec = (t["values"].get("items") or {}).get(item)
            if rec is not None:
                rec["region"] = "marked box"
        targets[r["id"]] = t
    refbrief.save(folder, doc)
    return {"ok": True, "targets": {k: {"role": v["role"], "values": sorted(v["values"]), "files": len(v["files"])}
                                    for k, v in targets.items() if not refs or v["ref"] in refs}}


def _region_mask(role, view, fg):
    reg = role.get("region", "figure")
    if isinstance(reg, list):
        ox, oy = view["offset"]
        m = np.zeros_like(fg)
        x0, y0, x1, y1 = reg[0] - ox, reg[1] - oy, reg[2] - ox, reg[3] - oy
        m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
        return m & fg
    return fg


def _load_pose(home, rid, view):
    p = home / "prepared" / rid / f"{view}.pose.json"
    return json.loads(p.read_text())["points"] if p.is_file() else []


def _crop(rgba, mask, path, pad=0.04, home=None) -> str | None:
    box = ri.bbox(mask)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    p = int(pad * max(x1 - x0, y1 - y0)) + 2
    h, w = mask.shape
    x0, y0, x1, y1 = max(0, x0 - p), max(0, y0 - p), min(w, x1 + p), min(h, y1 + p)
    sub = rgba[y0:y1, x0:x1].copy()
    sub[..., 3] = np.where(mask[y0:y1, x0:x1], sub[..., 3], (sub[..., 3] * 0.25).astype(np.uint8))
    saved = Path(_save(sub, path))
    return str(saved.relative_to(home)) if home else str(saved)


def _box_crop(rgba, box, path, home) -> str:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    h, w = rgba.shape[:2]
    sub = rgba[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    return str(Path(_save(sub, path)).relative_to(home))


def face_box(points, fg=None):
    """Face box from the 68 face landmarks, widened to the forehead and ears; None when unseen."""
    if len(points) < 91:
        return None
    face = np.array([p for p in points[23:91] if p[2] >= 0.3])
    if len(face) < 20:
        return None
    x0, y0 = face[:, 0].min(), face[:, 1].min()
    x1, y1 = face[:, 0].max(), face[:, 1].max()
    w, h = x1 - x0, y1 - y0
    return [x0 - 0.25 * w, y0 - 0.55 * h, x1 + 0.25 * w, y1 + 0.12 * h]


def _hand_box(points, idx):
    """A box around one hand's points, or None when they are unseen or not where a hand can be:
    the hand must lie farther from its shoulder than the elbow does (DWPose once put a hand
    hidden in a long sleeve on the shoulder)."""
    if len(points) <= max(idx):
        return None
    hand = np.array([points[i] for i in idx if points[i][2] >= 0.3])
    if len(hand) < 10:
        return None
    side = "l_" if idx[0] == L_HAND[0] else "r_"
    sh, el = _pt(points, side + "shoulder"), _pt(points, side + "elbow")
    centre = hand[:, :2].mean(0)
    if sh[2] >= 0.3 and el[2] >= 0.3:
        upper = np.hypot(el[0] - sh[0], el[1] - sh[1])
        if np.hypot(centre[0] - sh[0], centre[1] - sh[1]) < 1.2 * upper:
            return None
    x0, y0, x1, y1 = hand[:, 0].min(), hand[:, 1].min(), hand[:, 0].max(), hand[:, 1].max()
    s = max(x1 - x0, y1 - y0) * 0.7 + 4
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return [cx - s, cy - s, cx + s, cy + s]


def landmarks(points, box) -> dict:
    """Landmark heights as fractions of the figure height, measured from the top of the figure."""
    import refpose

    top, ground = box[1], box[3]
    hgt = max(1, ground - top)
    out = {}
    for name, pair in (("eye", ("l_eye", "r_eye")), ("shoulder", ("l_shoulder", "r_shoulder")), ("hip", ("l_hip", "r_hip")),
                       ("knee", ("l_knee", "r_knee")), ("ankle", ("l_ankle", "r_ankle"))):
        ys = [points[refpose.BODY[n]][1] for n in pair if points[refpose.BODY[n]][2] >= 0.3]
        if ys:
            out[name] = round((float(np.mean(ys)) - top) / hgt, 4)
    if len(points) > refpose.CHIN and points[refpose.CHIN][2] >= 0.3:
        out["chin"] = round((points[refpose.CHIN][1] - top) / hgt, 4)
    return out


def item_rows(els: dict, box) -> dict:
    """Top and bottom of every garment or item mask as fractions of the figure height.

    Item edges (a skirt hem, a boot top) are drawn on a design sheet at the same height in every
    view, so they are steadier proportion landmarks than pose points."""
    hgt = max(1, box[3] - box[1])
    out = {}
    for name, m in els.items():
        if name in ("hair", "skin", "face") or m is None or not m.any():
            continue
        rows = np.nonzero(m.any(1))[0]
        out[name] = [round((float(rows[0]) - box[1]) / hgt, 4), round((float(rows[-1] + 1) - box[1]) / hgt, 4)]
    return out


def edge_ratio_difference(rows: dict, key_rows: dict, *, low: float = 0.05, high: float = 0.95) -> dict:
    """Compare item edges of two views of one design (for grading against an answer key).

    Each edge at height e (fraction from the top; ground at 1) splits the figure in the ratio
    (1 - e) / e. A figure with longer legs or a longer torso changes these ratios by the same
    relative amount, while edges that slant in profile (a hem, a boot top) move them only a few
    percent. Returns the relative difference per edge and the median."""
    def ratios(r):
        return {f"{i} {side}": (1 - e) / e for i, (top, bottom) in r.items()
                for side, e in (("top", top), ("bottom", bottom)) if low < e < high}
    a, b = ratios(rows), ratios(key_rows)
    diff = {k: round(abs(a[k] / b[k] - 1), 4) for k in a if k in b}
    return {"edges": diff, "median": round(float(np.median(list(diff.values()))), 4) if diff else None}


def _extract_role(r, rgba, region, els, pts, out_dir, t, home):
    kind = r["role"]
    fg = region
    box = ri.bbox(fg) or [0, 0, rgba.shape[1], rgba.shape[0]]
    vals, files = t["values"], t["files"]
    rgb = rgba[..., :3]
    ignore = set(r.get("ignore") or [])
    if kind in ("colours", "outfit", "accessories"):
        names = [n for n in (r.get("items") or []) if n not in ignore]
        if kind == "colours":
            names = [n for n in ["hair", "skin"] + names if n in els and n not in ignore]
            names = list(dict.fromkeys(names))
        items = {}
        for n in names:
            m = els.get(n)
            if m is None or not m.any():
                items[n] = {"found": False}
                continue
            sw = ri.swatches(rgb, m & fg)
            items[n] = {"found": True, "box": ri.bbox(m), "share": round(float(m.sum() / max(1, fg.sum())), 4),
                        "swatches": sw, "base": sw[0]["hex"] if sw else None}
            files[f"item:{n}"] = _crop(rgba, m, out_dir / f"item_{_safe(n)}.png", home=home)
            files[f"mask:{n}"] = str(Path(_save((m * 255).astype(np.uint8), out_dir / f"mask_{_safe(n)}.png")).relative_to(home))
        vals["items"] = items
        if kind == "colours" and not names:
            vals["figure_swatches"] = ri.swatches(rgb, fg, k=6, min_share=0.04)
    if kind == "hair":
        m = els.get("hair")
        if m is not None and m.any():
            sw = ri.swatches(rgb, m & fg)
            hb = ri.bbox(m)
            vals.update(swatches=sw, base=sw[0]["hex"] if sw else None,
                        length=round((hb[3] - box[1]) / max(1, box[3] - box[1]), 3),
                        share=round(float(m.sum() / max(1, fg.sum())), 4))
            files["crop"] = _crop(rgba, m, out_dir / "hair.png", home=home)
            files["mask"] = str(Path(_save((m * 255).astype(np.uint8), out_dir / "hair_mask.png")).relative_to(home))
        else:
            vals["found"] = False
    if kind == "skin_tone":
        m = els.get("skin")
        if m is not None and els.get("hair") is not None:
            m = m & ~els["hair"]
        if m is not None and m.any():
            sw = ri.swatches(rgb, m & fg, k=3)
            lit = max(sw, key=lambda s: s["lab"][0]) if sw else None
            vals.update(swatches=sw, base=sw[0]["hex"] if sw else None, lit=lit and lit["hex"],
                        lab=sw[0]["lab"] if sw else None, pixels=int(m.sum()))
            files["mask"] = str(Path(_save((m * 255).astype(np.uint8), out_dir / "skin_mask.png")).relative_to(home))
        else:
            vals["found"] = False
    if kind in ("face", "expression", "art_style", "render_look", "lighting"):
        fb = face_box(pts)
        if fb is None and els.get("face") is not None and els["face"].any():
            fb = ri.bbox(els["face"])
            vals["face_from"] = "sam3"
        elif fb is not None:
            vals["face_from"] = "pose"
        if fb is not None:
            vals["face_box"] = [int(round(v)) for v in fb]
            vals["face_px"] = int(round(fb[3] - fb[1]))
            files["face"] = _box_crop(rgba, fb, out_dir / "face.png", home)
    if kind in ("proportions", "body_shape", "pose") and pts:
        lm = landmarks(pts, box)
        vals["landmarks"] = lm
        if kind == "proportions":
            import refpose

            body = {n: (pts[i][0], pts[i][1]) for n, i in refpose.BODY.items() if pts[i][2] >= 0.3}
            chin = (pts[refpose.CHIN][0], pts[refpose.CHIN][1]) if pts[refpose.CHIN][2] >= 0.3 else None
            vals["proportions"] = refpose.fit_proportions({"body": body, "chin": chin}, box[1], box[3])
            vals["height_px"] = box[3] - box[1]
            vals["item_rows"] = item_rows(els, box)
        if kind == "body_shape":
            hgt = max(1, box[3] - box[1])
            rows = {}
            ys = {k: box[1] + v * hgt for k, v in lm.items()}
            if "shoulder" in ys and "hip" in ys:
                sh, hp = ys["shoulder"] + 0.01 * hgt, ys["hip"]
                rows.update(shoulder=sh, chest=sh + 0.3 * (hp - sh), waist=sh + 0.65 * (hp - sh), hip=hp)
            if "hip" in ys and "knee" in ys:
                rows.update(thigh=(ys["hip"] + ys["knee"]) / 2, knee=ys["knee"])
            if "knee" in ys and "ankle" in ys:
                rows.update(calf=ys["knee"] + 0.35 * (ys["ankle"] - ys["knee"]), ankle=ys["ankle"] - 0.02 * hgt)
            widths = ri.row_widths(fg, rows, exclude=els.get("hair"))
            vals["widths"] = {k: round(v / hgt, 4) for k, v in widths.items()}
            vals["rows"] = {k: round((y - box[1]) / hgt, 4) for k, y in rows.items()}
            vals["hair_excluded"] = els.get("hair") is not None
        if kind == "pose":
            vals["points"] = pts
            files["skeleton"] = _skeleton(rgba, pts, out_dir / "pose.png", home)
    if kind in ("art_style", "render_look"):
        crops = {}
        if "face_box" in vals:
            crops["face"] = files["face"]
        hm = els.get("hair")
        if hm is not None and hm.any():
            crops["hair"] = _detail_crop(rgba, hm, out_dir / "style_hair.png", home)
        for idx in (L_HAND, R_HAND):
            hb = _hand_box(pts, idx)
            if hb is not None and "hand" not in crops:
                crops["hand"] = _box_crop(rgba, hb, out_dir / "style_hand.png", home)
        if "hand" not in crops:
            vals["hand_crop"] = "no hand found where a hand can be; none proposed"
        cloth = fg & ~(hm if hm is not None else np.zeros_like(fg))
        if els.get("skin") is not None:
            cloth &= ~els["skin"]
        if cloth.any():
            crops["cloth"] = _detail_crop(rgba, cloth, out_dir / "style_cloth.png", home)
        files.update({f"style:{k}": v for k, v in crops.items()})
        vals["line"] = _line_stats(rgba, fg)
    if kind == "lighting":
        m = els.get("skin")
        if m is not None and m.any():
            lab = ri.srgb_to_lab(rgb)
            xs = np.nonzero(m)[1]
            mid = np.median(xs)
            left = m & (np.arange(m.shape[1])[None] < mid)
            right = m & (np.arange(m.shape[1])[None] >= mid)
            if left.any() and right.any():
                dl = float(np.median(lab[left][:, 0]) - np.median(lab[right][:, 0]))
                vals["key_side"] = "image-left" if dl > 2 else "image-right" if dl < -2 else "frontal or flat"
                vals["skin_l_left_minus_right"] = round(dl, 1)
            sw = ri.swatches(rgb, m, k=3)
            if sw:
                ls = [s["lab"][0] for s in sw]
                vals["skin_l_range"] = round(max(ls) - min(ls), 1)
    if kind == "notes":
        vals["note"] = r.get("note", "")


def _safe(name):
    import re

    return re.sub(r"[^a-z0-9_-]+", "_", name.lower()).strip("_")[:40] or "item"


def _detail_crop(rgba, mask, path, home, size=0.22):
    """A square crop where the mask has the most edges (strands, folds) for style reference."""
    import cv2

    g = cv2.cvtColor(np.ascontiguousarray(rgba[..., :3]), cv2.COLOR_RGB2GRAY).astype(np.float32)
    e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) * mask
    box = ri.bbox(mask)
    s = int(size * max(rgba.shape[:2]))
    s = max(32, min(s, box[2] - box[0], box[3] - box[1]) if box else s)
    integ = cv2.integral(e)
    best, at = -1.0, (box[0], box[1])
    step = max(4, s // 6)
    for y in range(box[1], max(box[1] + 1, box[3] - s + 1), step):
        for x in range(box[0], max(box[0] + 1, box[2] - s + 1), step):
            y1, x1 = min(y + s, e.shape[0]), min(x + s, e.shape[1])
            v = integ[y1, x1] - integ[y, x1] - integ[y1, x] + integ[y, x]
            if v > best:
                best, at = v, (x, y)
    return _box_crop(rgba, [at[0], at[1], at[0] + s, at[1] + s], path, home)


def _line_stats(rgba, fg):
    """Outline darkness and width: dark thin strokes at colour boundaries (line art) or none (painted)."""
    lab = ri.srgb_to_lab(rgba[..., :3])
    L = lab[..., 0]
    dark = fg & (L < 25)
    return {"dark_share": round(float(dark.sum() / max(1, fg.sum())), 4),
            "median_l": round(float(np.median(L[fg])), 1) if fg.any() else None}


def _skeleton(rgba, pts, path, home):
    from PIL import ImageDraw
    import refpose

    im = Image.fromarray(rgba).convert("RGBA")
    flat = Image.new("RGBA", im.size, (255, 255, 255, 255))
    flat.alpha_composite(im)
    flat = Image.blend(flat, Image.new("RGBA", im.size, (255, 255, 255, 255)), 0.55)
    d = ImageDraw.Draw(flat)
    B = refpose.BODY
    bones = [("l_shoulder", "r_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"),
             ("r_elbow", "r_wrist"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"), ("l_hip", "r_hip"),
             ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("nose", "l_eye"),
             ("nose", "r_eye")]
    w = max(2, im.size[1] // 200)
    for a, b in bones:
        pa, pb = pts[B[a]], pts[B[b]]
        if pa[2] >= 0.3 and pb[2] >= 0.3:
            col = (40, 120, 230) if a.startswith("l_") or b.startswith("l_") else (230, 90, 40)
            d.line([pa[0], pa[1], pb[0], pb[1]], fill=col, width=w)
    for i in list(L_HAND) + list(R_HAND):
        if i < len(pts) and pts[i][2] >= 0.3:
            d.ellipse([pts[i][0] - w, pts[i][1] - w, pts[i][0] + w, pts[i][1] + w], fill=(30, 160, 80))
    return str(Path(_save(np.asarray(flat.convert("RGB")), path)).relative_to(home))


def _describe(kind, t, home, describe_fn=None):
    """Short written description from the configured vision reviewer (marked proposed)."""
    import vlm_client

    prompts = {
        "art_style": "These crops come from one character illustration. In at most 60 words, describe only its art "
                     "style: line weight and colour, shading method (cel, soft, painted), eye drawing, hair rendering "
                     "and level of detail. No character names, no outfit description.",
        "render_look": "In at most 40 words, describe only the render look of these crops: flat or 3D, number of "
                       "shade steps, highlights, texture, edge softness. No character names.",
        "expression": "In at most 25 words, describe only the facial expression in this face crop (eyes, brows, "
                      "mouth). No character names.",
        "lighting": "In at most 30 words, describe only the lighting in this image: key light direction, contrast, "
                    "rim light, shadow colour. No character names.",
    }
    images = [home / f for k, f in t["files"].items() if f and (k.startswith("style:") or k == "face")][:4]
    if kind == "lighting" or not images:
        images = [home / f for f in t["files"].values() if f][:1]
    def ask(p, ims):
        with vlm_client.use_role("describe"):
            return vlm_client.ask(p, ims)

    fn = describe_fn or ask
    try:
        text = fn(prompts[kind], images).strip()
    except Exception as exc:   # the description is optional; record why it is missing
        return {"text": None, "error": str(exc)[:200]}
    try:
        by = vlm_client.endpoint("describe")[1] if describe_fn is None else "vision reviewer"
    except RuntimeError:
        by = "vision reviewer"
    return {"text": text, "by": by, "status": "proposed"}


# ---------------------------------------------------------------- merge


VIEW_COVERAGE = {"front": (0,), "back": (180,), "left side": (90,), "right side": (270,),
                 "front three-quarter": (45, 315), "back three-quarter": (135, 225)}


def merge(folder, *, max_colour_de=10.0, max_proportion_diff=0.08) -> dict:
    doc = refbrief.load(folder)
    targets = doc.get("targets", {})
    roles = {r["id"]: r for r in doc["roles"] if r["status"] != "rejected"}
    conflicts, palette, merged = [], {}, {}
    # Colours: every source that measured an item's base colour.
    sources = {}
    for rid, t in targets.items():
        if rid not in roles:
            continue
        v = t["values"]
        if t["role"] in ("colours", "outfit", "accessories"):
            for item, rec in (v.get("items") or {}).items():
                if rec.get("found") and rec.get("swatches"):
                    sources.setdefault(item, []).append((rid, t, rec["swatches"][0]))
        if t["role"] == "hair" and v.get("swatches"):
            sources.setdefault("hair", []).append((rid, t, v["swatches"][0]))
        if t["role"] == "skin_tone" and v.get("swatches"):
            sources.setdefault("skin", []).append((rid, t, v["swatches"][0]))
    for item, src in sorted(sources.items()):
        src = sorted(src, key=lambda s: (s[1]["priority"], s[0]))
        pick = src[0]
        palette[item] = {"hex": pick[2]["hex"], "lab": pick[2]["lab"], "from": pick[0]}
        worst = max((float(ri.delta_e(a[2]["lab"], b[2]["lab"])), a, b) for i, a in enumerate(src) for b in src[i + 1:]) \
            if len(src) > 1 else None
        if worst and worst[0] > max_colour_de:
            tie = len(src) > 1 and src[0][1]["priority"] == src[1][1]["priority"]
            conflicts.append(_conflict(doc, f"colour:{item}", {s[0]: s[2]["hex"] for s in src},
                                       round(worst[0], 1), max_colour_de, pick, tie, "colour (CIEDE2000)"))
    # Proportions and body shape: numeric measures from more than one source.
    for kind, key in (("proportions", "proportions"), ("body_shape", "widths"), ("proportions", "landmarks")):
        src = sorted([(rid, t) for rid, t in targets.items() if rid in roles and t["role"] == kind and t["values"].get(key)],
                     key=lambda s: (s[1]["priority"], s[0]))
        if not src:
            continue
        merged.setdefault(kind, {})[key] = {"values": src[0][1]["values"][key], "from": src[0][0]}
        for name in src[0][1]["values"][key]:
            vals = {rid: t["values"][key][name] for rid, t in src if name in t["values"][key]}
            if len(vals) > 1:
                hi, lo = max(vals.values()), min(vals.values())
                rel = (hi - lo) / max(abs(hi), 1e-6)
                if rel > max_proportion_diff:
                    tie = src[0][1]["priority"] == src[1][1]["priority"]
                    conflicts.append(_conflict(doc, f"{kind}:{name}", vals, round(rel, 3), max_proportion_diff,
                                               (src[0][0], src[0][1]), tie, "relative difference"))
    # User facts that name a colour are checked against the pixels.
    for i, f in enumerate(doc.get("facts", [])):
        if f.get("colour") and f.get("item") in palette:
            rgb = [int(f["colour"][k:k + 2], 16) for k in (1, 3, 5)]
            de = float(ri.delta_e(ri.srgb_to_lab(np.array(rgb, np.uint8)), palette[f["item"]]["lab"]))
            if de > max_colour_de:
                conflicts.append({"topic": f"fact:{f['item']}", "values": {"note": f["colour"], palette[f["item"]]["from"]:
                                                                          palette[f["item"]]["hex"]},
                                  "difference": round(de, 1), "limit": max_colour_de,
                                  "decision": "use the image value until resolved",
                                  "reason": f"the fact '{f['text']}' disagrees with the measured {f['item']} colour; "
                                            "a note may describe another version of the design", "status": "open"})
    old = {c["topic"]: c for c in doc.get("conflicts", []) if c.get("status") in ("approved", "corrected")}
    doc["conflicts"] = [old.get(c["topic"], c) for c in conflicts]
    # A decided colour conflict sets the palette entry, whatever the priorities say.
    for c in doc["conflicts"]:
        kind, _, item = c["topic"].partition(":")
        use = c.get("use")
        if c.get("status") in ("approved", "corrected") and use and kind in ("colour", "fact") and item in palette:
            if use == "note":
                rgb = np.array([int(c["values"]["note"][k:k + 2], 16) for k in (1, 3, 5)], np.uint8)
                palette[item] = {"hex": c["values"]["note"], "lab": [round(float(x), 1) for x in ri.srgb_to_lab(rgb)],
                                 "from": "note"}
            else:
                pick = next((s for s in sources.get(item, []) if s[0] == use), None)
                if pick:
                    palette[item] = {"hex": pick[2]["hex"], "lab": pick[2]["lab"], "from": use}
    doc["gaps"] = gaps(doc)
    doc["merged"] = {"palette": palette, **merged,
                     "style_from": sorted({targets[r]["ref"] for r in targets if r in roles
                                           and targets[r]["role"] in refbrief.SINGLE_SOURCE})}
    refbrief.save(folder, doc)
    return {"ok": True, "palette": {k: v["hex"] for k, v in palette.items()},
            "conflicts": [{k: c[k] for k in ("topic", "decision", "status")} for c in doc["conflicts"]],
            "gaps": [g["what"] for g in doc["gaps"]]}


def _conflict(doc, topic, values, diff, limit, pick, tie, unit):
    if tie:
        return {"topic": topic, "values": values, "difference": diff, "limit": limit, "unit": unit,
                "decision": "reviewer decides (equal priority)", "reason": "sources have the same priority", "status": "open"}
    role = next(r for r in doc["roles"] if r["id"] == pick[0])
    return {"topic": topic, "values": values, "difference": diff, "limit": limit, "unit": unit,
            "decision": f"use {pick[0]}",
            "reason": f"{pick[0]} has priority {role['priority']} ({role['role']} on {role['ref']}"
                      + (f"/{role['view']}" if role.get("view") else "") + "), the highest among the sources",
            "status": "proposed"}


def gaps(doc) -> list[dict]:
    """What no usable reference shows, each with the brief's gap plan."""
    plan = doc.get("gap_plan") or refbrief.DEFAULT_GAP_PLAN
    held = {(a["ref"], a.get("view")) for a in doc.get("answer_keys", [])}
    out = []
    used_views = {}
    for r in doc["roles"]:
        if r["status"] == "rejected":
            continue
        ref = doc["references"][r["ref"]]
        for name, v in (ref.get("views") or {}).items():
            if r.get("view") in (None, name) and (r["ref"], name) not in held and (r["ref"], None) not in held:
                used_views.setdefault((r["ref"], name), (v, set()))[1].add(r["role"])
    shape_roles = {"outfit", "proportions", "body_shape", "pose", "hair"}
    yaws = {v.get("yaw") for (v, kinds) in used_views.values() if kinds & shape_roles}
    for label, options in VIEW_COVERAGE.items():
        if not yaws & set(options):
            out.append({"what": f"{label} view", "why": "no reference view at this angle is used by an outfit, "
                        "shape, pose or hair role", "plan": plan, "status": "open"})
    for part in ("feet", "hands", "face"):
        seen = [k for k, (v, kinds) in used_views.items() if (v.get("parts") or {}).get(part)]
        if not seen:
            out.append({"what": part, "why": f"no used view shows the {part} clearly (pose detector)", "plan": plan,
                        "status": "open"})
    for kind in refbrief.ROLES:
        if kind == "notes":
            continue
        if not any(r["role"] == kind and r["status"] != "rejected" for r in doc["roles"]):
            out.append({"what": kind.replace("_", " "), "why": "no reference has this role", "plan": plan,
                        "status": "open"})
    for rid, ref in doc["references"].items():
        for f in ref.get("flags", []):
            if f["kind"] in ("cut_off", "hidden") and f["severity"] == "warn":
                what = f"{rid}/{f.get('view')}: {f.get('part') or ', '.join(f.get('edges', []))}"
                same = next((g for g in out if g["what"] == what), None)
                if same:  # pose detector and reviewer both report it: one gap, both reasons
                    same["why"] += "; " + f["detail"]
                else:
                    out.append({"what": what, "why": f["detail"], "plan": plan, "status": "open"})
    return out
