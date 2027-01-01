"""One-call reference intake for callers (`./art brief intake`).

    ./art brief intake DIR IMAGE "NOTE" IMAGE "NOTE" ...   # or one --note for all images
    ./art brief intake DIR                                  # after a change: measure again, same summary

Runs init, add, prepare, roles, one SAM 3 batch, extract and merge, then prints a compact summary:
each image's proposed roles, the measured targets, conflicts and gaps, and every choice the caller
could change, each with its default and the exact command. Nothing in it needs anyone to look at an
image: roles come from the notes plus measurements (sheet split, view labels, SAM 3 items, colours,
proportions). Open conflicts get a default decision so `approve` is never refused. The board image
is for humans and is not rendered here. Vision-model calls happen only on request (`--ask`,
`--describe`) and are counted in `cost`.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import refbrief

# Garment and accessory phrases tried with SAM 3 when the note names no items. Each phrase is its own
# candidate; overlapping candidates are merged by `pick_items`. Generic: no character names.
OUTFIT_WORDS = ("shirt", "jacket", "coat", "dress", "skirt", "shorts", "pants", "sleeves", "gloves", "boots",
                "shoes", "socks", "necktie", "bow", "belt", "scarf", "cape", "vest")
ACCESSORY_WORDS = ("headset", "headphones", "hair ties", "hair ornament", "hat", "hair ribbon", "glasses",
                   "earrings", "bag", "armband", "choker", "necklace", "bracelet")
PROP_WORDS = ("held object",)   # anything carried: listed with the accessories; rename it with `edit`
MIN_SCORE = 0.4      # SAM 3 detection score for an item to count as present (calibrated in the report)
MIN_SHARE = 0.003    # item pixels over figure pixels
MIN_SHARE_ACCESSORY = 0.001   # jewellery and other small accessories
MAX_SHARE = 0.6      # a "garment" covering more than this is the whole figure, not an item
SAME_ITEM_IOU = 0.6  # two phrases whose masks overlap this much name one item: keep the higher score

# Note words -> roles. Matching is on whole words or word starts.
ROLE_WORDS = {
    "art_style": ("style", "art", "drawing", "linework", "line art"),
    "render_look": ("style", "render", "shading", "look"),
    "lighting": ("lighting", "light"),
    "outfit": ("outfit", "costume", "clothes", "clothing", "wardrobe", "garment"),
    "accessories": ("outfit", "costume", "accessor"),
    "colours": ("outfit", "costume", "colour", "color", "palette"),
    "hair": ("hair",),
    "face": ("face",),
    "skin_tone": ("skin",),
    "expression": ("expression", "smile"),
    "pose": ("pose",),
    "proportions": ("proportion", "body", "build", "figure"),
    "body_shape": ("body", "build", "shape", "figure"),
}
NEGATE = re.compile(r"\b(?:not|no|ignore|except|without|never)\b\s+(?:the\s+|its\s+|their\s+)?([a-z ]+)")
DESIGN_ROLES = ("outfit", "accessories", "colours", "hair", "face", "skin_tone", "proportions", "body_shape", "pose")
STYLE_ROLES = ("art_style", "render_look", "lighting")
BACK_ROLES = ("outfit",)   # roles a sheet's back view gives by default


START = './art brief intake DIR IMAGE "NOTE" [IMAGE "NOTE" ...] [--approve agent]'


def readiness() -> dict:
    """What intake needs on this machine (`./art doctor --job brief`): file checks only, no model loads."""
    import element_masks
    import refpose

    checks = {}
    for name, find in (("sam3_weights", element_masks.find_sam3_weights), ("sam3_code", element_masks.find_sam3_code),
                       ("pose_detector", lambda: refpose.find("yolox_l.onnx")),
                       ("pose_keypoints", lambda: refpose.find("dw-ll_ucoco_384.onnx"))):
        try:
            checks[name] = str(find())
        except (OSError, ValueError) as exc:
            checks[name] = f"missing: {exc}"
    missing = sorted(k for k, v in checks.items() if v.startswith("missing"))
    out = {"ok": True, "job": "brief", "ready": not missing, "checks": checks, "start": START}
    if missing:
        out["missing"] = missing
        out["effect"] = "intake stops at the step that needs the file and names it"
    out["note"] = "Nothing else to check: run the start command; intake reports anything missing itself."
    return out


def note_roles(note: str) -> dict:
    """{'roles': [...], 'ignore': [...], 'only': bool, 'hold_out': [view words]} from a plain note."""
    text = " " + (note or "").lower() + " "
    neg = set()
    for m in NEGATE.finditer(text):
        words = m.group(1).split()[:3]
        for role, keys in ROLE_WORDS.items():
            if any(w.startswith(k) for w in words for k in keys if " " not in k):
                neg.add(role)
    pos = set()
    clean = NEGATE.sub(" ", text)
    for role, keys in ROLE_WORDS.items():
        for k in keys:
            if re.search(r"\b" + re.escape(k), clean):
                pos.add(role)
    if "art_style" in pos and not re.search(r"\bstyle\b|\bdrawing\b|\blinework\b|\bline art\b", clean):
        pos.discard("art_style")   # "art" alone (e.g. "the art") is not a style claim
    if "art_style" in pos:
        pos.add("render_look")
    hold = [v for v in ("side", "back", "three-quarter", "front")
            if re.search(r"\b(?:hold|held|answer key|grade)\b[^.;]*\b" + v, text)]
    return {"roles": sorted(pos - neg), "ignore": sorted(neg), "only": bool(re.search(r"\bonly\b", text)),
            "hold_out": hold}


def _split_global(note: str, refs: dict) -> dict:
    """One note for all images -> a note per reference, by clause. 'sheet' means the multi-view image,
    'other' the rest; a file name or reference ID names that image."""
    out = {rid: [] for rid in refs}
    sheets = [r for r, v in refs.items() if len(v.get("views") or {}) > 1]
    aliases = {}
    for rid, ref in refs.items():
        source = Path(ref.get("source") or "")
        aliases[rid] = {name.casefold() for name in (rid, source.name, source.stem) if name}
    claimed = set()
    for clause in re.split(r";|\.(?=\s|$)|,\s*(?:and\s+)?|\s+and\s+", note or ""):
        c = clause.strip().casefold()
        if not c:
            continue
        named = [rid for rid, names in aliases.items()
                 if any(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", c) for name in names)]
        if not named and re.search(r"\bsheet\b", c):
            named = sheets
        if not named and re.search(r"\b(other|second|remaining|rest)\b", c):
            named = [r for r in refs if r not in claimed and r not in sheets] or [r for r in refs if r not in claimed]
        claimed.update(named)
        for r in named or refs:
            out[r].append(clause.strip())
    return {r: "; ".join(p) for r, p in out.items()}


def _front(views: dict) -> str | None:
    fronts = [n for n, v in views.items() if v.get("label") == "front"]
    pool = fronts or list(views)
    return max(pool, key=lambda n: views[n].get("figure_score") or 0) if pool else None


def plan_roles(doc: dict, notes: dict) -> dict:
    """Roles, answer keys and the reason for each, from the notes and the measured views."""
    refs = doc["references"]
    parsed = {rid: note_roles(notes.get(rid, "")) for rid in refs}
    sheets = [r for r in refs if len(refs[r].get("views") or {}) > 1]
    claims = {}   # role -> [ref]
    for rid, p in parsed.items():
        for role in p["roles"]:
            claims.setdefault(role, []).append(rid)
    design = (claims.get("outfit") or sheets or [r for r in refs if r not in claims.get("art_style", [])]
              or list(refs))[0]
    style = (claims.get("art_style") or [r for r in refs if r != design] or [design])[0]
    roles, why, keys = [], {}, []

    def add(rid, role, view, reason, priority=1):
        if role in parsed[rid]["ignore"]:
            return
        rid_ = f"{rid}-{role}" + (f"-{view}" if view and len(refs[rid].get("views") or {}) > 1 else "")
        roles.append({"id": rid_, "role": role, "ref": rid,
                      "view": view if len(refs[rid].get("views") or {}) > 1 else None, "priority": priority})
        why[rid_] = reason

    for rid in refs:
        views = refs[rid].get("views") or {}
        front = _front(views)
        own = set(parsed[rid]["roles"])
        if not parsed[rid]["only"]:
            if rid == style:
                own |= {"art_style", "render_look"}
            if rid == design:
                own.add("outfit")
        mine = sorted(own)
        defaults = []
        if rid == design and not parsed[rid]["only"]:
            defaults = [r for r in DESIGN_ROLES if r not in own and r not in claims]
        if rid == style and not parsed[rid]["only"]:
            defaults += [r for r in ("lighting",) if r not in own and r not in claims]
        for role in mine:
            if role in STYLE_ROLES and role != "lighting" and rid != style:
                continue  # style comes from one image only
            add(rid, role, front, "note" if role in parsed[rid]["roles"] else "default: " + (
                "style source" if role in STYLE_ROLES else "design source"),
                priority=1 if rid in (design, style) or role in parsed[rid]["roles"] else 2)
        for role in defaults:
            add(rid, role, front, "default: design source" if rid == design else "default: style source",
                priority=1 if rid == design else 2)
        if len(views) > 1:
            held = parsed[rid]["hold_out"]
            for name, v in views.items():
                if name == front:
                    continue
                label = v.get("label") or ""
                if label in held or (label != "back" and not held) or (label == "back" and "back" in held):
                    keys.append({"ref": rid, "view": name, "use": "grade generated views; never a generation input"})
                    why[f"{rid}/{name}"] = "default: answer key (a sheet's side or extra view)" if label not in held \
                        else "note: held out"
                elif label == "back" and "outfit" in own:
                    for role in BACK_ROLES:
                        add(rid, role, name, "default: back of the outfit")
    return {"roles": roles, "answer_keys": keys, "why": why, "design": design, "style": style}


FAMILIES = {"footwear": ("boots", "shoes", "socks"), "top": ("shirt", "vest", "jacket", "coat"),
            "hair accessory": ("hair ties", "hair ornament", "hair ribbon"), "head": ("headset", "headphones"),
            "neck": ("choker", "necklace")}
PART_INSIDE = 0.7    # share of a candidate inside a kept item of the same colour: a part of it
SAME_COLOUR_DE = 12  # CIEDE2000 between base colours for "same colour"


def _family(name):
    return next((f for f, names in FAMILIES.items() if name in names), None)


def pick_items(found: dict, scores: dict, fg_pixels: int, rgb=None, height: int | None = None) -> dict:
    """Items present on a view from the SAM 3 sweep: {outfit, accessories, scores, dropped}.

    Supplies the humanoid outfit/accessory caller vocabulary and family rules to `segment.sweep_vocabulary`."""
    import refbrief_image as ri
    import segment

    vocab_all = OUTFIT_WORDS + ACCESSORY_WORDS + PROP_WORDS
    res = segment.sweep_vocabulary(
        found,
        scores,
        fg_pixels,
        vocabulary=vocab_all,
        rgb=rgb,
        height=height,
        min_score=MIN_SCORE,
        min_share=MIN_SHARE,
        min_share_by_name={w: MIN_SHARE_ACCESSORY for w in ACCESSORY_WORDS + PROP_WORDS},
        max_share=MAX_SHARE,
        same_item_iou=SAME_ITEM_IOU,
        part_inside=PART_INSIDE,
        same_colour_de=SAME_COLOUR_DE,
        families=FAMILIES,
        superset_exclusions=[("dress", ("skirt",), FAMILIES["top"], "top and skirt found")],
        merged_renames=[("footwear", 0.12, "boots", "renamed boots (merged footwear taller than a shoe)")],
        swatch_fn=lambda rgb_a, m_a: (sw[0]["lab"] if (sw := ri.swatches(rgb_a, m_a, k=3)) else None),
    )
    return {
        "outfit": [n for n in res["kept"] if n in OUTFIT_WORDS],
        "accessories": [n for n in res["kept"] if n not in OUTFIT_WORDS],
        "scores": res["scores"],
        "merged": res["merged"],
        "dropped": res["dropped"],
        "masks": res["masks"],
    }


# Generic phrases swept only to name what no item covers (never items themselves).
HINT_WORDS = ("headwear", "jewelry")
BODY_PARTS = ("hair", "skin", "face")   # covered by their own roles, never "unnamed"
MIN_UNNAMED = 0.01   # share of the figure a region needs before it is reported as unnamed
ENCLOSED_DE = 6.0    # Lab distance to the backdrop colour under which a region is probably enclosed backdrop
HUMANOID_ZONES = ((0.18, "head"), (0.50, "upper body"), (0.85, "legs"), (1.01, "feet"))


def unnamed_regions(fg, claimed, rgb=None, hand_points=(), candidates=None, limit=3, background=None) -> list:
    """Parts of the figure no item or body mask covers, largest first: [{box, share, colour, where, at_hand, maybe}].

    Delegates to `segment.unnamed_regions` with humanoid vertical zone bands and hand keypoint anchors."""
    import refbrief_image as ri
    import segment

    return segment.unnamed_regions(
        fg,
        claimed,
        rgb,
        anchor_points=hand_points,
        candidates=candidates,
        limit=limit,
        background=background,
        min_share=MIN_UNNAMED,
        enclosed_de=ENCLOSED_DE,
        zones=HUMANOID_ZONES,
        swatch_fn=lambda rgb_a, reg_a: ri.swatches(rgb_a, reg_a, k=2),
    )


def _set_items(doc, plan_items):
    """Give outfit/accessories/colours roles their items; a back view keeps the front items it shows."""
    for r in doc["roles"]:
        key = (r["ref"], r.get("view"))
        got = plan_items.get(key)
        if not got or r.get("items"):
            continue
        if r["role"] == "outfit":
            r["items"] = got["outfit"]
        elif r["role"] == "accessories":
            r["items"] = got["accessories"]
        elif r["role"] == "colours":
            r["items"] = got["outfit"] + got["accessories"]


def _progress(step, **fields):
    """One compact JSON line on stderr, so a caller whose shell times out still sees where it stopped."""
    print(json.dumps({"progress": step, **fields}, separators=(",", ":")), file=sys.stderr, flush=True)


def intake(folder, pairs=(), *, note_all="", name=None, items=None, ask=False, describe=False, approve=None,
           predictor=None, pose_fn=None) -> dict:
    """Build (or refresh) a brief in one call and return the compact summary."""
    import numpy as np
    import refbrief_steps as rs

    t0 = time.time()
    folder_p = refbrief.brief_path(folder).parent
    vlm = {"calls": 0}
    if pairs:
        if refbrief.brief_path(folder).exists() and refbrief.load(folder)["references"]:
            raise ValueError(f"{folder} already has references. Run ./art brief intake {folder} (no images) to "
                             "measure again, or give a new folder")
        refbrief.init(folder, name=name)
        notes = {}
        for image, note in pairs:
            stem = re.sub(r"[^a-z0-9]+", "_", Path(image).stem.lower()).strip("_")[:40].strip("_") or "ref"
            rid, k = stem, 2
            while rid in refbrief.load(folder)["references"]:
                rid, k = f"{stem}_{k}", k + 1
            refbrief.add(folder, image, ref_id=rid, note=note or note_all or "no note: roles by default",
                         licence=None)
            notes[rid] = note
        doc = refbrief.load(folder)
        doc["intake_pending"] = {"notes": notes, "note_all": note_all, "items": items, "ask": ask}
        refbrief.save(folder, doc)
    doc = refbrief.load(folder)
    if (pending := doc.get("intake_pending")) and "notes" in pending:
        notes, note_all = pending["notes"], pending["note_all"]
        items = items or pending["items"]
        ask = ask or pending["ask"]
        _progress("prepare", images=len(notes))
        prep = rs.prepare(folder, pose_fn=pose_fn, ask=ask)
        if ask:
            vlm["calls"] += sum(len(r["views"]) for r in prep["references"].values())
        doc = refbrief.load(folder)
        if note_all:
            common_notes = _split_global(note_all, doc["references"])
            notes = {rid: note or common_notes[rid] for rid, note in notes.items()}
        plan = plan_roles(doc, notes)
        doc["roles"] = [refbrief.parse_role(dict(r, by="agent"), r["ref"], i) for i, r in enumerate(plan["roles"])]
        doc["answer_keys"] = plan["answer_keys"]
        doc["intake"] = {"why": plan["why"], "design": plan["design"], "style": plan["style"],
                         "notes": notes, "note_all": note_all}
        doc["intake"]["items_from"] = "--items" if items else "SAM 3 sweep"
        if items:
            for r in doc["roles"]:
                if r["role"] in ("outfit", "colours") and r["ref"] == plan["design"]:
                    r["items"] = [i for i in items if i not in ACCESSORY_WORDS + PROP_WORDS]
                if r["role"] == "accessories" and r["ref"] == plan["design"]:
                    r["items"] = [i for i in items if i in ACCESSORY_WORDS + PROP_WORDS]
        doc["intake_pending"] = {"prepare_roles": True}
        refbrief.save(folder, doc)
    if doc.get("intake_pending", {}).get("prepare_roles"):
        rs.prepare(folder, pose_fn=pose_fn)
        doc = refbrief.load(folder)
        doc.pop("intake_pending")
        refbrief.save(folder, doc)
    home = folder_p
    # One SAM 3 batch: every role's phrases, plus the item sweep on views whose item roles name none.
    jobs, sweep, item_views = {}, set(), set()
    for r in doc["roles"]:
        if r["status"] == "rejected":
            continue
        vname, v = rs._view_of(doc, r)
        key = (r["ref"], vname)
        image, els = jobs.setdefault(key, (home / v["file"], {}))
        for k, ph in rs._phrases(r).items():
            els.setdefault(k, [])
            els[k] += [p for p in ph if p not in els[k]]
        if r["role"] in ("outfit", "accessories"):
            item_views.add(key)
            els.setdefault("hair", list(rs.HAIR_PHRASES))
            for w in ("skin", "face"):
                els.setdefault(w, [w])
        if r["role"] in ("outfit", "accessories", "colours") and not r.get("items"):
            sweep.add(key)
            for w in OUTFIT_WORDS + ACCESSORY_WORDS + PROP_WORDS + HINT_WORDS:
                els.setdefault(w, [w])
    scores = {}
    _progress("sam3", views=len(jobs), note="waits for the shared GPU queue; if interrupted, run "
              f"./art brief intake {folder_p} to continue (roles are saved)")
    masks = rs.run_masks(jobs, home, predictor, scores=scores)
    _progress("extract")
    found_items = {}
    for key in sweep:
        vname = key[1]
        rgba = rs._rgba(home / doc["references"][key[0]]["views"][vname]["file"])
        fg = rgba[..., 3] >= 128
        ys = np.nonzero(fg)[0]
        got = pick_items({k: m & fg for k, m in masks.get(key, {}).items()}, scores.get(key, {}), int(fg.sum()),
                         rgb=rgba[..., :3], height=int(ys.max() - ys.min() + 1) if ys.size else None)
        masks.setdefault(key, {}).update(got.pop("masks"))   # merged items measure their union
        found_items[key] = got
    # A back view lists the front's items it shows (the sweep runs on it too).
    plan_items = {}
    for (rid, vname), got in found_items.items():
        plan_items[(rid, vname)] = got
        if doc["references"][rid]["views"][vname].get("label") == "back":
            fr = next((g for (r2, v2), g in found_items.items() if r2 == rid and v2 != vname
                       and doc["references"][rid]["views"][v2].get("label") == "front"), None)
            if fr:   # the front's names, wherever SAM 3 returned a mask on the back
                on_back = {k for k, m in masks.get((rid, vname), {}).items() if m.any()}
                plan_items[(rid, vname)] = dict(got, outfit=[i for i in fr["outfit"] if i in on_back] or got["outfit"])
    single = {(rid, None): g for (rid, v), g in plan_items.items() if len(doc["references"][rid]["views"]) == 1}
    _set_items(doc, {**plan_items, **single})
    # What no item, hair, skin or face mask covers: reported with box, colour and place, never guessed.
    unnamed = {}
    for key in sorted(item_views):
        rid, vname = key
        v = doc["references"][rid]["views"][vname]
        rgba = rs._rgba(home / v["file"])
        fg = rgba[..., 3] >= 128
        view_masks = masks.get(key, {})
        named = {i for r in doc["roles"] if r["ref"] == rid and r["status"] != "rejected"
                 and r["role"] in ("outfit", "accessories") and r.get("view") in (vname, None)
                 for i in (r.get("items") or [])}
        claimed = [view_masks[n] & fg for n in named | set(BODY_PARTS) if n in view_masks]
        others = {n: view_masks[n] & fg for n in OUTFIT_WORDS + ACCESSORY_WORDS + PROP_WORDS + HINT_WORDS
                  if n in view_masks and n not in named}
        pts = rs._load_pose(home, rid, vname)
        hands = [(p[0], p[1]) for i, p in enumerate(pts) if (i in (9, 10) or i >= 91) and p[2] >= 0.3]
        bg = (doc["references"][rid].get("prepare") or {}).get("background")
        regions = unnamed_regions(fg, claimed, rgba[..., :3], hands, others, background=bg)
        if regions:
            unnamed[f"{rid}/{vname}"] = regions
    doc.setdefault("intake", {})["unnamed"] = unnamed
    doc.setdefault("intake", {})["items"] = {f"{k[0]}/{k[1]}": {"scores": g["scores"], "merged": g["merged"],
                                                                "dropped": g["dropped"]} for k, g in found_items.items()}
    refbrief.save(folder, doc)
    rs.extract(folder, element_masks=masks, describe=describe, pose_fn=pose_fn)
    if describe:
        vlm["calls"] += sum(1 for r in doc["roles"] if r["role"] in ("art_style", "render_look", "expression",
                                                                     "lighting"))
    rs.merge(folder)
    doc = refbrief.load(folder)
    for c in doc["conflicts"]:
        if c.get("status") == "open":
            pick = _default_pick(doc, c)
            c.update({"decision": f"use {pick}", "use": pick, "status": "proposed", "by": "default",
                      "reason": f"default: {pick} is the design source" if pick != "note"
                      else "default: the written fact"})
    old = doc.get("intake", {}).get("runs", 0)
    doc.setdefault("intake", {}).update(runs=old + 1, seconds=round(time.time() - t0, 1), vlm_calls=vlm["calls"])
    refbrief.save(folder, doc)
    if approve:   # every conflict has a decision by now, so this is never refused
        refbrief.approve(folder, approve)
    return summary(folder, seconds=time.time() - t0, vlm_calls=vlm["calls"], sam3_batches=1 if jobs else 0)


def _default_pick(doc, c):
    design = (doc.get("intake") or {}).get("design")
    srcs = list(c["values"])
    roles = {r["id"]: r for r in doc["roles"]}
    for s in srcs:
        if s in roles and roles[s]["ref"] == design:
            return s
    return next((s for s in srcs if s != "note"), srcs[0])


def summary(folder, *, seconds=None, vlm_calls=0, sam3_batches=0) -> dict:
    """Compact JSON: what each image gives, measured targets, conflicts, gaps and the caller's choices."""
    doc = refbrief.load(folder)
    d = str(refbrief.brief_path(folder).parent)
    why = (doc.get("intake") or {}).get("why", {})
    t = doc.get("targets", {})
    refs = {}
    for rid, ref in doc["references"].items():
        views = ref.get("views") or {}
        held = {a.get("view") for a in doc["answer_keys"] if a["ref"] == rid}
        out = {}
        multi = len(views) > 1
        for vname in (views or {"main": {}}):
            label = (views.get(vname) or {}).get("label")
            rs_ = [r for r in doc["roles"] if r["ref"] == rid and r["status"] != "rejected"
                   and (not multi or r.get("view") == vname)]
            name = vname + (f" ({label})" if multi and label and label != vname else "")
            if vname in held or None in held:
                out[name] = "answer key"
            elif rs_:
                out[name] = [r["role"] + ("" if why.get(r["id"], "note") == "note" else "*") for r in rs_]
            else:
                out[name] = "unused"
        flags = sorted({f["kind"] + (":" + f["view"] if f.get("view") else "") for f in ref.get("flags", [])
                        if f.get("severity") == "warn"})
        refs[rid] = {"file": Path(ref.get("source") or ref["file"]).name, "views": out,
                     **({"flags": flags} if flags else {})}
    items = {}
    for rid, tg in t.items():
        if tg["role"] in ("outfit", "accessories"):
            key = tg["ref"] + (f"/{tg['view']}" if len(doc["references"][tg["ref"]].get("views") or {}) > 1 else "")
            for n, rec in (tg["values"].get("items") or {}).items():
                items.setdefault(key, []).append(n if rec.get("found") else n + " (not found)")
    pal = {k: v["hex"] for k, v in (doc.get("merged") or {}).get("palette", {}).items()}
    prop = ((doc.get("merged") or {}).get("proportions") or {}).get("proportions", {}).get("values") or {}
    heads = prop.get("heads") if isinstance(prop, dict) else None
    conflicts = [{"topic": c["topic"], "values": c["values"], "default": c.get("decision"),
                  "change": refbrief.command("decide", folder, c["topic"], "--use", "SOURCE", "--reason", "TEXT")}
                 for c in doc["conflicts"]]
    gaps = sorted({g["what"] for g in doc["gaps"]})
    info = doc.get("intake") or {}
    def cmd(action, *args):
        return refbrief.command(action, folder, *args)

    reject_role = cmd("edit", "ROLE_ID", '{"status":"rejected"}')
    add_role = cmd("role", '{"ref":"REF","view":"VIEW","role":"ROLE"}')
    refresh = cmd("intake")
    choices = [
        {"choice": "roles (* = default, not from a note)", "default": "as in refs",
         "change": reject_role, "add": add_role, "hint": "ROLE_ID is REF-ROLE[-VIEW]."},
        {"choice": "design source (outfit, colours, body)", "default": info.get("design"), "change": "roles"},
        {"choice": "style source (one image only)", "default": info.get("style"), "change": "roles"},
        {"choice": "style text (art style, rendering, lighting words)",
         "default": "none needed: generation gets the style image and its crops themselves",
         "change": cmd("extract", "--ref", "STYLE_REF", "--describe"), "hint": "This uses counted vision calls."},
        {"choice": "items", "default": info.get("items_from", "SAM 3 sweep"),
         "change": cmd("edit", "ROLE_ID", '{"items":["ITEM"]}')},
        {"choice": "answer keys", "default": [f"{a['ref']}/{a.get('view') or 'all'}" for a in doc["answer_keys"]],
         "change": cmd("edit", "REF", '{"answer_key":false}'), "hint": "A view name can keep just that view as an answer key."},
        {"choice": "unnamed regions (figure parts no item covers)", "default": "left out of the items",
         "change": cmd("edit", "ROLE_ID", '{"items":["EXISTING_ITEM","NEW_ITEM"]}'), "after_change": refresh},
        {"choice": "gaps", "default": "generate options at the stage that needs them; the reviewer picks"},
        {"choice": "board image (humans only)", "default": "not rendered", "change": cmd("board", "--out", str(Path(d) / "board"))},
    ]
    try:
        import setup_settings
        if not setup_settings.complete():
            out_setup = "unanswered first-run questions: run ./art setup and ask your user"
        else:
            out_setup = None
    except Exception:   # never block intake on the settings file
        out_setup = None
    out = {"ok": True, "DIR": d, "refs": refs, "items": items, "palette": pal}
    if info.get("unnamed"):
        out["unnamed"] = info["unnamed"]
    if out_setup:
        out["setup"] = out_setup
    if heads:
        out["heads_tall"] = heads
    out.update(conflicts=conflicts, gaps=gaps, choices=choices,
               cost={"seconds": round(seconds, 1) if seconds is not None else None, "sam3_batches": sam3_batches,
                     "vlm_calls": vlm_calls, "image_views_needed": 0},
               approval=doc["approval"].get("status"),
               after_a_change=refresh, **refbrief.approval_action(folder, doc))
    return out
