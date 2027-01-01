"""The intake board: every reference with its regions marked and labelled, plus the extracted targets.

Panels are rendered into `board/` inside the brief folder and laid out with sheet.build, so the
board is a normal review sheet (stamped file plus latest.png when --out is a folder).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import glyphs
import refbrief
import sheet

PALETTE = [(230, 60, 50), (40, 120, 230), (30, 160, 80), (200, 130, 20), (150, 60, 200), (20, 170, 180),
           (220, 60, 160), (110, 110, 20), (90, 90, 90), (240, 110, 30)]
CELL_H = 640
COLUMNS = 4
# The sheet font has no glyphs for typographic punctuation; reviewer text often uses it.
PLAIN = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2011": "-", "\u2212": "-", "\u2018": "'", "\u2019": "'",
                       "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u00d7": "x"})


def _font(size):
    return sheet.font(size)


def _flat(path) -> Image.Image:
    im = Image.open(path).convert("RGBA")
    out = Image.new("RGBA", im.size, (255, 255, 255, 255))
    out.alpha_composite(im)
    return out


def _fit(im, h=CELL_H * 2):
    if im.height > h:
        im = im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS)
    return im


def _label(d, xy, text, color, size):
    f = _font(size)
    x, y = xy
    box = d.textbbox((x, y), text, font=f)
    d.rectangle([box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2], fill=(255, 255, 255, 230), outline=color, width=2)
    d.text((x, y), text, fill=color, font=f)


def text_panel(lines, path, width=1150, height=None, title=None):
    """Render wrapped text lines (str or (str, colour)) into a PNG."""
    size = 30
    f, tf = _font(size), _font(size + 8)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    rows = []
    if title:
        rows.append((title, (20, 20, 20), tf))
    for line in lines:
        text, color = (line, (30, 30, 30)) if isinstance(line, str) else line
        text = text.translate(PLAIN)
        for part in sheet.wrap(probe, text, f, width - 40) or [""]:
            rows.append((part, color, f))
    h = height or max(CELL_H, 30 + sum(int(r[2].size * 1.35) for r in rows))
    im = Image.new("RGB", (width, h), (250, 250, 248))
    d = ImageDraw.Draw(im)
    y = 18
    for text, color, face in rows:
        d.text((20, y), text, fill=color, font=face)
        y += int(face.size * 1.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def _reference_panel(doc, home, rid, ref, out):
    """The original image with its views (blue), excluded parts (red dashed) and role list."""
    im = _flat(home / ref["file"])
    d = ImageDraw.Draw(im)
    lw = max(3, im.height // 250)
    size = max(22, im.height // 28)
    held = {a.get("view") for a in doc["answer_keys"] if a["ref"] == rid}
    for name, v in (ref.get("views") or {}).items():
        is_key = name in held or None in held
        col = (200, 120, 0) if is_key else (20, 110, 220)
        d.rectangle(v["box"], outline=col, width=lw)
        roles = sorted({r["role"] for r in doc["roles"] if r["ref"] == rid and r["status"] != "rejected"
                        and r.get("view") in (None, name)})
        tag = f"{name} ({v.get('label', '?')}, {v.get('status')})"
        _label(d, (v["box"][0] + lw, v["box"][1] + lw), tag, col, size)
        _label(d, (v["box"][0] + lw, v["box"][1] + lw + int(size * 1.6)),
               "ANSWER KEY: held out" if is_key else (", ".join(roles) or "no role"), col, int(size * 0.8))
    for f in ref.get("flags", []):
        if "box" in f:
            sheet.dashed(d, f["box"], (220, 50, 40), step=max(8, lw * 4))
            _label(d, (f["box"][0], max(0, f["box"][1] - int(size * 1.5))), f["kind"] + ": excluded", (220, 50, 40),
                   int(size * 0.8))
    _fit(im).convert("RGB").save(out)
    return out


def _view_panel(doc, home, rid, view, v, out):
    """One view with every role region: SAM 3 item masks outlined and numbered, a colour key beside
    the figure (labels on the figure overlap where items are small and close), face box."""
    import cv2

    src = _flat(home / v["file"])
    scale = CELL_H * 2 / src.height
    fig = src.resize((max(1, round(src.width * scale)), CELL_H * 2), Image.LANCZOS)
    d = ImageDraw.Draw(fig)
    size = 34
    lw = 4
    marks, placed = [], set()
    for rid_role, t in doc.get("targets", {}).items():
        if t["ref"] != rid or t["view"] != view:
            continue
        for key, f in t["files"].items():
            if not (key.startswith("mask:") or key == "mask") or not f:
                continue
            name = key.split(":", 1)[1] if ":" in key else t["role"]
            if name in placed:
                continue
            placed.add(name)
            m = np.asarray(Image.open(home / f).convert("L").resize(fig.size, Image.NEAREST)) > 127
            if not m.any():
                continue
            col = PALETTE[len(marks) % len(PALETTE)]
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                if len(c) > 2:
                    d.line([tuple(p[0]) for p in c] + [tuple(c[0][0])], fill=col, width=lw)
            # The marker sits on the mask's most interior pixel, so it lands on the item itself.
            dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
            y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
            marks.append((name, col, int(x), int(y)))
        if "face_box" in t["values"] and "face box" not in placed:
            placed.add("face box")
            x0, y0, x1, y1 = [c * scale for c in t["values"]["face_box"]]
            d.rectangle([x0, y0, x1, y1], outline=(20, 20, 20), width=lw)
            marks.append(("face crop", (20, 20, 20), int(x1), int(y0)))
    r = 20
    f = _font(26)
    for i, (name, col, x, y) in enumerate(marks, 1):
        d.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(255, 255, 255), width=3)
        d.text((x, y), str(i), fill=(255, 255, 255), font=f, anchor="mm")
    key_w = 560 if marks else 0
    im = Image.new("RGB", (fig.width + key_w, fig.height), (255, 255, 255))
    im.paste(fig.convert("RGB"), (0, 0))
    d = ImageDraw.Draw(im)
    fk = _font(size)
    y = 20
    held = any(a["ref"] == rid and a.get("view") in (None, view) for a in doc["answer_keys"])
    if held:
        _label(d, (6, 6), "ANSWER KEY (held out, grading only)", (200, 120, 0), size)
    for i, (name, col, _, _) in enumerate(marks, 1):
        x = fig.width + 20
        d.ellipse([x, y + 4, x + 2 * r, y + 4 + 2 * r], fill=col)
        d.text((x + r, y + 4 + r), str(i), fill=(255, 255, 255), font=f, anchor="mm")
        for line in sheet.wrap(d, name.translate(PLAIN), fk, key_w - 90) or [""]:
            d.text((x + 2 * r + 14, y), line, fill=col, font=fk)
            y += int(size * 1.3)
        y += 10
    im.save(out)
    return out


def _colour_panel(doc, home, out):
    """Every measured base colour with its source, Lab values and conflict marks."""
    rows = []
    conflicts = {c["topic"]: c for c in doc.get("conflicts", [])}
    palette = (doc.get("merged") or {}).get("palette", {})
    for tid, t in doc.get("targets", {}).items():
        v = t["values"]
        if t["role"] in ("colours", "outfit", "accessories"):
            for item, rec in (v.get("items") or {}).items():
                if t["role"] != "colours":
                    continue
                rows.append((item, tid, rec.get("swatches") or [], rec.get("found", True)))
        if t["role"] in ("hair", "skin_tone") and v.get("swatches"):
            rows.append(("hair" if t["role"] == "hair" else "skin", tid, v["swatches"], True))
    rows.sort(key=lambda r: (r[0], r[1]))
    rh, w = 110, 2300
    im = Image.new("RGB", (w, 90 + rh * max(1, len(rows)) + 40), (250, 250, 248))
    d = ImageDraw.Draw(im)
    f, fb = _font(30), _font(32)
    d.text((20, 14), "Colours, CIE Lab (D65), proposed. Chips: Lab clusters by share; * = merged choice; "
                     "! = conflict", fill=(20, 20, 20), font=fb)
    y = 70
    for item, tid, sw, found in rows:
        chosen = palette.get(item, {}).get("from") == tid
        con = conflicts.get(f"colour:{item}")
        mark = ("* " if chosen else "  ") + ("! " if con else "")
        d.text((20, y + 20), f"{mark}{item}", fill=(200, 40, 30) if con else (20, 20, 20), font=f)
        d.text((380, y + 20), tid, fill=(80, 80, 80), font=f)
        x = 820
        if not found:
            d.text((x, y + 20), "not found by SAM 3", fill=(200, 40, 30), font=f)
        for s in sw[:4]:
            cw = int(150 + 300 * s["share"])
            rgb = tuple(int(s["hex"][i:i + 2], 16) for i in (1, 3, 5))
            d.rectangle([x, y + 6, x + cw, y + rh - 8], fill=rgb, outline=(60, 60, 60))
            d.text((x + 4, y + rh - 30), f"{s['hex']} L{s['lab'][0]:.0f} a{s['lab'][1]:.0f} b{s['lab'][2]:.0f} "
                   f"{int(100 * s['share'])}%", fill=(255, 255, 255) if s["lab"][0] < 55 else (0, 0, 0), font=_font(22))
            x += cw + 8
        y += rh
    im.save(out)
    return out


def _shape_panel(doc, home, out):
    """The proportions view with landmark lines and body widths, beside the held-out answer key."""
    t = next((t for t in doc.get("targets", {}).values() if t["role"] == "proportions"), None)
    shape = next((t for t in doc.get("targets", {}).values() if t["role"] == "body_shape"), None)
    if t is None:
        return None
    v = doc["references"][t["ref"]]["views"][t["view"]]
    im = _flat(home / v["file"])
    ox, oy = v["offset"]
    x0, y0, x1, y1 = [v["box"][0] - ox, v["box"][1] - oy, v["box"][2] - ox, v["box"][3] - oy]
    hgt = y1 - y0
    d = ImageDraw.Draw(im)
    size = max(18, im.height // 32)
    for name, frac in sorted(t["values"].get("landmarks", {}).items(), key=lambda kv: kv[1]):
        y = y0 + frac * hgt
        d.line([0, y, im.width, y], fill=(230, 60, 50), width=2)
        d.text((2, y - size - 2), f"{name} {frac:.3f}", fill=(230, 60, 50), font=_font(size))
    if shape:
        for name, frac in shape["values"].get("rows", {}).items():
            wv = shape["values"].get("widths", {}).get(name)
            if wv is None:
                continue
            y = y0 + frac * hgt
            cx = (x0 + x1) / 2
            d.line([cx - wv * hgt / 2, y, cx + wv * hgt / 2, y], fill=(40, 120, 230), width=3)
            d.text((cx + wv * hgt / 2 + 4, y - size / 2), f"{name} {wv:.3f}", fill=(40, 120, 230), font=_font(size))
    _fit(im).convert("RGB").save(out)
    return out


def _lines(doc):
    conf = ["Conflicts (references that disagree):"]
    for c in doc.get("conflicts", []):
        vals = ", ".join(f"{k} {v}" for k, v in c["values"].items())
        conf.append((f"- {c['topic']}: {vals}; difference {c['difference']} (limit {c['limit']}). "
                     f"Decision: {c['decision']} [{c['status']}]. {c['reason']}",
                     (180, 40, 30) if c["status"] == "open" else (30, 30, 30)))
    if len(conf) == 1:
        conf.append("- none")
    gaps = [f"Gaps (no reference shows it). Plan for each: {doc.get('gap_plan')}. Nothing is generated now."]
    for g in doc.get("gaps", []):
        gaps.append(f"- {g['what']}: {g['why']}")
    flags = ["Flags from prepare and extract:"]
    for rid, ref in doc["references"].items():
        for f in ref.get("flags", []):
            flags.append((f"- {rid}" + (f"/{f['view']}" if f.get("view") else "") + f" {f['kind']} [{f['severity']}]: "
                          f"{f['detail']}", (180, 90, 0) if f["severity"] == "warn" else (60, 60, 60)))
    for tid, t in doc.get("targets", {}).items():
        for item, rec in (t["values"].get("items") or {}).items():
            if not rec.get("found"):
                flags.append((f"- {t['ref']}/{t['view']} {item} [warn]: not found by SAM 3; rename the item "
                              f"(./art brief edit) or drop it", (180, 90, 0)))
    facts = ["Facts:"]
    for f in doc.get("facts", []):
        facts.append(f"- {f['text']} (source: {f['source']})")
    merged = doc.get("merged") or {}
    props = (merged.get("proportions") or {}).get("proportions")
    if props:
        facts.append("- proportions (from %s): " % props["from"] + ", ".join(f"{k} {v}" for k, v in props["values"].items()))
    for tid, t in doc.get("targets", {}).items():
        if t["role"] == "hair" and t["values"].get("length"):
            facts.append(f"- hair reaches {t['values']['length']:.2f} of the figure height ({tid})")
    return conf, gaps, flags, facts


def board(folder, out) -> dict:
    doc = refbrief.load(folder)
    home = refbrief.brief_path(folder).parent
    from owned_paths import report_folder
    bdir = home / "board"
    inputs = [home / ref["file"] for ref in doc["references"].values() if ref.get("file")]
    finish = report_folder(bdir, "brief-board", inputs)
    rows, groups = [], []
    for rid, ref in doc["references"].items():
        cells = [{"image": str(_reference_panel(doc, home, rid, ref, bdir / f"ref_{rid}.png").relative_to(home)),
                  "caption": f"{rid}: {ref['note']} | licence: {ref['licence'][:90]}"}]
        held = {a.get("view") for a in doc.get("answer_keys", []) if a["ref"] == rid}
        for name, v in (ref.get("views") or {}).items():
            if len(ref["views"]) == 1 and not any(t["ref"] == rid for t in doc.get("targets", {}).values()):
                break
            if name in held or None in held:   # shown once, under measured targets, as the answer key
                continue
            cells.append({"image": str(_view_panel(doc, home, rid, name, v, bdir / f"view_{rid}_{name}.png").relative_to(home)),
                          "caption": f"{rid}/{name}: regions in use (proposed)"})
        groups.append((rid, cells))
    # Pack references that fit together into one row (fewer empty cells); a long one gets its own rows.
    packed = []
    for rid, cells in groups:
        spot = next((p for p in packed if len(p["cells"]) + len(cells) <= COLUMNS), None) \
            if len(cells) <= COLUMNS else None
        if spot:
            spot["refs"].append(rid)
            spot["cells"] += cells
        else:
            for i in range(0, len(cells), COLUMNS):
                packed.append({"refs": [rid] if i == 0 else [], "cells": cells[i:i + COLUMNS]})
    for p in packed:
        rows.append({"label": ("Reference " if len(p["refs"]) == 1 else "References ") + ", ".join(p["refs"])
                     if p["refs"] else "", "cells": p["cells"]})
    targets = doc.get("targets", {})
    crops, seen = [], set()
    order = {"face": 0, "expression": 1, "art_style": 2, "render_look": 3, "lighting": 4, "pose": 5}
    for tid, t in sorted(targets.items(), key=lambda kv: order.get(kv[1]["role"], 9)):
        for key, f in t["files"].items():
            if not f or not (key == "face" or key.startswith("style:") or key == "skeleton"):
                continue
            # One crop per reference and kind: art style, render look and face share the face crop.
            kind = (t["ref"], key.replace("style:", ""))
            if kind in seen:
                continue
            seen.add(kind)
            label = {"face": "face crop", "skeleton": "pose points"}.get(key, key.replace("style:", "style crop: "))
            crops.append({"image": f, "caption": f"{t['ref']}/{t['view']} {label} ({t['role']})"})
    uniq = crops
    words = []
    for tid, t in targets.items():
        desc = t["values"].get("description") or {}
        if desc.get("text"):
            words.append(f"{t['role'].replace('_', ' ')} ({t['ref']}, by {desc.get('by')}, proposed): {desc['text']}")
        elif desc.get("error"):
            words.append(f"{t['role'].replace('_', ' ')}: no description ({desc['error']})")
        if t["values"].get("hand_crop"):
            words.append(f"{t['role'].replace('_', ' ')}: {t['values']['hand_crop']}")
    if words:
        uniq.append({"image": str(text_panel(words, bdir / "descriptions.png", width=1500).relative_to(home)),
                     "caption": "short written descriptions (vision reviewer)"})
    for i in range(0, len(uniq), COLUMNS):
        rows.append({"label": "Face, expression,\nstyle crops, pose" if i == 0 else "", "cells": uniq[i:i + COLUMNS]})
    items = []
    for tid, t in targets.items():
        if t["role"] in ("outfit", "accessories"):
            for item, rec in (t["values"].get("items") or {}).items():
                f = t["files"].get(f"item:{item}")
                items.append({"image": f, "caption": f"{t['ref']}/{t['view']} {item}" + ("" if rec.get("found") else ": NOT FOUND")}
                             if f else {"empty": f"{t['ref']}/{t['view']} {item}: not found by SAM 3"})
    for i in range(0, len(items), COLUMNS):
        rows.append({"label": "Outfit and accessory\nitems (SAM 3)" if i == 0 else "", "cells": items[i:i + COLUMNS]})
    shape = _shape_panel(doc, home, bdir / "shape.png")
    colour = _colour_panel(doc, home, bdir / "colours.png")
    key_cells = []
    for a in doc["answer_keys"]:
        ref = doc["references"][a["ref"]]
        for name, v in (ref.get("views") or {}).items():
            if a.get("view") in (None, name):
                key_cells.append({"image": v["file"], "caption": f"answer key {a['ref']}/{name}: held out, never an input"})
    conf, gaps, flags, facts = _lines(doc)
    texts = [text_panel(conf, bdir / "conflicts.png"), text_panel(gaps, bdir / "gaps.png"),
             text_panel(flags, bdir / "flags.png"), text_panel(facts, bdir / "facts.png")]
    measured = [{"image": str(colour.relative_to(home)), "caption": "colour swatches"},
                *([{"image": str(shape.relative_to(home)), "caption": "proportions (red) and body widths (blue), "
                                                                       "fractions of height"}] if shape else []), *key_cells,
                {"image": str(texts[3].relative_to(home)), "caption": "facts and measured proportions"}]
    for i in range(0, len(measured), COLUMNS):
        rows.append({"label": "Measured targets" if i == 0 else "", "cells": measured[i:i + COLUMNS]})
    legend = text_panel([
        ("Blue box: a view cut out of the reference; its label lists the roles that use it.", (20, 110, 220)),
        ("Orange box: answer key, held out to grade generated views; never an input.", (200, 120, 0)),
        ("Red dashed box: text, logo or callout excluded from every view.", (220, 50, 40)),
        "Coloured outlines with numbers: SAM 3 item masks (proposed); the key beside each view names them. "
        "Black box: face crop.",
        "Everything is proposed. To approve, say 'approve C0'. To correct, name the cell (for example "
        "'C5: this region should include the cuffs', 'A10: hair should be the lighter colour'); the agent applies "
        "it with "
        "./art brief edit and re-renders this board.",
        "Approval: " + doc.get("approval", {}).get("status", "pending"),
    ], bdir / "legend.png", title="How to read and approve this board")
    rows.insert(0, {"label": "Legend, conflicts,\ngaps, flags",
                    "cells": [{"image": str(legend.relative_to(home))},
                              *[{"image": str(p.relative_to(home))} for p in texts[:3]]]})
    approval = doc.get("approval", {})
    layout = {"title": f"C0 intake board: {doc.get('title') or doc['name']}",
              "subtitle": "Every region and value is PROPOSED by an agent. The user approves or corrects it here before "
                          "any generation. Approval: " + approval.get("status", "pending"),
              "rows": rows, "cell_height": CELL_H, "max_cell_width": 2300, "label_width": 300, "coordinates": True}
    (bdir / "layout.json").write_text(json.dumps(layout, indent=1) + "\n")
    finish()
    res = sheet.build(layout, Path(out).expanduser(), home, roots=[home, Path(out).expanduser().resolve().parent,
                                                                    Path(out).expanduser().resolve()])
    drawn = [t if isinstance(t, str) else t[0] for t in (*conf, *gaps, *flags, *facts)]
    drawn += [item for t in doc.get("targets", {}).values() for item in t.get("values", {}).get("items") or {}]
    res["warnings"] = list(dict.fromkeys(res["warnings"] + glyphs.warning(_font(30), [t.translate(PLAIN) for t in drawn])))
    return {"ok": True, "board": res, "layout": str(bdir / "layout.json")}
