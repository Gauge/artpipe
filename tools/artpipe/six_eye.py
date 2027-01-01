"""A second pair of eyes for step 6: the vision model that is set up compares the dressed 3D figure with its drawings.

It asks one region and one angle at a time and every pose, joins the answers and names the layer to look at. It never passes or refuses anything."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import re
import sys
import time

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image

import six_steps as six

SAY = {"shape": "shape", "width": "width", "colour": "colour", "missing": "missing", "extra": "too much", "torn": "torn", "unpainted": "unpainted", "moved": "in motion"}
LATE, SLOW = "not asked, the time was over", "no answer in time"
SIDE = 760                # the longer side of a picture as it is asked
MINUTES = 10              # after this the look stops with what is there; the time runs from the first free place of the model
WAIT = 60                 # minutes to wait for that place
FIRST = ("legs", "hanging cloth", "torso", "head")      # front and first side of each, then the other two sides, the figure at rest, the diagonals, the other poses
# What the model named without a cause in at least two of three figures: (kinds, where, what, what can be measured about it)
OFTEN = (({"width"}, r"\b(pants?|trousers?|legs?)\b", r"wid|bagg|bulk", "wider"),
         ({"colour"}, r"\b(pants?|trousers?|legs?|gloves?)\b", r"dark|black", "darker"),
         ({"shape", "moved"}, r"\b(hands?|fingers?)\b", r"open|spread|splay|detach|separat|float", None),
         ({"missing"}, r"\bears?\b", r"", None),
         ({"extra"}, r"\b(sleeves?|upper arms?)\b", r"emblem|ornament|plate|badge", None))
WIDER, DARKER = 1.05, 6   # the model's outline over the drawn one, and the lightness it lacks, from which such words are borne out
MANY = 3                  # so many pictures that show it make a fault sure
# Tried on three runs of one figure against what a person saw: these two wordings name nearly all of it. Asked for a mark, the model gives the same one to good and bad figures.
ASK = """Picture 1 is a character drawing. Picture 2 is a 3D model of the same character from the same side, {region} only. The 3D model must look like the drawing. Name what is wrong with the 3D model, the worst first, at most six points. Ignore the background colour and the drawing style.
Answer with JSON only: {{"faults": [{{"part": "...", "drawing": "...", "model": "...", "kind": "shape|width|colour|missing|extra|torn|unpainted", "bad": 1 to 5}}], "score": 0 to 10}}."""
MOVES = """The picture shows a 3D character in motion ({pose}). Look for things that cannot be right: cloth stretched like a sheet, a leg or arm coming through the cloth, holes, pieces floating or torn. Name only what you see.
Answer with JSON only: {{"faults": [{{"part": "...", "what": "...", "bad": 1 to 5}}], "ok": true or false}}."""
WHOSE = """A figure wears these things, each with its id: {things}.
Someone named places on it with these words: {words}.
For every number say which thing the place belongs to: its id, or body for skin, face, eyes, ears and bare hands, or none when it is no part of the figure. Another word for a thing means that thing. A sleeve, a pocket, a hem, a skirt, an emblem or a panel belongs to the garment it is part of, a cuff of a boot to the boot. Answer every number.
Answer with JSON only: {{"places": [{{"n": 1, "is": "id"}}]}}"""


def joints(path):
    """{bone: its place in metres} of the rig at rest"""
    from scipy.spatial.transform import Rotation
    doc, _ = six.model(path)
    out, todo = {}, [(i, np.eye(4)) for i in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    while todo:
        i, above = todo.pop()
        node, own = doc["nodes"][i], np.eye(4)
        if "matrix" in node:
            own = np.array(node["matrix"], float).reshape(4, 4).T
        else:
            own[:3, :3] = Rotation.from_quat(node.get("rotation", (0, 0, 0, 1))).as_matrix() * np.array(node.get("scale", (1, 1, 1)))
            own[:3, 3] = node.get("translation", (0, 0, 0))
        own = above @ own
        out[node.get("name")] = own[:3, 3]
        todo += [(j, own) for j in node.get("children", ())]
    return out


def outline(path):
    """where a picture shows the figure: its transparency, else all that differs from the ground at its corners"""
    with Image.open(path) as im:
        im = im.convert("RGBA")
    a = np.asarray(im)
    if a[..., 3].min() < 128:
        return a[..., 3] > 127
    ground = np.median(np.concatenate([a[:9, :9], a[:9, -9:]]).reshape(-1, 4), 0).astype(np.int16)
    r, g, b = (np.abs(a[..., k].astype(np.int16) - ground[k]) > 24 for k in range(3))
    return r | g | b


def masks(root):
    """{layer: {angle: where it is seen on the dressed figure}} of every layer that has such pictures"""
    out = {}
    for name in six.layers(root):
        for a in six.ANGLES:
            for kind in ("seen", "object"):
                path = root / "2-layers" / name / f"{kind}_{a}.png"
                if path.is_file():
                    with Image.open(path) as im:
                        m = np.asarray(im.getchannel("A") if im.mode == "RGBA" else im.convert("L")) > 127
                    if m.shape == six.SIZE[::-1] and m.any() and m.mean() < .9:
                        out.setdefault(name, {})[a] = m
                        break
    return out


def rows(root, worn):
    """{region: {angle: (first row, last row)}} between the joints of the rig, so that short and tall figures get their own"""
    at, camera = joints(root / "5-rig/rig.glb"), six.read(six.last_camera(root) / "camera.json")
    hips, neck, knee = at["hips"], at["neck"], (at["leftLowerLeg"] + at["rightLowerLeg"]) / 2
    crotch = (at["leftUpperLeg"] + at["rightUpperLeg"]) / 2
    level = {"breast": neck + .15 * (hips - neck), "neck": neck, "hips": hips, "thigh": crotch + .4 * (knee - crotch), "knee": knee}
    row = {a: {k: float(six.project(camera, a, p[None])[1][0]) for k, p in level.items()} for a in six.TURN if str(int(a)) in camera["views"]}
    out = {"head": {a: (0, r["breast"]) for a, r in row.items()}, "torso": {a: (r["neck"], r["thigh"]) for a, r in row.items()},
           "legs": {a: (r["hips"], six.SIZE[1]) for a, r in row.items()}}
    ends = []
    for name, seen in worn.items():
        for a in ("000", "180"):      # one cloth from leg to leg at the knee: a long skirt, robe or coat
            if a in seen and a in row:
                x = round(float(six.project(camera, a, knee[None])[0][0]))
                y = min(six.SIZE[1] - 1, round(row[a]["knee"]))
                if seen[a][y, max(0, x - 8):x + 9].all():
                    ends.append((np.nonzero(seen[a].any(1))[0].max() - row[a]["hips"]) / (row[a]["knee"] - row[a]["hips"]))
    if ends:
        out["hanging cloth"] = {a: (r["hips"], r["hips"] + max(ends) * (r["knee"] - r["hips"]) + 12) for a, r in row.items()}
    return out


def crop(path, box):
    with Image.open(path) as im:
        im = im.convert("RGBA")
    back = Image.new("RGBA", im.size, "#c9cacc")
    back.alpha_composite(im)
    im = back.convert("RGB").crop(box)
    k = SIDE / max(im.size)
    return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)


def questions(root, objects, poses=True):
    """[(region or pose, angle, text, pictures)] for one dressed figure"""
    out, known = [], {}
    shape_of = lambda path: known[path] if path in known else known.setdefault(path, outline(path))
    for region, spans in rows(root, masks(root)).items():
        for a in spans:
            drawn, made = root / f"1-sheet/view_{a}.png", objects / f"turn_{a}.png"
            if not drawn.is_file() or not made.is_file():
                continue
            both = shape_of(drawn) | shape_of(made)
            top, low = (int(np.clip(v, 0, six.SIZE[1])) for v in spans[a])
            ys, xs = np.nonzero(both[top:low])
            if len(ys):
                box = (max(0, xs.min() - 20), max(0, top + ys.min() - 20), min(six.SIZE[0], xs.max() + 21), min(six.SIZE[1], top + ys.max() + 21))
                out.append((region, a, ASK.format(region=region), [crop(drawn, box), crop(made, box)]))
    for path in sorted(objects.glob("pose_*_*.png")) if poses else ():
        pose, a = path.stem[5:].rsplit("_", 1)
        ys, xs = np.nonzero(shape_of(path))
        if len(ys):
            out.append((f"pose {pose}", a, MOVES.format(pose=pose.replace("_", " ")), [crop(path, (max(0, xs.min() - 20), max(0, ys.min() - 20), xs.max() + 21, ys.max() + 21))]))
    turn = lambda j: 2 if j[0] == "pose rest" else 4 if j[0].startswith("pose ") else 0 if j[1] in six.ANGLES[:2] else 1 if j[1] in six.ANGLES else 3
    return sorted(out, key=lambda j: (turn(j), FIRST.index(j[0]) if j[0] in FIRST else 0, j[0], j[1]))


def measured(root, objects):
    """{layer: {"wider": bool, "darker": bool}}: is the model really wider or darker than the drawing where this layer is seen?"""
    import cv2
    light = lambda path: cv2.cvtColor(np.asarray(Image.open(path).convert("RGB")).astype("float32") / 255, cv2.COLOR_RGB2LAB)[..., 0]
    sides, out = {}, {}
    for a in six.ANGLES:
        drawn, made = root / f"1-sheet/view_{a}.png", objects / f"turn_{a}.png"
        if drawn.is_file() and made.is_file():
            sides[a] = outline(drawn), outline(made), light(drawn), light(made)
    for name, seen in masks(root).items():
        wide, dark = [], []
        for a, m in seen.items():
            if a not in sides:
                continue
            one, two, la, lb = sides[a]
            own = (m & one).sum(1) > .9 * np.maximum(1, one.sum(1))      # rows that show this layer alone
            if own.sum() >= 20:
                wide.append(np.median(two[own].sum(1) / np.maximum(1, one[own].sum(1))))
            if (both := m & one & two).sum() >= 200:
                dark.append(np.median(la[both]) - np.median(lb[both]))
        out[name] = {"wider": bool(wide) and float(np.median(wide)) >= WIDER, "darker": bool(dark) and float(np.median(dark)) >= DARKER}
    return out


def doubtful(kind, where, shown, layer, facts):
    """is this one of the things the model often names without a cause, and does no measure bear it out?"""
    return any(kind in kinds and re.search(place, where, re.I) and re.search(what, shown, re.I) and not (fact and (facts.get(layer) or {}).get(fact)) for kinds, place, what, fact in OFTEN)


def plain(word):
    """the thing a place is named by: no side, nothing in brackets, not what it lies beside"""
    word = " ".join(str(word).lower().split())
    short = re.sub(r"\(.*?\)|\b(left|right|front|rear|back|viewer's|upper|lower|character's)\b", " ", word)
    return " ".join(re.split(r"\b(?:over|on|of|at|around|under|near|behind|with|beside|between)\b|[/,]", short)[0].split()) or word


def by_name(word, named):
    """the one layer whose id or name shares a word with this place; None when there is none or more than one"""
    clean = lambda t: {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in re.findall(r"[a-z]+", t.lower())} - {"and", "with", "the", "a", "of", "second", "main"}
    mine = clean(word)
    own = [n for n in named if clean(n) & mine]
    own = own or [n for n in named if clean(named[n]) & mine]
    return own[0] if len(own) == 1 else None


def owners(words, named, end=None):
    """{word: layer, "body" or None}: by name where that is plain, the rest is asked once"""
    out = {w: by_name(w, named) for w in dict.fromkeys(words)}
    if left := [w for w, n in out.items() if n is None][:60]:
        got = told(WHOSE.format(things="; ".join(f"{n}: {t}" for n, t in named.items()), words="; ".join(f"{i}. {w}" for i, w in enumerate(left, 1))), (), "places", thinking=False, end=end)
        for row in got if isinstance(got, list) else []:
            n = row.get("n") if isinstance(row, dict) else None
            if isinstance(n, int) and 1 <= n <= len(left) and row.get("is") in (*named, "body"):
                out[left[n - 1]] = row["is"]
    return out


def joined(answers, named, whose, facts=None):
    """One line per piece, worst first, with every kind of fault and the pictures that show it. A piece that no layer explains keeps its own word."""
    found = {}
    for place, angle, faults in answers:
        moved = place.startswith("pose ")
        for f in faults:
            if not isinstance(f, dict) or not str(f.get("part") or "").strip():
                continue
            word, bad = plain(f["part"]), f.get("bad")
            bad = min(5, max(1, round(bad))) if isinstance(bad, (int, float)) and not isinstance(bad, bool) else 1
            kind = "moved" if moved else str(f.get("kind")).lower() if str(f.get("kind")).lower() in SAY else "shape"
            layer = whose.get(word)
            shown = str(f.get("what") or f.get("model") or "").strip()[:200]
            found.setdefault((layer or word, layer in named), []).append((bad, f"{place} {angle}", kind, str(f["part"]).strip()[:80], shown, str(f.get("drawing") or "").strip()[:200]))
    out = []
    for (piece, layer), seen in found.items():
        faults = []
        for kind in dict.fromkeys(s[2] for s in seen):
            of = [s for s in seen if s[2] == kind]
            worst = max(of, key=lambda s: s[0])
            unsure = sum(doubtful(kind, s[3], s[4], piece, facts or {}) for s in of) >= len(of) / 2
            faults.append({"kind": kind, **({"often_a_mistake": True} if unsure else {}), "bad": worst[0], "where": worst[3], "model": worst[4], **({"drawing": worst[5]} if worst[5] else {}), "seen": sorted({s[1] for s in of})})
        seen_in = sorted({s[1] for s in seen})
        out.append({"piece": piece, "layer": layer, "bad": max(s[0] for s in seen), "times": len(seen_in), "seen": seen_in,
                    "faults": sorted(faults, key=lambda f: ("often_a_mistake" in f, -f["bad"] - .5 * min(MANY, len(f["seen"])), f["kind"]))})
    # sure ones first; among them what many pictures show weighs more than a single bad word
    return sorted(out, key=lambda r: (r["times"] < 2, r["times"] < MANY, -r["bad"] - .1 * min(20, r["times"]), r["piece"]))


def told(text, pictures, field, thinking=True, end=None):
    """the list the model gives under this name, or why there is none"""
    import vlm_client
    left = None if end is None else end - time.monotonic()
    if left is not None and left <= 0:
        return LATE
    try:
        with vlm_client.use_role("vision", within=left):
            got = vlm_client.ask_result(text, pictures, parse=vlm_client.parse_json, thinking=thinking, seed=0, timeout=900)
        said = got.get("parsed")
        return said[field] if got["ok"] and isinstance(said, dict) and isinstance(said.get(field), list) else str(got.get("error") or "no list in the answer")
    except TimeoutError:
        return SLOW
    except Exception as e:                      # no model, no answer: the step goes on without this look
        return f"{type(e).__name__}: {str(e)[:160]}"


def gathered(answers, named, facts=None, end=None):
    words = [plain(f["part"]) for _, _, faults in answers for f in faults if isinstance(f, dict) and str(f.get("part") or "").strip()]
    return joined(answers, named, owners(words, named, end), facts) if words else []


def look(root, objects=None, poses=True, minutes=MINUTES):
    """What the vision model would look at, worst first, for the step's record. It says so when no model could be asked, and stops when the time is over."""
    import vlm_client
    root = Path(root)
    objects = Path(objects) if objects else root / six.STEPS[-1]
    named = {r["id"]: r["name"] for r in six.read(root / "2-layers/step.json")["layers"]}
    pictures = {p.name: six.digest(p) for p in sorted((*objects.glob("turn_*.png"), *objects.glob("pose_*.png")))}
    if not vlm_client.configured("vision"):
        return {"rows": [], "asked": 0, "of": 0, "answered": 0, "why": "no vision model is set up", "pictures": pictures}
    jobs = questions(root, objects, poses)
    try:
        with vlm_client.slot(max_slots=vlm_client.default_max_slots(), timeout=60 * WAIT):
            pass                                                     # others may hold every place: their work is not this look's time
    except TimeoutError:
        return {"rows": [], "asked": 0, "of": len(jobs), "answered": 0, "why": f"the model had no free place for {WAIT} minutes", "pictures": pictures}
    end = time.monotonic() + 60 * minutes
    ask = lambda job: told(job[2], job[3], "faults", end=end)
    got = [ask(jobs[0])] if jobs else []      # when the first cannot be asked at all, the others are not tried
    if got and not (isinstance(got[0], str) and "Error" in got[0]):
        with ThreadPoolExecutor(vlm_client.default_max_slots()) as pool:
            got += pool.map(ask, jobs[1:])
    good = [(j[0], j[1], t) for j, t in zip(jobs, got) if isinstance(t, list)]
    late = any(t in (LATE, SLOW) for t in got)
    why = f"stopped after {minutes:g} minutes" if late else next((t for t in got if isinstance(t, str)), "")
    rows = gathered(good, named, measured(root, objects), time.monotonic() + 120)
    return {"rows": rows, "asked": sum(t != LATE for t in got), "of": len(jobs), "answered": len(good), "looked": [f"{place} {a}" for place, a, _ in good], **({"why": why} if why else {}), "pictures": pictures}


def lines(found):
    """the record in plain sentences, worst first, one per piece"""
    out = []
    for r in found.get("rows") or []:
        parts = [f"{f['where']}, {SAY[f['kind']]}: {f['model'] or 'not described'}" + (f" (drawn: {f['drawing']})" if f.get("drawing") else "") + (", often a mistake" if f.get("often_a_mistake") else "") for f in r["faults"][:3]]
        seen = "seen once, in " + r["seen"][0] if r["times"] == 1 else f"seen in {r['times']} pictures: " + ", ".join(r["seen"][:6]) + (" and more" if r["times"] > 6 else "")
        out.append(f"{r['piece']}: {'; '.join(parts)}. {seen[0].upper() + seen[1:]}. {r['bad']} of 5")
    return out


def fits(root, found):
    """does the record belong to the pictures that lie in step 6 now?"""
    folder = Path(root) / six.STEPS[-1]
    return bool(found) and all((folder / n).is_file() and six.digest(folder / n) == h for n, h in (found.get("pictures") or {}).items())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", help="the character's folder")
    p.add_argument("--objects", help="folder with turn_A.png and pose_P_A.png, when they do not lie in 6-objects yet")
    p.add_argument("--no-poses", action="store_true")
    p.add_argument("--minutes", type=float, default=MINUTES, help="stop after this long with what is there")
    a = p.parse_args(argv)
    found = look(a.folder, a.objects, not a.no_poses, a.minutes)
    own = Path(a.folder) / six.STEPS[-1] / "step.json"
    if not a.objects and own.is_file():
        six.write(own, {**six.read(own), "look_here": found})
    print(json.dumps({"ok": True, **found, "say": lines(found)}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
