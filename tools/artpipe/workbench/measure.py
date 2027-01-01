"""What can truly be measured in one picture, each number with how sure it is.

    python measure.py PICTURE [--cutout CUT.png] [--part NAME=MASK.png ...] [--marks MARKS.json] [--lens unknown|long|normal|wide|DEGREES] [--out FOLDER]

Alone it finds rings, what repeats round them, and the straight edges that tell the camera; with a cutout also the mirror line, with part
masks also what breaks it. MARKS.json (or the JSON itself) says what somebody saw:
    {"rings": {"rim": [[x,y], five or more]},                       a ring in a busy picture
     "pairs": {"lamp": [[x,y],[x,y]]}, "points": {"nose": [x,y]},   two places that mirror each other, single places
     "upright": [[[x,y],[x,y]]], "across": [...], "along": [...],   edges that run up, from side to side, from front to back (front end first)
     "horizon": [[x,y]], "round": {"rim": "across"},                the axle of a ring runs across, upright or along
     "level": {"nose": ["across", "middle"]},                       the point lies as far across as that mark, or in the middle
     "seen_from": "above left",                                     where the viewer stands, if two answers fit
     "count": {"spokes": {"ring": "rim", "between": [0.3, 0.7]},     what repeats round a marked ring, between two distances from its middle
               "windows": {"line": [[x,y],[x,y]]}},                  or in a row, from the middle of the first to the middle of the last
     "thin": {"mast": {"line": [[x,y],[x,y]], "about": 12}},         how thick along its length; the line runs in the middle of the part
     "unit": "lamp" or ["nose", "tail"], "miss_px": 2.5}            what counts as 1, how far a mark may be off
Prints one JSON object and writes marked.png and measured.json to FOLDER. Guide: docs/artpipe/MEASURE.md
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np

from workbench.output_paths import empty_folder
from workbench.seen import edges, lines, mirror, repeats, rings, stand, thick

LENSES = {"unknown": None, "long": (rings.FLAT, 12.), "normal": (25., 45.), "wide": (50., 75.)}
BUSY = 8                        # so many doubtful rings make a picture a busy one
WORK = 1600                     # pixels: larger pictures are measured at this size
INKS = [(230, 30, 30), (0, 130, 0), (20, 60, 255), (190, 0, 190), (230, 130, 0), (0, 140, 150)]


def num(value, digits=3):
    return float(f"{float(value):.{digits}g}") if abs(value) < 100 else round(float(value), 1)


def told(value, error, limit, ring=None, **more):
    """{"value", "plus_minus", "sure"}. `error` and `limit` in the same unit as each other."""
    return {"value": num(value), "sure": rings.word(error, limit, ring), **more}


def degrees_up(ell):
    """Where the short half of the ellipse points: 0 up, 90 right, always in the upper half."""
    x, y = -np.sin(ell[4]), np.cos(ell[4])
    if y > 0 or (y == 0 and x < 0):
        x, y = -x, -y
    return float(np.degrees(np.arctan2(x, -y)))


def ring_rows(found, shape, scale, lens, names=None):
    """The rings as rows for the caller."""
    found, axes = rings.gather(found) if names is None else (found, [])
    letters = {id(r): (chr(65 + i % 26), g["word"]) for i, g in enumerate(axes) for r in g["rings"]}
    rows = []
    for i, r in enumerate(found):
        ell, s = r["ellipse"], rings.in_space(r, shape, lens)
        row = {"name": names[i] if names else f"ring{i + 1}", "centre": [round(float(v) / scale, 1) for v in ell[:2]],
               "radius_px": told(ell[2] / scale, r["size_err"], rings.SIZE, r, percent=num(100 * r["size_err"], 2)),
               "short_to_long": told(r["ratio"], rings.short_err(r), rings.SIZE * r["ratio"], r, plus_minus=num(rings.short_err(r), 2)),
               "tilt_degrees": told(s["tilt"], s["tilt_err"], rings.ANGLE, r, plus_minus=num(s["tilt_err"], 2)),
               "leans_towards": round(degrees_up(ell)), "axis_either": [[round(float(v), 3) for v in a[0]] for a in s["axes"]],
               "seen_share": round(r["cover"], 2)}
        if r["ratio"] > .985:
            row["note"] = "round in the picture: a circle seen face on, or a ball"
        if "wire" in r:
            row["round_wire_px"] = told(r["wire"] / scale, 1.2 / r["wire"], .06, r, percent=num(120 / r["wire"], 2))
        if r.get("doubt"):
            row["note"] = r["doubt"]
        if id(r) in letters:
            row["axis"], row["axis_sure"] = letters[id(r)]
        rows.append(row)
    return found, rows


def sizes(found, rows, shape, lens, unit):
    """Every ring in units of one of them."""
    if not rows:
        return
    k = next((i for i, r in enumerate(rows) if r["name"] == unit), None)
    if unit and k is None:
        raise ValueError(f"no ring named {unit}, there are: {', '.join(r['name'] for r in rows)}")
    if k is None:
        k = max(range(len(rows)), key=lambda i: (rows[i]["radius_px"]["sure"] == "sure", found[i]["ellipse"][2]))
    for ring, row in zip(found, rows):
        if ring is found[k]:
            row["size"] = {"value": 1., "sure": "sure", "percent": 0., "unit": rows[k]["name"]}
            continue
        value, error = rings.against(found[k], ring, shape, lens)
        worst = min((rings.word(error, rings.SIZE, r) for r in (ring, found[k])), key=["not sure", "likely", "sure"].index)
        row["size"] = {"value": num(value), "sure": worst, "percent": num(100 * error, 2), "unit": rows[k]["name"]}


def three(value, error, limit, best="sure"):
    """A number whose range alone tells how sure it is, never surer than `best`."""
    words = ["not sure", "likely", "sure"]
    word = "sure" if error < limit else "likely" if error < 3 * limit else "not sure"
    return {"value": round(float(value), 1), "plus_minus": num(error, 2), "sure": min(word, best, key=words.index)}


def least(*rows):
    return min((r["sure"] for r in rows), key=["not sure", "likely", "sure"].index)


def camera_of(rgb, shape, marks, lens, scale, middle, cut=False):
    """(row for the caller, lens range when it is sure, straight pieces, auto camera)."""
    s = lines.segments(rgb)
    auto = lines.camera(s, shape, lens) if middle is None else None
    clues = any(marks.get(k) for k in ("pairs", *stand.AXES, "horizon", "round"))
    if not clues and not marks.get("points"):
        if auto is None:
            return {"from": "straight edges", "sure": "not sure", "note": "too few straight edges"}, None, s, None
        word = lines.trust(auto)
        if cut and word == "sure":
            word = "likely"
        row = {"from": "straight edges", "sure": word, "yaw": three(auto["yaw"], auto["yaw_err"], rings.ANGLE, word), "pitch": three(auto["pitch"], auto["pitch_err"], rings.ANGLE, word),
               "roll": three(auto["roll"], auto["roll_err"], rings.ANGLE, word)}
        if lens is None:
            row["lens_degrees"] = {**three(auto["field"], (auto["field_high"] - auto["field_low"]) / 2, 4., word), "from_to": [round(auto["field_low"]), round(auto["field_high"])]}
        if cut:
            row["note"] = "this picture is a cutout: if it was cropped, its middle is not the middle of the view. Give the whole picture and the cutout beside it"
        row["edges_explained"] = round(auto["share"], 2)
        row["sure"] = least(row["yaw"], row["pitch"])
        good = row.get("lens_degrees", {}).get("sure") == "sure"
        return row, ((auto["field_low"], auto["field_high"]) if good else None), s, auto if word == "sure" else None
    put = lambda v: (np.asarray(v, float) * scale).tolist()
    clue = {k: {n: put(v) for n, v in marks.get(k, {}).items()} for k in ("pairs", "points")}
    clue.update({k: [put(v) for v in marks.get(k, [])] for k in (*stand.AXES, "horizon")})
    clue["round"] = marks.get("_round", [])
    if marks.get("seen_from"):
        clue["seen_from"] = marks["seen_from"]
    source = "marks"
    if not any(clue[k] for k in (*stand.AXES, "horizon", "round")) and lines.trust(auto) != "not sure":
        # pairs or points alone leave the camera open: the straight edges of the picture close it
        source, clue["fine"] = "marks and straight edges", True
        for name, k in stand.AXES.items():
            clue[name] = [q.reshape(2, 2).tolist() for q, a in zip(s, auto["axis"]) if a == k][:10]
    miss = marks.get("miss_px", 2.5 / scale) * scale
    got = stand.read(clue, shape, middle, lens, {k: tuple(v) for k, v in marks.get("level", {}).items()}, marks.get("unit") if not isinstance(marks.get("unit"), list) else tuple(marks["unit"]), miss)
    if got is None:
        return {"from": source, "sure": "not sure", "note": "too few marks: add upright edges, edges front to back, or the horizon"}, None, s, None
    n, best = got["numbers"], "sure" if got["held"]["turn"] else "not sure"
    torn = got["worst_px"] > 3 * miss or got["left_px"] > miss
    if torn or got["other"]:
        best = "not sure" if got["left_px"] > 2.5 * miss or got["other"] else min(best, "likely", key=["not sure", "likely", "sure"].index)
    row = {"from": source, "sure": best, **{k: three(n[k][0], n[k][1], rings.ANGLE, best) for k in ("yaw", "pitch", "roll")}}
    if lens is None:
        end = n["field"][0] < 1.15 * rings.FLAT or n["field"][0] > 73          # at the end of what is tried: no answer, only a direction
        row["lens_degrees"] = three(n["field"][0], n["field"][1], 4., "not sure" if end else best)
    row["sure"] = least(row["yaw"], row["pitch"])
    row["marks_miss_px"] = {"middle": num(got["left_px"] / scale, 2), "worst": num(got["worst_px"] / scale, 2)}
    if not got["held"]["turn"]:
        row["note"] = "these marks do not fix the camera: add an upright edge, an edge front to back, or the horizon"
    elif got["other"]:
        row["other_answer"] = {"yaw": round(got["other"][0], 1), "pitch": round(got["other"][1], 1)}
        row["note"] = "two answers fit: name the front end first in an along edge, or say seen_from (above, below, left, right)"
    elif torn:
        row["note"] = "the marks contradict each other: a mark is wrong, or the picture's perspective is"
    places = {}
    for key, (at, error) in n.items():
        if key.startswith("at "):
            far = float(np.linalg.norm(error))
            places[key[3:]] = {"at": [round(float(v), 3) for v in at], "plus_minus": [num(v, 2) for v in error], "sure": min(rings.word(far, rings.SIZE), best, key=["not sure", "likely", "sure"].index)}
    if places:
        row["unit"] = marks.get("unit") or "the widest pair" if marks.get("pairs") else marks.get("unit") or "the first two points"
        row["places"] = places
        if marks.get("pairs") and "_flat" in n and n["_flat"][0] < .08:
            row["note"] = "seen almost straight from the front: how far a pair lies back cannot be read here"
    low, high = n["field"][0] - n["field"][1], n["field"][0] + n["field"][1]
    return row, ((max(rings.FLAT, low), high) if lens is None and row["lens_degrees"]["sure"] == "sure" else None), s, None


def counted(rgb, wanted, found, rows, lens, scale):
    """What repeats: what the caller asked for, or whatever goes round the surest rings. (rows, dots to mark)."""
    out, dots = [], []
    if not wanted:
        big = [i for i, r in enumerate(rows) if r["radius_px"]["sure"] == "sure" and found[i]["ratio"] > .25 and found[i]["ellipse"][2] > 30]
        done = []
        for i in sorted(big, key=lambda i: -found[i]["ellipse"][2]):
            ell = found[i]["ellipse"]
            if len(done) == 3 or any(np.hypot(*(ell[:2] - d[:2])) < .1 * d[2] and ell[2] > .5 * d[2] for d in done):
                continue                            # the rings of one wheel tell the same
            done.append(ell)
            for got in repeats.round_ring(rgb, ell, None, lens)[:2]:
                if got["sure"] == "sure":
                    out.append({"round": rows[i]["name"], "count": got["count"], "sure": got["sure"], "between": [num(v, 2) for v in got["between"]]})
        return out, dots
    names = [r["name"] for r in rows]
    for name, ask in wanted.items():
        if "line" in ask:
            ends = np.array(ask["line"], float) * scale
            got = repeats.along(rgb, *ends, ask["width"] * scale if "width" in ask else None)
            row = {"name": name, "count": got["count"], "sure": got["sure"]}
            if got.get("rivals"):
                row["or"] = got["rivals"]
            dots.append((name, got.get("places", []), got["sure"]))
        elif ask.get("ring") in names:
            got = repeats.round_ring(rgb, found[names.index(ask["ring"])]["ellipse"], ask.get("between"), lens)
            row = {"name": name, "round": ask["ring"], "count": got[0]["count"] if got else None, "sure": got[0]["sure"] if got else "cannot be counted"}
            if got:
                row["between"] = [num(v, 2) for v in got[0]["between"]]
                if "rival" in got[0]:
                    row["or"] = [got[0]["rival"]]
        else:
            row = {"name": name, "count": None, "sure": "cannot be counted", "note": f"no ring {ask.get('ring')} was found, there are: {', '.join(names) or 'none'}"}
        out.append(row)
    return out, dots


def mirrored(rgb, mask, parts, scale):
    """The mirror line of the whole and what breaks it, in the caller's pixels."""
    got = mirror.find(rgb, mask)
    if got is None:
        return None
    row = {"sure": got["sure"], "line": [[round(v / scale, 1) for v in p] for p in got["line"]], "degrees_from_upright": got["angle"], "outline_alike": got["same"],
           "breaks": [{"box": [round(v / scale) for v in b["box"]], "share": b["share"]} for b in got["breaks"]]}
    for b, raw in zip(row["breaks"], got["breaks"]):
        l, t, r, d = raw["box"]
        held = {n: float(m[t:d, l:r].sum() / max(1, m.sum())) for n, m in parts.items() if n and m[t:d, l:r].any()}
        if held:
            b["part"] = max(held, key=held.get)
    if got["sure"] == "not sure":
        row["note"] = "no mirror line in this picture: the thing is uneven, or seen from the side"
    return row


def thin_rows(rgb, wanted, mask, scale, unit):
    """How thick the named parts are from one end to the other. (rows, sides to mark)."""
    out, sides = [], []
    for name, ask in wanted.items():
        got = thick.measure(rgb, *(np.array(ask["line"], float) * scale), ask["about"] * scale if "about" in ask else None, mask=mask)
        if got is None:
            out.append({"name": name, "sure": "not sure", "note": "no two edges run along this line: move it to the middle of the part, or say about how many pixels thick it is"})
            continue
        row = {"name": name, "ends_px": [num(v / scale) for v in got["ends"]], "plus_minus": num(got["ends_error"] / scale, 2), "sure": got["ends_sure"],
               "along": [{"at": a, "px": num(w / scale), "plus_minus": num(e / scale, 2), "sure": s} for a, w, e, s in zip(got["at"], got["width"], got["error"], got["sure"])]}
        if unit:
            row["ends_in_unit"] = [num(v / scale / unit) for v in got["ends"]]
        if got["or"]:
            row["or_px"] = [num(v / scale) for v in got["or"]]
            row["note"] = "other edges run along it too, or it is not as thick as you said: look at marked.png and say about how many pixels thick it is"
        out.append(row)
        base = got["start"] + got["d"] * got["length"] * np.asarray(got["along"])[:, None]
        sides.append((name, [base + got["n"] * got["sides"][:, k:k + 1] for k in (0, 1)], got["ends_sure"]))
    return out, sides


def measure(picture, cutout=None, marks=None, lens=None, parts=None):
    """(answer, what to mark, working picture)."""
    marks = marks or {}
    unknown = set(marks) - {"rings", "pairs", "points", "upright", "across", "along", "horizon", "round", "level", "count", "thin", "unit", "size_unit", "miss_px", "middle", "seen_from"}
    if unknown:
        raise ValueError(f"unknown marks: {', '.join(sorted(unknown))}")
    for name, ask in {**marks.get("count", {}), **marks.get("thin", {})}.items():
        if "line" not in ask and (name in marks.get("thin", {}) or "ring" not in ask):
            raise ValueError(f"{name} needs a line of two places" + (" or a ring" if name in marks.get("count", {}) else ""))
    rgb, mask = edges.load(picture, cutout)
    original_size = rgb.shape[1::-1]
    scale = min(1., WORK / max(rgb.shape))
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask = None if mask is None else cv2.resize(mask.astype(np.float32), rgb.shape[1::-1], interpolation=cv2.INTER_AREA) > .5
    part_masks = {}
    for name, path in (parts or {}).items():
        part = whole_mask(path)
        width, height = part.shape[::-1]
        if (width, height) != original_size:
            raise ValueError(f"part mask {name!r} is {width} x {height} pixels, the picture is "
                             f"{original_size[0]} x {original_size[1]}; use a mask on the original picture canvas")
        part_masks[name] = (cv2.resize(part.astype(np.float32), rgb.shape[1::-1], interpolation=cv2.INTER_AREA) > .5
                            if scale < 1 else part)
    parts = part_masks
    shape = rgb.shape[:2]
    middle = np.array(marks["middle"], float) * scale if "middle" in marks else None
    e = edges.find(rgb, 1.6)
    named, names, lost, hits = marks.get("rings", {}), [], [], []
    for name, spots in named.items():
        r = rings.near(e, np.array(spots, float) * scale)
        if r:
            hits.append(r)
            names.append(name)
        else:
            lost.append(name)
    absent = [n for n in marks.get("round", {}) if n not in named]
    if absent:
        raise ValueError(f"round names rings that are not marked: {', '.join(absent)}")
    marks = {**marks, "_round": [(axis, hits[names.index(n)]["ellipse"]) for n, axis in marks.get("round", {}).items() if n in names]}
    row, seen, pieces, auto = camera_of(rgb, shape, marks, lens, scale, middle, mask is not None and not cutout)
    use = lens or seen
    found, rows = ring_rows(hits, shape, scale, use, names) if named else ring_rows(rings.rings(e), shape, scale, use)
    sizes(found, rows, shape, use, marks.get("size_unit"))
    vague = 0
    if not named:                                          # a guess nobody asked for helps nobody: only say that there is one
        keep = [i for i, r in enumerate(rows) if r["radius_px"]["sure"] != "not sure"]
        if len(rows) - len(keep) > BUSY:                   # leaves, sand and engraving bend like rings: there only the sure ones and those that share an axis count
            keep = [i for i in keep if rows[i]["radius_px"]["sure"] == "sure" or "axis" in rows[i]]
        big = max((f["ellipse"][2] for f in found), default=0)
        for f, r in zip(found, rows):
            if f["ellipse"][2] < min(40, .12 * big):
                r["tilt_degrees"]["sure"], r["note"] = "not sure", "small: the head of a rivet, a knob or a ball looks like this too, so the tilt says nothing"
        vague, found, rows = len(rows) - len(keep), [found[i] for i in keep], [rows[i] for i in keep]
    answer = {"schema": "artpipe.measure/1", "picture": str(picture), "size": [round(v / scale) for v in shape[::-1]], "camera": row,
              "lens_degrees_used": [round(float(v), 1) for v in rings.lenses(use, shape)], "lens_from": "given" if lens else "picture" if seen else "unknown, every lens counted",
              "rings": rows}
    if vague:
        answer["more_rings_unsure"] = vague
    if vague > BUSY and not named:
        answer["note"] = "a busy picture: mark the rings you want, five or more places on each"
    if lost:
        answer["no_ring_there"] = lost
    answer["repeats"], dots = counted(rgb, marks.get("count"), found, rows, use, scale)
    unit = next((r["radius_px"]["value"] for r in rows if r["name"] == marks.get("size_unit")), None)
    answer["thin"], sides = thin_rows(rgb, marks.get("thin", {}), mask, scale, unit)
    for name, m in parts.items():
        y, x = np.nonzero(m)
        if len(x):
            box = [round(float(v) / scale) for v in (x.min(), y.min(), x.max() + 1, y.max() + 1)]
            answer.setdefault("parts", {})[name] = {"box": box, "mirror": mirrored(rgb, m, {}, scale)}
    if mask is not None and not mask.all():
        answer["mirror"] = mirrored(rgb, mask, parts, scale)
    ink = [(r["name"], f["ellipse"], r["radius_px"]["sure"]) for f, r in zip(found, rows)]
    line = answer.get("mirror")
    return answer, {"rings": ink, "edges": (pieces, auto["axis"]) if auto else None, "dots": dots, "sides": sides, "scale": scale,
                    "mirror": line if line and line["sure"] != "not sure" else None, "counts": answer["repeats"]}, rgb


def whole_mask(path):
    """A part mask: white on black, or a cutout with see-through ground."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read {path}")
    if img.ndim == 3:
        img = img[..., 3] if img.shape[2] == 4 and img[..., 3].min() < 250 else img[..., :3].max(2)
    return img > img.max() * .5


def mark(rgb, marks):
    """The picture, paled, with every measured ring on it. Dashed is not sure."""
    im = (rgb * .55 + 105).clip(0, 255).astype(np.uint8).copy()
    if marks["edges"]:
        for q, k in zip(*marks["edges"]):
            if k >= 0:
                a, b = np.round(q * 8).astype(int).reshape(2, 2)
                cv2.line(im, tuple(map(int, a)), tuple(map(int, b)), [(230, 30, 30), (0, 130, 0), (20, 60, 255)][k], 2, cv2.LINE_AA, 3)
    if marks["mirror"]:
        a, b = (np.round(np.array(p) * marks["scale"]).astype(int).tolist() for p in marks["mirror"]["line"])
        cv2.line(im, a, b, (190, 0, 190), 2, cv2.LINE_AA)
        for b in marks["mirror"]["breaks"]:
            l, t, r, d = (round(v * marks["scale"]) for v in b["box"])
            cv2.rectangle(im, (l, t), (r, d), (190, 0, 190), 2)
    for name, pair, sure in marks["sides"]:
        for side in pair:
            cv2.polylines(im, [np.round(side * 8).astype(np.int32)], False, (230, 30, 30) if sure == "sure" else (230, 130, 0), 1, cv2.LINE_AA, 3)
        label(im, name, pair[1][len(pair[1]) // 2] + [6, 0], (230, 30, 30))
    for name, places, sure in marks["dots"]:
        for i, p in enumerate(places):
            cv2.circle(im, tuple(int(round(v)) for v in p), 5, (20, 60, 255), 2 if sure == "sure" else 1, cv2.LINE_AA)
            label(im, str(i + 1), np.array(p) + [6, -6], (20, 60, 255))
    counts = {}
    for c in marks["counts"]:
        if "round" in c and c["count"]:
            counts.setdefault(c["round"], []).append(f"{c['count']}{'' if c['sure'] == 'sure' else '?'}")
    for i, (name, ell, sure) in enumerate(marks["rings"]):
        ink, line = INKS[i % len(INKS)], np.round(rings.outline(ell, 720) * 8).astype(np.int32)
        if sure == "sure":
            cv2.polylines(im, [line], True, ink, 3, cv2.LINE_AA, 3)
        else:
            dash = 24 if sure == "likely" else 8
            for k in range(0, 720, dash * 2):
                cv2.polylines(im, [line[k:k + dash]], False, ink, 2, cv2.LINE_AA, 3)
        p = rings.outline(ell, 360)[(i * 47 + 20) % 360]
        label(im, " ".join([name, *(f"x{v}" for v in counts.get(name, []))]), p, ink)
    return im


def label(im, text, at, ink):
    at = (int(np.clip(at[0], 4, im.shape[1] - 90)), int(np.clip(at[1], 18, im.shape[0] - 6)))
    for colour, wide in (((255, 255, 255), 5), (ink, 2)):
        cv2.putText(im, text, at, cv2.FONT_HERSHEY_SIMPLEX, .6, colour, wide, cv2.LINE_AA)


def marks_of(text):
    return json.loads(text if text.lstrip().startswith("{") else Path(text).read_text())


def lens_of(text):
    if text in LENSES:
        return LENSES[text]
    low, _, high = text.partition("-")
    return float(low), float(high or low)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("picture")
    parser.add_argument("--cutout")
    parser.add_argument("--part", action="append", default=[], metavar="NAME=MASK.png")
    parser.add_argument("--marks", default="{}", type=marks_of)
    parser.add_argument("--out")
    parser.add_argument("--lens", default="unknown")
    args = parser.parse_args(argv)
    try:
        answer, marks, rgb = measure(args.picture, args.cutout, args.marks, lens_of(args.lens), dict(p.split("=", 1) for p in args.part))
    except (OSError, ValueError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1
    if args.out:
        out = Path(args.out)
        empty_folder(out)
        cv2.imwrite(str(out / "marked.png"), mark(rgb, marks)[..., ::-1])
        (out / "measured.json").write_text(json.dumps(answer, indent=1))
    print(json.dumps(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
