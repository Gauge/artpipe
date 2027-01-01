"""How often the measuring helper is right, on made-up pictures whose sizes are known.

    python measure_count.py FROM TO FOLDER [--marked]      runs scenes FROM up to TO, saves pictures and rows to FOLDER
    python measure_count.py --sum FOLDER                   the table over all rows in FOLDER

Every value the helper gives is held against the truth. Wrong is: off by more than 3 percent, 3 degrees (4 for the lens), or a count
that is not exact. The marks a caller would set are taken from the truth and shaken by about 2 pixels.
"""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "tools/artpipe"), str(Path(__file__).resolve().parent)]
import measure_scenes as scenes
from workbench import measure
from workbench.seen import rings

BETWEEN = {"spokes": lambda n: (.3, .75), "teeth": lambda n: (1 - 3 / n, 1.02), "rivets": lambda n: (.72, .88)}
SHAKE = 1.4


def match(row, true):
    """The true circle this found ring lies on, or None."""
    x, best = row["centre"], None
    for ell, circle in true:
        r = row["radius_px"]["value"]
        if np.hypot(*(ell[:2] - x)) > .2 * ell[2] + 3 or abs(ell[2] / r - 1) > .3:
            continue
        # the long half stands square to where the short half points, and that is counted from upright
        mine = np.array([*x, r, r * row["short_to_long"]["value"], np.radians(row["leans_towards"])])
        off = np.abs(rings.distance(ell, rings.outline(mine, 48))[0]).max() / max(ell[2], 45)
        if best is None or off < best[0]:
            best = (off, ell, circle)
    return best[1:] if best and best[0] < .12 else None


def ring_values(answer, true, how):
    out, known = [], {}
    for row in answer["rings"]:
        hit = match(row, true)
        if hit is None:
            out.append((how, "ring size", row["radius_px"]["sure"], None, f"{row['name']}: no true curve"))
            continue
        ell, circle = hit
        known[row["name"]] = circle
        out.append((how, "ring size", row["radius_px"]["sure"], 100 * abs(row["radius_px"]["value"] / ell[2] - 1), row["name"]))
        out.append((how, "short to long", row["short_to_long"]["sure"], 100 * abs(row["short_to_long"]["value"] / (ell[3] / ell[2]) - 1), row["name"]))
        out.append((how, "tilt", row["tilt_degrees"]["sure"], abs(row["tilt_degrees"]["value"] - circle["tilt"]), row["name"]))
    for row in answer["rings"]:
        base = known.get(row["size"]["unit"])
        if row["name"] in known and base and row["name"] != row["size"]["unit"]:
            out.append((how, "size against another ring", row["size"]["sure"], 100 * abs(row["size"]["value"] / (known[row["name"]]["radius"] / base["radius"]) - 1), row["name"]))
    groups = {}
    for row in answer["rings"]:
        if row.get("axis") and row["name"] in known and known[row["name"]]["name"] != "ball":
            groups.setdefault((row["axis"], row["axis_sure"]), []).append(known[row["name"]]["axis"])
    for (name, sure), axes in groups.items():
        if len(axes) > 1:
            out.append((how, "one axis", sure, max(float(np.degrees(np.arccos(min(1, abs(axes[0] @ a))))) for a in axes), name))
    return out


def camera_values(answer, truth, how, square):
    c, out = answer["camera"], []
    if "yaw" not in c:
        return out
    off = c["yaw"]["value"] - truth["yaw"]
    if square:                                              # straight edges cannot tell the front from the side
        off = (off + 45) % 90 - 45
    out.append((how, "yaw", c["yaw"]["sure"], abs(off), ""))
    out.append((how, "pitch", c["pitch"]["sure"], abs(c["pitch"]["value"] - truth["pitch"]), ""))
    if "lens_degrees" in c:
        out.append((how, "lens", c["lens_degrees"]["sure"], abs(c["lens_degrees"]["value"] - truth["field"]) * .75, ""))
    return out


def marks_for(truth, rng):
    """What a careful caller would click, and the true answers to it."""
    view, world = truth["view"], truth["world"]
    at = lambda p: (view.project(np.asarray(p, float)[None])[0, :2] + rng.normal(0, SHAKE, 2)).round(1).tolist()
    marks, want = {"rings": {}, "count": {}, "thin": {}, "miss_px": 2.5}, {}
    for r in world["repeats"]:
        if "ring" in r:
            circle = view.circle(r["centre"], r["axis"], r["ring"])["points"]
            marks["rings"]["rim"] = (circle[:: len(circle) // 9][:9] + rng.normal(0, SHAKE, (9, 2))).round(1).tolist()
            marks["count"][r["what"]] = {"ring": "rim", "between": BETWEEN[r["what"]](r["count"])}
        else:
            a, b = r["line"]
            step = (b - a) / r["count"]
            first, last = (.51, .49) if r["what"] == "planks" else (.5, .5)
            marks["count"][r["what"]] = {"line": [at(a + step * first), at(b - step * last)]}
        want[r["what"]] = r["count"]
    for i, r in enumerate(world["rods"]):
        a, b = r["a"] + (r["b"] - r["a"]) * .05, r["a"] + (r["b"] - r["a"]) * .95
        marks["thin"][f"rod{i}"] = {"line": [at(a), at(b)]}
        half = view.thickness((a + b) / 2, b - a, (r["r"][0] + r["r"][1]) / 2)
        marks["thin"][f"rod{i}"]["about"] = round(half * rng.uniform(.85, 1.15))
        want[f"rod{i}"] = lambda u, a=a, b=b, r=r: view.thickness(a + (b - a) * u, b - a, r["r"][0] + (r["r"][1] - r["r"][0]) * (.05 + .9 * u))
    # edges and mirrored places of a box as large as the thing
    size = np.array([rng.uniform(.4, .9), rng.uniform(.4, .9), rng.uniform(.5, 1.2)])
    corner = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * size
    marks["upright"] = [[at(corner[a]), at(corner[a] + [0, 2 * size[1], 0])] for a in (0, 1, 4, 5)]
    marks["along"] = [[at(corner[a] + [0, 0, 2 * size[2]]), at(corner[a])] for a in (0, 2, 4, 6)]
    places = rng.uniform(-1, 1, (4, 3)) * size
    places[:, 0] = np.abs(places[:, 0]) + .12
    marks["pairs"] = {f"p{i}": [at(p), at(p * [-1, 1, 1])] for i, p in enumerate(places)}
    marks["unit"] = f"p{int(places[:, 0].argmax())}"
    if not marks["rings"]:
        del marks["rings"]
    return marks, want, places


def told_values(answer, want, places):
    out = []
    for row in answer["repeats"]:
        if "name" not in row:                                # found alone, the caller asked for none
            continue
        out.append(("marked", "count round a ring" if "round" in row or "note" in row else "count in a row", row["sure"] if row["count"] else "not sure", 0. if row["count"] == want[row["name"]] else 99., f"{row['name']} {row['count']} for {want[row['name']]}"))
    for row in answer["thin"]:
        for one in row.get("along", []):
            out.append(("marked", "thickness", one["sure"], 100 * abs(one["px"] / want[row["name"]](one["at"]) - 1), row["name"]))
        if "ends_px" in row:
            out.append(("marked", "thickness at the ends", row["sure"], max(100 * abs(v / want[row["name"]](u) - 1) for u, v in enumerate(row["ends_px"])), row["name"]))
    unit = 2 * places[:, 0].max()
    base = answer["camera"].get("places", {})
    k = int(places[:, 0].argmax())
    for a in range(len(places)):
        one, zero = base.get(f"p{a} left"), base.get(f"p{k} left")
        if one and zero and a != k:                          # differences do not care where the middle was put
            gap = np.subtract(one["at"], zero["at"]) - (places[a] - places[k]) / unit
            out.append(("marked", "place in space", min(one["sure"], zero["sure"], key=["not sure", "likely", "sure"].index), 100 * float(np.linalg.norm(gap)), f"p{a}"))
    return out


def one(number, folder, marked=False):
    s = scenes.scene(number)
    truth, rng = s["truth"], np.random.default_rng(number)
    name = folder / f"{number:03}.png"
    cv2.imwrite(str(name), s["image"][..., ::-1])
    cut = folder / f"{number:03}_cut.png"
    cv2.imwrite(str(cut), s["mask"].astype(np.uint8) * 255)
    true = [(rings.fit(c["points"]), c) for c in truth["circles"]]
    true = [(ell, c) for ell, c in true if ell is not None]  # seen exactly from the side a circle is a line
    rows = []
    answer, ink, rgb = measure.measure(name)
    rows += ring_values(answer, true, "lens unknown") + camera_values(answer, truth, "straight edges", True)
    for r in answer["repeats"]:
        rows.append(("alone", "count round a ring", r["sure"], 0. if any(r["count"] == w["count"] for w in truth["world"]["repeats"]) else 99., f"{r['count']}"))
    if marked:
        cv2.imwrite(str(folder / f"{number:03}_marked.png"), measure.mark(rgb, ink)[..., ::-1])
    if truth["kind"] == "mirror" or truth["kind"] in ("house", "turned"):
        m = measure.mirrored(rgb, s["mask"], {}, 1.)
        plane = truth["kind"] == "mirror" and abs(truth["yaw"]) < 1
        if truth["kind"] != "turned":                        # a thing turned on a lathe is alike on both sides from everywhere
            x = truth["view"].project(np.zeros((1, 3)))[0, 0]
            rows.append(("cutout", "mirror line", m["sure"], 100 * abs(np.mean([p[0] for p in m["line"]]) - x) / 1000 if plane else 99., "straight" if plane else "no line there"))
    marks, want, places = marks_for(truth, rng)
    answer, ink, rgb = measure.measure(name, None, marks)
    rows += camera_values(answer, truth, "marked", False) + told_values(answer, want, places)
    if marked:
        cv2.imwrite(str(folder / f"{number:03}_told.png"), measure.mark(rgb, ink)[..., ::-1])
    if truth["circles"]:
        answer, _, _ = measure.measure(name, None, None, (truth["field"], truth["field"]))
        rows += ring_values(answer, true, "lens given")
    return [{"scene": number, "kind": truth["kind"], "style": truth["style"], "lens": truth["field"], "how": h, "what": w, "sure": s, "off": o if o is None else float(o), "note": n} for h, w, s, o, n in rows]


def table(rows):
    print("| what | how | sure | of these wrong | likely | more than 9 off | not sure | middle error of sure |\n|---|---|---|---|---|---|---|---|")
    total = [0, 0]
    for key in sorted({(r["what"], r["how"]) for r in rows}):
        mine = [r for r in rows if (r["what"], r["how"]) == key]
        by = {w: [np.inf if r["off"] is None else r["off"] for r in mine if r["sure"] == w] for w in ("sure", "likely", "not sure")}
        bad = sum(v > 3 for v in by["sure"])
        total[0] += len(by["sure"])
        total[1] += bad
        print(f"| {key[0]} | {key[1]} | {len(by['sure'])} | {bad} | {len(by['likely'])} | {sum(v > 9 for v in by['likely'])} | {len(by['not sure']) + sum(r['sure'] == 'cannot be counted' for r in mine)} | {np.median(by['sure']) if by['sure'] else 0:.2f} |")
    print(f"\nsure in all {total[0]}, wrong {total[1]}, that is {100 * total[1] / max(1, total[0]):.1f} percent, from {len({r['scene'] for r in rows})} pictures")
    for r in rows:
        if r["sure"] == "sure" and (r["off"] is None or r["off"] > 3):
            print("wrong:", r["scene"], r["kind"], r["style"], r["lens"], r["how"], r["what"], r["note"], "off", r["off"] if r["off"] is None else round(r["off"], 1))


def main():
    if sys.argv[1] == "--sum":
        table([r for f in sorted(Path(sys.argv[2]).glob("rows_*.json")) for r in json.loads(f.read_text())])
        return
    first, last, folder = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    folder.mkdir(parents=True, exist_ok=True)
    for number in range(first, last):
        rows = one(number, folder, "--marked" in sys.argv)
        (folder / f"rows_{number:03}.json").write_text(json.dumps(rows))
        print(number, rows[0]["kind"] if rows else "", len(rows), flush=True)


if __name__ == "__main__":
    main()
