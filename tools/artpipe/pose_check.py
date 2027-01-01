"""Does the drawn figure take the pose? Joints found in the picture against the joints of the skeleton.

`compare` is the measure, `draw` the loop around it: draw, look for the joints, and draw again with the next seed
while they are too far off. The finder is the keypoints block (DWPose on the CPU). Without its models or library the
first picture is kept and `pose.json` says that nothing was checked. Another seed is another picture: it may lose the style
or a held thing, and the note says so. When the caller has named a model for role `gate`, its hint about that stands beside it.
Top-level imports stay standard library only.
"""
import json
import shutil

SCHEMA = "artpipe.pose/1"
TRIES = 4
# COCO-18 index -> the finder's name. Hips and shoulders place the figure, the limb ends make the pose.
JOINTS = {2: "r_shoulder", 3: "r_elbow", 4: "r_wrist", 5: "l_shoulder", 6: "l_elbow", 7: "l_wrist",
          8: "r_hip", 9: "r_knee", 10: "r_ankle", 11: "l_hip", 12: "l_knee", 13: "l_ankle"}
TRUNK = (2, 5, 8, 11)
LIMBS = tuple(i for i in JOINTS if i not in TRUNK)
# Shares of the body length (neck to hips to knees to ankles, as drawn on the skeleton).
JOINT_OFF = 0.16      # one limb joint this far away is in another place
MEAN_OFF = 0.09       # all limb joints together
UNSURE = 0.3          # a joint found with less confidence counts as not found
MISSING = 2           # more limb joints not found than this: no figure that can be judged


def _length(points):
    def gap(a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    legs = [gap(points[a], points[b]) + gap(points[b], points[c]) for a, b, c in ((8, 9, 10), (11, 12, 13))
            if all(points[i] for i in (a, b, c))]
    hips = [points[i] for i in (8, 11) if points[i]]
    top = points[1] or points[2] or points[5]
    trunk = gap(top, [sum(v) / len(hips) for v in zip(*hips)]) if hips and top else 0
    return max(trunk + (max(legs) if legs else 0), 1.0)


def compare(asked, found):
    """`asked`: 18 pixel points or None. `found`: {name: (x, y, confidence)}. -> the verdict of one picture.

    The figure may stand a little beside the skeleton or be a little larger, so a shift and one scale are taken out."""
    want = {i: asked[i] for i in JOINTS if asked[i]}
    have = {i: found[JOINTS[i]][:2] for i in want if JOINTS[i] in found and found[JOINTS[i]][2] >= UNSURE}
    limbs = [i for i in LIMBS if i in want]
    missing = [JOINTS[i] for i in limbs if i not in have]
    if len(missing) > MISSING or len(have) < 4:
        return {"ok": False, "off": None, "joints": {}, "missing": missing, "reason": "the joints of a figure were not found"}
    ids = list(have)
    n = len(ids)
    wc, hc = ([sum(p[i][k] for i in ids) / n for k in (0, 1)] for p in (want, have))
    spread = sum((want[i][k] - wc[k]) ** 2 for i in ids for k in (0, 1))
    along = sum((want[i][k] - wc[k]) * (have[i][k] - hc[k]) for i in ids for k in (0, 1))
    scale = min(1.2, max(0.85, along / spread)) if spread else 1.0
    unit = _length(asked)
    move = [max(-0.12 * unit, min(0.12 * unit, hc[k] - wc[k])) for k in (0, 1)]

    def gap(i, j):
        return sum((have[j][k] - (wc[k] + move[k] + (want[i][k] - wc[k]) * scale)) ** 2 for k in (0, 1)) ** 0.5 / unit

    off = {i: gap(i, i) for i in limbs if i in have}
    mean = sum(off.values()) / len(off)
    far = [JOINTS[i] for i, v in off.items() if v > JOINT_OFF]
    ok = not far and mean <= MEAN_OFF
    out = {"ok": ok, "off": round(mean, 3), "joints": {JOINTS[i]: round(v, 3) for i, v in off.items()}, "missing": missing}
    if not ok:
        other = {i: i + 3 if i in (2, 3, 4, 8, 9, 10) else i - 3 for i in limbs}
        turned = [gap(i, other[i]) for i in off if other[i] in have]
        out["reason"] = ("left and right are exchanged: the figure is seen from the other side"
                         if turned and max(turned) <= JOINT_OFF else
                         "out of place: " + ", ".join(far) if far else "the whole figure is off the pose")
    return out


def look(path, asked, finder):
    """The verdict on the figure nearest the skeleton in the picture at `path`."""
    import numpy as np
    from PIL import Image
    import keypoints

    with Image.open(path) as im:
        rgba = np.asarray(im.convert("RGBA"))
    people = [s for s in keypoints.detect(rgba, subject="person", parts=("body",), min_confidence=0.2,
                                          estimator=finder)["subjects"]]
    rows = [compare(asked, {n: (p["x"], p["y"], p["confidence"]) for n, p in s["points"].items()}) for s in people]
    if not rows:
        return {"ok": False, "off": None, "joints": {}, "missing": [], "figures": 0, "reason": "no figure was found"}
    best = min(rows, key=rank)
    return {**best, "figures": len(rows)}


def rank(row):
    return (not row["ok"], row["off"] is None, len([v for v in row["joints"].values() if v > JOINT_OFF]), row["off"] or 0)


def finder():
    """(finder, None) or (None, why there is none and what installs it)."""
    import refpose

    if gone := refpose.lacking():
        return None, f"{gone[0]} not installed. To install the pose finder: {gone[1]}"
    try:
        from startup_env import load_onnxruntime
        load_onnxruntime()
        import keypoints
        return keypoints.Estimator(), None
    except (ImportError, FileNotFoundError) as exc:
        return None, str(exc).split(";")[0]


def plan_notes(step):
    """Say before the run that the figure will not be checked."""
    from contract import generates_skeleton
    import refpose
    import ways

    if step["kind"] != "pose" or step.get("batch_size", 1) > 1 or not generates_skeleton(step) or not (gone := refpose.lacking()):
        return []
    return [ways.left_out(step, f"The pose finder ({gone[0]})", "the generated figure is not compared with the asked pose", gone[1])]


def hint(step, path):
    """What the vision model the caller named says of the kept figure: (its look, None), (None, why there is none), (None, None) unasked."""
    import picture_gate

    wish = (step.get("prompt") or "").strip()
    if not wish or not picture_gate.asked():
        return None, None
    try:
        seen = picture_gate.look(path, wish, picture_gate.ready())
    except Exception as exc:      # the figure is done, whatever happens to the hint
        return None, str(exc) or type(exc).__name__
    return seen, None if seen else "the vision model gave no readable answer"


def lost(seen):
    """What the model misses of the prompt, in words, or "" for nothing."""
    style = [] if seen["style_matches"] else [f"the style is {seen['style_seen'] or 'another one'}, asked was {seen['style_asked'] or 'another one'}"]
    return "; ".join(style + ([f"not seen: {', '.join(seen['missing'])}"] if seen["missing"] else []))


def draw(step, asked, dest, render, graph, *, tries=TRIES, get=finder, get_hint=hint):
    """Render until the figure takes the pose, by its measured joints alone. The best try is the step's first pass; `pose.json` lists them all."""
    from picture_gate import HINT, reseed

    first = render(graph)
    doc = {"schema": SCHEMA, "checked": False, "ok": None, "tries": []}
    look_for, why = get()
    if look_for is None:
        doc["note"] = f"The pose was not checked: {why}"
    else:
        paths, rows = [first], doc["tries"]
        for n in range(tries):
            if n:
                paths.append(render(reseed(graph, n)))
            rows.append({"seed": (step["seed"] + n) % 2**64, "file": paths[n].name, **look(paths[n], asked, look_for)})
            if rows[n]["ok"]:
                break
        best = min(range(len(rows)), key=lambda i: rank(rows[i]))
        notes = []
        doc.update(checked=True, ok=rows[best]["ok"], chosen=best + 1, seed=rows[best]["seed"], off=rows[best]["off"])
        if not doc["ok"]:
            notes.append(f"The figure does not take the pose in {len(rows)} {'try' if len(rows) == 1 else 'tries'}; "
                         f"the closest is kept. {rows[best]['reason'][0].upper()}{rows[best]['reason'][1:]}.")
        if best:        # later steps read the first pass
            kept = first.with_name("try-01" + first.suffix)
            first.rename(kept)
            rows[0]["file"] = kept.name
            shutil.copyfile(paths[best], first)
            notes.append(f"Try {best + 1} was taken for its pose. Another seed may lose the style or a held thing: compare it with the other tries in pose.json.")
            seen, blind = get_hint(step, first)
            if seen:
                rows[best]["look"] = {**seen, "hint": HINT}
                if gone := lost(seen):
                    notes.append(f"The vision model remarks: {gone}. {HINT}")
            elif blind:
                notes.append(f"The hint of the vision model was not given: {blind}")
        if notes:
            doc["note"] = " ".join(notes)
    (dest / "pose.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return first


def warnings(dest):
    path = dest / "pose.json"
    note = json.loads(path.read_text(encoding="utf-8")).get("note") if path.is_file() else None
    return [note] if note else []
