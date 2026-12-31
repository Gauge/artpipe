"""Four drawings of a dressed figure in a tight plain grey suit. The kind greybody fits the body to them.

  python tools/artpipe/bodysuit.py FIGURE.json

FIGURE.json is the file of docs/artpipe/PEEL.md; needed here are figure, who, age and views (four). Written to WORK/body/:
suit_VIEW.png (the figure in the suit alone on transparency), whole_VIEW.png (the same on its ground), record.json,
clothes_VIEW.png of both sides (red: loose things and hands, green: trousers, blue: hands and tight cloth).
Loose clothes do not say where the body ends, a tight suit does. Grown figures only.
"""
import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

import peel
import peel_match

VIEWS = ("000", "090", "180", "270")
SUIT = ("a plain matt mid-grey fencing suit of stiff thick padded cloth, cut close to the figure: a narrow jacket with a high collar and narrow sleeves to "
        "the wrists, its front one even plain surface without buttons, that reaches down over the hips to the top of the thighs, below it narrow long "
        "trousers of the same grey cloth down to the ankles and grey socks. A tight smooth swimming cap of the same grey, without a peak, covers the whole skull. All hair is put away under it, no hair hangs down at the neck or the back")
WORDS = {"figure": "person", "face": "face", "hand": "hand", "suit": "grey suit", "cap": "grey cap", "hair": "long hair"}
# shares of the figure's height, or of an area; a grave one refuses the drawing
LIMITS = {"face_moved": .012, "hands_moved": .02, "feet_moved": .02, "height": .02, "outside": .03, "colour": .04, "hair": .012}


def person(who):
    """who stands there without what is said of hair and clothes: that would be drawn again"""
    return re.split(r",|\bwith\b|\bwearing\b|\bin an?\b|[.;:]", who)[0].strip() or who


def words(f, a, front=False):
    who = person(f["who"])
    turn = f"seen {peel.SEEN[a]}"
    ref = (" The first picture decides the direction and the stance. The second picture shows only which suit and cap it is." if front else "") + (
        " The figure keeps facing the same edge of the picture, in strict profile." if a in ("090", "270") else " Only the back shows, no face." if a == "180" else "")
    return (f"Change only the clothes and the hair: {who}, {turn}, now wears {SUIT}."
            f"{ref} All other clothes, belts, bags and shoes are gone. The build under the clothes is that of this person, "
            "neither slimmer nor stronger. Face, hands, stance, arms, legs, size and place in the picture stay exactly the same. "
            "Plain even light grey background.")


def plain(pic, figure, skin):
    """The suit as one even grey made from its outline alone: only the outline counts, and no kept picture can show the body under the cloth."""
    tall = float(np.ptp(np.flatnonzero(figure.any(1)))) or 1.
    figure = peel.blur(figure * 1., .003 * tall) > .5                # no small step or point in the outline either
    deep = np.clip(nd.distance_transform_edt(figure) / (.035 * tall), 0, 1)
    grey = peel.blur(95 + 50 * np.sqrt(deep), .01 * tall)[..., None]
    t = peel.blur((figure & ~peel.near(skin, 3)) * 1., 1.)[..., None]
    ground = np.median(pic[~peel.near(figure | skin, 20)], 0) if (~peel.near(figure | skin, 20)).any() else np.full(3, 200.)
    on = peel.blur((figure | skin) * 1., .7)[..., None]
    return (pic * (1 - t) + grey * t) * on + ground * (1 - on), figure | skin


def trunk_only(figure):
    """the largest piece, without threads that hang on it"""
    lb, k = nd.label(nd.binary_opening(figure, iterations=2))
    return figure & peel.near(lb == 1 + int(np.argmax(nd.sum(lb > 0, lb, range(1, k + 1)))), 3) if k else figure


def measure(was, now, pic):
    """was: masks of the dressed picture, now: masks of the drawing already bent onto it"""
    fig, new = was["figure"], now["figure"]
    rows = np.flatnonzero(fig.any(1))
    tall = float(np.ptp(rows)) or 1.
    middle = lambda m: np.array(nd.center_of_mass(m))
    facts = {}
    for name in ("face", "hand"):
        if was[name].sum() > 150:
            facts[name + ("_moved" if name == "face" else "s_moved")] = round(
                float(np.hypot(*(middle(was[name]) - middle(now[name]))) / tall), 4) if now[name].sum() > 80 else 1.
    grew = np.flatnonzero(new.any(1))
    facts["feet_moved"] = round(abs(float(rows[-1] - grew[-1])) / tall, 4) if len(grew) else 1.
    facts["height"] = round(max(0., float(rows[0] - grew[0])) / tall, 4) if len(grew) else 1.
    far = nd.distance_transform_edt(~fig)
    facts["outside"] = round(float((new & (far > .006 * tall)).sum() / max(1, new.sum())), 4)
    skin = now["face"] | now["hand"]
    p = peel.lab(pic)
    inner = nd.binary_erosion(new & ~peel.near(skin, .02 * tall), iterations=max(2, int(.006 * tall)))
    facts["colour"] = round(float((np.hypot(p[..., 1], p[..., 2])[inner] > 12).mean()), 4) if inner.any() else 1.
    return facts


def faults(facts):
    return [f"{k} {v} (at most {LIMITS[k]})" for k, v in facts.items() if v > LIMITS[k]]


def cost(facts):
    return sum(v / LIMITS[k] for k, v in facts.items())


def draw(f, a, seeds, rounds=2):
    """the best suit drawing of one view: (picture, masks, facts)"""
    out, log = Path(f["work"]) / "body", f["record"].setdefault(a, {"tries": []})
    done = out / f"suit_{a}.png"
    if done.is_file() and log.get("seed") is not None:
        return
    dressed = peel.read(f["views"][a])
    was = {k: v > 127 for k, v in peel.label(f, f"suit-dressed-{a}", {"v" + a: f["views"][a]}, WORDS)["v" + a].items()}
    tries = []
    for rnd in range(rounds):
        front = [str(out / "whole_000.png")] if a != "000" else []   # every second drawing only: the reference can turn the figure to the front
        steps = [{"id": f"s{a}n{rnd * seeds + s}", "kind": "edit", "engine": "klein", "input": f["views"][a], "prompt": words(f, a, bool(front) and s % 2 == 1),
                  "seed": f.get("seed", 100) + 70000 + 10 * int(a) + rnd * seeds + s, **({"references": front} if front and s % 2 == 1 else {})} for s in range(seeds)]
        tag = hashlib.sha1(json.dumps(steps).encode() + b"".join(Path(p).read_bytes() for p in front)).hexdigest()[:6]
        got = peel.art(f, f"suit-{a}-{tag}", steps)
        steps = [t for t in steps if Path(got[t["id"]]).is_file()]   # an earlier run may have thrown some away
        if not steps:
            continue
        found = peel.label(f, f"suit-{a}-{tag}", {t["id"]: got[t["id"]] for t in steps}, WORDS)
        for t in steps:
            keep = peel.near(was["face"] | was["hand"], 6)
            if keep.sum() < 400:                                     # from behind only the hands are the same
                keep = was["figure"]
            pic, also, _ = peel_match.align(dressed, peel.read(got[t["id"]]), keep)
            now = {k: also(v) > 127 for k, v in found[t["id"]].items()}
            now["figure"] |= now["face"] | now["hand"] | now["suit"] | now["cap"]
            hair = now.pop("hair") & ~peel.near(now["face"], 2)      # hair that hangs down is no body; a beard stays with the face
            rows = np.flatnonzero(now["figure"].any(1))
            hair[:rows[0] + int(.1 * np.ptp(rows))] = False          # the skull itself is never cut
            share = round(float((hair & now["figure"]).sum() / max(1, now["figure"].sum())), 4)
            now["figure"] = trunk_only(now["figure"] & ~peel.near(hair, 1))
            facts = {**measure(was, now, pic), "hair": share}
            Path(got[t["id"]]).unlink(missing_ok=True)               # what stays is the even picture below
            if any(facts.get(k, 0) > 3 * LIMITS[k] for k in ("face_moved", "outside", "height", "colour")) or a == "180" and now["face"].sum() > .006 * now["figure"].sum():
                log["tries"].append({"seed": t["seed"], **facts, "faults": ["another view, another stance or not the suit"], "thrown_away": True})
                print(json.dumps({"view": a, **log["tries"][-1]}), flush=True)
                continue
            tries.append((len(faults(facts)), cost(facts), t["seed"], pic, now, facts))
            log["tries"].append({"seed": t["seed"], **facts, "faults": faults(facts)})
            print(json.dumps({"view": a, **log["tries"][-1]}), flush=True)
        if tries and min(t[0] for t in tries) == 0:
            break
    if not tries:
        log["open"] = ["no drawing kept view and stance in the plain suit"]
        save(f)
        if a == "000":
            raise SystemExit(json.dumps({"ok": False, "stopped_at": a, "why": f"{log['open'][0]}, run again with another seed"}))
        return                                                       # the body is fitted to the other views
    bad, _, seed, pic, now, facts = min(tries, key=lambda t: t[:2])
    log.update(seed=seed, facts=facts, open=faults(facts))
    pic, figure = plain(pic, now["figure"], (now["face"] | now["hand"]) & now["figure"])
    peel.save(pic, out / f"whole_{a}.png")
    peel.save(np.dstack([pic, peel.blur(figure * 255., .7)]), done)
    save(f)


def clothes(f):
    """which edge of the dressed sides says something of the body: clothes_VIEW.png with loose things, trousers and hands, tight cloth"""
    out = Path(f["work"]) / "body"
    if all((out / f"clothes_{a}.png").is_file() for a in ("090", "270")):
        return
    ask = {"hair": WORDS["hair"], "hand": WORDS["hand"], "legs": "trousers", "top": "coat, jacket, tunic or shirt",
           **{f"{k}{n}": x for k in ("loose", "tight") for n, x in enumerate(f.get(k, []))}}
    found = peel.label(f, "sides-" + hashlib.sha1(json.dumps(ask).encode()).hexdigest()[:6], {"v" + a: f["views"][a] for a in ("090", "270")}, ask)
    out.mkdir(parents=True, exist_ok=True)
    for a in ("090", "270"):
        m = {k: v > 127 for k, v in found["v" + a].items()}
        any_of = lambda *start: np.any([v for k, v in m.items() if k.startswith(start)] or [m["hair"] & False], 0)
        peel.save(np.dstack([any_of("loose", "hair", "hand"), m["legs"] & ~m["top"], any_of("hand", "tight")]) * 255., out / f"clothes_{a}.png")


def save(f):
    p = Path(f["work"]) / "body" / "record.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(f["record"], indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("figure")
    p.add_argument("--seeds", type=int, default=2)
    o = p.parse_args()
    f = json.loads(Path(o.figure).read_text())
    if not isinstance(f.get("age"), (int, float)) or f["age"] < 18:
        raise SystemExit("needs 'age', and only grown figures of 18 or more get a body")
    if set(f.get("views", {})) != set(VIEWS):
        raise SystemExit("needs the four views 000, 090, 180 and 270")
    f = peel.load(o.figure) | {"age": f["age"]}
    book = Path(f["work"]) / "body" / "record.json"
    f["record"] = json.loads(book.read_text()) if book.is_file() else {}
    draw(f, "000", o.seeds + 1)                                      # first, it is the second picture of the others
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda a: draw(f, a, o.seeds), VIEWS[1:]))
    clothes(f)
    print(json.dumps({"ok": True, "open": [f"{a}: {x}" for a in VIEWS for x in f["record"][a]["open"]], "record": str(book)}))


if __name__ == "__main__":
    main()
