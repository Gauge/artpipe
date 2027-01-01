"""Steps 2 and 3 of a character: peel.py takes off layer after layer, item_draw.py draws each thing whole, layer_marks.py measures it.
This hands over their files under the names of the six steps."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

import spatial
from paths import code_root

from ..wardrobe import behave, look, plan as wardrobe, run as listing
from .plan import ANGLES, SHADES, figure, near, shade, tones, validate


DUMMY = 30          # of 255: so far a dummy that came out lies from the grey that peel.py lays in, 97 of 100 pixels of it


def why(done):
    """(the reason in one line when it stopped, what is still on the figure). A layer found in no view or not come off cleanly stops nobody."""
    last = lambda text: (text.strip().splitlines() or [""])[-1]
    text = last(done.stderr) if done.returncode else last(done.stdout)
    try:
        said = json.loads(text)
    except ValueError:
        return text or f"peel.py ended with {done.returncode}", []
    if not done.returncode and ("ok" in said):
        left = said.get("open") or []
        return "", [*(left if isinstance(left, list) else [left]), *(f"not looked at, the first draft by order stands: {p}" for p in said.get("not_looked_at", []))]
    return text, []


def unpinned():
    """This run was tied to one card when it started. Its drawing jobs choose their own, perhaps the other one."""
    env = dict(os.environ)
    if env.get("ARTPIPE_CARD_UUID") and env.get("CUDA_VISIBLE_DEVICES") == env["ARTPIPE_CARD_UUID"]:
        del env["CUDA_VISIBLE_DEVICES"], env["ARTPIPE_CARD_UUID"]
    return env


def tool(name, *words):
    done = subprocess.run([sys.executable, "-B", str(code_root / "tools/artpipe" / name), *map(str, words)], cwd=code_root, capture_output=True, text=True, env=unpinned())
    print(done.stdout[-4000:], done.stderr[-4000:], sep="\n")
    return done


def mask(path, size):
    return np.asarray(Image.open(path).convert("L")) > 127 if path.is_file() else np.zeros(size[::-1], bool)


def run(step, dest, resolve, render):
    from owned_paths import managed_work
    validate(step)
    character = json.loads(Path(resolve(step["character"])).read_text(encoding="utf-8"))
    sheet, body = Path(resolve(step["sheet"])), Path(resolve(step["body"]))
    body = body.parent if body.suffix == ".npz" else body
    if (body / "body.npz").is_file() and (sheet / "camera.json").is_file() and not all((body / f"{n}_{a}.png").is_file() for n in ("body", "trunk") for a in ANGLES):
        # The body itself lies there: its pictures come from it, through its own camera where a drawing stands beside its place.
        with managed_work(code_root, Path(step["work"]) / "_body", "body", [sheet, body, resolve(step["character"])]) as made:
            done = tool("peel_body.py", body / "body.npz", next(p for p in (body / "camera.json", sheet / "camera.json") if p.is_file()), made, *([sheet / "cut_000.png"] if (sheet / "cut_000.png").is_file() else []))
        if done.returncode:
            raise RuntimeError(f"body.npz gives no pictures: {(done.stderr.strip().splitlines() or ['no reason given'])[-1]}")
        body = made
    missing = [str(p.name) for p in (*(sheet / f"view_{a}.png" for a in ANGLES), sheet / "camera.json", *(body / f"body_{a}.png" for a in ANGLES)) if not p.is_file()]
    if missing:
        raise ValueError(f"Missing pictures: {', '.join(missing)}")
    beside = Path(resolve(step["character"])).with_name("wardrobe.json")
    listed = json.loads(beside.read_text(encoding="utf-8")) if beside.is_file() else {}
    # A changed seed, camera or caller's layer list is a new peel.
    identity = hashlib.sha256(json.dumps([character, listed.get("answer")
                                          if listed.get("by") == "vision model" else None],
                                         sort_keys=True).encode())
    for path in (sheet / "camera.json", body / "camera.json",
                 *(folder / f"{stem}_{a}.png" for a in ANGLES for folder, stem in ((sheet, "view"), (body, "body"), (body, "trunk")))):
        identity.update(hashlib.sha256(path.read_bytes()).digest() if path.is_file() else bytes(32))
    known = identity.hexdigest()[:12]
    with managed_work(code_root, Path(step["work"]) / known, "undress", [sheet, body, resolve(step["character"]), beside]) as work:
        return _peel(step, dest, resolve, character, listed, sheet, body, work)


def _peel(step, dest, resolve, character, listed, sheet, body, work):
    (work / "1-sheet").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sheet / "camera.json", work / "1-sheet/camera.json")
    spatial.write_json(work / "character.json", character)
    for a in ANGLES:
        shutil.copyfile(sheet / f"view_{a}.png", work / f"1-sheet/view_{a}.png")
    character, told, left = take_off(character, listed, sheet, body, work, step.get("tries", 1))
    made = Path(resolve(step["body"]))
    made = (made.parent if made.suffix == ".npz" else made) / "greybody.json"
    hand_over(character, told, work, dest, [*listed.get("open", []), *left], json.loads(made.read_text(encoding="utf-8")).get("open", []) if made.is_file() else [])
    if step.get("objects", True):
        whole(work, dest)
    return dest / "sheet.png"


def take_off(character, listed, sheet, body, work, tries):
    """(character, figure of peel, what stays open). A list the vision model made may grow: after every large layer the figure is searched for what no thing explains.
    A list somebody wrote is taken as it is."""
    raw = listed.get("answer") if listed.get("by") == "vision model" else None
    grown = work / "grown.json"                                      # a stopped run goes on with what it had found
    if raw and grown.is_file() and (kept := json.loads(grown.read_text(encoding="utf-8")))["from"] == raw:
        off = [r for r in character["layers"] if r.get("natural")]      # a list from before knows them as parts of the body only
        raw, character, looked = kept["answer"], {**character, "layers": wardrobe.before_hair(kept["layers"], off)}, kept["looked"]
        start, open_ = kept["from"], kept.get("open", {})
    else:
        start, looked, open_ = raw, [], {}
    ours, note = shade(character["layers"])[0], work / "figure.json"
    if any((work / "2-layers").glob("*/without_*.png")):             # chosen once: whatever is drawn later meets a dummy that stands there already
        ours = json.loads(note.read_text(encoding="utf-8")).get("dummy", SHADES[0]) if note.is_file() else SHADES[0]

    def tell(character):
        return {**figure(character, sheet, body, work), "dummy": ours}
    told, left = tell(character), []
    spatial.write_json(work / "figure.json", told)
    while raw:
        worn = [not x.get("natural") and x.get("kind") != "hair" for x in told["layers"]]
        after = next((x for k, x in enumerate(told["layers"][:-1]) if worn[k] and any(worn[k + 1:]) and x["id"] not in looked and not x.get("flat")), None)
        if after is None:
            break
        fault, _ = why(tool("peel.py", work / "figure.json", "--tries", tries, "--until", after["id"]))
        if fault:
            raise RuntimeError(fault)
        names = [x["id"] for x in told["layers"]]
        gone = set(names[:names.index(after["id"]) + 1])
        raw, rows, said = grow(character["layers"], raw, gone, after["id"], told, work)
        if said:
            open_[after["id"]] = said
        looked.append(after["id"])
        character = {**character, "layers": rows}
        spatial.write_json(grown, {"from": start, "answer": raw, "layers": rows, "looked": looked, "open": open_})
        told = tell(character)
        spatial.write_json(work / "figure.json", told)
    fault, left = why(tool("peel.py", work / "figure.json", "--tries", tries))
    if fault:
        raise RuntimeError(fault)
    alike = [f"{x.get('name') or x['id']} cannot be told from the dummy, look at it" for x in character["layers"] if near(tones([x]), ours)]
    return character, told, [*left, *(x for said in open_.values() for x in said), *alike, *plain_grey(told, work)]


def came_out(told, work, name, a, bare):
    """where the dummy stands after that layer: only the layers in bare let it come out, and only where their drawings changed something"""
    picture = work / "2-layers" / name / f"without_{a}.png"
    drawn = np.any([mask(p, Image.open(picture).size) if (p := work / "2-layers" / n / f"changed_{a}.png").is_file() else True for n in bare], 0)
    return grey(picture, told["views"][a], told["body"][a], told.get("dummy", SHADES[0])) & drawn


def plain_grey(told, work):
    """one line for each layer under which plain grey was taken for the dummy: cloth of that very grey looks the same"""
    said = []
    for x in told["layers"]:
        views = [a for a in ANGLES if x.get("bare") and (work / "2-layers" / x["id"] / f"without_{a}.png").is_file() and came_out(told, work, x["id"], a, [x["id"]]).mean() > .0005]
        if views:
            said.append(f"under {x['id']} the plain grey in view {', '.join(views)} was taken for the dummy; cloth in that very grey cannot be told from it, look at it")
    return said


def grow(rows, raw, gone, last, told, work):
    """(answer, rows, open): what comes to light under a layer and is in no row becomes a row of its own, right where it lies"""
    here, first = work / "2-layers" / last, work / "2-layers/_work/00-dressed/labels"
    pictures = {a: here / f"without_{a}.png" for a in ANGLES}
    marks = {a: {p.stem: np.asarray(Image.open(p).convert("L")) > 127 for p in (here / "labels" / a).glob("*.png")} for a in ANGLES}
    dressed = {a: {p.stem: np.asarray(Image.open(p).convert("L")) > 127 for p in (first / a).glob("*.png")} for a in ANGLES}

    def free(sets):
        return look.places({a: m["figure"] for a, m in sets.items() if "figure" in m},
                           {a: np.any([m[k] for k in m if k != "figure"] or [m["figure"] & False], 0) | sets[a].get("dummy", False) for a, m in sets.items() if "figure" in m})
    bare = [x["id"] for x in told["layers"] if x["id"] in gone and x.get("bare")]      # only under these the dummy can come out
    for a in ANGLES:
        if "figure" in marks[a] and bare:
            marks[a]["dummy"] = came_out(told, work, last, a, bare)
    before = {a: np.any([m for v, m in free(dressed) if v == a] or [False], 0) for a in ANGLES}      # the list was asked about these already
    gaps = [(a, m) for a, m in free(marks) if (m & ~before[a]).sum() > .5 * m.sum()]
    if not gaps:
        return raw, rows, []
    left = [x for x in raw if x["id"] not in gone and x.get("hangs_on") not in gone]
    seen = look.shown(pictures, gaps, work / f"2-layers/_work/places-{last}.png")
    got = listing.more([str(pictures[a]) for a in ("000", "090", "180")] + [str(seen)], wardrobe.follow(left, [], len(gaps), ""))
    longer, done, _ = look.answered(got, gaps, left, wardrobe.faults, wardrobe.placed) if isinstance(got, dict) else (left, {}, False)
    names = {x["id"] for x in raw}
    fresh, said = [x for x in longer if x["id"] not in names], []
    for i, n in done.items():                                        # a place that is part of a thing of the list: its mark there, or nobody takes it off
        if n in names and (part := next((p for y in told["layers"] if n in (y["id"], *y["parts"]) for p in (n, *y["parts"]) if p in y["parts"]), None)):
            path = here / "labels" / gaps[i][0] / f"{part}.png"
            old = np.asarray(Image.open(path).convert("L")) > 127 if path.is_file() else gaps[i][1] & False
            Image.fromarray((old | gaps[i][1]).astype("uint8") * 255).save(path)
            said.append(f"under {last} more of {n} came to light in view {gaps[i][0]} than its words find, it was marked there")
    if fresh:
        asked = {f"{x['id']}.{i}": w for x in fresh for i, w in enumerate(wardrobe.wordings(x))}
        found = listing.search(pictures, work / "_look", asked)
        area = {a: np.any([m for v, m in gaps if v == a] or [np.zeros_like(marks[a]["figure"])], 0) for a in ANGLES if "figure" in marks[a]}
        for x in list(fresh):                                        # its words are those that hit the place it was seen in, and little else
            fit = {i: sum(int((found[a][f"{x['id']}.{i}"] & m).sum()) for a, m in area.items()) / max(1, sum(int((found[a][f"{x['id']}.{i}"] | m & False).sum()) for a, m in area.items()))
                   for i, _ in enumerate(wardrobe.wordings(x))}
            best = max(fit, key=fit.get)
            if fit[best] < .4:
                fresh.remove(x)
                said.append(f"under {last} the vision model saw {x['name']}, but its words do not find it")
                continue
            x["find"] = wardrobe.wordings(x)[best]
            for a in area:
                hit = found[a][f"{x['id']}.{best}"]
                Image.fromarray(hit.astype("uint8") * 255).save(here / "labels" / a / f"{x['id']}.png")
    longer = [x for x in longer if x["id"] in names or x in fresh]
    said += [f"under {last} no thing of the list explains a place in view {gaps[i][0]}" for i in range(len(gaps)) if i not in done]
    if not fresh:
        return raw, rows, said
    off = {r["id"] for r in rows if r["id"] in gone or r.get("with") in gone}
    said += [f"{x['id']} came to light under {last}: write openings, binding, lies and over into its row" for x in fresh]
    return [x for x in raw if x["id"] in off] + longer, [r for r in rows if r["id"] in off] + behave.carried(wardrobe.before_hair(wardrobe.layers(longer), [r for r in rows if r.get("natural") and r["id"] not in off]), rows), said


def grey(now, was, body, shade=SHADES[0]):
    """where the plain dummy came out: drawn anew, inside the body, and as light as the grey that peel.py lays in there. Other cloth is not, grey or not"""
    from peel import plain_dummy
    folder, view = Path(body).parent, Path(body).stem.rsplit("_", 1)[-1]
    now, was = (np.asarray(Image.open(p).convert("RGB")).astype(int) for p in (now, was))
    apart = np.full(now.shape[:2], 999.)
    for p in [Path(body), *(q for n in ("trunk", "arm") if (q := folder / f"{n}_{view}.png").is_file())]:      # one of them was laid in
        laid, stands = plain_dummy(p, shade)
        if stands.any():
            away = np.abs(cv2.blur((now - laid).mean(2).astype("float32"), (max(3, len(now) // 80 | 1),) * 2))      # over a small place: the folds of a drawing lie elsewhere
            apart = np.where(stands, np.minimum(apart, away), apart)
    return (apart < DUMMY) & (np.ptp(now, axis=2) < 16) & (np.abs(now - was).max(2) > 6)


def whole(work, dest):
    """Every thing drawn alone and complete, then measured: lines, locks and places. Weak spots go into `open`.
    One thing that fails holds nobody up: its row says under `undrawn` why. Only when nothing could be drawn the run fails."""
    said = json.loads((dest / "undress.json").read_text(encoding="utf-8"))
    # The public rows omit peel instructions. Pass the actual part names
    # (including aliases found during peel) to the drawing process alone.
    figure_path = work / "figure.json"
    peeled = json.loads(figure_path.read_text(encoding="utf-8"))["layers"] if figure_path.is_file() else []
    parts = {r["id"]: r["parts"] for r in peeled if set(r["parts"]) != {r["id"]}}
    drawing_rows = [dict(r, take_off={"parts": parts[r["id"]]}) if r["id"] in parts else r for r in said["layers"]]
    spatial.write_json(work / "character.json", {**json.loads((work / "character.json").read_text(encoding="utf-8")), "layers": drawing_rows})

    def failed(row, reason):
        row["undrawn"] = reason
        said["open"].setdefault(row["id"], {})["undrawn"] = [reason]

    for row in said["layers"]:
        done = tool("item_draw.py", work, row["id"])
        try:
            answer = json.loads(done.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            answer = {"why": done.stderr.strip()[-300:] or f"item_draw.py ended with {done.returncode}"}
        success = not done.returncode and answer.get("ok")
        if answer.get("occlusion"):
            row["occlusion"] = answer["occlusion"]
        if answer.get("orders"):
            row["orders"] = answer["orders"]
        for name in answer.get("files", ()):
            if not success and not (answer.get("occlusion") and name.startswith("occlusion/")):
                continue
            target = dest / "layers" / row["id"] / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(work / "2-layers" / row["id"] / name, target)
        if not success:
            failed(row, f"it could not be drawn alone: {answer.get('why') or answer.get('error') or 'no reason given'}")
            if answer.get("candidate"):                                # refused, not missing: the page shows what was drawn beside the reason
                for p in sorted((work / "2-layers" / row["id"] / answer["candidate"]).glob("object_*.png")):
                    target = dest / "layers" / row["id"] / "_rejected" / p.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(p, target)
            continue
        row.update({k: answer[k] for k in ("placed", "material_check", "faults") if answer.get(k)})      # placed "outline only": the pictures on the figure say where and how large, not what colour
        if answer.get("open"):
            said["open"].setdefault(row["id"], {})["drawn"] = answer["open"]
    # Each seen pixel ends in exactly one layer. What a layer gave up goes to its neighbour.
    from item_owners import ledger, words
    kept = [r for r in drawing_rows if not next(x for x in said["layers"] if x["id"] == r["id"]).get("undrawn")]
    owners = ledger(work / "2-layers", kept, dest / "layers")
    spatial.write_json(dest / "layers/seen-pixels.json", owners)
    alone, shared = words(owners)
    for name, lines in alone.items():
        said["open"].setdefault(name, {})["pixels"] = lines
    if shared:
        said["open"].setdefault("figure", {})["pixels"] = shared
    from layer_marks import fill
    drawn = set()                                                      # hair is measured from its clean cut, and that cut stays the picture of it
    for row in said["layers"]:
        for a in ANGLES if row.get("kind") == "hair" and not row.get("undrawn") else ():
            if (cut := dest / "layers" / row["id"] / f"object_{a}.png").is_file():
                drawn.add(cut)
                Image.open(cut).convert("RGBA").getchannel("A").point(lambda v: 255 if v > 127 else 0).save(dest / "masks" / a / f"{row['id']}.png")
    for fault in fill(work, said["layers"], dest / "masks", dest / "marks"):      # each begins with the layer's id
        row = next(r for r in said["layers"] if r["id"] == fault.split(" ", 1)[0])
        if not row.get("undrawn"):
            failed(row, f"it {fault.split(' ', 1)[1].rstrip('.')}")
    if all(r.get("undrawn") for r in said["layers"]):
        raise RuntimeError("Not one thing could be drawn alone. " + " ".join(f"{r['id']}: {r['undrawn']}." for r in said["layers"]))
    undrawn = {r["id"] for r in said["layers"] if r.get("undrawn")}
    for asked in json.loads((dest / "marks/_review.json").read_text(encoding="utf-8"))["requests"]:
        if asked["id"] in undrawn:
            continue
        said["open"].setdefault(asked["id"], {}).setdefault("measured", []).append(f"look at {', '.join(asked['features'])} in view {asked['view']}")
    for p in sorted((dest / "marks").rglob("*")):
        if p.is_file() and p.name != "_review.json" and p.relative_to(dest / "marks").parts[0] not in undrawn:
            target = dest / "layers" / p.relative_to(dest / "marks")
            if target in drawn:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
    spatial.write_json(dest / "undress.json", said)
    spatial.write_json(dest / "layers/step.json", {"layers": said["layers"], "open": said["open"]})


def hand_over(character, told, work, dest, left=(), body=()):
    names = [x["id"] for x in told["layers"]]
    hair = {x["id"] for x in character["layers"] if x.get("kind") == "hair"}
    size = Image.open(told["views"]["000"]).size
    for name in names:
        made = work / "2-layers" / name
        (dest / "layers" / name).mkdir(parents=True, exist_ok=True)
        (dest / "masks" / name).mkdir(parents=True, exist_ok=True)
        for a in ANGLES:
            shutil.copyfile(made / f"without_{a}.png", dest / "layers" / name / f"without_{a}.png")
            shutil.copyfile(made / f"without_{a}.png", dest / "masks" / name / f"without_{a}.png")
            off = mask(made / f"removed_{a}.png", size)
            if name in hair and (made / f"seen_{a}.png").is_file():      # what came off with it, ears and nape, is no hair
                off &= np.asarray(Image.open(made / f"seen_{a}.png").convert("RGBA").resize(size))[..., 3] > 127
            (dest / "masks" / a).mkdir(exist_ok=True)
            Image.fromarray(off.astype("uint8") * 255).save(dest / "masks" / a / f"{name}.png")
            if (made / f"seen_{a}.png").is_file():
                shutil.copyfile(made / f"seen_{a}.png", dest / "masks" / name / f"seen_{a}.png")
    (dest / "base").mkdir(exist_ok=True)
    for p in sorted((work / "3-base").glob("*.png")):
        shutil.copyfile(p, dest / "base" / p.name)
    shutil.copyfile(work / "1-sheet/camera.json", dest / "base/camera.json")
    shutil.copyfile(work / "2-layers/sheet.png", dest / "sheet.png")
    log = json.loads((work / "2-layers/_work/peel.json").read_text(encoding="utf-8"))
    spatial.write_json(dest / "base/step.json", {"drawings_disagree": log.get("drawings_disagree", [])})      # step 3 takes the folder with it
    found = {x["id"]: x for x in json.loads((work / "2-layers/_work/layers.json").read_text(encoding="utf-8"))}
    rows = [{**{k: v for k, v in row.items() if k != "take_off"}, **{k: found[row.get("with", row["id"])][k] for k in ("under", "seed")},
             **({"refused": found[row["id"]]["refused"]} if found.get(row["id"], {}).get("refused") else {})} for row in character["layers"]]
    spatial.write_json(dest / "undress.json", {"schema": "artpipe.undress/1", "layers": rows, "open": {**({"list": list(left)} if left else {}), **({"body": list(body)} if body else {}), **{k: x["open"] for k, x in found.items() if x.get("open")}},
                                               "base_against_start": log.get("base_against_start")})
