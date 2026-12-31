"""The report's own pool of real subjects: characters, creatures, props, plants, rooms and short films (docs/dev/SAMPLE_RECIPES.md).

With the card they are drawn from new briefs. Without it they come from pictures of our own earlier runs that no
report, corpus, battery or bench used. Everything but a room and a film is cut out."""
from collections import Counter
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import samples_choice
import samples_inputs as si
import samples_make

SIZES = dict(character=6, creature=4, prop=5, plant=2, room=3, film=6)
WHOLE = ("room", "film")  # not cut out
FILM_FPS = 16
ALIVE = ("character", "creature")
FILMS = ("video", "guidedvideo")
CUT = "birefnet"  # on the processor it needs no ComfyUI: about 15 s a picture at 512 px on two threads
BRIEFS = {
    "character": "{person}, full body, standing with both arms a little away from the body, head and feet inside the picture",
    "creature": "{creature}, whole body seen from the side, nothing cut off", "prop": "{object}, whole object, nothing cut off",
    "plant": "{plant}, whole plant, nothing cut off", "room": "{room}, {light}, no people"}  # a film takes one scene of the word list `film`: the opening picture | what moves
ANIMAL = re.compile(r"\b(fox|cat|dog|rabbit|hare|panda|puffin|penguin|vole|owl|bird|bear|mouse|frog|dragon|animal|creature|robot)\b", re.I)
PLANT = re.compile(r"\b(plant|succulent|bonsai|flower|fern|cactus|sprig|shrub|mushroom)\b", re.I)
PERSON = re.compile(r"\b(adult|m[ae]n|wom[ae]n|person|elderly|portrait|courier|design|character)\b", re.I)
VIEW = re.compile(r"\b(scenery|landscape|scene|mountains?|lake|bay|lighthouse|cabin|viaduct|(?:wide|aerial|distant) view|panorama|poster|lettering|text|icon set)\b", re.I)


def ids(of="any"):
    """Pool ids for the `of` of a maker."""
    groups = {"any": [g for g in SIZES if g not in WHOLE], "alive": ALIVE}.get(of, [of])
    return [f"{g}-{i + 1}" for g in groups for i in range(SIZES[g])]


def assign(sample, turn):
    """Name the subject of every input that shows one: different ones within a sample, all in turn over a kind's samples."""
    taken = set()
    for name, spec in sample["inputs"].items():
        if spec["make"] not in si.POOLED:
            continue
        if "as" in spec:  # the same subject once more, for a second clip of one figure
            if (same := sample["inputs"][spec["as"]].get("subject")):
                spec["subject"] = same
            continue
        names = ids("film" if spec["make"] == "film" else spec.get("of", "any"))
        si.rng(sample["owner"].rsplit(":", 1)[0], "subjects").shuffle(names)
        spec["subject"] = next((n for n in names[turn % len(names):] + names if n not in taken), names[0])
        taken.add(spec["subject"])
        if spec.get("background") == "room":
            spec["room"] = si.rng(sample["owner"], name).choice(ids("room"))


def wanted(samples):
    return sorted({spec[k] for s in samples for spec in s["inputs"].values() for k in ("subject", "room") if k in spec})


def brief(seed, name, ledger):
    """A new prompt for one pool entry. The ledger refuses any that was used before."""
    owner, group = f"{seed}:pool:{name}", name.split("-")[0]
    first = ledger.notes.get(owner, {}).get("attempt", 0)
    scenes = list(si.words()["film"])
    si.rng(seed, "scenes").shuffle(scenes)
    for attempt in range(first, first + 50):
        words = si.Brief(f"{owner}:{attempt}")
        if group == "film":  # each film its own scene, another one after ten that were used before
            text = words.fill(scenes[(int(name.split("-")[1]) - 1 + SIZES["film"] * (attempt // 10)) % len(scenes)])
        else:
            text = words.fill(BRIEFS[group] + (". {style}." if group == "room" else ", on a plain empty {colour} background. {style}."))
        if si.UNSAFE.search(text):
            continue
        try:
            ledger.add([si.text_key(text)], owner, {"attempt": attempt})
        except si.Seen:
            continue
        return text
    raise ValueError(f"no new brief left for {name}")


def group_of(kind, prompt):
    """What an earlier picture shows, from its kind and the first words of its prompt. None when it does not say."""
    start = prompt[:80]
    if kind in FILMS:
        return "film"
    if kind == "background":
        return "room"
    if kind in ("portrait", "fastimage") or VIEW.search(start):
        return None
    if kind in ("character", "pose") and PERSON.search(prompt) and not ANIMAL.search(start):
        return "character"
    if ANIMAL.search(start):
        return "creature"
    if PERSON.search(start):
        return "character" if re.search(r"\bfull[ -](body|length)", prompt, re.I) else None
    return "plant" if PLANT.search(start) else "prop" if kind in ("prop", "icon", "illustration") else None


def plain(image):
    """True when the picture stands on an even ground, so a cutout has one clear subject."""
    a = np.asarray(image.convert("RGB").resize((128, 128))).astype(int)
    edge = np.concatenate([a[0], a[:64, 0], a[:64, -1]])
    return np.abs(edge - np.median(edge, axis=0)).max(axis=1).mean() < 14


def earlier(home, group, ledger, owner, skip=()):
    """An unused picture of our own earlier runs: (path, prompt). Notes in the ledger keep a replay on the same one."""
    known = ledger.notes.get(owner, {}).get("earlier")
    kinds = FILMS if group == "film" else ("character", "pose", "illustration", "prop", "icon", "background")
    with sqlite3.connect(f"file:{home / 'data/artpipe/catalog.sqlite3'}?mode=ro", uri=True, timeout=20) as db:
        rows = db.execute(f"SELECT id,kind,detail FROM assets WHERE kind IN ({','.join('?' * len(kinds))})", kinds).fetchall()
    rows.sort()
    si.rng(owner, "earlier").shuffle(rows)
    for key, kind, detail in sorted(rows, key=lambda r: r[0] != known):
        info = json.loads(detail)
        prompt = (info.get("brief") or {}).get("prompt")
        path = next((home / f["path"] for f in info.get("files") or [] if f["path"].endswith("/frames/0000.png" if group == "film" else "/pass-01.png")), None)
        if (key in skip or not path or not isinstance(prompt, str) or group_of(kind, prompt) != group or si.UNSAFE.search(prompt)
                or ledger.used(si.text_key(prompt), owner) or not path.is_file()):
            continue
        sha = "f:" + si.digest(path)
        if ledger.used(sha, owner):
            continue
        with Image.open(path) as image:
            if group not in WHOLE and not plain(image):
                continue
        ledger.add([sha, si.text_key(prompt)], owner, {"earlier": key})
        return key, path, prompt
    raise ValueError(f"no unused {group} left in our earlier runs")


def in_pieces(solid):
    """True when more than a fiftieth of a cutout lies apart from its main piece: loose tools, a second figure, ground."""
    from scipy.ndimage import label
    small = solid[:: max(1, len(solid) // 400), :: max(1, len(solid) // 400)]
    sizes = np.bincount(label(small, np.ones((3, 3)))[0].ravel())[1:]
    return len(sizes) > 1 and sizes.max() < .98 * sizes.sum()


def trim(path, target, source=None):
    """Crop a cutout to its subject. False when it holds nothing, nearly the whole picture, loose pieces, or a rim of its old ground."""
    with Image.open(path) as image:
        image = image.convert("RGBA")
    alpha = np.asarray(image)[..., 3]
    ys, xs = np.nonzero(alpha > 12)
    if not .02 < (alpha > 128).mean() < .85:
        return False
    if source:
        with Image.open(source) as old:
            rgb = np.asarray(old.convert("RGB").resize(image.size)).astype(int)
        ground = np.median(np.concatenate([rgb[0], rgb[: len(rgb) // 2, 0], rgb[: len(rgb) // 2, -1]]), axis=0)
        solid = Image.fromarray(((alpha > 200) * 255).astype(np.uint8))
        inner = np.asarray(solid.filter(ImageFilter.MinFilter(9))) > 0
        rim = inner & ~(np.asarray(solid.filter(ImageFilter.MinFilter(15))) > 0)
        if (np.abs(rgb - ground).max(axis=2)[rim] < 24).mean() > .2:
            return False
        if in_pieces(alpha > 128):
            return False
    target.parent.mkdir(parents=True, exist_ok=True)
    image.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)).save(target)
    return True


def branch(name, seed, target):
    """A drawn stem with leaves and berries. Stands in for a plant when our earlier runs have none left."""
    r, w, h = si.rng(seed, name, "branch"), 700, 1000
    image = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    d, n = ImageDraw.Draw(image), r.randint(7, 13)
    green, bend = [r.randint(20, 110), r.randint(90, 180), r.randint(20, 90)], r.uniform(-.25, .25)
    stem = [(w * (1 + bend * math.sin(t * 2.6)), h * 2 * (.97 - .9 * t)) for t in (i / 40 for i in range(41))]
    for i in range(n):
        x, y = stem[3 + round(i * 34 / n)]
        side, long, wide = 1 if i % 2 else -1, w * r.uniform(.45, .75) * (1 - .5 * i / n), r.uniform(.16, .3)
        a, tone = r.uniform(.2, .8), [min(255, round(c * r.uniform(.75, 1.25))) for c in green]
        edge = [(t, wide * math.sin(math.pi * t ** .8) * (1 + .08 * math.sin(t * 50))) for t in (j / 40 for j in range(41))]
        shape = [(x + side * long * (t * math.cos(a) + v * math.sin(a)), y - long * (t * math.sin(a) - v * math.cos(a)))
                 for t, v in [*edge, *((t, -v) for t, v in reversed(edge))]]
        d.polygon(shape, (*tone, 255))
        d.line([(x, y), (x + side * long * math.cos(a), y - long * math.sin(a))], (*[c // 2 for c in tone], 255), 6)
        if r.random() < .4:
            d.ellipse((x - 26, y - 26, x + 26, y + 26), (r.randint(150, 240), 40, r.randint(30, 160), 255))
    d.line(stem, (90, 70, 40, 255), 14, "curve")
    target.parent.mkdir(parents=True, exist_ok=True)
    image = image.resize((w, h), Image.Resampling.LANCZOS)
    image.crop(image.getbbox()).save(target)


def load(folder):
    """The entries that exist: {name: {group, source, prompt, file}}."""
    return {note.stem: json.loads(note.read_text(encoding="utf8")) for note in folder.glob("*.json")}


def fill(folder, names, seed, home, scratch, ledger, run, draw=None):
    """Make the entries of `names` that are missing. `run(steps)` runs a job on the processor and `draw(steps)` one on
    the card; both return {step id: file}. A drawn one
    without a clean cutout is drawn again from another brief, at most twice. Pictures stay in `scratch` for a run that was cut off. Returns {name: {group, source, prompt, file}} of all that exist."""
    found = load(folder)
    todo, skip = [n for n in names if n not in found], Counter()
    refused = {n: [] for n in todo}

    def keep(name, prompt, source, path, cut, old=None):
        film = name.startswith("film")
        target = folder / (f"{name}.mp4" if film else f"{name}.png")
        if film:
            target.parent.mkdir(parents=True, exist_ok=True)
            samples_make.encode(path, FILM_FPS, target)
        elif path is None:
            branch(name, seed, target)
        elif cut:
            if not trim(path, target, old):
                return
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(path) as image:
                image.convert("RGB").save(target)
        si.settle([target])
        found[name] = dict(group=name.split("-")[0], source=source, prompt=prompt, file=str(target))
        note = folder / f"{name}.part"  # other groups read the folder meanwhile
        note.write_text(json.dumps(found[name], indent=1), encoding="utf8")
        si.settle([note])
        note.replace(folder / f"{name}.json")

    for turn in range(3 if draw else 0):
        left = [n for n in todo if n not in found]
        if not left:
            return found
        prompts = {n: brief(seed, f"{n}-{turn}" if turn else n, ledger) for n in left}
        kept = {n: old for n in left if (old := scratch / f"{n}-{turn}.png").is_file()}
        steps = []
        for i, name in enumerate(left):
            tall, room = name.startswith("character"), name.startswith(WHOLE)
            if name not in kept:
                steps.append(dict(id=f"p{i}", kind="illustration", engine="klein", **samples_choice.settings("illustration", dict(engine="klein"), dict(width=0)),
                                  prompt=prompts[name].split(" | ")[0], seed=si.rng(seed, name, turn).randrange(2 ** 31),
                                  width=1280 if room else 832 if tall else 1024, height=720 if room else 1216 if tall else 1024))
        done = draw(steps) if steps else {}
        for i, name in enumerate(left):
            if f"p{i}" in done:
                scratch.mkdir(parents=True, exist_ok=True)
                part = scratch / f"{name}-{turn}.part"
                shutil.copyfile(done[f"p{i}"], part)
                si.settle([part])
                part.replace(scratch / f"{name}-{turn}.png")
                kept[name] = scratch / f"{name}-{turn}.png"
        if not kept:
            return found
        drawn = [n for n in left if n in kept]
        show = lambda name: kept[name].relative_to(si.code_root).as_posix()
        # The cutouts run on the processor, so that the card loads no other model between the pictures.
        cuts = [dict(id=n, kind="cutout", engine=CUT, device="cpu", despill=True, input=show(n)) for n in drawn if not n.startswith(WHOLE)]
        films = [dict(id=n, kind="video", prompt=prompts[n].split(" | ")[1] + ", steady camera", width=1280, height=704, frames=33, fps=FILM_FPS,
                      seed=si.rng(seed, n, turn, "film").randrange(2 ** 31), input=show(n)) for n in drawn if n.startswith("film")]
        made = {**(run(cuts) if cuts else {}), **(draw(films) if films else {})}
        for name in drawn:
            room = name.startswith("room")  # its picture is the entry itself
            if path := kept[name] if room else made.get(name):
                if name.startswith("film"):
                    path = sorted((Path(path).parent / "frames").glob("*.png"))
                keep(name, prompts[name], "drawn for this report", path, not name.startswith(WHOLE), None if room else kept[name])
    if draw:
        return found
    for _ in range(3):  # a picture that gives no clean cutout is replaced by the next one
        cuts = []
        for name in [n for n in todo if n not in found]:
            group = name.split("-")[0]
            try:
                key, path, prompt = earlier(home, group, ledger, f"{seed}:pool:{name}:{len(refused[name])}", refused[name])
            except ValueError:
                skip[group] += 1
                continue
            refused[name].append(key)
            if group in WHOLE:
                keep(name, prompt, f"our earlier run {key}", sorted(path.parent.glob("*.png")) if group == "film" else path, False)
                continue
            scratch.mkdir(parents=True, exist_ok=True)
            with Image.open(path) as image:
                image.convert("RGB").save(scratch / f"{name}.png")
            cuts.append((name, prompt, key))
        for at in range(0, len(cuts), 6):
            part = cuts[at:at + 6]
            done = run([dict(id=f"c{i}", kind="cutout", input=(scratch / f"{n}.png").relative_to(si.code_root).as_posix(), engine=CUT, device="cpu", despill=True)
                        for i, (n, _, _) in enumerate(part)])
            for i, (name, prompt, key) in enumerate(part):
                if path := done.get(f"c{i}"):
                    keep(name, prompt, f"our earlier run {key}", path, True, scratch / f"{name}.png")
        if not cuts:
            break
    for name in todo:
        if name not in found and name.startswith("plant"):
            keep(name, "a drawn stem with leaves", "drawn by code", None, False)
    return found


class Missing(ValueError):
    """The report has no picture, room or film of this group."""


def pick(found, name):
    """The entry, or a stand-in when it could not be made: same group first, then anything with a cutout."""
    if name in found:
        return found[name]
    group = name.split("-")[0]
    same = sorted(n for n in found if n.startswith(group + "-"))
    other = same or ([] if group in WHOLE else sorted(n for n in found if not n.startswith(WHOLE)))
    if not other:
        raise Missing(f"the report has no {group} to show")
    return found[other[si.rng(name).randrange(len(other))]]
