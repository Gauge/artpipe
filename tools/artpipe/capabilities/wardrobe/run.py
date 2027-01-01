"""List what a figure wears with the vision model that is set up, check every thing in the pictures, and write it into character.json."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading

import cv2
import numpy as np
from PIL import Image
import scipy.ndimage as nd

import spatial
from paths import code_root

from . import behave, cover, look, vote
from .plan import ANGLES, BAND, BARELY, KINDS, LIMBS, NATURAL, PAIRS, SMALL, WORN, ZONES, before_hair, belongs, faults, fitted, follow, handed, hanging, head, hems, layers, may_grow, mended, natural, own, own_piece, paired, placed, question, reach, role, seeing, validate, wordings, written

LEAST = 60          # pixels of a thing in a view
SAME = .65          # share of a thing that its like covers when both are one finding
TALL = .12          # of the height: a boot that is seen higher up lies over the trousers
WORN_ON_LIMBS = ("armour", "cuffs", "gloves", "boots", "shoes", "legwear")
PIECE = .15         # of a mark: each of two pieces in it has at least so much
PLAIN = ("hip plates", "short skirt"), ("skirt", "long skirt")      # what a search finds when the words of the model are too special
EDGED = .7          # of its edge that meets a garment: the collar lies on that one
FLARES = 1.15       # so much wider is a turned-down collar below than above
BEHIND = .1         # of its size in the view that shows most of it: a thing seen less than this in front is seen from behind only
HEM = .02           # of the height: so much lower ends the longer one
STRAY = .5          # share of what a wording marks that must be the thing's own, to search by it again
TURNS = 2           # further questions about what the pictures did not bear out
SHADOW = (.003, .006), (.0045, .007), 12, 120      # two strips beside a common border, in heights of the figure; so many hundredths darker is a shadow; shorter borders tell nothing
HELD = .25          # of the edge of a thing that meets other things: with less at the thing that is said to carry it, it hangs somewhere else
AT_ONCE = 27        # words in one search: about half a minute on a card
EDGE = .008         # of the height: how far a glove may reach beyond the marked hand when a piece on the forearm begins there
WAIT = 1200         # seconds for one question together with the wait for a free place at the model
BY_HAND = ("Each row, outermost first, needs id, name, kind (cloth, hard or hair), material, colour and take_off with say, parts and under, and better also role and form. "
           "docs/artpipe/PEEL.md explains them")
NO_MODEL = f"No vision model is set up to list the clothes. Write layers into character.json by hand, or set one up with ./art config. {BY_HAND}"
LOCK = threading.RLock()
BARE = ("neck", "arm", "leg", "foot")
FLAT = ("hair", "beard", "hairpiece", "ornament", "pouch", "glasses")      # what lies on top or comes last anyway
APART = 14          # colour distance without light and dark, from which left and right are two things


def ask(pictures, tries, first=0):
    """(rows, hands, notes): the first answer that one can undress by; what was wrong with an answer goes into the next question.
    When all are refused, the last one is mended and its faults are named."""
    import vlm_client
    if not vlm_client.configured("vision"):
        raise RuntimeError(NO_MODEL)
    said, notes, last, uncovered_ = "", [], None, None
    for n in range(tries):
        try:
            with vlm_client.use_role("vision", within=WAIT):
                got = vlm_client.ask_json(question() + said, pictures, max_tokens=6000, seed=first + n)
        except (vlm_client.RequestFailed, ConnectionError, TimeoutError) as e:
            if last:                                                 # what an earlier try gave is better than nothing
                notes.append(f"the vision model did not answer again: {str(e)[:120]}")
                break
            raise RuntimeError(f"The vision model did not answer: {str(e)[:200]}. Set one up with ./art config, or write layers into character.json by hand. {BY_HAND}") from None
        except ValueError:
            got = None
        rows = got.get("layers") if isinstance(got, dict) else got
        hands = got.get("hands") if isinstance(got, dict) else None
        hands = hands if hands in WORN else None
        bad = faults(rows, got.get("bare") if isinstance(got, dict) else ())
        if bad and bad == uncovered_:                                # asked once and said again: then it is so
            notes[:] = [f"the vision model saw it twice: {'; '.join(bad)}"]
            bad = []
        uncovered_ = bad if all(b.startswith(BARELY) for b in bad) else None
        if not bad:
            return paired(rows), hands, notes
        last = (rows, hands) if isinstance(rows, list) and rows else last
        notes.append(f"answer {n + 1} was refused: {'; '.join(bad)}")
        said = f"\nAn earlier answer was refused because: {'; '.join(bad)}. Avoid that, but invent nothing: what is bare stays bare."
    rows, open_ = mended(last[0]) if last else ([], [])
    if not rows:
        raise RuntimeError(f"No usable list of clothes: {notes[-1]}. Write layers into character.json by hand. {BY_HAND}")
    return paired(rows), last[1], notes + open_


def more(pictures, words, seed=0):
    """the answer to one further question, or nothing: what stays open is named, it stops nobody"""
    import vlm_client
    try:
        with vlm_client.use_role("vision", within=WAIT):
            return vlm_client.ask_json(words, pictures, max_tokens=3000, seed=seed)
    except (vlm_client.RequestFailed, ConnectionError, TimeoutError, ValueError):
        return None


def search(views, work, asked):
    with LOCK:                                                       # the passes share what was found: a word is looked for once
        return searched(views, work, asked)


def searched(views, work, asked):
    """{view: {name: mask}}. Words that were looked for in these pictures before are not looked for again, long lists go in several short jobs."""
    import peel
    known = work / "words.json"
    where = json.loads(known.read_text(encoding="utf-8")) if known.is_file() else {}
    stamp = hashlib.sha1(b"".join(Path(p).read_bytes() for p in views.values())).hexdigest()[:8]
    key = lambda w: f"{stamp} {w}"
    todo = [w for w in dict.fromkeys(asked.values()) if key(w) not in where]
    parts = -(-len(todo) // AT_ONCE)
    jobs = [todo[i::parts] for i in range(parts)]
    images = {"v" + a: p for a, p in views.items()}
    label = lambda name, what: peel.label({"work": str(work)}, name, images, what)
    found, old = {}, {}
    for w in dict.fromkeys(asked.values()):
        if key(w) in where:
            name, n = where[key(w)]
            old.setdefault(name, {})[n] = w
    try:
        for words in jobs:
            name = "wardrobe-" + hashlib.sha1(json.dumps([stamp, words]).encode()).hexdigest()[:8]
            old[name] = {f"w{i}": w for i, w in enumerate(words)}
            where |= {key(w): [name, n] for n, w in old[name].items()}
        for name, what in old.items():
            got = label(name, what)
            found |= {w: {v[1:]: got[v][n] > 127 for v in got} for n, w in what.items()}
    except SystemExit as e:                                          # an exit would end the whole run without a word
        raise RuntimeError(str(e)) from None
    work.mkdir(parents=True, exist_ok=True)
    spatial.write_json(known, where)
    return {a: {n: found[w][a] for n, w in asked.items()} for a in views}


def seen(rows, views, work, body=()):
    """(rows with what the pictures say of them, notes, ids found nowhere, places that no word explains, the marks and their words by id).
    Every thing is looked for by several wordings, no single one finds all of it in every view; cover.py gives every pixel to one thing.
    find is the wording that shows most of it, more are those that add to it, less are the things those words also hit; the colour is measured"""
    import peel
    asked = {f"{x['id']}.{i}": w for x in rows for i, w in enumerate(wordings(x))}
    asked |= {"is.hair": "hair", "is.face": "face", "is.ear": "ear", "is.figure": "person", "is.hand": "hand"} | {f"is.bare.{w}": f"bare {w}" for w in BARE}
    found = search(views, work, asked)
    for a, here in found.items():
        if (whole := look.outline(Path(views[a]))) is not None and whole.any():
            here["is.figure"] = whole
    skin = look.bare(views, found, LEAST, [f"{x['id']}.{i}" for x in rows if x["type"] in WORN_ON_LIMBS for i in range(len(wordings(x)))])
    for a, m in body:                                                # the model said that nothing is worn there
        skin[a] = skin[a] | m
    gloved, helmet = (any(x["type"] == t for x in rows) for t in ("gloves", "hat"))
    armed = any(x["type"] == "cuffs" or role(x) == "bracers" for x in rows)
    chin = cover.chin(found, LEAST)
    votes, sides = {}, {}
    for a, here in found.items():
        with Image.open(views[a]) as im:
            picture = np.asarray(im.convert("RGB"))
        figure = here["is.figure"] if here["is.figure"].any() else np.any([here[f"{x['id']}.{i}"] for x in rows for i in range(len(wordings(x)))] or [here["is.figure"]], 0)
        skip = here["is.hair"] | here["is.face"] | here["is.ear"] | skin[a] | (here["is.hand"] & (not gloved))
        sides[a], votes[a] = (figure, skip, picture), {}
        belt = cover.waist([here[f"{x['id']}.{i}"] for x in rows if x["type"] == "belt" for i in range(len(wordings(x)))], figure)
        for x in rows:
            words = {i: here[f"{x['id']}.{i}"] for i in range(len(wordings(x)))} | ({cover.HAND: here["is.hand"]} if x["type"] == "gloves" else {})
            if x["type"] == "gloves" and armed and here["is.hand"].any():      # words for gloves also mark the leather above them: beside a forearm piece they end with the hand
                near = nd.binary_dilation(here["is.hand"], iterations=max(1, round(EDGE * len(figure))))
                words = {i: m & near for i, m in words.items()}
            if (m := marks_of(x).get(a)) is not None and m.shape == figure.shape:
                words[cover.PLACE] = m
            if (off := cover.beyond(x, belt, len(figure))).any():
                words = {i: m & ~off for i, m in words.items()}
            half = (lambda m, a=a, h=x["half"], f=here["is.figure"]: peel.halved(m, f, a, h)) if x.get("half") else None
            if got := cover.claims(x, words, figure, skip, half, LEAST, chin):
                votes[a][x["id"]] = got
    for x in rows:                                                   # one small thing in one place: in front if it is there
        if x["type"] == "ornament" and (on := [a for a in votes if any(isinstance(w, int) for w in votes[a].get(x["id"], {}))]):
            keep = "000" if "000" in on else max(on, key=lambda a: len(votes[a][x["id"]]))
            for a in on:
                if a != keep and cover.PLACE not in votes[a][x["id"]]:
                    del votes[a][x["id"]]
    counted = [x | {"said": len(wordings(x)) + (x["type"] == "gloves")} for x in rows]
    marks, share = cover.solve(counted, votes, sides)
    known = {n for got in votes.values() for n, c in got.items() if any(w is not None for w in c)}      # some word found it
    total = lambda got: sum(int(m.sum()) for m in got.values())
    out, lost, notes, clear, merged = [], [], [], {}, {}
    for k, x in enumerate(rows):
        n = x["id"]
        if n in known and total(marks.get(n, {})) >= LEAST:
            continue
        twin = next((y["id"] for y in rows if y is not x and y["type"] == x["type"] in SMALL and y["id"] in marks and y["id"] not in merged and cover.alike(votes, y["id"], n, SAME)), None) if n in known else None
        if twin:
            merged[n] = twin
            marks.pop(n, None)
            notes.append(f"{twin} and {n} cannot be told apart in the pictures, they come off together")
            continue
        lost.append(n)
        marks.pop(n, None)
        if n not in known and x["type"] in (*SMALL, "hair", "beard"):
            notes.append(f"{n} ({x['name']}) was named but is in no picture, left out")
        elif n not in known:
            notes.append(f"{n} ({x['name']}) was not found in the pictures, look at its words")
        else:
            other = cover.holds(marks, votes, n)
            notes.append(f"{n} ({x['name']}): its words only find other things{f', the mark of {other} covers it' if other else ''}, look at them")
    for x in rows:
        n, words = x["id"], wordings(x)
        if n in marks:
            got = marks[n]
            a = max(got, key=lambda a: got[a].sum())
            tone = np.median(sides[a][2][got[a]], 0)
            hits = {i: {v: c[n][i][0] for v, c in votes.items() if i in c.get(n, {})} for i in range(len(words))}
            sure = [i for i, h in hits.items() if h and np.mean([share[v, n][i] for v in h]) >= STRAY] or [i for i, h in hits.items() if h][:1]
            picked, have = [], {}
            while sure and len(picked) < 3:                          # the words later steps search by: they add up to what is there
                fresh = {i: sum(int((m & got.get(v, m & False) & ~have.get(v, m & False)).sum()) for v, m in hits[i].items()) for i in sure if i not in picked}
                i = max(fresh, key=fresh.get, default=None)
                if i is None or picked and fresh[i] < .05 * total(have):
                    break
                picked.append(i)
                have = {v: have.get(v, m) | m for v, m in hits[i].items()} | {v: m for v, m in have.items() if v not in hits[i]}
            less = [y["id"] for y in rows if y["id"] in marks and y["id"] != n and y.get("hangs_on") != n
                    and sum(int((m & marks[y["id"]].get(v, m & False)).sum()) for v, m in have.items()) > max(.01 * total(have), .3 * total(marks[y["id"]]))]
            if x["type"] in ("boots", "shoes") and "000" in got and found["000"]["is.figure"].any():
                stands = np.flatnonzero(found["000"]["is.figure"].any(1))
                x = x | {"tall": bool(stands[-1] - np.percentile(np.nonzero(got["000"])[0], 2) > TALL * np.ptp(stands))}
            said = [words[i] for i in picked]
            clear[n] = got, said
            x = x | {"find": (said or [x["find"]])[0], "more": said[1:], "less": less, "shown": shown(got), "colour": "#%02x%02x%02x" % tuple(int(v) for v in tone)}
            if halves := apart(x, got, got, views):
                notes.append(f"{n}: left and right differ in colour, they are two things")
                out += halves
                continue
        elif n not in known and x["type"] in (*SMALL, "hair", "beard"):
            continue
        out.append(x)
    explained = {a: sides[a][1] | (here["is.hand"] & gloved) | (here["is.face"] & helmet) | np.any([m for got in votes[a].values() for w, (m, _) in got.items() if w is not None] or [sides[a][1]], 0) for a, here in found.items()}
    halved = {x["id"].rpartition("_")[0]: x["id"] for x in out if x.get("half") == "left"}
    left = {x["id"] for x in out}
    with_ = {x["id"]: merged.get(x["id"]) or x.get("hangs_on") for x in out}
    with_ = {n: halved.get(merged.get(on, on), merged.get(on, on)) for n, on in with_.items()}
    return [x | {"hangs_on": with_[x["id"]] if with_[x["id"]] in left else None} for x in out], notes, lost, look.places({a: here["is.figure"] for a, here in found.items()}, explained), clear


def shown(marks):
    """the views that show enough of a thing to go on from. A strip between coat and arm tells no colour: beside one the picture model made a red cardigan brown"""
    size = {a: int(m.sum()) for a, m in marks.items()}
    return [a for a, n in size.items() if n >= max(4 * LEAST, .05 * max(size.values()))]


def marks_of(x):
    """{view: mask} of the places the model named as this thing"""
    return {a: np.asarray(Image.open(code_root / p).convert("L")) > 127 for a, p in (x.get("area") or {}).items() if (code_root / p).is_file()}


def mark(x, view, m, work, name="area", afresh=False):
    old = None if afresh else marks_of(x).get(view)
    path = work / name / f"{x['id']}_{view}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((m if old is None else m | old).astype("uint8") * 255).save(path)
    x["area"] = {**(x.get("area") or {}), view: str(path.relative_to(code_root))}


def halved(m, view, half):
    import peel
    return peel.halved(m, None, view, half)


def sided(x, rows, view, m):
    """From behind left and right are easily mixed up: the side of the place says which of the two it is."""
    import peel
    twin = next((y for y in rows if x.get("half") and y.get("half") and y is not x and y["id"].replace(y["half"], "") == x["id"].replace(x["half"], "")), None)
    return twin if twin and peel.halved(m, None, view, x["half"]).sum() < m.sum() / 2 else x


def apart(x, hit, sure, views):
    """both halves of a pair as rows of their own when they differ in colour, light and dark aside"""
    import cv2
    import peel
    if x.get("hangs_on") or x.get("half") or "000" not in hit or not (x["type"] in PAIRS or x["type"] == "armour" and set(x.get("covers") or []) <= LIMBS):
        return None
    m = hit["000"] & sure.get("000", hit["000"])
    with Image.open(views["000"]) as im:
        pic = np.asarray(im.convert("RGB"))
    lab = cv2.cvtColor((pic / 255).astype("float32"), cv2.COLOR_RGB2LAB)
    halves = {h: peel.halved(m, None, "000", h) for h in ("left", "right")}
    if min(q.sum() for q in halves.values()) < max(LEAST, .25 * max(q.sum() for q in halves.values())):
        return None
    tone = {h: np.median(lab[q], 0) for h, q in halves.items()}
    if np.hypot(*(tone["left"] - tone["right"])[1:]) < APART:
        return None
    return [{**x, "id": f"{x['id']}_{h}", "half": h, "name": f"{x['name']} on the {h} side of the figure", "colour": "#%02x%02x%02x" % tuple(int(v) for v in np.median(pic[q], 0))}
            for h, q in halves.items()]


def run(step, dest, resolve, render):
    from owned_paths import managed_work
    validate(step)
    character = json.loads(Path(resolve(step["character"])).read_text(encoding="utf-8"))
    sheet = Path(resolve(step["sheet"]))
    target = dest / "character.json"
    age = character.get("age")
    if isinstance(age, bool) or not isinstance(age, int) or age < 18:
        raise ValueError("character.json: age must be a whole number from 18 up")
    if character.get("layers"):                                      # somebody wrote them: they count
        if bad := written(character["layers"]) or [t for x in character["layers"] for t in behave.wrong(x, [y["id"] for y in character["layers"]])]:
            raise ValueError(f"character.json: {'; '.join(bad)}. {BY_HAND}")
        spatial.write_json(target, character)
        spatial.write_json(dest / "wardrobe.json", {"schema": "artpipe.wardrobe/1", "by": "character.json",
                                                   "open": [f"{x['id']} has no role, later steps go by its name" for x in character["layers"] if not x.get("role")]
                                                   + [f"{x['id']} does not say {', '.join(lacks)}: write them into its row, PEEL.md names the words" for x in character["layers"] if x.get("kind") != "hair" and (lacks := [k for k in behave.FIELDS[:4] if k not in x])]})
        return target
    views = {a: sheet / f"view_{a}.png" for a in ANGLES}
    if missing := [p.name for p in views.values() if not p.is_file()]:
        raise ValueError(f"Missing in the sheet folder: {', '.join(missing)}")
    pictures = [str(views[a]) for a in ("000", "090", "180")]
    with managed_work(code_root, step["work"], "wardrobe", [sheet, resolve(step["character"])]) as work:
        return _list(step, target, character, views, pictures, work)


def _list(step, target, character, views, pictures, work):
    # A list once made stays for this sheet and these words: another answer of the model would start the whole undressing afresh
    of = hashlib.sha256(b"".join(views[a].read_bytes() for a in ANGLES) + json.dumps({k: v for k, v in character.items() if k not in ("layers", "steps")}, sort_keys=True).encode()).hexdigest()
    book = work / "list.json"
    if not step.get("again") and book.is_file() and (kept := json.loads(book.read_text(encoding="utf-8")))["of"] == of and all((code_root / p).is_file() for x in kept["answer"] + kept["grown"] for p in (x.get("area") or {}).values()):
        return deliver(target, character, behaved(kept, views, work, book, step.get("passes", 3)))
    count = step.get("passes", 3)
    with ThreadPoolExecutor(count) as pool:                          # at once: how many questions really run together the setting of the model decides
        jobs = [pool.submit(once, k, views, pictures, work, step.get("tries", 3)) for k in range(count)]
        done = [j for j in jobs if not j.exception()]
    if not done:
        raise jobs[0].exception()
    passes = [j.result() for j in done]
    out, marks, said, called = vote.voted([p[:2] for p in passes], lambda few: owned(few, views, work, count))
    notes = [f"pass {jobs.index(j) + 1} gave no list: {str(j.exception())[:200]}" for j in jobs if j.exception()] + said
    seen_in = {}
    for a, p in views.items():
        with Image.open(p) as im:
            seen_in[a] = np.asarray(im.convert("RGB")).astype(float)
    marks, spread = cover.by_colour(marks, seen_in, [x["id"] for x in out if x["type"] in (*SMALL, "hair", "beard", "hairpiece")], [x["id"] for x in out if x.get("half")])      # a narrow thing is too easily taken for a shadow
    notes += [f"{n}: in view {a} no word found it, its place there was told by its colour" for n, a in spread]
    out, marks, told = parted(out, marks, views, work, count)
    notes += told
    figures = {a: got for a, p in views.items() if (got := look.outline(Path(p))) is not None}
    small = [x["id"] for x in out if x["type"] in SMALL]
    out, marks, grown, told = rooted(out, tidy(marks, figures, small), views, work, str(character.get("words") or ""), count)
    notes += told
    marks = tidy(marks, figures, small)
    figures |= {a: np.any([m[a] for m in marks.values() if a in m] or [np.zeros(seen_in[a].shape[:2], bool)], 0) for a in views if a not in figures}
    marks, told = look.other_side(marks, figures, views)
    notes += [f"{n}: in view {a} no word found it, its place there was told by the opposite view" for n, a in told]
    out, told = shaded(wrists(out, marks), marks, views)
    notes += told
    under, doubt = cover.buried(out, marks, figures)
    notes += [f"{n} is said to lie over {o}, but little of it is seen there, look at the order" for n, o in doubt]
    for n, o in under:
        out = turned(out, n, o)
        notes.append(f"{n} was said to lie over {o}, but almost nothing of it is seen there: taken the other way round")
    names = {x["id"] for x in out}
    notes += list(dict.fromkeys(t if n is None else vote.renamed(t, ids) for p, ids in zip(passes, called) for n, t in p[2] if n is None or n in ids))
    notes += [t for t in faults(out) if not t.startswith(BARELY)]    # named, not stopped: the next steps work with what is there
    hands = max(dict.fromkeys(p[3] for p in passes), key=[p[3] for p in passes].count)
    for x in out:                                                    # the finished marks count, every pixel has one owner
        x.pop("area", None)
        for a, m in marks.get(x["id"], {}).items():
            mark(x, a, m, work, "marks", afresh=True)
        if x.get("area"):
            x |= {"only_area": True, "less": [n for n in x.get("less") or [] if n in names]}      # cut out of its words, which count again where something was drawn anew
    for x in grown:
        for a, m in marks.get(x["id"], {}).items():
            mark(x, a, m, work, "marks", afresh=True)
    if not out:
        raise RuntimeError(f"No thing of the list is in the pictures: {'; '.join(notes)}. Write layers into character.json by hand. {BY_HAND}")
    kept = {"of": of, "answer": out, "grown": grown, "passes": len(passes), "hands": hands, "open": notes}
    spatial.write_json(book, kept)
    return deliver(target, character, behaved(kept, views, work, book, count))


def behaved(kept, views, work, book, count):
    """the list with what its things are like. It stands beside the rows and not in them: the undressing of a list that is there already goes on"""
    if kept.get("like"):
        return kept
    marks = {x["id"]: {a: np.asarray(Image.open(code_root / p).convert("L")) > 127 for a, p in x["area"].items()} for x in kept["answer"] + kept["grown"] if x.get("area")}
    out, told = by_itself(kept["answer"], marks)
    kept = {**kept, "answer": out, "open": kept["open"] + told, "grown": carries(kept["grown"], out, marks)}
    like, unsaid = behave.behaving(kept["answer"], marks, views, work, more, count, kept["grown"])
    kept = {**kept, "like": like, "unsaid": unsaid}
    if like:
        spatial.write_json(book, kept)
    return kept


def deliver(target, character, kept):
    """both files from the list as it was made; what takes the things off is worded anew each time"""
    out, grown = kept["answer"], kept["grown"]
    off, stays = natural(grown, out)
    rows = [x | kept["like"].get(x["id"], {}) for x in before_hair(layers(out), off)]
    spatial.write_json(target, {**character, "layers": rows, **({"grown": stays} if stays else {}), **hidden(out)})
    spatial.write_json(target.with_name("wardrobe.json"), {"schema": "artpipe.wardrobe/1", "by": "vision model", **{k: kept[k] for k in ("passes", "hands", "answer")}, "open": kept["open"] + kept["unsaid"]})
    return target


def hidden(rows):
    """keep without the face when a closed helmet hides it: else the visor would be kept as a face"""
    if not any(x.get("closed") for x in rows):
        return {}
    return {"keep": {} if any(x.get("dummy") for x in rows) else {"hand": "hand"}}


def doubtful(rows, marks):
    """the ids of what may be a part of another thing or of the body: soft collars and cuffs, what is seen from behind only, tails and shells"""
    def behind(got):
        most = max(m.sum() for m in got.values())
        return "180" in got and got["180"].sum() >= most / 2 and got.get("000", got["180"] & False).sum() < BEHIND * most
    return [x["id"] for x in rows if marks.get(x["id"]) and (may_grow(x) or x["type"] in ("collar", "cuffs") or x["type"] in SMALL and not x.get("hangs_on") and behind(marks[x["id"]]))]


def ties(rows, marks, views, doubt):
    """{id: id}: what is seen from behind only, begins where a thing of the front ends and has its colour, holds that thing: the bow of an apron"""
    import cv2
    lab, out = {}, {}
    for a, p in views.items():
        with Image.open(p) as im:
            lab[a] = cv2.cvtColor((np.asarray(im.convert("RGB")) / 255).astype("float32"), cv2.COLOR_RGB2LAB)
    size = lambda n, a: int(marks.get(n, {}).get(a, np.zeros(1)).sum())
    for x in rows:
        n = x["id"]
        if n not in doubt or x["type"] not in SMALL or size(n, "000") or not size(n, "180"):
            continue
        tone, near_ = np.median(lab["180"][marks[n]["180"]], 0), {}
        for y in rows:
            o = y["id"]
            if o != n and y["type"] in ("garment", "legwear", "armour") and size(o, "000") >= 4 * LEAST and size(o, "180") < BEHIND * size(o, "000") \
                    and touch({a: m for a, m in marks[n].items() if a in ("090", "270")}, marks[o]):
                near_[o] = float(np.linalg.norm((np.median(lab["000"][marks[o]["000"]], 0) - tone) * (.5, 1, 1)))
        if near_ and min(near_.values()) < APART:
            out[n] = min(near_, key=near_.get)
    return out


def most_say(said, count):
    """what more than half of the answers say, or None"""
    best = max(said, key=said.count, default=None)
    return best if said.count(best) > count / 2 else None


def owned(few, views, work, count=3):
    """{key: "own", "part" or None}: what too few passes named is asked about once more, each with its place in the picture"""
    keys = sorted(few, key=lambda n: -vote.size(few[n][1]))[:8]
    pictures = [str(views[a]) for a in ("000", "090", "180")] + [str(look.marked(views, {n: few[n][1] for n in keys}, work / "few.png"))]
    with ThreadPoolExecutor(count) as pool:
        got = [g for g in pool.map(lambda k: more(pictures, own_piece([(few[n][0], few[n][2]) for n in keys]), k), range(count)) if isinstance(g, dict)]
    said = {n: most_say([t.get("is") for g in got for t in (g.get("things") if isinstance(g.get("things"), list) else ()) if isinstance(t, dict) and t.get("n") == i][:count], count) for i, n in enumerate(keys, 1)}
    return {n: {"own": "own", "part": "part", "none": "part"}.get(v) for n, v in said.items()}


def rooted(rows, marks, views, work, brief, count=3):
    """(rows, marks, parts of the body, notes): what grows on the body leaves the list, what is fixed to a thing goes into that thing, small jewellery is only named."""
    doubt = doubtful(rows, marks)
    pictures = [str(views[a]) for a in ("000", "090", "180")] + ([str(look.marked(views, {n: marks[n] for n in doubt}, work / "belongs.png"))] if doubt else [])
    with ThreadPoolExecutor(count) as pool:
        got = [g for g in pool.map(lambda k: more(pictures, belongs(rows, doubt, brief), k), range(count)) if isinstance(g, dict)]
    several = lambda g, k: [t for t in g[k] if isinstance(t, dict)] if isinstance(g.get(k), list) else []
    text = lambda t, k: t[k].strip() if isinstance(t.get(k), str) else ""
    notes, marks, ids = [], dict(marks), {x["id"] for x in rows}
    is_ = {n: most_say([(text(t, "is"), t.get("to") if text(t, "is") == "fixed" else None) for g in got for t in several(g, "things") if t.get("n") == i][:count], count) for i, n in enumerate(doubt, 1)}
    small = {}
    for g in got:
        for w, t in {text(t, "name").lower().split()[-1]: t for t in several(g, "small") if text(t, "name")}.items():
            small.setdefault(w, []).append(t)
    notes += [f"{text(t[0], 'name')}{' on the ' + text(t[0], 'on').replace('_', ' ') if text(t[0], 'on') else ''}: small jewellery, no layer of its own" for t in small.values() if len(t) > count / 2]
    seen = {}
    for g in got:
        for k in KINDS if isinstance(g.get("grown"), dict) else ():
            t = g["grown"].get(k)
            if isinstance(t, dict) and text(t, "name") and text(t, "find"):
                seen.setdefault(k, []).append(t)
    if "shell" in seen:                                              # told so, the model names the spikes of a shell all the same
        seen.pop("spikes", None)
    grows, of_kind = {}, {}
    for k, t in seen.items():
        listed_ = most_say([text(q, "id") if text(q, "id") in ids else None for q in t], len(t))
        x = next((x for x in rows if x["id"] == listed_), None)
        x = x if x and (may_grow(x) or is_.get(listed_) == ("grown", None)) and listed_ not in grows else None      # the horns are no shell because they lie in its mark
        if len(t) > count / 2 and not (x and is_.get(listed_) == ("worn", None)):
            grows[x["id"] if x else k] = t
            of_kind[x["id"] if x else k] = k
    for x in rows:
        if x["id"] in grows or not marks.get(x["id"]):
            continue
        said = is_.get(x["id"])
        if said == ("grown", None) or said is None and x["id"] in doubt and may_grow(x):      # nobody knows: a tail is a tail
            grows[x["id"]] = [{"name": x["name"], "find": x["find"]}]
    hat = [x["id"] for x in rows if x["type"] == "hat" and x["id"] in marks]
    if hat and most_say([text(g, "face") for g in got], count) == "closed":      # what looked like a face is the visor
        face = search(views, work, {"face": "face"})
        n = max(hat, key=lambda n: sum(int(m.sum()) for m in marks[n].values()))
        marks[n] = {a: marks[n].get(a, m["face"] & False) | m["face"] for a, m in face.items() if (marks[n].get(a, m["face"] & False) | m["face"]).any()}
        rows = [x | {"closed": True} if x["id"] == n else x | {"dummy": True} if x["type"] == "gloves" else x for x in rows]
        notes.append(f"{n}: it hides the whole face, the head under it is the plain grey dummy")
    parts, gone = [], set(grows)
    for k, t in grows.items():
        x = next((x for x in rows if x["id"] == k), None)
        words = list(dict.fromkeys([w for q in t for w in (text(q, "find"), text(q, "name"))] + ([*own(x)] if x else []) + [head({"name": text(t[0], "name")})[-1]]))
        name = of_kind.get(k) or head(x)[-1].lower()                 # a tail that stood as hair in the list is a tail
        name = name if name == k or name not in ids and name not in {p["id"] for p in parts} else f"{name}_grown"
        parts.append({"id": name, "name": x["name"] if x else text(t[0], "name"), "words": words, "was": k if x else None})
    parts, marks = grown_marks(parts, marks, views, work)
    for p in parts:
        notes.append(f"{p['id']} ({p['name']}): grows on the body, " + ("it comes off after the clothes" if p["id"].removesuffix("_grown") in NATURAL else "it stays on and is no layer"))
    rows = [x for x in rows if x["id"] not in gone]
    into = {n: v[1] for n, v in [*is_.items(), *((n, ("fixed", o)) for n, o in ties(rows, marks, views, doubt).items())] if v and v[0] == "fixed" and n not in gone and v[1] in {x["id"] for x in rows} and v[1] != n}
    into = {n: o for n, o in into.items() if o not in into and touch(marks[n], marks.get(o, {})) and trims(next(x for x in rows if x["id"] == n), o, marks)}
    joined = {}
    for n, o in into.items():
        x, y = (next(x for x in rows if x["id"] == i) for i in (n, o))
        for a, m in marks.pop(n).items():
            marks[o] = {**marks[o], a: marks[o].get(a, m & False) | m}
        joined.setdefault(o, []).append(x)
        notes.append(f"{n} ({x['name']}): belongs to {o}, it comes off with it")
    for o, those in joined.items():
        y = next(x for x in rows if x["id"] == o)
        has = {*(y.get("covers") or ()), *(z for x in those for z in x.get("covers") or ())}
        y |= {"name": f"{y['name']} with {' and '.join(bare_name(x['name']) for x in those)}", "covers": [z for z in ZONES if z in has], "more": [*y.get("more", ()), *(x["find"] for x in those)]}
        y["shown"] = shown(marks[o])
    lead = lambda n: into.get(n, n)
    rows = [x | {"hangs_on": lead(x["hangs_on"]) if x.get("hangs_on") and lead(x["hangs_on"]) not in (*gone, x["id"]) else None,
                 **{k: sorted({lead(i) for i in x.get(k) or () if lead(i) not in (*gone, x["id"])}) for k in ("lies_over", "less") if k in x}} for x in rows if x["id"] not in into]
    for o in joined:
        rows = again(rows, marks, views, work, o, count)
    return rows, marks, parts, notes


def trims(x, o, marks):
    """is this collar or cuff a trim of o, whatever was said? Turned down it lies on its garment: that is what its lower edge meets, and it gets wider downwards.
    A standing collar whose lower edge another layer covers, or that comes out of the neck in one width, is a thing of its own"""
    if x["type"] not in ("collar", "cuffs"):
        return True
    down, meets, wider = x["type"] == "collar", {}, []
    for a, m in marks[x["id"]].items():
        lower = np.flatnonzero(m.any(1))
        third = max(1, len(lower) // 3)
        wide = m[lower].sum(1)
        wider.append(wide[-third:].mean() / wide[:third].mean())
        owner = {n: of[a] for n, of in marks.items() if n != x["id"] and a in of}
        for c in np.flatnonzero(m.any(0)):
            rows = np.flatnonzero(m[:, c])
            beside = slice(rows[-1] + 1, rows[-1] + 1 + max(4, len(m) // 80)) if down else slice(max(0, rows[0] - max(4, len(m) // 80)), rows[0])
            if n := next((n for n, q in owner.items() if q[beside, c].any()), None) if o not in owner or not owner[o][beside, c].any() else o:
                meets[n] = meets.get(n, 0) + 1
    return meets.get(o, 0) >= EDGED * sum(meets.values()) > 0 and (not down or max(wider) >= FLARES)


def lies(rows, top, low):
    """rows where top lies over low and not the other way round"""
    return [x | {"lies_over": sorted({*(x.get("lies_over") or ())} - {top, low} | ({low} if x["id"] == top else set()))} if x["id"] in (top, low) else x for x in rows]


def wrists(rows, marks):
    """the piece on the forearm and the glove: the one that is wider where they meet lies on top, for its edge is the unbroken one, whatever the passes say. Hardly any difference: as said"""
    gloves, arms = [x for x in rows if x["type"] == "gloves" and x["id"] in marks], [x for x in rows if x["type"] != "gloves" and role(x) == "bracers" and x["id"] in marks]
    for g in gloves:
        for c in arms:
            much = wide_at(marks[c["id"]], marks[g["id"]])
            if much is not None and abs(np.log(much)) >= .05:
                rows = lies(rows, *((c["id"], g["id"]) if much > 1 else (g["id"], c["id"])))
    return rows


def shaded(rows, marks, views):
    """(rows, notes): of two pieces that meet, the one that gets darker towards the common border lies in the shadow of the other and so under it, whatever was said.
    Counts only where the shadow is clearer than the pattern of the piece itself: in a hatched drawing light and dark tell nothing"""
    worn = [x for x in rows if x["type"] not in ("hair", "beard", "hairpiece") and marks.get(x["id"])]
    covers, light, notes = {x["id"]: reach(x).get("covers") or () for x in worn}, {}, []
    for a, p in views.items():
        with Image.open(p) as im:
            light[a] = 100 * np.log(cv2.GaussianBlur(np.asarray(im.convert("L")).astype("float32"), (0, 0), 1) + 8)
    tall = {a: int(np.ptp(np.nonzero(m)[0])) for a in light if (m := np.any([of[a] for of in marks.values() if a in of] or [np.zeros((1, 1), bool)], 0)).any()}
    for i, x in enumerate(worn):
        for y in worn[i + 1:]:
            if behave.beside(covers[x["id"]], covers[y["id"]]):
                continue
            one, two = marks[x["id"]], marks[y["id"]]
            seen = [got for a in tall if a in one and a in two and (got := shadow(light[a], one[a], two[a], tall[a]))]
            most = sum(k for k, _ in seen)
            for low, top, n in ((x["id"], y["id"], -1), (y["id"], x["id"], 1)):
                if most >= SHADOW[3] and sum(k for k, way in seen if way == n) >= .9 * most:
                    was = next(z for z in rows if z["id"] == low).get("lies_over") or ()
                    rows = lies(rows, top, low)
                    notes += [f"{low} was said to lie over {top}, but it lies in the shadow of it: taken the other way round"] if top in was else []
    return rows, notes


def carries(grown, rows, marks):
    """The grown parts, each with the pieces it lies over: in the view that shows most of it, it stands between two parts of such a piece and touches both, as a shell between the two sleeves of a shirt.
    Only for what sits on one side of the body: clothes go round it, and each of two can part the other one, in front or behind"""
    out = []
    for x in grown:
        of, over = marks.get(x["id"]) or {}, []
        home = max(of, key=lambda a: of[a].sum(), default=None)
        for y in rows if home in ("000", "180") else ():
            worn = marks.get(y["id"], {}).get(home)
            if y["type"] in ("hair", "beard", "hairpiece") or worn is None or not worn.any():
                continue
            left, right = np.maximum.accumulate(worn, 1), np.maximum.accumulate(worn[:, ::-1], 1)[:, ::-1]
            between = int((left & right & of[home]).sum())
            parts, n = nd.label(worn)
            tall, met = max(1, len(worn) // 700), np.zeros(n + 1, bool)
            met[np.unique(parts[look.near(of[home], 2 * tall) & worn])] = True
            big = [i for i in range(1, n + 1) if met[i] and (parts == i).sum() >= .1 * worn.sum()]
            if between > .3 * (between + worn.sum()) and len(big) > 1:
                over.append(y["id"])
        out.append(x | {"lies_over": over} if over else x)
    return out


def shadow(light, one, two, tall):
    """(length of the common border, -1 when the first piece lies in the shadow of the second, 1 the other way, 0 neither); None where too little of it is seen"""
    r = max(1, tall // 700)
    border = look.near(one, r) & look.near(two, r)
    if border.sum() < 30:
        return None
    d, way = nd.distance_transform_edt(~border) / tall, []
    for near_, far in ((SHADOW[0], (.010, .016)), (SHADOW[1], (.010, .014))):      # not right at the border: there the two colours run into each other
        got = []
        for m in (one, two):
            c, f = (light[m & (d > lo) & (d < hi)] for lo, hi in (near_, far))
            if min(len(c), len(f)) < 30:
                return None
            quarter, half, most = np.percentile(f, (25, 50, 75))
            got.append((float(np.median(c) - half), float(most - quarter)))
        dark = lambda a, b: a[0] <= -SHADOW[2] and b[0] - a[0] >= .8 * SHADOW[2] and -a[0] > a[1]
        way.append(-1 if dark(*got) else 1 if dark(got[1], got[0]) else 0)
    return int(border.sum()), way[0] if way[0] == way[1] else 0


def wide_at(arm, hand):
    """how much wider the first piece is than the second right where they meet, the middle one of all places; None when they meet nowhere.
    From the front when it is seen there: both arms stand clear of the body, and a little further on a fist is wider than any cuff"""
    out = []
    for a in ["000"] if "000" in arm and "000" in hand else arm:
        if a not in hand:
            continue
        high = len(arm[a])
        r = max(2, high // 300)
        parts, k = nd.label(look.near(arm[a], r) & look.near(hand[a], r))
        for i in range(1, k + 1):
            if (parts == i).sum() < LEAST / 2:
                continue
            y, x = np.argwhere(parts == i).mean(0)
            box = tuple(slice(max(0, int(c - high * .06)), int(c + high * .06)) for c in (y, x))
            if not (arm[a][box].any() and hand[a][box].any()):
                continue
            along = np.argwhere(hand[a][box]).mean(0) - np.argwhere(arm[a][box]).mean(0)
            along = along / max(1e-6, np.linalg.norm(along))
            u = np.arange(-int(high * .05), int(high * .05) + 1)
            def width(m, step):
                at = np.round(np.stack([y + step * along[0] - u * along[1], x + step * along[1] + u * along[0]])).astype(int)
                ok = (at[0] >= 0) & (at[0] < m.shape[0]) & (at[1] >= 0) & (at[1] < m.shape[1])
                return m[at[0][ok], at[1][ok]].sum()
            one, two = (np.mean([width(m, s * high * d) for d in (.003, .004, .005)]) for m, s in ((arm[a], -1), (hand[a], 1)))
            if one and two:
                out.append(one / two)
    return float(np.median(out)) if out else None


def bare_name(name):
    return name[2:] if name.startswith("a ") else name


def touch(one, two):
    """do two marks meet in some view?"""
    return any((look.near(m, max(2, len(m) // 150)) & two[a]).any() for a, m in one.items() if a in two)


def by_itself(rows, marks):
    """(rows, notes): what was said to hang on a thing and hardly meets it in the pictures comes off alone, before what it lies on. A cord at the belt that hangs out over a coat would else
    wait for the belt, and the coat would be drawn with it"""
    out, notes = [], []
    for x in rows:
        o, mine = x.get("hangs_on"), marks.get(x["id"], {})
        if o and mine and marks.get(o):
            meets = {y["id"]: sum(int((look.near(m, max(2, len(m) // 150)) & ~m & marks[y["id"]][a]).sum()) for a, m in mine.items() if a in marks[y["id"]]) for y in rows if y is not x and marks.get(y["id"])}
            most = sum(meets.values())
            if most and meets[o] < HELD * most:
                on = [n for n, k in meets.items() if k >= HELD * most]
                x = x | {"hangs_on": None, "lies_over": sorted({*(x.get("lies_over") or ()), *on})}
                notes.append(f"{x['id']} hardly meets {o} in the pictures: it comes off by itself, before {' and '.join(on) or 'what it lies on'}")
        out.append(x)
    return out, notes


def again(rows, marks, views, work, n, count):
    """a thing that has grown by its parts lies in another way on its neighbours: asked once more what is on top"""
    known = {x["id"]: marks[x["id"]] for x in rows if marks.get(x["id"]) and x["type"] not in FLAT and not x.get("hangs_on")}
    pairs = [p for p in look.meeting(known) if n in p] if n in known else []
    if not pairs:
        return rows
    hit = {i: known[i] for i in dict.fromkeys(i for p in pairs for i in p)}
    board = look.marked(views, hit, work / f"again-{n}.png")
    with ThreadPoolExecutor(count) as pool:
        said = [look.lying(g, pairs) for g in pool.map(lambda k: more([str(views["000"]), str(board)], seeing(rows, len(hit), pairs), k), range(count))]
    for a, b in pairs:
        up = most_say([(a, b) if (a, b) in s else (b, a) if (b, a) in s else None for s in said], count)
        if up:
            rows = [x | {"lies_over": sorted({*(x.get("lies_over") or ())} - {a, b} | ({up[1]} if x["id"] == up[0] else set()))} if x["id"] in (a, b) else x for x in rows]
    return rows


def grown_marks(parts, marks, views, work):
    """(parts found, marks): a part of the body is what half of its words show, with the place it had; the smaller one lies on the larger one, and nothing worn keeps a pixel of it"""
    if not parts:
        return [], marks
    found = search(views, work, {f"{p['id']}.{i}": w for p in parts for i, w in enumerate(p["words"])} | {"is.figure": "person"})
    whole = {a: got if (got := look.outline(Path(p))) is not None else found[a]["is.figure"] for a, p in views.items()}
    limit = {a: .5 * max(1, m.sum()) for a, m in whole.items()}
    got = {}
    for p in parts:
        had = marks.pop(p["was"], {}) if p["was"] else {}
        for a in views:
            hits = [m for i in range(len(p["words"])) if 0 < (m := found[a][f"{p['id']}.{i}"]).sum() < limit[a]]
            m = np.mean(hits, 0) >= .5 if hits else whole[a] & False
            m = (m | had.get(a, m & False)) & whole[a]
            if m.sum() >= LEAST:
                got.setdefault(p["id"], {})[a] = m
    order = sorted(got, key=lambda n: sum(m.sum() for m in got[n].values()))
    for i, n in enumerate(order):
        for a in got[n]:
            for o in order[:i]:
                got[n][a] = got[n][a] & ~got[o].get(a, got[n][a] & False)
    marks = {n: {a: q for a, m in of.items() if (q := m & ~np.any([g[a] for g in got.values() if a in g] or [m & False], 0)).any()} for n, of in marks.items()}
    out = []
    for p in parts:
        if of := {a: m for a, m in got.get(p["id"], {}).items() if m.any()}:
            a = max(of, key=lambda a: of[a].sum())
            with Image.open(views[a]) as im:
                tone = np.median(np.asarray(im.convert("RGB"))[of[a]], 0)
            marks[p["id"]] = of
            out.append({"id": p["id"], "name": p["name"], "colour": "#%02x%02x%02x" % tuple(int(v) for v in tone), "parts": {p["id"]: p["words"][0]}})
    return out, marks


def tidy(marks, figures, small=()):
    """a loose scrap, smaller than any thing, goes to the neighbour it touches most; beside bare skin it is the edge of the body and nobody's"""
    out = {n: dict(of) for n, of in marks.items()}
    for a, figure in figures.items():
        names = [n for n in out if a in out[n]]
        owner = np.full(figure.shape, -1)
        for i, n in enumerate(names):
            owner[out[n][a]] = i
        was = owner.copy()
        for i, n in enumerate(names):
            if n in small:
                continue
            parts, k = nd.label(was == i, np.ones((3, 3)))
            size = np.bincount(parts.ravel())
            size[0] = 0
            for q, at in enumerate(nd.find_objects(parts), 1):
                if size[q] >= look.LEAST * figure.sum() or size[q] == size.max():
                    continue
                box = tuple(slice(max(0, s.start - 3), s.stop + 3) for s in at)
                m = parts[box] == q
                rim = nd.binary_dilation(m, iterations=2) & ~m & figure[box]
                round_ = was[box][rim]
                round_ = round_[round_ != i]
                owner[box][m] = np.bincount(round_ + 1).argmax() - 1 if len(round_) else -1
        for i, n in enumerate(names):
            out[n][a] = owner == i
    return {n: {a: m for a, m in of.items() if m.any()} for n, of in out.items()}


def turned(rows, n, o):
    """not n lies over o, but o over n"""
    return [x | {"lies_over": [k for k in x["lies_over"] if k != o]} if x["id"] == n else x | {"lies_over": sorted({*(x.get("lies_over") or ()), n})} if x["id"] == o else x for x in rows]


def two_hems(got, ids):
    """{id: (upper, lower)} of an answer that says so and describes both"""
    out, whole = {}, lambda p: isinstance(p, dict) and all(isinstance(p.get(k), str) and p[k].strip() for k in ("name", "find", "looks"))
    for t in got["things"] if isinstance(got, dict) and isinstance(got.get("things"), list) else []:
        if isinstance(t, dict) and t.get("hems") == 2 and isinstance(n := t.get("n"), int) and 0 < n <= len(ids) and whole(t.get("upper")) and whole(t.get("lower")):
            out[ids[n - 1]] = t["upper"], t["lower"]
    return out


def pieces(words, m):
    """(marks of the shorter piece, marks of the longer one): what words show of a mark that holds both. The longer one goes on to the lower end and begins well below the top, the shorter one the other way round."""
    ends = lambda q: np.percentile(np.nonzero(q)[0], [2, 98])
    (top, low), ups, lows, step = ends(m), [], [], HEM * len(m)
    for w in words:
        own = w & m
        if own.sum() < STRAY * w.sum() or not PIECE * m.sum() <= own.sum() <= (1 - PIECE) * m.sum():      # another thing of the figure, a detail, or all of it
            continue
        first, last = ends(own)
        if last > low - step / 2 and first > top + 2 * step:
            lows.append(own)
        elif first < top + 2 * step and last < low - step:
            ups.append(own)
    return ups, lows


def alike(p, q):
    return (p & q).sum() > .7 * (p | q).sum()


def legs_apart(m):
    """does the lower end stand on two legs? Then these are trousers and no hem"""
    rows = np.nonzero(m.any(1))[0]
    ends = m[int(np.percentile(rows, 80)):int(np.percentile(rows, 95)) + 1]
    gaps = [np.diff(np.flatnonzero(r)).max(initial=1) > .1 * np.ptp(np.flatnonzero(r)) for r in ends if r.any()]
    return bool(gaps) and np.mean(gaps) > .5


def reaches(told, i, mark, figure, all_):
    """the parts of the body one of two pieces covers: what more than half of the answers say, else where its own mark lies"""
    said = [set(t[i]["covers"]) & set(all_) for t in told if isinstance(t[i].get("covers"), list) and all(isinstance(z, str) for z in t[i]["covers"])]
    out = {z for z in all_ if sum(z in s for s in said) > len(said) / 2}
    if not out:
        high, low = np.percentile(cover.heights(figure)[np.nonzero(mark)[0], 0], [5, 95])
        out = {z for z in all_ if min(low, BAND[z][1]) - max(high, BAND[z][0]) > .3 * (BAND[z][1] - BAND[z][0])}
    return out


def parted(rows, marks, views, work, count=3):
    """(rows, marks, notes): a mark that holds a shorter piece over a longer one becomes two rows. More than half of the answers must see two hems, and both must be found in the pictures."""
    of = {x["id"]: marks[x["id"]] for x in rows if hanging(x) and marks.get(x["id"])}
    if not of:
        return rows, marks, []
    name = {x["id"]: x["name"] for x in rows}
    pictures = [str(views["000"]), str(look.marked(views, of, work / "hems.png"))]
    with ThreadPoolExecutor(count) as pool:
        said = [two_hems(g, list(of)) for g in pool.map(lambda k: more(pictures, hems([name[n] for n in of]), k), range(count))]
    notes, marks = [], dict(marks)
    for n in of:
        told = [s[n] for s in said if n in s]
        if len(told) <= count / 2:
            continue
        x = next(x for x in rows if x["id"] == n)
        pair = [{**x, "id": f"{n}_{at}", **{k: told[0][i][k].strip() for k in ("name", "find", "looks")}, "looks_180": told[0][i]["looks"].strip(),
                 "also": list(dict.fromkeys([*(t[i]["find"].strip() for t in told[1:]), *PLAIN[i]]))} for i, at in enumerate(("over", "under"))]
        found = search(views, work, {f"{p['id']}.{i}": w for p in pair for i, w in enumerate(dict.fromkeys(own(p)))})
        a = max(of[n], key=lambda a: of[n][a].sum())
        # a word meant for one piece may find the other: where its mark lies says which one it is
        words = [list(dict.fromkeys(own(p))) for p in pair]
        by = lambda i, b: {w: found[b][f"{pair[i]['id']}.{k}"] for k, w in enumerate(words[i])}
        lots = {b: pieces(list({**by(0, b), **by(1, b)}.values()), m) for b, m in of[n].items()}
        ups, lows = lots[a]
        sure = bool(ups and lows) or any(alike(p, q) for lot in (ups, lows) for k, p in enumerate(lot) for q in lot[:k])
        turned = pieces(list(by(1, a).values()), of[n][a])[0]        # words for the longer one find the shorter: then nobody knows which is which
        if not sure or turned or legs_apart(of[n][a]):
            notes.append(f"{n}: the model sees two hems, one over the other, the pictures do not show two pieces, it stays one thing")
            continue
        upper = of[n][a] & ~(np.mean(lows, 0) >= .5) if lows else np.mean(ups, 0) >= .5
        cols = np.flatnonzero(upper.any(0))
        rim = max(1, len(cols) // 10)
        edge = int(np.median([np.nonzero(upper[:, c])[0].max() for c in (*cols[:rim], *cols[-rim:])]))
        split, by_edge = {p["id"]: {} for p in pair}, []
        for b, m in of[n].items():
            ups, lows = lots[b]
            if lows:
                lower = np.mean(lows, 0) >= .5
                upper = m & ~lower
            elif ups:
                upper = np.mean(ups, 0) >= .5
                lower = m & ~upper
            else:                                                    # no word tells them apart here: the longer one begins where the shorter one ends at its sides
                upper, lower = m & (np.arange(len(m))[:, None] <= edge), m & (np.arange(len(m))[:, None] > edge)
                by_edge.append(b)
            split[pair[0]["id"]][b], split[pair[1]["id"]][b] = upper, lower
        upper, lower = (split[p["id"]][a] for p in pair)
        with Image.open(views[a]) as im:
            pic = np.asarray(im.convert("RGB"))
        figure = look.outline(Path(views[a]))
        figure = figure if figure is not None else np.any([got[a] for got in marks.values() if a in got], 0)
        has = [z for z in ZONES if z in (x.get("covers") or ())]
        reach = [reaches(told, i, m, figure, has) for i, m in enumerate((upper, lower))]
        reach[1] = reach[1] or {"hips"}
        reach[0] |= set(has) - reach[1]                              # what the old thing covered stays covered
        for i, p in enumerate(pair):
            of_type = [t[i].get("type") for t in told if t[i].get("type") in ("garment", "legwear", "armour")]
            stuff_ = [t[i]["material"].strip() for t in told if isinstance(t[i].get("material"), str) and t[i]["material"].strip()]
            tone = np.median(pic[(upper, lower)[i]], 0)
            p |= {"covers": [z for z in has if z in reach[i]], "type": max(of_type, key=of_type.count) if of_type else x["type"], "material": stuff_[0] if stuff_ else x.get("material"),
                  "colour": "#%02x%02x%02x" % tuple(int(v) for v in tone)}
        pair[1]["hangs_on"] = None                                   # on a belt hangs what is seen there, the longer one is worn under it
        for p in pair:
            p.pop("area", None)
            p.pop("role", None)
            marks[p["id"]] = {b: m for b, m in split[p["id"]].items() if m.any()}
        del marks[n]
        swap = lambda ids: [i for j in ids or () for i in ([p["id"] for p in pair] if j == n else [j])]
        rows = [y for z in rows for y in (pair if z is x else [z])]
        rows = [{**y, **{k: swap(y[k]) for k in ("lies_over", "less") if y.get(k)}} for y in rows]
        rows = [y | {"hangs_on": pair[0]["id"]} if y.get("hangs_on") == n else y for y in rows]
        rows = [y | {"lies_over": sorted({*(y.get("lies_over") or ()), pair[1]["id"]} - {y["id"]})} if y["id"] == pair[0]["id"] else y for y in rows]
        notes.append(f"{n}: two pieces, one over the other, {pair[0]['name']} and {pair[1]['name']}" + (f"; in view {', '.join(by_edge)} no word told them apart, it was done by the height of its edge" if by_edge else ""))
    return rows, marks, notes


def once(k, views, pictures, work, tries):
    """One pass: (rows, marks {id: {view: mask}}, [(id or None, what stays open)], hands). Every pass asks the same with other seeds."""
    seed, own = 100 * k, work / f"pass-{k + 1}"
    rows, hands, said = ask(pictures, tries, seed)
    settled, looked, out, told, gaps, wrong, bad, hit, lies, body, unseen = {}, {}, [], [], [], "", {}, {}, {}, [], set()
    # under a helmet the face may be a visor: then it says nothing about the hands
    covered = not any(x["type"] == "hat" for x in rows) and look.covered(views, search(views, work, {"hand": "hand", "face": "face"}), LEAST)
    for turn in range(TURNS + 1):
        rows = fitted(rows)
        out, told, lost, gaps, hit = seen(rows, views, work, body)
        row = {x["id"]: x for x in rows}
        new = {n: got for n, (got, _) in hit.items() if n in row and not row[n].get("right") and looked.get(n) != tuple(wordings(row[n]))}      # not looked at yet, or with new words
        gaps = [(a, m) for a, m in gaps if (m & ~settled.get(a, m & False)).sum() > .5 * m.sum()]
        wrong = handed(rows, hands, covered)
        doubt = wrong or not turn and hands not in ("gloves", "gauntlets")      # bare hands are looked at once more, large
        crops = look.hands(search(views, work, {"hand": "hand"})) if doubt and turn < TURNS else []
        if turn == TURNS or not (lost or gaps or wrong or crops or new):
            break
        if new:
            pairs = [p for p in look.meeting({n: got for n, (got, _) in hit.items() if n in row and row[n]["type"] not in FLAT and not row[n].get("hangs_on")}) if frozenset(p) not in lies]
            got = more([pictures[0], str(look.marked(views, new, own / f"marks-{turn + 1}.png"))], seeing(rows, len(new), pairs), seed)
            lies |= {frozenset(p): p for p in look.lying(got, pairs)}
            rows, off = look.judged(got, new, rows)
            told_of = look.spoken(got, new)
            looked |= {n: tuple(wordings(row[n])) for n in told_of}  # one without an answer is asked about again
            unseen = (unseen | set(new)) - told_of
            bad = {n: v for n, v in bad.items() if not next((x for x in rows if x["id"] == n), {}).get("right")} | off      # without an answer it stays wrong
        got = more(pictures + ([str(look.shown(views, gaps + crops, own / f"places-{turn + 1}.png"))] if gaps or crops else []),
                   follow(rows, [f"{n}: {row[n]['name']}" for n in lost if n in row], len(gaps), wrong, len(crops)), seed) if gaps or crops or lost or wrong else None
        rows, done, changed = look.answered(got, gaps + crops, rows, faults, placed, lost)
        hands = got["hands"] if isinstance(got, dict) and got.get("hands") in WORN else hands
        fresh = look.body(got, gaps)
        body += fresh
        for i, n in done.items():
            a, m = (gaps + crops)[i]
            if n and (i < len(gaps) or next(x for x in rows if x["id"] == n)["type"] == "gloves"):
                mark(sided(next(x for x in rows if x["id"] == n), rows, a, m), a, m, own)
            settled[a] = settled.get(a, m) | m
        if not changed and not done and not bad and not fresh:
            break
    said, there = [(None, t) for t in said], {x["id"] for x in out}
    said += [(n, f"{n}: its mark {'also shows ' + ', '.join(others) if others else 'does not show it alone'}, look at it") for n, others in bad.items() if n in there]
    said += [(None, f"the vision model gave no answer about the marks of {', '.join(sorted(unseen & there))} in one pass, nobody has checked them there")] if unseen & there else []
    if wrong:
        said.append((None, wrong))
    said += [(next((n for n in there if t.startswith((f"{n} ", f"{n}:"))), None), t) for t in told]
    said += [(None, f"no thing of the list explains a place in view {a}, {100 * np.nonzero(m)[1].mean() / m.shape[1]:.0f} % from the left and {100 * np.nonzero(m)[0].mean() / m.shape[0]:.0f} % from the top") for a, m in gaps]
    marks = {}
    for x in out:
        got = hit.get(x["id"]) or (hit.get(x["id"].rpartition("_")[0]) if x.get("half") else None)
        for a, m in (got[0] if got else {}).items():
            if (m := m if x["id"] in hit else halved(m, a, x["half"])).any():
                marks.setdefault(x["id"], {})[a] = m
        x["lies_over"] = sorted(b for t, b in lies.values() if t in (x["id"], x["id"].rpartition("_")[0] if x.get("half") else None) and b in there)
    return out, marks, said, hands
