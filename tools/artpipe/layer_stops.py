"""What a caller reads where the rounds of a split stop: how far it is, what is still to come, one sheet with all that waits, and the few
questions that change the picture. Each question has a mark on its sheet, the field that answers it and the answer to copy."""
from __future__ import annotations

import json
from pathlib import Path

from layer_answers import GROUND

FEW = 4                                                 # questions asked at a stop; the others stand in a list
SMALL = .001                                            # share of the picture below which paint nobody owns is not among the few questions
OWNERS = 3                                              # numbered places of shade beside one thing; the last number holds what is smaller
CELL = 640                                              # px, one picture on the sheet of a stop


def listed(names, most=6):
    names = list(dict.fromkeys(names))
    return ", ".join(map(str, names[:most])) + (f" and {len(names) - most} more" if len(names) > most else "")


def to_come(stops):
    """The stops still to be expected, in words."""
    if not stops:
        return "No further stop is expected."
    said = "; ".join(f"{k}. round {s['round']}: {listed(s['shows'])}" for k, s in enumerate(stops, 1))
    return f"{len(stops)} {'stop' if len(stops) == 1 else 'stops'} to expect: {said}. A thing that comes into view or is drawn once more can add one."


def unfound(tree):
    """The caller's words that nothing answers to, once for each name."""
    there = {p["name"] for p in tree.get("parts") or ()}
    out = {}
    for w in tree.get("words") or ():
        name = w.get("name") or w["word"].strip().replace(" ", "_")
        out.pop(name, None)
        if not w.get("rows") and name not in there:
            out[name] = {**w, "name": name}
    return list(out.values())


# --- how far it is ---

def cancelled(tree):
    """Why nothing at all was drawn at this stop, or None."""
    things = (tree.get("waiting") or {}).get("things") or ()
    if things and not any(t.get("drawings") for t in things):
        return next((str(t["why"]) for t in things if t.get("why")), "no drawing came about")
    return None


def was_cancelled(tree):
    return any(t.get("stopped") for t in (tree.get("waiting") or {}).get("things") or ())


def smeared(tree):
    """Things that have left with nothing painted behind them."""
    return list(dict.fromkeys(n for f in tree.get("rounds") or () if any(o.get("check") == "smear" for o in f.get("open") or ()) for n in f["lifted"]))


def state(tree, todo, *, drew=True, added=(), again=None):
    """One sentence that stands first: finished, or what it waits for, and which places behind are still empty. `drew`: an edit model ran;
    `added`: things named in the middle whose outlines come first; `again`: a round done anew that waits for what was said of it before."""
    rounds, facts = todo.get("rounds") or [], tree.get("rounds") or ()
    done = dict.fromkeys(n for f in facts for n in f["lifted"])
    waiting, number = tree.get("waiting") or {}, tree.get("next_round")
    here = list(dict.fromkeys(n for t in waiting.get("things") or () for n in t["things"]))
    called = lambda t: t["id"] + (f" ({listed(t['things'])})" if len(t["things"]) > 1 else "")  # noqa: E731
    ids = [called(t) for t in waiting.get("things") or () if t.get("drawings")]
    none = [called(t) for t in waiting.get("things") or () if not t.get("drawings")]
    behind = [n for of in rounds for n in of if n not in done and n not in here]
    still = f" Nothing is painted yet behind {listed([*here, *behind])}." if here or behind else ""
    missing = [w["name"] for w in unfound(tree)]
    lacks = f" Not found: {listed(missing)}." if missing else ""
    if not rounds:
        return "nothing to lift: no thing was found, only the picture itself is there." + lacks
    if why := cancelled(tree):
        return f"not drawn: round {number} of {len(rounds)} has no drawing ({why.rstrip('.')}). {f'{listed([*done])} came off in the rounds before, the rest are outlines only.' if done else 'These are outlines only.'}{still}{lacks}"
    if again:
        return f"round {again} of {len(rounds)} is done anew and waits for what you said of it before.{still}{lacks}"
    if added:
        return f"round {number or len(rounds)} of {len(rounds)} waits for your look at the outlines of {listed(added)}.{still}{lacks}"
    if ids:
        return f"round {number} of {len(rounds)} waits for your picks: {listed(ids)}." + (f" No drawing came about for {listed(none)}." if none else "") + f"{still}{lacks}"
    empty = smeared(tree)
    if not drew and (done or behind):
        return f"outlines only: no edit model ran, so nothing is painted behind {listed([*done, *behind])}.{lacks}"
    if number:
        return f"round {number} of {len(rounds)} is next and waits for your look at round {number - 1}.{still}{lacks}"
    if empty:
        return f"finished with gaps: behind {listed(empty)} there is only a hint of the colours beside it.{lacks}"
    return f"finished: {len(facts)} {'round' if len(facts) == 1 else 'rounds'}, {len(done)} {'thing' if len(done) == 1 else 'things'} lifted.{lacks}"


def of_run(record):
    """That sentence for a run, for the first line of its status: from the last step that has one, or the round it is at."""
    return of_folder(record.folder, [s["id"] for s in record.steps if s["kind"] == "layerise"])


def pending(folder):
    """A completed checkpoint can still need a choice before the split is done."""
    try:
        with (Path(folder) / "report.json").open(encoding="utf-8") as stream:
            report = json.load(stream)
    except (OSError, ValueError):
        return None
    review = report.get("review_round")
    if isinstance(review, dict) and (review.get("next_round") is not None or " waits " in report.get("state", "")):
        questions = [item for item in report.get("questions") or ()
                     if isinstance(item, dict) and item.get("field") == "changes" and item.get("ask")]
        return {**review, **({"order_questions": questions} if questions else {})}
    return None


def of_folder(folder, names):
    out = None
    for name in names:
        try:
            with open(Path(folder) / name / "report.json", encoding="utf-8") as file:
                head = file.read(4000)
        except OSError:
            try:
                lines = (Path(folder) / name / "steps/rounds.txt").read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            out = f"at work: {lines[-1]}" if lines else out
            continue
        begin = head.find('"state": "')                 # it stands first, so the whole report need not be read
        if 0 <= begin < 20:
            out = json.JSONDecoder().raw_decode(head[begin + 9:])[0]
    return out


# --- whose is it ---

def places(mask):
    """The places of a mask that get a number, largest first, as [bool (H, W)]. What lies near each other is one place."""
    import numpy as np
    from scipy import ndimage
    import layer_leftovers
    import layer_paint

    if not layer_leftovers.pieces(mask).any():
        return []
    ids, count = ndimage.label(layer_paint.grown(mask, .01), np.ones((3, 3)))
    size = np.bincount(ids[mask], minlength=count + 1)
    order = [n for n in np.argsort(-size[1:], kind="stable") + 1 if size[n]]
    out = [mask & (ids == n) for n in order[:OWNERS - 1]]
    if rest := order[OWNERS - 1:]:
        out.append(mask & np.isin(ids, rest))
    return out


def kept_mask(mask):
    """{"at", "mask"} of a place, small enough for a text file, with an `id` from its content."""
    import base64
    import hashlib
    import zlib
    import numpy as np
    import layer_own

    x0, y0, x1, y1 = (int(v) for v in layer_own.box(mask))
    data = np.packbits(mask[y0:y1, x0:x1]).tobytes()
    return {"id": hashlib.blake2b(repr((x0, y0, x1, y1)).encode() + data, digest_size=4).hexdigest(), "at": [x0, y0, x1, y1], "mask": base64.b64encode(zlib.compress(data, 9)).decode()}


def whole_mask(row, shape):
    import numpy as np
    import layer_matte

    (x0, y0, x1, y1), local = layer_matte.gap_local_mask(row, shape)
    out = np.zeros(shape, bool)
    out[y0:y1, x0:x1] = local
    return out


def beside(mask, rows):
    """Names of what stands at a place, the nearest first, and the surface that lies there."""
    import cv2
    import numpy as np

    far, near, ground = cv2.distanceTransform(1 - mask.astype(np.uint8), cv2.DIST_L2, 5), [], (0, None)
    reach = .05 * max(mask.shape)
    for r in rows:
        of = np.asarray(r["mask"]) > .5
        if not of.any():
            continue
        if r.get("role") == "scene":
            ground = max(ground, (int((of & mask).sum()), r["name"]), key=lambda g: g[0])
        elif (d := float(far[of].min())) <= reach:
            near.append((d, r["name"]))
    return [n for _, n in sorted(near)], ground[1]


def surface(mask, rows):
    """The surface that a shade given to the `ground` lies on."""
    import numpy as np
    import layer_paint

    for at in (mask, layer_paint.grown(mask, .03)):
        if name := beside(at, rows)[1]:
            return name
        size, name = max(((int(((np.asarray(r["mask"]) > .5) & at).sum()), r["name"]) for r in rows), default=(0, None))
        if size:                                        # a table top is a thing, and ground for what stands on it
            return name
    raise ValueError("No ground was found at this place. Name the thing instead")


def shade_marks(things, asked, casts, rows, roots):
    """{"S1": {"id", "at", "mask", "thing"}} for every place of shade asked about at a stop. `asked`: {thing: bool}, `casts`: [bool], shade of
    which nobody knows the thing."""
    import numpy as np

    out = {}
    for thing, mask in [*((t["id"], asked[t["id"]]) for t in things if t["id"] in asked), *((None, m) for m in casts)]:
        for place in places(np.asarray(mask) > .5) if thing else [mask]:
            near = list(dict.fromkeys(roots.get(n, n) for n in beside(place, rows)[0]))
            own = [n for t in things if t["id"] == thing for n in t["things"]]
            out[f"S{len(out) + 1}"] = {**kept_mask(place), "thing": thing, "px": int(place.sum()), "near": [*own, *(n for n in near if n not in own)][:4]}
    return out


# --- the questions ---

def shade_questions(marks, sheet):
    return [{"mark": mark, "ask": f"Whose is {mark}" + (f" beside {row['thing']}, a shade or a piece that is gone in drawings" if row["thing"] else ", a shade") + f"? {listed([*row['near'], GROUND])}.",
             "sheet": sheet, "field": "whose", "answer": {"whose": {mark: row["near"][0] if row["near"] else GROUND}}, "without": "it stays in the ground",
             "weight": row["px"], "key": None} for mark, row in marks.items()]


def piece_questions(leftovers):
    out, pages = [], (leftovers or {}).get("sheets") or [None]
    for p in (leftovers or {}).get("pieces") or ():
        if "piece" in p:
            sheet = pages[min(len(out) // 8, len(pages) - 1)]           # `layer_leftovers.sheets` puts eight on a page
            out.append({"mark": str(p["piece"]), "ask": f"What is piece {p['piece']}? Nobody named this paint. Say to which thing it belongs, or that it is {GROUND}.", "sheet": sheet, "field": "whose",
                        "answer": {"whose": {str(p["piece"]): GROUND}}, "without": f"it stays in {p.get('layer', 'the ground')}", "weight": int(p.get("pixels") or 0), "key": f"piece {p.get('layer')} {p['box']}"})
    return out


def order_questions(tree, names, sheet, resume=None):
    """Who is in front, of what still stands: the answer that would change something is the one to copy. `resume`: the saved round it goes to, where
    the run waits at none."""
    out = []
    for q in tree.get("questions") or ():
        about = q.get("about") or ()
        if q.get("why") not in ("order", "frame") or not about or not set(about) <= set(names):
            continue
        x0, y0, x1, y1 = q.get("at") or (0, 0, 0, 0)
        if q["why"] == "order":
            front, back = about[:2]
            ask, answer = f"Which is in front, {front} or {back}? {front} was taken.", {"changes": [{"front": [back, front]}]}
        else:
            ask, answer = q["ask"].partition(": ")[2], {"changes": [{"join": list(about), "role": "scene"}]}
        out.append({"mark": f"#{q['number']}", "ask": ask, "sheet": sheet, "field": "changes", "answer": {**({"resume": resume} if resume else {}), **answer}, "without": f"it stays as it is: {q.get('took')} in front" if q["why"] == "order" else "they leave as things of their own",
                    "weight": (x1 - x0) * (y1 - y0), "key": f"{q['why']} {' '.join(sorted(about))}"})
    return out


def missing_questions(gone, picture, sheet, resume=None, *, rounds=True):
    """`gone`: as `unfound`. A named thing without an outline, with the ways that help. `resume`: the saved round the answer goes to, where the run waits at none;
    `rounds` False: it goes to the search itself."""
    to = {"resume": resume} if resume else {}
    out = []
    for n, w in enumerate(gone, 1):
        name = w["name"]
        box = ["left", "top", "right", "bottom"]
        text = {"steps": [{"id": "read", "kind": "textblock", "input": picture, "mode": "find", "device": "cpu"}]}
        added = {**to, "changes": [{"add": name, "say": w["word"], "mask": "@RUN:read/masks/FILE.png"}]}
        out.append({"mark": f"M{n}", "ask": f"{name} was not found: nothing in the picture answers to {w['word']!r}" + (f" ({w['why']})" if w.get("why", "nothing found") != "nothing found" else "") + ". Where is it?", "sheet": sheet, "field": "elements",
                    "answer": {**to, "elements": [{"name": name, "say": "another word for it", "at": box}]},
                    "ways": {"another word": {**to, "elements": [{"name": name, "say": "what it looks like, in one or two words"}]},
                             "a box": {**to, "elements": [{"name": name, "say": w["word"], "at": box}]},
                             "lettering": {"first": f"./art plan '{json.dumps(text)}' --save read", "then": added}},
                    "without": "it stays in what lies there and does not move" + ("" if rounds else ". Give the whole list of elements again with this entry changed"), "weight": 10 ** 9, "key": f"missing {name}"})
    return out


def ranked(questions, asked=(), pixels=0):
    """(the few that change most, the others, what has been asked by now). What was asked at an earlier stop (`asked`: keys) goes to the others, and
    paint too small to change a picture of `pixels`."""
    late = lambda q: q["key"] in asked or q["field"] == "whose" and q["weight"] < SMALL * pixels  # noqa: E731
    fresh = sorted((q for q in questions if not late(q)), key=lambda q: -q["weight"])
    out = [{k: v for k, v in q.items() if k not in ("weight", "key")} for q in [*fresh, *filter(late, questions)]]
    few = min(FEW, len(fresh))
    return out[:few], out[few:], list(dict.fromkeys([*asked, *(q["key"] for q in fresh[:few] if q["key"])]))


def in_words(few, rest):
    said = [f"{q['mark']} ({q['sheet']}): {q['ask']} Without an answer {q['without']}." if q.get("sheet") else f"{q['mark']}: {q['ask']} Without an answer {q['without']}." for q in few]
    return [*said, *([f"{len(rest)} smaller {'question stands' if len(rest) == 1 else 'questions stand'} under more_questions in report.json."] if rest else [])]


def owners(whose, marks, picks, number):
    """The step's `whose` as the fields the rounds know: (shade by thing, `give_to`). `marks`: as `shade_marks`, `picks`: the things that have one."""
    shade, moves = {}, []
    for mark, name in whose.items():
        if str(mark).isdecimal():
            moves.append({"piece": int(mark), "to": name})
            continue
        if mark not in marks:
            raise ValueError(f"whose: there is no {mark} on the sheet of this stop. " + (f"There are {', '.join(marks)}" if marks else "It asks about no shade"))
        thing = marks[mark]["thing"] or next(iter(picks), None)
        if thing not in picks:
            raise ValueError(f"whose: {mark} lies beside {thing}, so give a pick for {thing} in round {number} too" if thing else f"whose: {mark} needs a pick in round {number} beside it")
        shade.setdefault(thing, []).append({"mark": marks[mark]["id"], "of": name})
    return shade, moves


# --- the sheets ---

def _write(pen, x, y, text, size=18, fill="black"):
    pen.text((x, y), text, fill=fill, font_size=size)


def stop_sheet(before, things, marks, dest, file, title):
    """All that waits at a stop on one picture: each thing before and in every drawing, with the marks of the questions."""
    import numpy as np
    from PIL import Image, ImageDraw
    import layer_saves

    h, w = before.shape[:2]
    rows, shape = [], (h, w)
    for t in things:
        mine = {m: r for m, r in marks.items() if r["thing"] == t["id"]}
        at = [t["at"], *(r["at"] for r in mine.values())]
        x0, y0, x1, y1 = *(min(b[k] for b in at) for k in (0, 1)), *(max(b[k] for b in at) for k in (2, 3))
        pad = round(.15 * max(x1 - x0, y1 - y0)) + 16
        box = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
        rows.append((t, mine, box, min(2.0, CELL / (box[2] - box[0]), CELL / (box[3] - box[1]))))
    loose = {m: r for m, r in marks.items() if r["thing"] is None}
    if loose:
        rows.append(({"id": "whose shade?", "drawings": [], "sheet": None}, loose, (0, 0, w, h), min(1.0, 3 * CELL / w)))
    placed, y, wide = [], 34, 0
    for t, mine, box, zoom in rows:
        cw, ch = round((box[2] - box[0]) * zoom), round((box[3] - box[1]) * zoom)
        cells = [None, *t["drawings"]]
        cols = max(1, min(len(cells), (3 * CELL + 16) // (cw + 8)))
        placed.append((t, mine, box, zoom, cw, ch, cells, cols, y))
        wide = max(wide, cols * (cw + 8))
        y += 26 + -(-len(cells) // cols) * (ch + 26) + 12
    sheet = Image.new("RGB", (max(wide, 900), y), "white")
    pen = ImageDraw.Draw(sheet)
    _write(pen, 6, 6, title)
    for t, mine, box, zoom, cw, ch, cells, cols, top in placed:
        pen.rectangle((0, top, sheet.width, top + 24), fill="#e4e2da")
        _write(pen, 6, top + 2, t["id"] + (f": {listed(t['things'])}" if len(t.get("things") or ()) > 1 else "") + (f"   (sheet {t['sheet']})" if t.get("sheet") else "") + ("" if t["drawings"] or not t.get("sheet") else "   no drawing came about"))
        for k, cell in enumerate(cells):
            x, yy = k % cols * (cw + 8), top + 26 + k // cols * (ch + 26)
            if cell is None:
                image, name = Image.fromarray(before[..., :3]), "before"
            else:
                image, name = Image.open(dest / cell["file"]).convert("RGB"), cell["drawing"] + (" *" if cell["drawing"] == t.get("suggested") else "") + ("  !" if cell.get("marks") else "")
            sheet.paste(image.crop(box).resize((cw, ch), Image.Resampling.LANCZOS), (x, yy + 22))
            _write(pen, x + 4, yy + 2, name, 16)
            if cell is None:
                mark_shade(sheet, mine, shape, box, zoom, (x, yy + 22), (cw, ch))
    layer_saves.save_image(sheet, dest / file)
    return file


def mark_shade(sheet, marks, shape, box, zoom, at, size):
    """Blue outlines with their number on a crop that lies `at` on the sheet."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    pen = ImageDraw.Draw(sheet)
    for mark, row in marks.items():
        mask = whole_mask(row, shape)
        shown = Image.fromarray(mask.astype(np.uint8) * 255).crop(box).resize(size)
        line = np.asarray(shown.filter(ImageFilter.MaxFilter(3))) > np.asarray(shown.filter(ImageFilter.MinFilter(3)))
        sheet.paste("blue", at, Image.fromarray(line.astype(np.uint8) * 255))
        x0, y0, x1, y1 = row["at"]                      # above the place, or below it at the upper edge, so that what is asked about stays to be seen
        x, y = at[0] + round((x0 - box[0]) * zoom), at[1] + round((y0 - box[1]) * zoom) - 24
        y = y if y >= at[1] else at[1] + round((y1 - box[1]) * zoom) + 4
        x, y = min(max(x, at[0] + 2), at[0] + size[0] - 30), min(max(y, at[1] + 2), at[1] + size[1] - 22)
        pen.rectangle((x - 2, y - 1, x + 28, y + 19), fill="blue")
        _write(pen, x + 2, y, mark, 16, "white")


def missing_sheet(picture, rows, gone, file):
    """The picture with what was found and a ruler in source pixels, so that a box for what was not found can be read off."""
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy import ndimage
    import layer_saves

    h, w = picture.shape[:2]
    zoom, edge = min(2.0, max(1.0, 1100 / max(h, w))), 44
    ground = Image.fromarray(np.asarray(picture)[..., :3]).resize((round(w * zoom), round(h * zoom)), Image.Resampling.LANCZOS)
    sheet = Image.new("RGB", (ground.width + edge, ground.height + edge + 24 * len(gone)), "white")
    top = 24 * len(gone) + edge
    pen = ImageDraw.Draw(sheet)
    for n, one in enumerate(gone, 1):
        _write(pen, 6, 3 + 24 * (n - 1), f"M{n}: {one['name']} was not found ({one['word']})", 17, "#b00000")
    sheet.paste(ground, (edge, top))
    colours = ("yellow", "cyan", "magenta", "lime", "orange", "red", "deepskyblue")
    for k, r in enumerate(r for r in rows if r.get("role") != "scene"):
        mask = np.asarray(r["mask"]) > .5
        if not mask.any():
            continue
        line = Image.fromarray(((mask ^ ndimage.binary_erosion(mask, iterations=max(1, round(1.5 / zoom)))) * 255).astype(np.uint8)).resize(ground.size)
        sheet.paste(colours[k % len(colours)], (edge, top), line)
        ys, xs = np.nonzero(mask)
        x, y = edge + round(xs.mean() * zoom), top + round(ys.mean() * zoom)
        box = pen.textbbox((x, y), r["name"], font_size=15)
        pen.rectangle(box, fill="black")
        _write(pen, x, y, r["name"], 15, colours[k % len(colours)])
    step = next(s for s in (50, 100, 200, 250, 500, 1000) if max(h, w) / s <= 16)
    for v in range(0, w, step):
        pen.line((edge + v * zoom, top - 8, edge + v * zoom, top), fill="black", width=2)
        _write(pen, edge + v * zoom + 2, top - 24, str(v), 14)
    for v in range(0, h, step):
        pen.line((edge - 8, top + v * zoom, edge, top + v * zoom), fill="black", width=2)
        _write(pen, 2, top + v * zoom, str(v), 14)
    layer_saves.save_image(sheet, file)


def with_owners(step, file, had):
    """The step with its `whose` turned into the owners of shade in `picks` and into `give_to`, by the marks saved with the round `file`."""
    import numpy as np
    import layer_answers
    import layer_saves

    got = layer_saves.some_of(file, "tree", "left")
    tree, rows, number = got["tree"], got["left"], int(Path(file).stem) + 1
    mine = {p["thing"]: p for p in layer_answers.merged(step, had)["picks"] if p["round"] == number and not layer_answers.about(p)[2] and p["take"] != layer_answers.ASK}
    shade, moves = owners(step["whose"], tree.get("marks") or {}, mine, number)
    boxes = {p["piece"]: p["box"] for p in (tree.get("leftovers") or {}).get("pieces") or () if "piece" in p}
    names = {r["name"] for r in rows}
    if strange := [n for n in step["whose"].values() if n not in names | {GROUND}]:
        raise ValueError(f"whose: {strange[0]!r} does not stand in the picture of round {number}. There stand {', '.join(sorted(names))}, and {GROUND} is whatever surface lies there")
    for move in moves:
        if move["to"] == GROUND and GROUND not in names:
            if move["piece"] not in boxes:
                raise ValueError(f"whose: there is no piece {move['piece']} at this stop" + (f". There are {', '.join(map(str, boxes))}" if boxes else ""))
            x0, y0, x1, y1 = boxes[move["piece"]]
            at = np.zeros(np.shape(rows[0]["mask"]), bool)
            at[y0:y1, x0:x1] = True
            move["to"] = surface(at, rows)
    out = {k: v for k, v in step.items() if k != "whose"}
    if shade:
        given = {t: {**mine[t], "shade": layer_answers._shade(mine[t].get("shade"), of)} for t, of in shade.items()}
        out["picks"] = [*(p for p in step.get("picks") or () if not (p["round"] == number and p["thing"] in given and not layer_answers.about(p)[2])), *given.values()]
    if moves:
        old = step.get("give_to") or []
        out["give_to"] = [*([old] if isinstance(old, dict) else old), *moves]
    return out
