"""A thing that runs on beneath another one and that the drafts broke off there, such as the lower of two crossed straps. The finder then
sees it in two pieces, one on either side of the place. An edit joins them, and counts only where the finder sees one thing afterwards.
Two pieces in one line can also be two things. Where they differ beside the gap, they stay apart and the place gets a number for the caller."""

LONG = 2.0           # least length of a piece against its width for its direction to say anything
AIM = 25             # most degrees by which a piece may point past the other one
WIDTH = 1.7          # most the pieces may differ in width
KEPT = .7            # least share of both pieces that the one thing has to cover
SEEDS = 2            # edits for one thing
HUE = .12            # most that the shares of red, green and blue may differ: sun against shade on one strap came to .07, webbing against leather to .22
LIGHT = 5            # most that one piece may be brighter: shade takes less
WEAVE = 2            # most that their fine pattern may differ in strength
BROAD = 1.35         # most that they may differ in width beside the gap

ASK = ("The {name} is torn where something lay over it, and a piece of it is missing. Mend it: the {name} runs on unbroken from one piece to the "
       "other, straight, with the same width, colour and material. Keep the rest of the picture identical.")
MENDED = ("{id}: every drawing without {over} broke {name} off beneath it, so an edit of its own joined the two pieces, which look alike. If they are two things, "
          "resume with \"picks\": [{{\"round\": {round}, \"thing\": \"{name}\", \"take\": \"apart\"}}]")
TORN = "{id}: every drawing without {over} broke {name} off beneath it, and no edit joined the pieces: `redo` with another seed, or a drawing of its own"
DOUBT = ("{id}: {name} ends at {over}, and in line with it another piece goes on that differs in {unlike}, so they were left apart. If both are one thing, "
         "resume with \"picks\": [{{\"round\": {round}, \"thing\": \"{name}\", \"take\": \"joined\"}}]")
APART, JOINED = "apart", "joined"                        # what a caller says of such a place in `picks`


def _line(mask):
    """(centre, unit direction of the long side, length, width) of a piece, in x and y."""
    import numpy as np

    at = np.stack(np.nonzero(mask)[::-1]).astype(float)
    mid = at.mean(axis=1, keepdims=True)
    size, way = np.linalg.eigh(np.cov(at - mid) + 1e-6 * np.eye(2))
    return mid[:, 0], way[:, 1], np.sqrt(12 * size[1]), np.sqrt(12 * size[0])


def one_thing(a, b):
    """Whether two pieces go on from one another: both long, about as wide, and each points at the other."""
    import numpy as np

    (p, u, long_a, wide_a), (q, v, long_b, wide_b) = _line(a), _line(b)
    if min(long_a / wide_a, long_b / wide_b) < LONG or max(wide_a / wide_b, wide_b / wide_a) > WIDTH:
        return False
    to = (q - p) / max(1e-6, np.linalg.norm(q - p))
    return min(abs(u @ to), abs(v @ to)) >= np.cos(np.radians(AIM))


def _ends(piece, gone, long=1.5):
    """The end of `piece` beside `gone`, `long` times its width, without the rim that took the cover's paint."""
    from scipy import ndimage

    off = ndimage.distance_transform_edt(~gone)
    nearest = off[piece].min()
    end = piece & (off > nearest + 2) & (off <= nearest + 2 + max(8, long * _line(piece)[3]))
    return end if end.any() else piece


def unlike(picture, a, b, gone):
    """In what two pieces differ beside the gap, in words. Light and shade on one thing are no difference."""
    import cv2
    import numpy as np
    from scipy import ndimage

    grey = cv2.cvtColor(picture, cv2.COLOR_RGB2Lab)[..., 0].astype(np.float32) / 2.55

    def of(piece):
        part = piece.astype(np.float32)
        fine = grey - cv2.GaussianBlur(grey * part, (0, 0), 2.5) / np.maximum(cv2.GaussianBlur(part, (0, 0), 2.5), 1e-3)      # of the piece alone, not of its outline
        end = _ends(piece, gone)
        core = ndimage.binary_erosion(end, iterations=2)
        core = core if core.sum() >= 20 else end
        paint = np.median((picture[core] / 255.) ** 2.2, axis=0) + .01
        return paint / paint.sum(), paint.sum(), max(.04, fine[core].std() / max(8., np.median(grey[core]))), 2 * ndimage.distance_transform_edt(piece)[end].max()
    (hue, light, weave, wide), (hue2, light2, weave2, wide2) = of(a), of(b)
    far = lambda x, y, most: max(x / y, y / x) > most  # noqa: E731
    return [w for w, differs in (("colour", np.abs(hue - hue2).max() > HUE or far(light, light2, LIGHT)), ("width", far(wide, wide2, BROAD)),
                                 ("weave", far(weave, weave2, WEAVE))) if differs]


def lit(picture, drawn, sides, gone, wide=None, whole=None):
    """`drawn` in the light of what the picture shows of the thing on its `sides` (bool masks): beside each it has that one's tone, and between them
    it goes evenly from one to the other. `wide`: how far into a side its tone is read, left out as far as the piece is wide. `whole`: the thing as
    drawn; then only its fine pattern counts, not the light and shade that the drawing put there."""
    import cv2
    import numpy as np

    of = lambda p: cv2.cvtColor(p.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)  # noqa: E731
    lab, seen = of(drawn), of(picture)
    total, off = np.zeros(gone.shape, np.float32), np.zeros(lab.shape, np.float32)
    if whole is not None:
        part, far = whole.astype(np.float32), max(2., .2 * min(_line(s)[3] for s in sides))
        lab = lab - cv2.GaussianBlur(lab * part[..., None], (0, 0), far) / np.maximum(cv2.GaussianBlur(part, (0, 0), far), 1e-3)[..., None]
    beside = None if wide is None else cv2.distanceTransform((~gone).astype(np.uint8), cv2.DIST_L2, 5)
    for side in sides:
        end = _ends(side, gone, 1.5 if whole is None else .5) if wide is None else side & (beside > 1) & (beside <= wide)
        if not end.any():
            continue
        near = 1 / np.maximum(cv2.distanceTransform((~side).astype(np.uint8), cv2.DIST_L2, 5), .5)
        total += near
        off += near[..., None] * (np.median(seen[end], axis=0) - (0 if whole is not None else np.median(lab[end], axis=0)))
    if not total.any():
        return drawn
    return np.clip(np.rint(cv2.cvtColor(lab + off / total[..., None], cv2.COLOR_Lab2RGB) * 255), 0, 255).astype(np.uint8)


def _between(two, by):
    """The band from one piece to the other, no wider than they are."""
    import cv2
    import numpy as np
    from layer_paint import grown

    band = np.zeros(two[0].shape, np.uint8)
    cv2.fillConvexPoly(band, cv2.convexHull(np.stack(np.nonzero(two[0] | two[1])[::-1], axis=1).astype(np.int32)), 1)
    return grown(band > 0, by)


def pieces(finds, seen, gone, near, picture=None):
    """The two pieces of the thing of which `seen` is known, or None; of several pairs one that looks alike in `picture`. `finds`: bool
    masks of its word in the picture without the cover; `gone`: where that lay; `near`: the same, a little wider."""
    import numpy as np
    from scipy import ndimage

    if any(np.count_nonzero(m & seen) >= .5 * np.count_nonzero(seen) and np.count_nonzero(m & ~near) and _across(m, near) for m in finds):
        return None                                     # it goes on already
    loose = []
    for m in (*finds, seen):
        ids, n = ndimage.label(m & ~gone, np.ones((3, 3)))
        loose += [ids == k for k in range(1, n + 1) if np.count_nonzero(ids == k) >= 40 and (near & (ids == k)).any()]
    own = [p for p in loose if np.count_nonzero(p & seen) >= .5 * np.count_nonzero(p)]
    far = [p for p in loose if not any((p & o).any() for o in own)]
    pairs = [(a, b) for i, a in enumerate(own) for b in (*own[i + 1:], *far) if not (a & b).any() and one_thing(a, b)]
    alike = lambda ab: picture is not None and not unlike(picture, *ab, gone)  # noqa: E731
    return max(pairs, key=lambda ab: (len(pairs) > 1 and alike(ab), np.count_nonzero(ab[0] | ab[1])), default=None)


def _across(mask, near):
    """Whether `mask` goes on through `near` to its other side: without that place it falls into pieces that lie on it."""
    import numpy as np
    from scipy import ndimage

    whole, n = ndimage.label(mask, np.ones((3, 3)))
    for k in range(1, n + 1):
        ids, m = ndimage.label((whole == k) & ~near, np.ones((3, 3)))
        if sum(np.count_nonzero(ids == j) >= 40 for j in range(1, m + 1)) > 1:
            return True
    return False


def mend(picture, gone, rows, draw, search, *, margin, pixel_art=False, told=None, others=()):
    """(`picture` with the things of `rows` whole that ran on beneath `gone`, [{"name", "mask", "drawn" (where), "number", "prompt"}], [(name, in
    what the pieces differ)] of those that stay torn). `rows`: {"name", "word", "mask"} of things that lie behind what left.
    `draw(prompt, picture, number)` gives a drawing or None, `search(picture, words)` the finds. `told`: {name: `APART` or `JOINED`}, what the
    caller said. `others`: (name, mask) of the things that have a name of their own: a piece of one of those is another thing until the caller says so."""
    import numpy as np
    from draft_join import align_thing, evened
    from layer_paint import grown, window
    from scipy import ndimage

    near, mended, torn, told = grown(gone, margin), [], [], told or {}
    rows = [r for r in rows if r.get("word") and (r["mask"] & near).any() and told.get(r["name"]) != APART]
    if not rows:
        return picture, mended, torn
    of = lambda finds, word: [f["mask"] > .5 for f in finds if f["word"] == word]  # noqa: E731
    first = search(picture, sorted({r["word"] for r in rows}))
    for r in rows:
        if not (two := pieces(of(first, r["word"]), r["mask"], gone, near, picture)):
            continue
        if told.get(r["name"]) != JOINED:
            named = ["name"] * any(n != r["name"] and np.count_nonzero(m & p) >= .5 * np.count_nonzero(p) for n, m in others for p in two)
            if differs := named + unlike(picture, *two, gone):
                torn.append((r["name"], differs))
                continue
        both, best = two[0] | two[1], None
        for number in range(SEEDS):
            drawn = draw(ASK.format(name=r["word"]), picture, number)
            for m in () if drawn is None else of(search(drawn, [r["word"]]), r["word"]):
                if min(np.count_nonzero(m & p) / np.count_nonzero(p) for p in two) < KEPT or not _across(m, near):
                    continue
                rim = grown(near, margin) & both
                off = np.abs(drawn[rim].astype(int) - picture[rim]).mean()
                if best is None or off < best[0]:
                    best = off, drawn, m, number
        if best is None:
            torn.append((r["name"], []))
            continue
        _, drawn, whole, number = best
        if not pixel_art:                               # the drawing may lie a little beside the pieces
            win = window(both | whole, .02)
            moved, (shape,), _ = align_thing(picture[win], drawn[win], mask=both[win], exclude=near[win], ground=False, extra=[whole[win].astype(np.uint8) * 255])
            drawn, whole = drawn.copy(), whole.copy()
            drawn[win], whole[win] = moved, np.asarray(shape) > 127
        place = grown(whole, margin / 4) & near & _between(two, margin / 8) & ~ndimage.binary_erosion(both, iterations=2)     # the pieces' own rim took the cover's
        drawn = drawn if pixel_art else lit(picture, drawn, two, gone, whole=whole)
        laid = np.where(place[..., None], drawn, picture)
        picture = laid if pixel_art else evened(laid, place, drawn, seen=both)
        mended.append({"name": r["name"], "mask": whole & place | both, "drawn": place, "number": number, "prompt": ASK.format(name=r["word"])})
    return picture, mended, torn


def behind(picture, gone, rows, rec, runner, search, *, over, seed, kept=None, pixel_art=False, told=None, others=(), number=1):
    """`mend` in a round: (picture, what was mended). `rec`, the record of `layer_paint.hidden`, hears of the drawings, the paint and what
    stays torn. `over`: what left, in words. `number`: the round. Each place has an id, T and the round and its count there."""
    import shutil
    import tempfile
    from pathlib import Path
    import numpy as np
    from PIL import Image
    import layer_fill_shared as fill
    from layer_paint import MARGIN
    import paths

    root = Path(paths.code_root) / "data/artpipe/tmp"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="torn-", dir=root))
    shape, asked = gone.shape, {}

    def draw(prompt, image, number):
        x0, y0, x1, y1 = fill._local_work_box(gone, shape) if max(shape) > fill.LOCAL_WORK_MAX_DIM else (0, 0, shape[1], shape[0])
        turn = len(asked)
        sid, file = f"mend_{seed}_whole_{turn + 1}", folder / f"{turn}.png"
        Image.fromarray(image[y0:y1, x0:x1]).save(file)
        way = {"way": "redraw", "engine": fill.DEFAULT_EDIT_MODEL, "seed": seed + 700 + number, "try": 1, "drawing": sid}
        rec["edits"] += 1
        try:
            reports, dirs = runner([fill._build_edit_step(sid, file, prompt, way["seed"], fill.DEFAULT_EDIT_MODEL, folder, width=x1 - x0, height=y1 - y0)], way["seed"])
            png, why = fill._plate_of(sid, reports, dirs)
        except (OSError, RuntimeError, ValueError) as exc:
            png, why = None, str(exc)[:200]
        out = None
        if png is not None:
            with Image.open(png) as im:
                out = image.copy()
                out[y0:y1, x0:x1] = np.asarray(im.convert("RGB").resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS))
        asked[prompt, number] = {**way, **({"error": why} if out is None else {"file": kept("mend", sid, out) if kept else sid})}
        return out

    y, x = np.nonzero(gone)
    at, count = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1], []

    def told_of(name, say, way=0, differs=()):
        count.append(name)
        place = f"T{number}.{len(count)}"
        rec["open"].append({"check": "torn", "id": place, "at": at, "tried": 0 if differs else SEEDS, **({"hint": True} if way else {}),
                            "say": say.format(id=place, over=over, name=name, round=number, unlike=" and ".join(differs))})
        rec["open_ways"].append(way)
    try:
        picture, mended, torn = mend(picture, gone, rows, draw, search, margin=MARGIN, pixel_art=pixel_art, told=told, others=others)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    for m in mended:
        way = {k: v for k, v in asked[m["prompt"], m["number"]].items() if k != "file"}
        rec["ways"].append(way)
        rec["made"][m["drawn"]] = len(rec["ways"])
        told_of(m["name"], MENDED, len(rec["ways"]))
    taken = {(m["prompt"], m["number"]) for m in mended}
    rec["tries"] += [{**row, "thing": f"what runs on beneath {over}", "taken": key in taken} for key, row in asked.items()]
    for name, differs in torn:
        told_of(name, DOUBT if differs else TORN, differs=differs)
    return picture, mended


def handed_on(rows, mended, hole):
    """The thing holds all of itself now: the new piece, and the far one that another row had taken for its own. Changes `rows`."""
    import numpy as np
    import layer_own

    for m in mended:
        for r in rows if any(r["name"] == m["name"] for r in rows) else ():
            mask = r["mask"] | m["mask"] if r["name"] == m["name"] else r["mask"] & ~m["mask"]
            if not np.array_equal(mask, r["mask"]):
                r.update(mask=mask, made=mask & hole, area=int(mask.sum()), box=layer_own.box(mask) if mask.any() else [0, 0, 0, 0])
