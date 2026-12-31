"""Places on the figure that no thing of the list explains: found by measure, shown to the vision model with numbers."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import scipy.ndimage as nd

from .plan import LETTERS

LEAST = .002        # of the figure: a smaller place is no thing
MOST = 12           # places in one question
TILE = 440
PALE = 3            # colour of a face: a drawing without colour has none, the palest painted face had 5
SKIN = 25           # colour distance between hand and face: bare hands stay under 12, gloves and gauntlets lie above 37


def near(m, r):
    return cv2.dilate(m.astype("uint8"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0


def places(figure, explained, most=MOST):
    """[(view, mask)], largest first; figure and explained are {view: mask}. Rims and thin gaps between two marks are no places."""
    out = []
    for a, m in figure.items():
        if not m.any():
            continue
        r = max(1, round(.004 * np.ptp(np.flatnonzero(m.any(1)))))
        inside = nd.binary_erosion(m, iterations=r)
        rest = nd.binary_opening(inside & ~near(explained[a], r), iterations=r)
        parts, n = nd.label(rest)
        sizes = np.bincount(parts.ravel())
        out += [(a, near(parts == i, r) & m & ~explained[a], int(sizes[i])) for i in range(1, n + 1) if sizes[i] >= LEAST * m.sum()]
    return [(a, m) for a, m, _ in sorted(out, key=lambda x: -x[2])[:most]]


def hands(found):
    """both hands in front and one from the side as further places, to be looked at large: a palm says little"""
    out = []
    for a, most in (("000", 2), ("090", 1)):
        parts, n = nd.label(found[a]["hand"]) if a in found else (None, 0)
        sizes = np.bincount(parts.ravel())[1:] if n else np.zeros(0)
        out += [(a, parts == i + 1) for i in np.argsort(-sizes)[:most] if sizes[i] > 60]
    return out


def covered(pictures, found, least=60):
    """are the hands of quite another colour than the face? found is {view: {"hand", "face"}}"""
    far = []
    for a, m in found.items():
        if min(m["hand"].sum(), m["face"].sum()) >= least:
            with Image.open(pictures[a]) as im:
                lab = cv2.cvtColor((np.asarray(im.convert("RGB")) / 255).astype("float32"), cv2.COLOR_RGB2LAB)
            far.append(np.linalg.norm(np.median(lab[m["hand"]], 0) - np.median(lab[m["face"]], 0)))
    return bool(far) and float(np.median(far)) > SKIN


def marked(pictures, hit, path):
    """one picture with the mark of every thing in the view that shows most of it: the thing as drawn, all around it dimmed"""
    tiles = []
    for i, got in enumerate(hit.values(), 1):
        a = max(got, key=lambda a: got[a].sum())
        with Image.open(pictures[a]) as im:
            pic = np.asarray(im.convert("RGB")).astype(float)
        m = got[a]
        r = max(1, len(m) // 400)
        pic[~m] = pic[~m] * .35 + 40
        pic[near(m, 2 * r) & ~m] = 255, 0, 0
        ys, xs = np.nonzero(m)
        side = int(max(np.ptp(ys) * 1.25, np.ptp(xs) * 1.25, len(m) * .5))
        tiles.append(numbered(crop(pic.astype("uint8"), ys, xs, side), i))
    return board(tiles, path)


def crop(z, ys, xs, side):
    y, x = (ys.min() + ys.max() - side) // 2, (xs.min() + xs.max() - side) // 2
    pad = side + max(0, -y, -x)
    return np.pad(z, ((pad, pad), (pad, pad), (0, 0))[:z.ndim], mode="edge")[y + pad:y + pad + side, x + pad:x + pad + side]


def numbered(tile, i):
    im = Image.fromarray(tile).resize((TILE, TILE), Image.LANCZOS)
    ImageDraw.Draw(im).text((8, 2), str(i), fill=(255, 0, 0), font=ImageFont.load_default(44), stroke_width=3, stroke_fill="white")
    return im


def board(tiles, path):
    wide = min(4, len(tiles))
    out = Image.new("RGB", (wide * (TILE + 8), -(-len(tiles) // wide) * (TILE + 8)), "white")
    for i, im in enumerate(tiles):
        out.paste(im, (i % wide * (TILE + 8), i // wide * (TILE + 8)))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path)
    return path


def shown(pictures, found, path):
    """one picture with every place cut out large, outlined in red, with a letter"""
    tiles = []
    for i, (a, m) in enumerate(found):
        with Image.open(pictures[a]) as im:
            pic = np.array(im.convert("RGB"))
        ys, xs = np.nonzero(m)
        side = int(max(np.ptp(ys) * 1.5, np.ptp(xs) * 1.5, len(m) * .2))
        tile = np.array(Image.fromarray(crop(pic, ys, xs, side)).resize((TILE, TILE), Image.LANCZOS))
        where = np.asarray(Image.fromarray(crop(m, ys, xs, side)).resize((TILE, TILE)))
        tile[near(where, 4) & ~near(where, 1)] = 255, 0, 0
        tiles.append(numbered(tile, LETTERS[i]))
    return board(tiles, path)


def outline(picture):
    """the figure as the sheet cut it out, or None. A search for a person has holes in one that is not built like a man."""
    path = picture.with_name(picture.name.replace("view_", "cut_"))
    if path == picture or not path.is_file():
        return None
    with Image.open(path) as im, Image.open(picture) as view:
        if "A" not in im.getbands() or im.size != view.size:
            return None
        return np.asarray(im.getchannel("A")) > 127


def mirrored(mark, figure, other):
    """a mark of one view as it lies in the opposite one: both figures laid on each other by their middle, their feet and their height"""
    (ya, xa), (yb, xb) = np.nonzero(figure), np.nonzero(other)
    size, (one, two) = np.ptp(yb) / max(1, np.ptp(ya)), [(np.percentile(x, 1) + np.percentile(x, 99)) / 2 for x in (xa, xb)]
    y, x = np.mgrid[:other.shape[0], :other.shape[1]]
    v, u = np.rint((y - yb.min()) / size + ya.min()).astype(int), np.rint(one - (x - two) / size).astype(int)
    ok, out = (v >= 0) & (v < figure.shape[0]) & (u >= 0) & (u < figure.shape[1]), np.zeros(other.shape, bool)
    out[ok] = mark[v[ok], u[ok]]
    return out


def other_side(marks, figures, views):
    """(marks, [(id, view)]): what sticks out of the figure in one side view sticks out in the other as well, though in another light no word may find it there.
    Only for a thing without any mark there, only pixels that no other mark explains, and none in the colour of the face"""
    out, told = {n: dict(of) for n, of in marks.items()}, []
    if not all(a in figures and figures[a].any() for a in ("000", "090", "270")):
        return out, told
    tall = np.ptp(np.flatnonzero(figures["000"].any(1)))
    free = {a: figures[a] & ~np.any([of[a] for of in marks.values() if a in of] or [figures[a] & False], 0) for a in ("000", "090", "270")}
    lab = {}
    for a in free:
        with Image.open(views[a]) as im:
            lab[a] = cv2.cvtColor((np.asarray(im.convert("RGB")) / 255).astype("float32"), cv2.COLOR_RGB2LAB)
    face = free["000"].copy()
    face[int(np.flatnonzero(figures["000"].any(1))[0] + .16 * tall):] = False
    if face.sum() < 60:                                              # a closed helmet: nothing tells skin from cloth
        return out, told
    skin = np.median(lab["000"][face], 0)
    for n, of in marks.items():
        for a, b in (("090", "270"), ("270", "090")):
            if a not in of or not of[a].any() or b in of and of[b].any():
                continue
            want = mirrored(of[a], figures[a], figures[b])
            got = nd.binary_opening(free[b] & near(want, max(1, round(.008 * tall))) & (np.linalg.norm((lab[b] - skin) * (.5, 1, 1), axis=2) > 22) & nd.binary_erosion(figures[b]))
            if got.sum() >= max(60, .08 * want.sum()):
                out[n][b] = near(got, 1) & free[b]
                told.append((n, b))
    return out, told


def bare(pictures, found, least=60, worn=()):
    """{view: mask}: what words for bare neck, arms, legs and feet show in the colour of the face.
    In a drawing without colour white armour looks like a white face: there a limb is bare only when none of the words `worn`, those for pieces worn on limbs, fits it."""
    lab = {}
    for a, p in pictures.items():
        with Image.open(p) as im:
            lab[a] = cv2.cvtColor((np.asarray(im.convert("RGB")) / 255).astype("float32"), cv2.COLOR_RGB2LAB)
    skin = [np.median(lab[a][m["is.face"]], 0) for a, m in found.items() if m["is.face"].sum() >= least]
    if not skin:
        return {a: m["is.face"] & False for a, m in found.items()}
    skin = np.median(skin, 0)
    grey = np.hypot(*skin[1:]) < PALE
    out = {}
    for a, m in found.items():
        limb = np.any([v for k, v in m.items() if k.startswith("is.bare")] or [m["is.face"] & False], 0)
        out[a] = limb & False
        pieces = [m[k] for k in worn if k in m and m[k].any() and (m[k] & limb).sum() > m[k].sum() / 2] if grey else []
        parts, n = nd.label(limb)
        for i, at in enumerate(nd.find_objects(parts), 1):           # a whole limb is bare or it is not: a shadow on it says nothing
            one = parts[at] == i
            if any((p[at] & one).sum() > one.sum() / 2 for p in pieces):
                continue
            if one.sum() >= least and np.linalg.norm((np.median(lab[a][at][one], 0) - skin) * (.5, 1, 1)) < SKIN / 2:
                out[a][at] |= one
    return out


def body(got, found):
    """[(view, mask)] of the places that are the figure itself and nothing it wears"""
    said = {}
    for p in got["places"] if isinstance(got, dict) and isinstance(got.get("places"), list) else []:
        if isinstance(p, dict) and isinstance(p.get("n"), str) and len(p["n"]) == 1 and 0 <= (n := LETTERS.find(p["n"])) < len(found):
            said.setdefault(n, set()).add(p.get("is"))
    return [found[n] for n, what in said.items() if what == {"figure"}]


def meeting(marks, most=MOST):
    """[(id, id)] of the marks {id: {view: mask}} that share a border, the longest first"""
    out, names = [], list(marks)
    for i, n in enumerate(names):
        for o in names[i + 1:]:
            long = [0]
            for a in set(marks[n]) & set(marks[o]):
                m, q = marks[n][a], marks[o][a]
                high = max(1, len(m))
                long.append(int((near(m, max(1, high // 200)) & q).sum()) / max(1, high // 200) / high)
            if max(long) > .03:
                out.append((max(long), n, o))
    return [(n, o) for _, n, o in sorted(out, key=lambda x: -x[0])[:most]]


def lying(got, pairs):
    """{(upper, lower)} as the answer says"""
    out = set()
    for p in got["over"] if isinstance(got, dict) and isinstance(got.get("over"), list) else []:
        n = p.get("pair") if isinstance(p, dict) else None
        if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= len(pairs) and p.get("top") in pairs[n - 1]:
            out.add((p["top"], next(x for x in pairs[n - 1] if x != p["top"])))
    return out


def judged(got, hit, rows):
    """(rows, {id: the other things its mark shows}). The model did not know what a mark should be, it said what it sees: right is a mark that shows its thing and no other.
    A wrong one is searched by the spare words as well."""
    wrong, said = {}, got.get("marks") if isinstance(got, dict) else None
    spare = got.get("words") if isinstance(got, dict) and isinstance(got.get("words"), dict) else {}
    names, rows = list(hit), {x["id"]: dict(x) for x in rows}
    for p in said if isinstance(said, list) else []:
        n = p.get("n") if isinstance(p, dict) else None
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= len(names) or names[n - 1] not in rows or not isinstance(p.get("shows"), list):
            continue
        x = rows[names[n - 1]]
        sees = {str(y) for y in p["shows"]} - {y["id"] for y in rows.values() if y.get("hangs_on") == x["id"]}      # a pouch may lie in the mark of its belt
        if sees == {x["id"]}:
            x["right"] = True
        else:
            wrong[x["id"]] = [n for n in rows if n in sees and n != x["id"]]
            x["also"] = list(dict.fromkeys([*x.get("also", []), *worded(spare.get(x["id"]))]))[:4]
    return list(rows.values()), wrong


def spoken(got, hit):
    """the ids of the marks the answer says something usable about"""
    names, said = list(hit), got.get("marks") if isinstance(got, dict) else None
    return {names[p["n"] - 1] for p in said if isinstance(p, dict) and isinstance(p.get("n"), int) and not isinstance(p["n"], bool) and 1 <= p["n"] <= len(names)
            and isinstance(p.get("shows"), list)} if isinstance(said, list) else set()


def worded(words):
    return [w.strip() for w in words if isinstance(w, str) and 0 < len(w.split()) < 7] if isinstance(words, list) else []


def answered(got, found, rows, faults, placed, lost=()):
    """(rows with what the answer adds, {place that is settled: the one thing it shows, or None}, changed). A new thing without a usable entry leaves its place open."""
    got = got if isinstance(got, dict) else {}
    many = lambda k: got[k] if isinstance(got.get(k), list) else []
    rows, names, changed = [dict(x) for x in rows], {x["id"] for x in rows}, False
    fresh = []
    for x in many("layers"):
        if isinstance(x, dict) and x.get("id") not in names and not [f for f in faults([*rows, x]) if str(x.get("id")) in f]:
            fresh.append(x)
            names.add(x["id"])
    words = {k: list(v) for k, v in got["words"].items() if k in lost and isinstance(v, list)} if isinstance(got.get("words"), dict) else {}
    said = {}
    for p in many("places"):
        n = p.get("n") if isinstance(p, dict) else None
        if isinstance(n, str) and len(n) == 1 and 0 <= (n := LETTERS.find(n)) < len(found):
            what = p.get("is")
            if what == "new" and len(fresh) == 1:
                what = fresh[0]["id"]
            if what in names or what in ("figure", "held") or what == "new" and fresh:
                said.setdefault(n, []).append(what)
                if what in names:
                    words.setdefault(what, []).append(p.get("find"))
    done = {i: what[0] if len(what) == 1 and what[0] in names else None for i, what in said.items()}      # a place that is one thing marks that thing
    for x in [*rows, *fresh]:
        also = list(dict.fromkeys([*x.get("also", []), *worded(words.get(x["id"]))]))[:4]
        if also != x.get("also", []):
            x["also"], changed = also, True
    return placed(rows, fresh), done, changed or bool(fresh)
