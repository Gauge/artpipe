"""Take everything off a drawn figure layer by layer, down to the bald base with a plain dummy body, from one command.

    python tools/artpipe/peel.py FIGURE.json [--until LAYER] [--sheet]

FIGURE.json names the dressed straight views and the layers, outermost first. Every stage is drawn in the front view,
then in the others with the new front as reference, set back into the picture it came from, and checked by numbers.
A stage that fails is drawn again with other seeds and stops with a message when the tries run out. Running the same
command again goes on where it stopped. Format and limits: docs/artpipe/PEEL.md
"""
import argparse
import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
import scipy.ndimage as nd
import scipy.sparse as sparse
import scipy.sparse.linalg as linalg
from PIL import Image

import callers
from mask_distance import near
import peel_base
import draft_join
import item_opened
import item_tone
import item_whole
import layer_matte
import layer_paint
import layer_rounds
import peel_match
import peel_views
import six_steps
import surface

ROOT = Path(__file__).resolve().parents[2]
SEEN = {"000": "from the front", "090": "exactly from their own left side, facing the left edge of the picture",
        "180": "exactly from behind", "270": "exactly from their own right side, facing the right edge of the picture"}
DUMMY = ("a smooth matt grey shop dummy: one plain {tone} grey plastic surface without any detail, "
         "no skin, no underwear, no seams and no joints")
SHADE = 138         # of 255: how light the dummy is. The figure file names another even grey under `dummy` when the clothes have this one
LIMITS = dict(likeness=.45, shift_px=30, moved=.10, left=.10, leftover=.04, strayed=.012, hole=.004, grown=.003, beyond=.012, coloured=.06, strange=.35, foreign=.15, shrunk=.008)


def lab(a):
    return cv2.cvtColor((np.clip(a, 0, 255) / 255).astype("float32"), cv2.COLOR_RGB2LAB)


def read(p):
    im = Image.open(p)
    if im.mode == "RGBA":
        im = Image.alpha_composite(Image.new("RGBA", im.size, (188, 188, 190, 255)), im)
    return np.array(im.convert("RGB")).astype("float32")


def _ownership(path):
    from owned_paths import recorded_files
    return recorded_files(path.parent, "peel-" + path.name, [path.name])


@contextlib.contextmanager
def _output(path):
    """Publish only to a new name or over an unchanged Peel artifact."""
    from owned_paths import spare
    path = Path(path)
    finish = _ownership(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = spare(path.with_name("." + path.name + ".part"))
    with part.open("xb") as stream:
        yield stream
    _ownership(path)
    part.replace(path)
    finish()


def _text(path, text):
    with _output(path) as stream:
        stream.write(text.encode("utf-8"))


def save(a, p):
    with _output(p) as stream:
        Image.fromarray(np.clip(a, 0, 255).round().astype("uint8")).save(stream, "PNG")


def _optional(path, pixels=None):
    """An absent result retires only the unchanged picture we generated."""
    if pixels is not None:
        save(pixels, path)
    elif path.exists():
        finish = _ownership(path)
        path.unlink()
        finish()


def blur(a, s):
    return cv2.GaussianBlur(a.astype("float32"), (0, 0), s)


def touching(extra, seed):
    """the pieces of extra that hang together with seed"""
    lb, _ = nd.label(extra | seed, np.ones((3, 3)))
    ids = np.unique(lb[seed])
    return np.isin(lb, ids[ids > 0]) & (extra | seed)


# ---------------------------------------------------------------- the figure file

def load(path):
    f = json.loads(Path(path).read_text())
    here = Path(path).resolve().parent
    fix = lambda p: str((here / p).resolve())
    f["views"] = {a: fix(p) for a, p in f["views"].items()}
    f["body"] = {a: fix(p) for a, p in (f.get("body") or {}).items()}
    for name in ("trunk", "arm"):                                    # peel_body.py writes them beside body_VIEW.png
        beside = {a: Path(p).with_name(f"{name}_{a}.png") for a, p in f["body"].items() if Path(p).name == f"body_{a}.png"}
        f[name] = {a: fix(p) for a, p in (f.get(name) or {a: p for a, p in beside.items() if p.is_file()}).items()}
    f["work"] = fix(f.get("work", f["figure"] + "_peel"))
    f.setdefault("keep", {"hair": "hair", "face": "face", "hand": "hand"})
    for x in f.setdefault("grown", []):                              # horns, a shell, a tail: they stay on like the face
        f["keep"] = {**f["keep"], **x["parts"]}
        x["only_area"] = bool(x.get("area"))
    f.setdefault("over", list(f["keep"]))
    for x in f["layers"]:                                            # these too stay in front until it is their turn
        f["over"] += [p for p in x.get("parts") or () if x.get("natural") and p not in f["over"]]
    if any(x.get("natural") for x in f["layers"]):                   # hide or shell: its bare forearms are its own, no sleeve
        for x in f["layers"]:
            x["own_arms"] = True
    seen = set()
    for n, x in enumerate(f["layers"]):
        for key in ("id", "say", "parts", "under"):
            if not x.get(key):
                raise SystemExit(f"layer {n + 1} needs '{key}'")
        if x["id"] in seen :
            raise SystemExit(f"layer name used twice: {x['id']}")
        seen.add(x["id"])
        if x.get("without"):                                         # it was put on: the pictures before that show what lies under it
            x["without"] = {a: fix(p) for a, p in x["without"].items()}
    if "000" not in f["views"]:
        raise SystemExit("views needs the front, '000'")
    return f


def stages(f):
    return f["layers"]


def scratch(f):
    from owned_paths import destination, unlinked
    work = Path(f["work"])
    unlinked(work)
    return destination(work, "2-layers/_work")


def words(f, n):
    """what the label step looks for before stage n: the figure, the kept parts and every layer still worn"""
    out = {"figure": "person", **f["keep"]}
    for x in f["layers"][n:]:
        out |= x["parts"]
    return out


def goes_too(x):
    """what leaves with a piece that lies on other clothes, as it stands on the sheet: what the caller knows of, a strap or a hand's glove, and its shadow.
    The model hears only of the first: told of a shadow it draws one. The join measures the shadow and takes it along"""
    return "" if x.get("bare") or x.get("kind") == "hair" else " and ".join([*x.get("goes_too", []), "its shadow on what lies beside and under it"])


def prompt(f, n, view, front=True, body=True, standing=False, beside=None):
    """short on purpose: whatever is named is drawn anew, and a "no muscles" draws muscles"""
    x = f["layers"][n]
    if standing:                                                     # the dummy is in the picture already, only its surroundings are drawn
        return (f"{beside or x.get('beside_' + view, x.get('beside', x['under']))} The plain grey shop dummy stays exactly as it is, one smooth closed grey surface, "
                "and meets the clothes in clean lines. Change nothing else.").strip()
    stand = (x.get("stand") or {}).get(view)                         # somebody said how the legs stand in this view: its drawing disagrees with another one about them
    p = "" if view == "000" or not (front or body and x.get("bare")) else f"The first picture shows {f['who']}, seen {SEEN[view]}. "
    p += f"Remove {x.get('short') or x['say']}{f', with it {also}' if (also := ' and '.join(x.get('goes_too', []))) else ''}. {x.get('under_' + view) or x['under']} "
    if stand:
        p += stand + " "
    if x.get("bare"):
        p += f"The body that comes out there is {DUMMY.format(tone='dark' if f.get('dummy', SHADE) < 110 else 'pale')}. "
    if view != "000" and front:
        p += "The second picture shows the same figure from the front after the change. "
        p += f"The first picture keeps its one figure, its pose and its view, {SEEN[view]}. "      # else it turns to the front, or a second figure is drawn
        if view == "180":                                            # and its buckle and buttons come along
            p += "Only the back of the head and the back of the clothes are seen. "
    if x.get("bare") and body and view in f["body"] and not stand:
        p += "The last picture shows the grey dummy that stands under the clothes, only for its shape. "
    return p + "Change nothing else."


def bare_words(x):
    """for a piece that lies on what is seen all round it. A material named here is painted, even that of the piece itself, and so is a tear or a stain.
    Without the word about ornaments the model makes a trim or a clasp of what was there"""
    return f"Remove {x.get('short') or x['say']} and every ornament here{f', with it {also}' if (also := ' and '.join(x.get('goes_too', []))) else ''}. The clothes right beside run on over this place, plain and whole, in the same colour and pattern. Change nothing else."


def place(old, x, over, more=None):
    """where the drawing may work: the layer with the hollows between its pieces, never the hair, the face or the hands before it"""
    off = np.any([old[p] > 127 for p in x["parts"] if p in old], 0)
    others = np.zeros_like(off)                                      # a belt also answers to "straps": it is a layer of its own
    for p, m in old.items():
        m = m > 127                                                  # wholly inside: swallowed by the word; partly: what lies beneath
        if p not in ("figure", *x["parts"], *over) and m.sum() > 60 and (m & off).sum() > .4 * m.sum() \
                and (m & off).sum() < .5 * off.sum():                # most of the layer itself: the outer one has it
            others |= m
    others = near(others, 5) if (off & ~others).sum() > .3 * off.sum() else np.zeros_like(off)
    off = off & ~others
    if more is not None:
        off = off | more
    hull = cv2.morphologyEx(np.pad(off, 80).astype("uint8"), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (141, 141)))[80:-80, 80:-80] > 0
    front = np.any([old[p] > 127 for p in over if p in old and p not in x["parts"] and p not in x.get("shows", [])]
                   or [np.zeros_like(off)], 0)
    if x.get("kind") == "hair":                                      # a little into the face, or the hairline stays as an edge
        front = nd.binary_erosion(front & ~near(off, 1), iterations=10)
    return near(hull, 34) & near((old["figure"] > 127) | off, 30) & ~front & ~others      # a bag that hangs beside the figure is no part of its outline


def plain_dummy(path, shade=SHADE):
    """(picture, mask) of the accepted body in this view: one matt grey, softly shaded, with a fine dark outline"""
    im = np.array(Image.open(path).convert("RGBA")).astype("float32")
    m = im[..., 3] > 127
    w = m.astype("float32")
    light = blur(im[..., :3].mean(-1) * w, 6) / np.maximum(blur(w, 6), .02)
    light = shade + np.clip((light - np.median(light[m])) * .8, -45, 28) * min(1, shade / SHADE)
    pic = np.dstack([light, light + 1, light + 3])
    rim = np.clip(1 - nd.distance_transform_edt(m) / 2.6, 0, 1)[..., None]
    return pic * (1 - .8 * rim) + np.float32([34, 36, 42]) * .8 * rim, m


def collar(m):
    """(narrowest row of the neck, row where it has become twice as wide) of the body from the front: there skin ends and dummy begins. None without a neck"""
    rows = np.flatnonzero(m.any(1))
    tall = len(rows)
    wide = nd.gaussian_filter1d(np.array([np.ptp(np.flatnonzero(m[y])) + 1 if m[y].any() else 0 for y in range(rows[0], rows[-1] + 1)], float), 2)
    head = int(np.argmax(wide[:int(.13 * tall)]))
    neck = head + int(np.argmin(wide[head:int(.24 * tall)]))
    far = np.flatnonzero(wide[neck:int(.3 * tall)] > 2 * wide[neck])
    return (int(rows[0]) + neck, int(rows[0]) + neck + int(far[0])) if wide[neck] < .95 * wide[head] and len(far) else None


def throat(m, line, left):
    """from the side the body's own chin hangs below the collar line, where the drawn jaw is: there its neck goes straight up instead"""
    rows = np.arange(line, min(len(m), line + int(.1 * np.ptp(np.flatnonzero(m.any(1))))))
    v = m if left else m[:, ::-1]
    front = np.array([np.argmax(v[y]) if v[y].any() else -1 for y in rows])
    back = int(np.argmax(front))
    v = v.copy()
    v[line:line + back + 1, :max(0, front[back])] = False
    return v if left else v[:, ::-1]


def only_neck(m, row):
    """from the front and from behind the body's own head and ears stand beside a drawn head: above its neck only the columns of the neck stay"""
    x = np.flatnonzero(m[row]) if 0 <= row < len(m) else []
    if not len(x):
        return m
    m = m.copy()
    m[:row, :x[0]] = m[:row, x[-1] + 1:] = False
    return m


def open_ground(pic):
    """the ground round the figure, as far as it can be reached from the rim of the picture"""
    p = lab(pic)
    rim = np.concatenate([p[0], p[:, 0], p[:, -1]])
    even_ = np.abs(blur(p, .8) - np.median(rim, 0)).max(-1) < 8      # a drawn patch has a ground a little lighter; the dummy is far darker
    lb, _ = nd.label(even_)
    return np.isin(lb, np.setdiff1d(np.unique(np.concatenate([lb[0], lb[:, 0], lb[:, -1]])), [0]))


def lit_skin(pic, part):
    """the colour of lit skin in a part of the picture, None when there is too little"""
    p = lab(pic)[part]
    p = p[np.hypot(p[:, 1], p[:, 2]) > 5] if len(p) else p
    return np.median(p[p[:, 0] > .75 * np.percentile(p[:, 0], 65)], 0) if len(p) > 150 else None


def only_hair(pic, off, skin):
    """hair without the ears and the nape that its word took along: pieces in the hue of the skin, when the hair has another one"""
    core = nd.binary_erosion(off, iterations=2)
    if skin is None or core.sum() < 200:
        return off
    p = blur(lab(pic), 1)[..., 1:]
    hair = np.median(p[core], 0)
    if np.hypot(*(hair - skin[1:])) < 12:
        return off
    like = off & (np.hypot(*np.moveaxis(p - skin[1:], -1, 0)) < np.hypot(*np.moveaxis(p - hair, -1, 0)))
    cut = near(nd.binary_opening(like, iterations=2), 2)
    rest = off & ~cut
    thin, _ = nd.label(rest & ~near(nd.binary_opening(rest, iterations=2), 3), np.ones((3, 3)))      # the outline of what was cut away, a line of its own
    return rest & ~np.isin(thin, np.setdiff1d(np.unique(thin[near(cut, 2)]), [0]))


def neck_skin(pic, dummy, line, skin, not_here):
    """(picture, where): above the collar line the grey neck of the dummy gets the colour of the skin and keeps its light"""
    want, m = dummy
    p, w = lab(pic), lab(want)
    rows = np.arange(len(m))[:, None]
    not_here = not_here | open_ground(pic) & (rows < line[1])        # the body's own face may stand in front of the drawn one
    grey = m & ~not_here & (rows < line[1]) & (np.hypot(blur(p[..., 1], .8), blur(p[..., 2], .8)) < 6) \
        & ((np.abs(blur(p[..., 0], 1) - blur(w[..., 0], 1)) < 14) | (rows > line[0]))
    lb, _ = nd.label(near(grey, 1) & m & ~not_here & (rows < line[1]))
    grey = np.isin(lb, np.setdiff1d(np.unique(lb[line[1] - 3:line[1]]), [0]))      # only what hangs together with the trunk
    if skin is None or grey.sum() < 20:
        return pic, grey & False
    grey |= near(grey, 4) & m & ~not_here & (rows < line[1]) & (np.hypot(p[..., 1], p[..., 2]) < max(9, .6 * np.hypot(*skin[1:])))      # the seam between the dummy and the drawn skin
    light = np.clip(.93 * skin[0] + .8 * (w[..., 0] - np.median(w[..., 0][m])), 0, 100)
    new = cv2.cvtColor(np.dstack([light, 0 * light + skin[1], 0 * light + skin[2]]).astype("float32"), cv2.COLOR_LAB2RGB) * 255
    beside = near(grey, 7) & ~near(grey, 1) & (np.hypot(p[..., 1], p[..., 2]) > 7) & (p[..., 0] > .4 * skin[0]) & (rows < line[1])
    if beside.sum() > 40:                                            # and runs into the drawn skin next to it
        far, (iy, ix) = nd.distance_transform_edt(~beside, return_indices=True)
        tone = blur(p * beside[..., None], 3) / (blur(beside, 3)[..., None] + 1e-3)
        t = np.exp(-far / (.4 * (line[1] - line[0])))[..., None]
        soft = np.dstack([light, 0 * light + skin[1], 0 * light + skin[2]]) * (1 - t) + blur(tone[iy, ix], 2) * t
        new = cv2.cvtColor(soft.astype("float32"), cv2.COLOR_LAB2RGB) * 255
    t = (np.clip(blur(grey, 1), 0, 1) * (rows < line[1]) * m)[..., None]
    return pic * (1 - t) + new * t, grey


def neck_edge(pic, grey, m, line, ground=None):
    """(picture, where): no seam above a neck that has just become skin, and with a ground no grey beside it where the drawing made it wider than the body"""
    p, rows = lab(pic), np.arange(len(m))[:, None]
    chroma = np.hypot(p[..., 1], p[..., 2])
    wide = grey & False
    if ground is not None:
        lb, k = nd.label(near(grey, 16) & ~near(m, 1) & (rows < line) & (chroma < 9) & (np.abs(p - lab(ground)).max(-1) > 5), np.ones((3, 3)))
        tone = nd.median(p[..., 0], lb, range(1, k + 1)) if k else []  # the dark rim of an ear or a chin is none of it
        wide = near(np.isin(lb, [i for i, v in enumerate(tone, 1) if v > 45 and (lb == i).sum() > 30]), 1) & ~near(m, 1) & (rows < line)
        pic = np.where(wide[..., None], ground, pic)
    skin = (rows < line) & (chroma > 9) & near(grey, 24) | grey
    seam = near(grey, 3) & near((chroma > 9) & ~near(grey, 3) & (rows < line), 5) & m & (rows < line)      # where the two kinds of skin meet
    good = (skin & ~seam).astype("float32")
    if seam.any() and good.any():
        calm = blur(pic * good[..., None], 3) / (blur(good, 3)[..., None] + 1e-3)
        t = np.clip(blur(seam, 1.2), 0, 1)[..., None] * (skin | seam)[..., None]
        pic = pic * (1 - t) + calm * t
    return pic, grey | wide | seam


def lit_on(bare, stands, pic, m, row):
    """the trunk below this row goes on in the light of the picture above it, which another renderer may have made"""
    both = (stands & m)[row - 6:row + 1]
    x = np.flatnonzero(both.any(0))
    if len(x) < 20:
        return bare
    d = ((pic - bare)[row - 6:row + 1].mean(-1) * both).sum(0)[x] / both.sum(0)[x]
    d = nd.gaussian_filter1d(np.interp(np.arange(m.shape[1]), x, d), 4)
    fade = np.clip(1 - (np.arange(len(m)) - row) / (.12 * np.ptp(np.flatnonzero(m.any(1)))), 0, 1)
    return (bare + (d * (fade * fade * (3 - 2 * fade))[:, None])[..., None]).clip(0, 255)


def elbows(bare, stands, pic, m, row):
    """an elbow that stands out before or behind the trunk runs back into it below this row, not in a step"""
    long = int(.13 * np.ptp(np.flatnonzero(m.any(1))))
    bare, stands = bare.copy(), stands.copy()
    here, there = np.flatnonzero(m[row]), np.flatnonzero(stands[row])
    if not len(here) or not len(there):
        return bare, stands
    for out, k in ((-1, 0), (1, -1)):
        wide = out * (here[k] - there[k])
        if wide < 2:
            continue
        for y in range(row, min(len(m), row + long)):
            own = np.flatnonzero(stands[y])
            if not len(own):
                break
            t = (y - row) / long
            end = own[k] + out * wide * (1 - t * t * (3 - 2 * t))
            a, b = sorted((own[k], int(round(end))))
            x = np.arange(max(0, a - 6), min(m.shape[1], b + 7))
            x = x[(x - end) * out <= 0]
            x = x[(x - (own[k] - 6 * out)) * out >= 0]
            if len(x) < 2:
                continue
            part = np.clip((x - own[k] + 6 * out) * out / (abs(end - own[k]) + 6), 0, 1)      # over the seam into the shade of the elbow's own edge
            src = np.clip(here[k] - out * np.round((1 - part) * (wide + 6)), 0, m.shape[1] - 1).astype(int)
            mix = np.clip((x - own[k] + 6 * out) * out / 6, 0, 1)[:, None]
            bare[y, x] = bare[y, x] * (1 - mix) + pic[row, src] * mix
            stands[y, x] = True
    return bare, stands


def sleeved(bare, stands, pic, m, off, elbow):
    """the body without arms, with the forearms of the whole body where the layer covered them: a robe hides arms and legs at once"""
    lb, k = nd.label(nd.binary_opening(m & ~near(stands, 2) & (np.arange(len(m)) > elbow)[:, None], iterations=2))
    arms = [i for i in range(1, k + 1) if (lb == i).sum() > 400 and off[lb == i].mean() > .3]
    if not arms:
        return bare, stands
    here = near(np.isin(lb, arms), 3) & m & ~stands
    return np.where(here[..., None], pic, bare), stands | here


def far_arm(pic, m, arm, hand, low):
    """from the side a piece of the hand on the far side may be all that was seen: the body's own far arm is laid to it, behind the body"""
    lb, k = nd.label(nd.binary_opening(hand, iterations=1))
    size = nd.sum(lb > 0, lb, range(1, k + 1)) if k else []
    if k < 2:
        return pic, m
    rest = lb == 1 + int(np.argsort(size)[-2])
    if not 120 < rest.sum() < .8 * max(size):                        # a whole hand needs nothing
        return pic, m
    grey, a = arm
    move = lambda v, dy, dx: nd.shift(v.astype("float32"), (dy, dx) + (0,) * (v.ndim - 2), order=0) if dy or dx else v.astype("float32")
    best = max((float((np.roll(a[::2, ::2], (dy // 2, dx // 2), (0, 1)) & rest[::2, ::2]).sum()) * 4 - .15 * np.hypot(dx, dy), dy, dx)
               for dy in range(-120, 121, 8) for dx in range(-80, 81, 8))
    if best[0] < .4 * rest.sum():
        return pic, m
    grey, a = move(grey, *best[1:]), move(a, *best[1:]) > .5
    here = a & ~m & low[:, None]
    if rest.sum() > .35 * max(size):                                 # enough of the hand to stand for itself: only the forearm above it
        here &= np.arange(len(m))[:, None] < np.flatnonzero(rest.any(1))[0] + 3
    here = touching(here & ~near(rest, 0), near(rest, 3) & a) & here | here & near(rest, 3)
    here = nd.binary_opening(here, iterations=2)
    here = touching(here, near(rest, 4))                             # nothing that floats
    return np.where(here[..., None], grey, pic), m | here


def scraps(old, x, over):
    """old with a hand on the far side that the layer half covers given to the layer: cut out by its label it keeps the layer's
    scraps, so it is drawn whole again. The large hand before the figure is never touched"""
    part = next((p for p in x["parts"] if p in old and (old[p] > 127).sum() > 400), None)
    if part is None or "hand" not in old or "hand" not in over or "hand" in x["parts"] or x.get("kind") == "hair":
        return old
    hand, mine = old["hand"] > 127, np.any([old[p] > 127 for p in x["parts"] if p in old], 0)
    lb, k = nd.label(near(hand, 2))
    size = nd.sum(hand, lb, range(1, k + 1)) if k else []
    gone, touch = hand & False, near(mine, 3)
    for i in range(1, k + 1):
        one = hand & (lb == i)
        if size[i - 1] < .4 * max(size) and (one & touch).sum() > .1 * size[i - 1]:
            gone |= one
    if not gone.any():
        return old
    return old | {"hand": np.where(gone, 0, old["hand"]), part: np.where(gone, 255, old[part])}


def second_hand(hand):
    """whether there is another hand beside the largest one, also only a bit of it"""
    lb, k = nd.label(near(hand, 2))
    size = np.sort(nd.sum(hand, lb, range(1, k + 1))) if k else [0]
    return None if size[-1] < 60 else bool(k > 1 and size[-2] >= max(40, .01 * size[-1]))


def made_hand(now, was):
    """what the word for the hand finds after a drawing and what hangs together with no hand that was there"""
    lb, _ = nd.label(near(now, 2))
    return now & ~np.isin(lb, np.setdiff1d(np.unique(lb[was & now]), [0]))


def far_half(old, x, over):
    """the piece of a far hand that the layer half covers. A forearm that short_hands gave to the sleeve is none: the dummy's own comes there"""
    was = short_hands(old, x)
    return (was["hand"] > 127) & ~(scraps(was, x, over)["hand"] > 127) if "hand" in old else old["figure"] < 0


def short_hands(old, x):
    """old with the bare forearm given to the layer above it when the word for the hand found both: only the hand itself stays skin"""
    part = next((p for p in x["parts"] if p in old and (old[p] > 127).sum() > 400), None)
    if part is None or not x.get("bare") or "hand" not in old or "hand" in x["parts"] or x.get("own_arms"):
        return old
    tall = np.ptp(np.flatnonzero((old["figure"] > 127).any(1)))
    hand, mine = old["hand"] > 127, np.any([old[p] > 127 for p in x["parts"] if p in old], 0)
    lb, k = nd.label(near(hand, 1))
    gone, touch = hand & False, near(mine & ~hand, 5)
    for i in range(1, k + 1):
        one = hand & (lb == i)
        if one.sum() < 400 or (one & touch).sum() < 10:
            continue
        at = np.argwhere(one).astype(float)
        root = np.argwhere(one & touch).mean(0)
        axis = np.linalg.eigh(np.cov((at - at.mean(0)).T))[1][:, -1]
        axis = axis if (at.mean(0) - root) @ axis > 0 else -axis      # from the sleeve to the finger tips
        u = at @ axis
        tip, end = np.percentile(u, 99.5), np.percentile(np.argwhere(one & touch) @ axis, 60)
        if end > np.percentile(u, .5) + .35 * np.ptp(u):             # it lies along the arm: no sleeve
            continue
        if tip - np.percentile(u, .5) > .165 * tall:
            cut = at[u < tip - .125 * tall].astype(int)
            gone[cut[:, 0], cut[:, 1]] = True
    if not gone.any():
        return old
    return old | {"hand": np.where(gone, 0, old["hand"]), part: np.where(gone, 255, old[part])}


def no_fingers(m, stands, hand):
    """the body without its own hands where the drawn ones are: they hang a little differently and would show between the drawn fingers"""
    lb, k = nd.label(near(hand, 1))
    mid, out = np.mean(np.flatnonzero(stands.any(0))), m.copy()
    yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]
    for i in range(1, k + 1):
        one = hand & (lb == i)
        if one.sum() < 400:
            continue
        at = np.argwhere(one).astype(float)
        axis = np.linalg.eigh(np.cov((at - at.mean(0)).T))[1][:, -1]
        axis = axis if axis @ (1, .5 * np.sign(at[:, 1].mean() - mid)) > 0 else -axis      # down and away from the body
        u, top = yy * axis[0] + xx * axis[1], np.percentile(at @ axis, 2)
        out &= ~(near(one, .6 * np.sqrt(one.sum())) & (u > top + .22 * (np.percentile(at @ axis, 98) - top)) & ~near(stands, 2) & ~one)
    return out


def own_hand(res, now, lent, was):
    """a far hand that was drawn whole again takes the colour of the piece of it that the dressed picture showed"""
    if lent.sum() < 60 or not now.any():
        return res
    lb, _ = nd.label(near(now, 1))
    one = now & np.isin(lb, np.setdiff1d(np.unique(lb[near(lent, 4)]), [0]))
    seen, p, q = nd.binary_erosion(lent) if nd.binary_erosion(lent).sum() > 40 else lent, lab(res), lab(was)
    here = seen & one if (seen & one).sum() > 40 else one
    if here.sum() < 40:
        return res
    lit = lambda v, m: np.median(v[m][v[m][:, 0] >= np.percentile(v[m][:, 0], 40)], 0)      # its lit side, not the shadow of the layer
    step = lit(q, seen) - lit(p, here)
    step[0] = np.clip(step[0], -30, 30)
    t = np.clip(blur(one, .8), 0, 1)[..., None]
    out = cv2.cvtColor((p + step * t).astype("float32"), cv2.COLOR_LAB2RGB) * 255
    return np.where(t > .02, out, res).clip(0, 255).round()


def forearm(dummy, hand, part, clean=False):
    """from the side the arm lies before the trunk: the forearm of the dummy with edges of its own, from the wrist to the elbow"""
    pic, m = dummy
    lb, k = nd.label(nd.binary_opening(hand, iterations=2))
    if not k:
        return pic, m, hand & False
    one = lb == 1 + int(np.argmax(nd.sum(lb > 0, lb, range(1, k + 1))))
    rows = np.flatnonzero(m.any(1))
    y0 = rows[0] + int(part * np.ptp(rows))
    c = np.array(nd.center_of_mass(one))
    lines = np.abs(np.arange(len(m))[:, None] - c[0]) < .09 * np.ptp(rows)
    ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    m = m if clean else np.where(lines, cv2.morphologyEx(m.astype("uint8"), cv2.MORPH_OPEN, ball) > 0, m)      # its own fingers stand out before the thigh
    run = np.flatnonzero(m[y0])
    if one.sum() < 400 or not len(run) or c[0] < y0 + 40:
        return pic, m, hand & False
    elbow = np.array([y0 - 8., (run[0] + run[-1]) / 2])
    up = (elbow - c) / np.hypot(*(elbow - c))
    yy, xx = np.mgrid[:m.shape[0], :m.shape[1]].astype("float32")
    u, v = (yy - c[0]) * up[0] + (xx - c[1]) * up[1], (yy - c[0]) * -up[1] + (xx - c[1]) * up[0]
    top = np.percentile(u[one], 97)
    end = one & (u > top - 14) & (u < top - 3)
    a, b = np.percentile(v[end], (3, 97))
    long = np.hypot(*(elbow - c))
    t = np.clip((u - top) / max(1, long - top), 0, 1)
    half = (b - a) / 2 * (.96 + .34 * np.sin(np.pi * np.clip(t * .75, 0, 1)))
    mid = (a + b) / 2 * (1 - t)
    d = half - np.abs(v - mid)
    arm = (d > 0) & (u > top - 8) & (u < long)
    light = (132 + 16 * np.sqrt(np.clip(d / np.maximum(half, 1), 0, 1)))[..., None] + np.float32([0, 1, 3])
    rim = np.clip(1 - d / 2.6, 0, 1)[..., None] * .8 * np.clip((long - top) / (.05 * np.ptp(rows)) - 1, 0, 1)      # a short piece at the elbow has no edges of its own
    soft = (np.clip(d + .5, 0, 1) * np.clip((long - u) / 45, 0, 1) * (u > top - 8))[..., None]       # the elbow goes over into the arm
    return pic * (1 - soft) + (light * (1 - rim) + np.float32([34, 36, 42]) * rim) * soft, m | arm, arm


def fall(pic, old, name, off, m, free):
    """trousers that went on inside the boots are laid in along the legs of the dummy down to the ankles; returns (picture, place)"""
    g = old[name] > 127
    rows = np.flatnonzero(m.any(1))
    ankle = rows[0] + int(.935 * np.ptp(rows))
    down = np.arange(len(m))[:, None] < ankle
    fill = near(m, 4) & near(off, 3) & down & free & ~g
    if fill.sum() < 300 or not g.any():
        return pic, g & False
    hem = np.flatnonzero(g.any(1))[-1]
    low = g & (np.arange(len(g))[:, None] > hem - 70)
    tone = np.median(pic[low if low.sum() > 200 else g], 0)
    # round like a leg: darker towards the edges
    d = nd.distance_transform_edt(fill | g)
    shade = (.72 + .33 * np.sqrt(np.clip(d / max(6, np.percentile(d[fill], 95)), 0, 1)))[..., None]
    soft = np.clip(blur(fill, 1), 0, 1)[..., None] * free[..., None]
    return pic * (1 - soft) + tone * shade * soft, fill


def same_lines(one, two, zone):
    """how much of the lines of one picture the other still shows in the zone, 1 for all of them, whatever the light"""
    a, b = ((blur(p, 1) - blur(p, 4)).mean(-1)[zone] for p in (one, two))
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-3)) if zone.any() else 0.


def old_lines(old, new, off, where=False, figure=None):
    """share of a removed layer's place where the new picture still has its lines, like the outline of a pocket that lay on it.
    With figure, where the old picture shows it, the new outer edge does not count: a sleeve under a cape ends at the ground close to where the cape did"""
    zone = nd.binary_erosion(off, iterations=8)
    if figure is not None and zone.any():
        ground = nd.binary_opening((np.abs(new - bare_ground(new, figure)).max(-1) < 10) & off, iterations=2) | ~figure
        lb, _ = nd.label(ground)                                     # a pale spot on grey cloth is no ground: that hangs together with what lies round the figure
        ground = np.isin(lb, np.unique(lb[~figure & ground]))
        zone &= ~near(ground, max(9, round(18 * np.ptp(np.flatnonzero(figure.any(1))) / 1100)))
    if zone.sum() < 2000:
        return zone & False if where else 0.
    a, b = ((blur(p, 1) - blur(p, 4)).mean(-1) * zone for p in (old, new))
    aa, bb = blur(a * a, 9), blur(b * b, 9)
    kept = zone & (aa > 2) & (bb > 1) & (blur(a * b, 9) > .6 * np.sqrt(np.maximum(aa * bb, 1e-6)))
    return kept if where else round(float(kept.sum() / zone.sum()), 4)


def bare_ground(first, figure):
    """the empty ground of a picture, also behind the figure: from the rim of the hole inwards without a step, light and shadow run on"""
    known = ~near(figure, 14)
    if known.all() or not known.any():
        return first.copy()
    size = (known.shape[1] // 6, known.shape[0] // 6)               # the ground is soft: a sixth of the size is enough
    w = cv2.resize(known.astype("float32"), size, interpolation=cv2.INTER_AREA)
    small = cv2.resize((first * known[..., None]).astype("float32"), size, interpolation=cv2.INTER_AREA)
    even_ = blur(small, 1) / np.maximum(blur(w, 1), 1e-3)[..., None]
    hole = w < .5
    at = np.full(hole.shape, -1)
    at[hole] = np.arange(hole.sum())
    n = int(hole.sum())
    if n:
        many, want, rows = np.zeros(n), np.zeros((n, 3)), []
        for axis in (0, 1):
            a, b = (np.s_[:-1], np.s_[1:]) if axis == 0 else (np.s_[:, :-1], np.s_[:, 1:])
            for one, two in ((a, b), (b, a)):
                i, k = at[one], at[two]
                np.add.at(many, i[i >= 0], 1)
                rows.append((i[(i >= 0) & (k >= 0)], k[(i >= 0) & (k >= 0)]))
                rim = (i >= 0) & (k < 0)
                np.add.at(want, i[rim], even_[two][rim])
        i, k = (np.concatenate(v) for v in zip(*rows))
        solve = linalg.factorized(sparse.csc_matrix((np.concatenate([many + 1e-9, -np.ones(len(i))]), (np.concatenate([np.arange(n), i]), np.concatenate([np.arange(n), k])))))
        even_[hole] = np.stack([solve(want[:, c]) for c in range(3)], 1)
    ground = cv2.resize(even_.astype("float32"), known.shape[::-1], interpolation=cv2.INTER_CUBIC)
    t = np.clip((nd.distance_transform_edt(known) - 1) / 10, 0, 1)[..., None]      # the grain of the picture fades in beside it
    return first * t + ground * (1 - t)


def undress(cur, old, x, over, zone, dummy, force=False, first=None, behind=()):
    """the picture with the accepted dummy standing where the layer was, before anything is drawn; None when they do not fit.
    first: the dressed picture, what is still as it was there is no dummy yet. behind: names of parts that stand behind the body, a shell or wings: they go on where the layer hid them"""
    pic, m = dummy
    off = np.any([old[p] > 127 for p in x["parts"] if p in old], 0)
    hide, c = own_skin(cur, old, off, over), lab(cur)
    if x.get("beside") == "" and off.any():                          # the same cloth beside it that no word found goes as well
        named = np.any([v > 127 for p, v in old.items() if p != "figure" and p not in x["parts"]] or [off & False], 0)
        lb, k = nd.label((old["figure"] > 127) & ~named & ~off)      # a leg that is hide for the most part is hide, also where a shadow gives it the tone of the skirt
        if k:
            hide = hide | np.isin(lb, 1 + np.flatnonzero(nd.mean(hide, lb, range(1, k + 1)) > .5)) & (lb > 0)
        odd = (old["figure"] > 127) & ~named & ~off & (np.abs(blur(c, 1) - np.median(c[off], 0)).max(-1) < 20)
        odd &= ~hide & near(off, .05 * np.ptp(np.flatnonzero((old["figure"] > 127).any(1))))      # a whole leg in the tone of the skirt is no rest of it
        off = off | touching(nd.binary_opening(odd, iterations=1), near(off, 5) & (old["figure"] > 127)) & (odd | off)
    if off.sum() < 60 or not force and (off & m).sum() < .5 * off.sum():
        return None
    kept = (old["figure"] > 127) & ~near(off, 3) | np.any([old[p] > 127 for p in over if p in old and p not in x["parts"]] or [off & False], 0)
    # dummy that stands there already is painted once more with it, or the seam shows as a line
    names = np.any([v > 127 for p, v in old.items() if p != "figure" and p not in x["parts"]] or [off & False], 0)
    same = m & ~names & (np.abs(cur - pic).max(-1) < 24)
    if first is not None:                                            # a hide as grey as the dummy was there from the start
        same &= blur(np.abs(cur - first).max(-1), 2) > 1.5
    kept &= ~same
    # crumbs of its edge that no word found: small, named by nothing else, right beside it
    lb, k = nd.label(kept & ~near(names, 1))
    size, by = nd.sum(lb > 0, lb, range(1, k + 1)), nd.maximum(near(off, 6), lb, range(1, k + 1))
    crumb = np.isin(lb, [i + 1 for i in range(k) if by[i] and size[i] < .004 * (old["figure"] > 127).sum()])
    if first is not None:
        crumb &= ~hide
    # bare skin between a leg that is dummy already and the shoe that goes now: nothing of it is left alone between two grey parts
    lb, k = nd.label(kept & ~near(names, 1))
    if k and x.get("bare") and (same & ~near(off, 2)).sum() > .02 * (old["figure"] > 127).sum():
        size, by, up = nd.sum(lb > 0, lb, range(1, k + 1)), nd.maximum(near(off, 6), lb, range(1, k + 1)), nd.maximum(near(same, 6), lb, range(1, k + 1))
        crumb |= np.isin(lb, [i + 1 for i in range(k) if by[i] and up[i] and size[i] < .06 * (old["figure"] > 127).sum()])
    kept &= ~near(crumb, 2) | names
    off = off | crumb
    back = back_parts(old, x, behind)
    kept &= ~(back & near(off, 6 * surface.scale(old["figure"] > 127)))      # the soft edge of the piece on what stands behind it
    foot, tall = np.flatnonzero((old["figure"] > 127).any(1))[-1], np.ptp(np.flatnonzero((old["figure"] > 127).any(1)))
    low = off & (np.arange(len(off))[:, None] > foot - .08 * tall)
    cast = near(low, .08 * tall) if low.sum() > .1 * off.sum() else low      # shoes: their whole shadow on the floor goes with them
    full = (old["figure"] > 127) | off | cast
    plain = blur(bare_ground(cur, near(full, 30)), 12)
    odd = ~near(full, 2) & (np.abs(cur - plain).max(-1) > 9)      # scraps and the haze of the piece that no word found, not even that for the figure
    if cast is low:                                                  # the shadow of the figure on the floor is no scrap of the piece: only darker, without an edge
        tone, light = c - lab(plain), blur(c[..., 0], 2)
        odd &= ~((tone[..., 0] < 0) & (np.abs(tone[..., 1:]).max(-1) < 5) & (np.hypot(nd.sobel(light, 0), nd.sobel(light, 1)) / 8 < 1.5))
    lb, _ = nd.label(nd.binary_opening(odd, iterations=2))
    rest = near(off, 30) & odd | np.isin(lb, np.setdiff1d(np.unique(lb[near(off, 12)]), [0]))
    ground = bare_ground(cur, full | near(rest, 2))
    here = near(off, 5) & ~kept | (near(off, 18) | (near(cast, .08 * tall) if cast is not low else cast)) & ~near(old["figure"] > 127, 0) & ~near(kept, 2) | near(rest, 3) & ~near(kept, 2)      # as far as its shadow on the ground lies: there it meets the floor as it is
    sure = near(off, 5) | near(rest, 3)                              # further out the new floor runs into the old one: a hard edge drew a light disc round the feet
    away, wide = nd.distance_transform_edt(~(cast | off)), max(18, .08 * tall) if cast is not low else 18
    t = np.where(sure, 1, np.clip(1 - (away - 5) / wide, 0, 1)) * here
    out = cur * (1 - t[..., None]) + ground * t[..., None]
    stand = m & (zone & (old["figure"] > 127) | near(off, 12)) & ~kept      # beside a leg that is seen the wider leg of the dummy has no place
    stand = touching(stand, stand & off)
    if back.any():
        gap = goes_behind(back, off, (here | near(off, 7) & back) & ~kept & ~stand, near(off, 6) | stand)
        if gap.any():
            with contextlib.suppress(ValueError):
                out = surface.go_on(out, gap, back & ~near(off, 6))
    soft = np.clip(blur(stand, .8), 0, 1)[..., None] * ~kept[..., None]
    return out * (1 - soft) + pic * soft


def own_skin(cur, old, off, over):
    """what is nearer to the colour of the face or the hands than to the piece: a forearm or a neck without a name of its own, also where it has light spots"""
    out, c = off & False, lab(cur)
    wide = blur(c, 5 * surface.scale(old["figure"] > 127))
    for p in over:
        if off.any() and (own := (old[p] if p in old else off * 0) > 127).sum() > 200:
            out |= np.linalg.norm(wide - np.median(c[own], 0), axis=-1) <= np.linalg.norm(wide - np.median(c[off], 0), axis=-1)
    return out


def head_whole(old, x, skin):
    """old with the ear and the jaw given back to the face: the word for a shirt finds the neck and, from the side, all skin up to the hair. The neck goes with the shirt, the head does not"""
    if "face" not in old or "hair" not in old or "face" in x["parts"]:
        return old
    low = [np.flatnonzero((old[p] > 127).any(1)) for p in ("face", "hair")]
    if not all(map(len, low)):
        return old
    mine = skin & (np.arange(len(skin))[:, None] <= min(v[-1] for v in low)) & near((old["face"] > 127) | (old["hair"] > 127), 40 * surface.scale(old["figure"] > 127))
    mine &= np.any([old[p] > 127 for p in x["parts"] if p in old] or [skin & False], 0)
    return old if not mine.any() else old | {p: np.where(mine, 0, old[p]).astype("uint8") for p in x["parts"] if p in old} | {"face": np.where(mine, 255, old["face"]).astype("uint8")}


def as_before(old, first, same, parts):
    """old, where the pixels nobody drew over belong to the thing they belonged to on the dressed figure: a later search may take bare legs for the skirt above them.
    first: the labels of the dressed figure. Right beside its old place a piece may still gain its soft edge"""
    out, u = dict(old), surface.scale(old["figure"] > 127)
    for p in parts:
        if p in old and p in first and (was := first[p] > 127).any():
            out[p] = np.where(same & ~near(was, max(2, round(6 * u))), 0, np.where(same & was, 255, old[p])).astype("uint8")
    return out


def bare_dummy(pic, m, grown):
    """(picture, mask) of the dummy without what grows on the figure and comes off as a layer of its own: horns and a tail in it would come out again below them.
    grown: masks of these parts. What sticks out of the body is cut off, what lies before it is made smooth. The horns of the dummy need not lie where they were drawn:
    when a part grows on the head, nothing thin stays on the head"""
    rows = np.flatnonzero(m.any(1))
    if not grown or not len(rows):
        return pic, m
    tall, y = np.ptp(rows), np.arange(len(m))[:, None]
    r = max(3, round(.022 * tall))
    whole = lambda r: cv2.morphologyEx(np.pad(m, r + 1).astype("uint8"), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))[r + 1:-r - 1, r + 1:-r - 1] > 0
    thick = whole(r)
    wide = m[rows[0] + round(.08 * tall):rows[0] + round(.3 * tall)]
    neck = rows[0] + round(.08 * tall) + int(np.argmin(np.where(wide.any(1), (wide & thick[rows[0] + round(.08 * tall):rows[0] + round(.3 * tall)]).sum(1), m.shape[1])))
    here = m & near(np.any(grown, 0), 3)
    if any(g.any() and np.median(np.nonzero(g)[0]) < neck for g in grown):
        thick &= (y >= neck) | whole(round(1.5 * r))                 # a horn is thicker than a tail, a head is thicker still
        here |= m & (y < neck) & ~thick
    gone = nd.binary_opening(here & ~thick, iterations=1)
    left = m & ~gone
    lb, k = nd.label(left)                                           # the tip of a horn no mark reaches hangs on nothing now
    if k > 1:
        size = np.bincount(lb.ravel())[1:]
        beside = nd.maximum(near(gone, 3), lb, range(1, k + 1))
        left &= ~np.isin(lb, [i + 1 for i in range(k) if beside[i] and size[i] < .1 * size.max()])
    flat = left & near(np.any([g for g in grown if (g & m).sum() < .15 * m.sum()] or [m & False], 0), r)      # a shell covers the whole back, there is nothing to smooth by
    w = blur(left & ~flat, 1.5 * r)[..., None]
    soft = blur(np.where((left & ~flat)[..., None], pic, 0), 1.5 * r) / np.maximum(w, 1e-3)
    t = np.clip(blur(flat, 2), 0, 1)[..., None] * (w > .05)
    return pic * (1 - t) + soft * t, left


def back_parts(old, x, behind):
    return np.any([old[p] > 127 for p in behind if p in old and p not in x["parts"]] or [old["figure"] < 0], 0)


def goes_behind(back, off, gap, unknown):
    """where a part behind the body comes out beside it: of the place that is empty now all that lies nearer to that part than to the ground or to anything else"""
    if not gap.any() or not back.any() or unknown.all():
        return gap & False
    iy, ix = nd.distance_transform_edt(unknown | gap, return_distances=False, return_indices=True)
    return gap & near(off, 7) & back[iy, ix]


def heels(start, shoes, free, m, right):
    """from the side: a shoe that a trouser leg covered is filled up at the heel in its own colour, or the drawing makes a clog of it"""
    lb, k = nd.label(nd.binary_erosion(shoes, iterations=2))
    size = nd.sum(lb > 0, lb, range(1, k + 1)) if k else []
    if not k:
        return start, shoes & False
    out, all_ = start, shoes & False
    first = 1 + int(np.argmax(size))
    span = np.ptp(np.flatnonzero((lb == first).any(0)))
    for i in sorted((i for i in range(1, k + 1) if size[i - 1] > .15 * max(size)), key=lambda i: i == first):      # the near one last, it lies in front
        ys, xs = np.nonzero(lb == i)
        toe, tall = (xs.min(), 1) if right else (xs.max(), -1), np.ptp(ys)
        heel = toe[0] + toe[1] * span
        back = [(heel, ys.max() - .3 * tall), (heel + toe[1] * .01 * span, ys.max() - .55 * tall), (heel - toe[1] * .02 * span, ys.min() + .22 * tall),
                (heel - toe[1] * .08 * span, ys.min() + .16 * tall)]
        hull = cv2.convexHull(np.concatenate([np.c_[xs, ys], np.array(back)]).astype("int32"))
        fill = np.zeros(shoes.shape, "uint8")
        cv2.fillConvexPoly(fill, hull, 1)
        above = np.cumsum((lb == i)[::-1], 0)[::-1] > 0              # only over the shoe, not under its toe
        fill = (fill > 0) & free & above & ~nd.binary_erosion(shoes, iterations=2) & (True if i == first else ~m)
        tone = np.median(start[lb == i], 0)
        soft = np.clip(blur(fill, .8), 0, 1)[..., None] * free[..., None]
        out, all_ = out * (1 - soft) + tone * soft, all_ | fill
    return out, all_


def half_hand(cur, hand, off, side=768):
    """a far hand of which the layer hid a part, alone on empty ground and enlarged, its hidden part and the wrist filled in its own colour:
    (picture to draw on, (x, y, size) of the square). Beside the body the drawing would lay a leg over it again"""
    ys, xs = np.nonzero(hand)
    right = np.mean(np.nonzero(near(off, 8) & near(hand, 8))[1]) > xs.mean()      # the side on which the layer lay over it
    edge, tall = np.percentile(xs, 97 if right else 3), np.ptp(ys)
    size = int(2.1 * tall)
    x0, y0 = int(edge - size / 2), int(ys.min() - .75 * tall)
    fill = np.zeros((size, size), bool)
    to = np.clip(np.round(edge + .8 * (edge - xs)) - x0, 0, size - 1).astype(int)
    fill[ys - y0, to] = fill[ys - y0, xs - x0] = True
    wide = np.ptp(np.nonzero(fill)[1])
    arm = np.float32([[edge - x0 - .28 * wide, ys.min() - y0 + .3 * tall], [edge - x0 + .28 * wide, ys.min() - y0 + .3 * tall],
                      [edge - x0 + .34 * wide, -4], [edge - x0 - .26 * wide, -4]])
    drawn = np.zeros((size, size), "uint8")
    cv2.fillConvexPoly(drawn, arm.round().astype("int32"), 1)
    fill = nd.binary_closing(near(fill, 1) | drawn > 0, iterations=6) | drawn > 0
    tone, seen = np.median(cur[nd.binary_erosion(hand, iterations=2)], 0), np.zeros((size, size), bool)
    pic = np.full((size, size, 3), 190.0)
    soft = np.clip(blur(fill, .8), 0, 1)[..., None]
    pic = pic * (1 - soft) + tone * soft
    inside = (ys - y0 >= 0) & (ys - y0 < size) & (xs - x0 >= 0) & (xs - x0 < size)
    seen[(ys - y0)[inside], (xs - x0)[inside]] = True
    core = nd.binary_erosion(seen, iterations=1)
    yy, xx = np.nonzero(core)
    pic[yy, xx] = cur[yy + y0, xx + x0]
    return cv2.resize(pic.astype("float32"), (side, side), interpolation=cv2.INTER_CUBIC).clip(0, 255), (x0, y0, size)


def alone(pic, size, at, lent):
    """one drawn hand cut from its empty ground: (picture in its own size, mask, how well it covers the half that was seen; 0 when it is none)"""
    pic = cv2.resize(pic.astype("float32"), (size, size), interpolation=cv2.INTER_AREA)
    rim = np.concatenate([pic[-6:].reshape(-1, 3), pic[size // 2:, :6].reshape(-1, 3), pic[size // 2:, -6:].reshape(-1, 3)])
    m = np.abs(lab(pic) - lab(np.median(rim, 0)[None, None].astype("float32"))).max(-1) > 9
    lb, k = nd.label(nd.binary_opening(m, iterations=1))
    if not k:
        return pic, m, 0
    m = nd.binary_fill_holes(lb == 1 + int(np.argmax(nd.sum(lb > 0, lb, range(1, k + 1)))))
    ys, xs = np.nonzero(lent)
    y, x = ys - at[1], xs - at[0]
    ok = (y >= 0) & (y < size) & (x >= 0) & (x < size)
    cover, rows = float(m[y[ok], x[ok]].sum() / len(ys)), np.arange(size) >= ys.min() - at[1]
    more = m[rows].sum() / len(ys)
    return pic, m, cover if cover > .75 and 1.25 < more < 4 and not m[-3:].any() else 0


def seamless(pic):
    """0 to 1: how little a drawn hand shows of the picture it was drawn on: no flat coloured half and no straight line down the middle"""
    h, w = pic.shape[:2]
    light = lab(pic)
    m = nd.binary_fill_holes(nd.binary_opening(np.abs(light - np.median(light[-6:].reshape(-1, 3), 0)).max(-1) > 9))
    m = nd.binary_erosion(m, iterations=max(1, w // 150))
    light, rows = light[..., 0], np.s_[int(.38 * h):int(.85 * h)]
    flat = np.maximum(blur(light ** 2, w / 256) - blur(light, w / 256) ** 2, 0) < .12
    halves = [float((flat & m)[rows][:, s].sum() / max(1, m[rows][:, s].sum())) for s in (np.s_[:w // 2], np.s_[w // 2:])]
    soft, k = blur(light, w / 640), max(1, w // 384)
    step = nd.median_filter(np.pad(np.abs(soft[:, 2 * k:] - soft[:, :-2 * k]), ((0, 0), (k, k))), (max(3, h // 25), 1))
    line = ((step > 3) & m)[rows].sum(0) / (.47 * h)
    return max(0., 1 - max(halves)) * max(0., 1 - float(line[int(.4 * w):int(.6 * w)].max()))


HAND = ("This is one complete relaxed human hand with its wrist, seen from the side, hanging down with loosely curled fingers and a thumb. "
        "The palm side is turned to the viewer and the thumb is on the {thumb}. Finish the flat coloured part as the rest of the same hand, in the same skin, light and style. Empty plain light grey ground. Nothing else.")


def only_these(new, start, now, parts, free, m):
    """from a drawing that shows some things whole only those things, all else stays as it was before: (picture, labels)"""
    own = np.any([now[p] > 127 for p in parts if p in now] or [free & False], 0) & free
    if own.sum() < 200:
        return new, now
    if new.shape != start.shape:
        new = cv2.resize(new, start.shape[1::-1], interpolation=cv2.INTER_LANCZOS4)
    own = nd.binary_closing(near(own, 1), iterations=2) & free
    soft = np.clip(blur(own, .8), 0, 1)[..., None] * free[..., None]
    named = np.any([v > 127 for p, v in now.items() if p != "figure"] or [free & False], 0)
    rest = free & ~own | near(free, 6) & ~m & ~named                 # and the thin rest of a hem at the upper end of the place
    return start * (1 - soft) + new * soft, {p: np.where(rest, 255 * m if p == "figure" else 0, v).astype("uint8") for p, v in now.items()}


def waist(m):
    """how far down the narrowest place of the trunk lies, as a part of the height; from the front view of the body"""
    rows = np.flatnonzero(m.any(1))
    top, tall = rows[0], np.ptp(rows)
    mid = int(round(nd.center_of_mass(m)[1]))
    wide = []
    for y in range(top + int(.3 * tall), top + int(.47 * tall)):
        lb, _ = nd.label(m[y])
        wide.append((lb == lb[mid]).sum() if lb[mid] else m.shape[1])
    return (.3 * tall + int(np.argmin(nd.gaussian_filter1d(np.float32(wide), 4)))) / tall


def join_on(pic, garment, fill, free, u):
    """the seam between cloth laid in and the same garment that was seen before: what is left of the old hem and its shadow goes, and the colour runs on
    from below without a step; returns (picture, seam). The seam is drawn anew, or the model has nothing to join the two with"""
    seam = garment & near(fill, 16 * u) & free
    deep = garment & ~near(fill, 18 * u) & near(fill, 60 * u)
    if seam.sum() < 60 or deep.sum() < 200 * u * u:
        return pic, fill & False
    run = np.full_like(pic, 0, "float32")
    todo = seam | fill
    for s in (8 * u, 20 * u, 60 * u):                                # the nearest cloth first
        some = todo & (blur(deep, s) > .02)
        run[some] = surface.within(pic.astype("float32"), deep, s)[some]
        todo &= ~some
    run[todo] = np.median(pic[deep], 0)
    run = surface.within(run, seam | fill, 5 * u)
    w = np.where(seam, 1, np.exp(-nd.distance_transform_edt(~seam) / (45 * u)))
    soft = (np.clip(blur(seam | fill, 1), 0, 1) * free * w)[..., None]
    return pic * (1 - soft) + run * soft, seam


def rise(pic, old, name, m, part, free):
    """a garment that went on under the layer is laid in up to the waist, in its own colour; returns (picture, place)"""
    g = old[name] > 127
    rows = np.flatnonzero(m.any(1))
    y0 = rows[0] + int((part + .015) * np.ptp(rows))
    width = nd.gaussian_filter1d(g.sum(1).astype("float32"), 2)
    full = [y for y in range(len(width) - 45) if width[y] > 60 and width[y] > .9 * width[y:y + 45].max()]
    if not full or full[0] <= y0:
        return pic, g & False
    y1 = full[0] + 8
    span = lambda v: (np.flatnonzero(v)[0], np.flatnonzero(v)[-1])
    lb, _ = nd.label(m[y0])                                          # the trunk, not the arms beside it
    a0, b0 = span(lb == max(range(1, lb.max() + 1), key=lambda i: (lb == i).sum()))
    a1, b1 = span(g[y1])
    fill = np.zeros_like(g)
    for y in range(y0, y1):
        t = ((y - y0) / (y1 - y0)) ** .7
        fill[y, int(a0 + (a1 - a0) * t):int(b0 + (b1 - b0) * t) + 1] = True
    gap = ~g[y1 + 12] & fill[y1 - 1]                                 # between the legs
    fill[y1 - 14:y1, gap] = False
    body = m & (np.arange(len(m))[:, None] >= y0) & (np.arange(len(m))[:, None] < y1)
    lb, _ = nd.label(body)
    ids = np.unique(lb[fill & body])
    fill |= np.isin(lb, ids[ids > 0])                                # the seat lies under the cloth as well
    fill &= free & ~g
    near_top = g & (np.arange(len(g))[:, None] < y1 + 60)
    tone = np.median(pic[near_top if near_top.sum() > 200 else g], 0)
    soft = np.clip(blur(fill, 1), 0, 1)[..., None] * free[..., None]
    return pic * (1 - soft) + tone * soft, fill


# ---------------------------------------------------------------- the card

WAITED = {}


def cards(i=None):
    """the environment for the i-th job: PEEL_CARDS="cuda:0 cuda:1" spreads jobs over several cards; without i the quicker one"""
    names = os.environ.get("PEEL_CARDS", "").split()
    if names and i is None:
        i = min(range(len(names)), key=lambda k: WAITED.get(names[k], 0))
    env = dict(os.environ)
    if names:
        if env.get("ARTPIPE_CARD_UUID") and env.get("CUDA_VISIBLE_DEVICES") == env["ARTPIPE_CARD_UUID"]:
            del env["CUDA_VISIBLE_DEVICES"], env["ARTPIPE_CARD_UUID"]        # the run around us was tied to one card, this job may take another
        env["ARTPIPE_GPU_DEVICE"] = names[i % len(names)]
    return env


def art(f, name, steps):
    """all pictures of one call as one ./art run, so that the model is loaded once; PEEL_CARDS spreads them over several cards. Returns {step: result path}"""
    from owned_paths import component, destination, new_text, spare, unlinked
    component(name)
    many = max(1, min(len(steps), len(os.environ.get("PEEL_CARDS", "").split())))
    groups = [steps[k::many] for k in range(many)]
    folder = destination(scratch(f), "jobs")
    jobs = [folder / f"{name}{f'-{i}' if i else ''}.json" for i in range(many)]
    for job in jobs:
        component(f"{f['figure']}-{job.name}")
        for path in (job, job.with_suffix(".out.json"), job.with_suffix(".log")):
            _ownership(path)
    inside = destination(ROOT, "input/peel")
    inside.mkdir(parents=True, exist_ok=True)
    home = Path(os.environ.get("ARTPIPE_HOME") or ROOT)
    copy_lock = threading.Lock()

    def bring(v):
        if isinstance(v, list):
            return [bring(q) for q in v]
        if isinstance(v, str) and v.startswith("/") and Path(v).is_file():
            data = Path(v).read_bytes()
            to = inside / f"{hashlib.sha1(data).hexdigest()[:12]}{Path(v).suffix}"
            with copy_lock:  # Several groups in this job may share an input.
                if unlinked(to) is None:
                    with to.open("xb") as stream:
                        stream.write(data)
                elif not to.is_file() or to.read_bytes() != data:
                    raise ValueError(f"Unexpected Peel input at {to}")
            return str(to)
        return v

    def one(i, group):
        job = jobs[i]
        out, log_path = job.with_suffix(".out.json"), job.with_suffix(".log")
        if not (out.is_file() and json.loads(out.read_text() or "{}").get("ok")):
            _text(job, json.dumps({"name": f"peel-{f['figure']}-{name}", "steps": [{k: bring(v) for k, v in step.items()} for step in group]}, indent=1))
            send = spare(inside / f"{f['figure']}-{job.name}")
            new_text(send, job.read_text())
            from paths import cli_command

            cmd = shlex.split(os.environ.get("PEEL_THROUGH", "")) + cli_command(
                "run", "--priority", os.environ.get("PEEL_PRIORITY", "2"), send, root=ROOT)
            t0, got = time.time(), None
            for again in (True, False):                              # a run that lost its server or its turn gets a second one
                finish = _ownership(log_path)
                try:
                    with log_path.open("a") as log:
                        got = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=log, encoding="utf-8", env=cards(i))
                finally:
                    finish()
                if not got.returncode and json.loads(got.stdout or "{}").get("ok"):
                    break
                if not again:
                    raise SystemExit(f"{name}: the drawing job failed, see {job.with_suffix('.log')}: {got.stdout[-400:]}")
            _text(out, got.stdout)
            WAITED[cards(i).get("ARTPIPE_GPU_DEVICE")] = time.time() - t0
        results = json.loads(out.read_text())["results"]
        return {step["id"]: home / results[step["id"]] for step in group}
    with ThreadPoolExecutor(many) as pool:
        return {k: v for got in pool.map(one, range(many), groups) for k, v in got.items()}


def halved(m, figure, view, half):
    """The left or the right one of a pair, as the figure has them. From the side it is the near one; pieces are never cut unless one spans both sides."""
    if view in ("090", "270"):
        return m if (view == "090") == (half == "left") else m & False
    cols = np.flatnonzero((figure > (127 if figure.dtype != bool else 0)).any(0)) if figure is not None and figure.any() else np.arange(m.shape[1])
    mid, right = (cols[0] + cols[-1]) / 2, (view == "000") == (half == "left")
    lab_, n = nd.label(m)
    out = m & False
    for i, at in enumerate(nd.find_objects(lab_), 1):
        a, b = at[1].start, at[1].stop
        if min(b - mid, mid - a) > .25 * (b - a):                    # one piece across the middle
            here = lab_ == i
            here[:, np.arange(m.shape[1]) < mid if right else np.arange(m.shape[1]) >= mid] = False
            out |= here
        elif ((a + b) / 2 > mid) == right:
            out |= lab_ == i
    return out


def still(f, a, path):
    """where a picture is as the dressed sheet, or None when it is the sheet itself. A place marked there holds only on those pixels."""
    first = (f.get("views") or {}).get(a)
    if not first or not Path(first).is_file() or Path(first).resolve() == Path(path).resolve():
        return None
    was, now = read(first), read(path)
    if was.shape != now.shape:
        return np.zeros(now.shape[:2], bool)
    k = max(3, len(now) // 300 | 1)                                  # single pixels say nothing: a piece of new cloth is new as a whole
    return nd.uniform_filter((np.abs(now[..., :3].astype(float) - was[..., :3]).max(-1) > 12).astype(float), k) < .5


def solid(mark, pic):
    """the mark of the figure without holes that show no ground: light spots on a hide or a white stripe are left out by the word, a gap between arm and trunk is one"""
    m = mark > 127
    lb, k = nd.label(nd.binary_fill_holes(m) & ~m)
    if not k:
        return mark
    far = np.abs(blur(lab(pic) - lab(bare_ground(pic, m)), 1)).max(-1)
    ids = np.arange(1, k + 1)
    shut = (nd.sum(lb > 0, lb, ids) < 60 * surface.scale(m) ** 2) | (nd.median(far, lb, ids) > 9)
    return np.where(np.isin(lb, ids[shut]), 255, mark).astype("uint8")


def _label_targets(ask, items):
    """Check the request, worker sidecars and every mask directory as one batch."""
    from owned_paths import component, report_folder
    reserved = {"ask.json", "runtime.json", "log.txt", "done"}
    for name in reserved:
        _ownership(ask.with_name(name))
    sources = [row["image"] for row in items]
    targets = {}
    for row in items:
        folder = Path(row["out"])
        if (folder.parent != ask.parent or component(folder.name) in reserved
                or folder.name.startswith(".artpipe-") or folder in targets):
            raise ValueError(f"Expected a separate mask folder beside {ask}: {folder}")
        for key in row["parts"]:
            component(key)
        targets[folder] = report_folder(folder, "peel-masks", sources, create=False)
    return targets


def label(f, name, images, what, gone=None):
    """named masks for several pictures under one turn on the card: {key: {part: soft mask}}. gone is the layer that was just taken off: its fixed places no longer count"""
    from owned_paths import component, destination
    d = destination(scratch(f), Path("found") / component(name))
    ask = d / "ask.json"
    items = [{"image": str(p), "out": str(d / component(k)), "parts": what} for k, p in images.items()]
    # A completion marker can only skip dispatch after checking it and the masks it covers.
    _label_targets(ask, items)
    if not (d / "done").is_file():
        _text(ask, json.dumps(items))
        cmd = shlex.split(os.environ.get("PEEL_THROUGH", "")) + [
            os.environ.get("ARTPIPE_ML_PYTHON") or sys.executable, str(Path(__file__).resolve()), "--label", str(ask)]
        t0 = time.time()
        got = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=(env := callers.environment(cards())))
        WAITED[env.get("ARTPIPE_GPU_DEVICE")] = time.time() - t0
        _text(d / "log.txt", got.stdout)
        if got.returncode:
            raise SystemExit(f"{name}: the label run failed: {got.stdout[-600:]}")
        _text(d / "done", "")
    out = {}
    for k, p in images.items():
        shape = read(p).shape[:2]
        hit = {n: next(iter((d / k).rglob(f"{n}.png")), None) for n in what}
        out[k] = {n: np.array(Image.open(q).convert("L")) if q else np.zeros(shape, "uint8") for n, q in hit.items()}
        if out[k].get("figure") is not None:
            out[k]["figure"] = solid(out[k]["figure"], read(p))
        off = {}
        for x in f.get("layers", []):
            for n in x["parts"] if x.get("less") else ():
                if n in what:                                        # a tunic under straps is no part of what the word for straps found, a belt wholly in it is
                    mine, others = out[k][n] > 127, [out[k][q] > 127 for q in x["less"] if q in what]
                    off[n] = np.any([m for m in others if m.any() and (m & mine).sum() > .4 * m.sum()] or [np.zeros(shape, bool)], 0)
                    lb, count = nd.label(mine)                       # and a piece of its own that lies in a thing not much larger, like the buckle strap of a cuff
                    for m in others:
                        if m.sum() < 2 * mine.sum() and count:
                            share = nd.mean(m, lb, range(1, count + 1))
                            off[n] |= np.isin(lb, 1 + np.flatnonzero(share > .6))
        for x in (*f.get("layers", []), *f.get("grown", [])):        # places somebody showed by hand or the model named: no word finds them
            a, first = re.search(r"\d{3}", k), next((n for n in x["parts"] if n in what), None)
            if x.get("id") != gone and a and first and (p := (x.get("area") or {}).get(a[0])) and (p := ROOT / p).is_file():
                here = np.array(Image.open(p).convert("L"))
                if here.shape == shape:
                    there = still(f, a[0], images[k]) if x.get("id") else None      # the place was marked on the dressed sheet: where the picture is new, the words count
                    for n in x["parts"] if x.get("only_area") else ():
                        if n in what:
                            other = off.pop(n, False)                # what belongs to others is cut out of the words, never out of the marked place
                            out[k][n] = out[k][n] * (0 if there is None else ~there & ~np.asarray(other))
                    out[k][first] = np.maximum(out[k][first], here if there is None else here * there)
            elif x.get("only_area") and (a := re.search(r"\d{3}", k)):
                there = still(f, a[0], images[k])
                for n in x["parts"]:
                    if n in what:
                        out[k][n] = out[k][n] * (0 if there is None else ~there)
        for x in f.get("layers", []):
            if x.get("half") and (a := re.search(r"\d{3}", k)):
                for n in x["parts"]:
                    if n in what:
                        out[k][n] = np.where(halved(out[k][n] > 127, out[k].get("figure"), a[0], x["half"]), out[k][n], 0).astype("uint8")
        for n, where in off.items():                                 # words that also hit another thing named here: that stays where it is
            if where.any():
                rest, wide = (out[k][n] > 127) & ~where, max(3, shape[0] // 200)
                edge, deep = near(where, wide), nd.distance_transform_edt(rest)
                lb, count = nd.label(rest)                           # a thin seam round that thing is no piece of this one
                lone = [i for i in range(1, count + 1) if deep[lb == i].max() <= wide and edge[lb == i].mean() > .6]
                out[k][n] = np.where(where | np.isin(lb, lone), 0, out[k][n]).astype("uint8")
    return out


def label_now(ask):
    ask = Path(ask)
    if ask.name != "ask.json":
        raise ValueError("Expected a Peel label request named ask.json")
    _ownership(ask)
    items = json.loads(ask.read_text())
    targets = _label_targets(ask, items)
    import gpu_cards
    gpu_cards.bind()
    import segment
    try:
        _, facts = segment.segment_batch(items, engine="sam3", mask_mode="soft", overlap="allow",
                                         clip_foreground="none", priority=int(os.environ.get("PEEL_PRIORITY", "2")), return_metrics=True)
    finally:
        for folder, finish in targets.items():
            if folder.is_dir():
                finish()
    _text(ask.with_name("runtime.json"), json.dumps(facts))


# ---------------------------------------------------------------- one drawing: set in and checked

def even(b, area, now, a, true, on, other=None, reach=140, rest=False):
    """b with the colours of the newly drawn area led to the same material where the original drawing shows it.
    now and on are the labels of the new and of the old picture (bool), true marks pixels still those of the original,
    rest: new cloth without a name follows the nearest original cloth of its hue. other gives samples of a label from the other views when this one shows none. Returns (picture, {label: shift})."""
    out, told = b.copy(), {}
    sa, sb = blur(a, 2), blur(b, 2)
    close = near(area, reach)
    changed = np.abs(sa - sb).max(-1) > 8
    ground = np.abs(sb - np.median(sa[~near(on["figure"], 40)], 0)).max(-1) < 7 if "figure" in on and (~near(on["figure"], 40)).sum() > 500 else area & False
    if "figure" in now:                                              # light cloth is no ground, only what lies outside
        ground &= ~nd.binary_erosion(nd.binary_fill_holes(now["figure"]) if now["figure"].any() else now["figure"], iterations=4)
    area = area & ~ground
    taken = np.zeros(area.shape, bool)
    for p in sorted((p for p in now if p != "figure" and p in on), key=lambda p: on[p].sum()):       # the smaller name says more
        new = now[p] & area & ~taken & ~(on[p] & changed)             # was there before and looks different now: gone, an old label
        inside = nd.binary_erosion(new, iterations=2)
        if inside.sum() < 150:
            continue
        ref = nd.binary_erosion(on[p] & true & ~area, iterations=3)
        for q in on:
            if q not in ("figure", p) and on[q].sum() < on[p].sum():
                ref &= ~on[q]
        ref = ref & close if (ref & close).sum() > 1500 else ref
        want = sa[ref]
        if len(want) < 600:
            want = other(p) if other else None
            if want is None or len(want) < 600:
                continue
        weigh = np.float32([.5, 1, 1])                                # light may differ with the shape, the hue may not
        pick = want[np.linspace(0, len(want) - 1, min(len(want), 6000)).astype(int)].astype("float32")
        cv2.setRNGSeed(1)
        _, _, mid = cv2.kmeans(pick * weigh, 3, None, (3, 40, .1), 3, cv2.KMEANS_PP_CENTERS)
        nearest = lambda v: np.stack([np.linalg.norm(v * weigh - m, axis=-1) for m in mid], -1)
        dn, dw = nearest(sb[inside]), nearest(pick)
        cn, cw = dn.argmin(-1), dw.argmin(-1)
        if np.median(dn.min(-1)) > 12:                                # another colour: an old label, or the same hue drawn too bright
            hue, seen = np.median(sb[inside], 0), np.median(pick, 0)
            c0, c1 = np.hypot(*hue[1:]), np.hypot(*seen[1:])
            if min(c0, c1) < 4 or float(hue[1:] @ seen[1:]) < .8 * c0 * c1:
                continue
            taken |= new
            ratio = np.clip((pick.std(0) + 1) / (sb[inside].std(0) + 1), .6, 1.2)
            step = seen - hue + (sb[new] - hue) * (ratio - 1)
            field = np.zeros_like(b)
            field[new] = step
            out[new] += (blur(field, 3) / np.maximum(blur(new.astype("float32"), 3)[..., None], .05))[new]
            told[p] = [round(float(v), 1) for v in step.mean(0)]
            continue
        taken |= new
        away = nearest(sb[new])
        weight = np.exp(-(away / 9) ** 2) + 1e-9
        some = [i for i in range(3) if ((cn == i) & (dn.min(-1) < 20)).sum() >= 80 and (cw == i).sum() >= 80]
        if not some:
            continue
        weight /= weight[:, some].sum(-1, keepdims=True)
        move = np.zeros((int(new.sum()), 3), "float32")
        for i in some:
            mine, theirs = sb[inside][(cn == i) & (dn.min(-1) < 20)], pick[cw == i]
            mm, mt = mine.mean(0), theirs.mean(0)
            ratio = np.clip((theirs.std(0) + 1) / (mine.std(0) + 1), (.75, .6, .6), (1.15, 1.2, 1.2))
            step = np.clip(mt - mm, (-10, -22, -22), (10, 22, 22)) + (sb[new] - mm) * (ratio - 1)
            move += weight[:, i:i + 1] * step
        move *= np.clip((26 - away.min(-1)) / 8, 0, 1)[:, None]
        field = np.zeros_like(b)
        field[new] = move
        w = blur(new.astype("float32"), 3)[..., None]
        field = blur(field, 3) / np.maximum(w, .05)
        out[new] += field[new]
        told[p] = [round(float(v), 1) for v in move.mean(0)]
    # new cloth without a name
    lone = area & now["figure"] & ~np.any([now[p] & ~(on[p] & changed) for p in now if p != "figure" and p in on] or [area & False], 0) if rest and "figure" in now else area & False
    lone &= np.hypot(sb[..., 1], sb[..., 2]) > 6
    lb, k = nd.label(nd.binary_opening(lone, iterations=3))
    for i in range(1, k + 1):
        one = near(lb == i, 3) & area
        if one.sum() < 300:
            continue
        hue = np.median(sb[one], 0)
        far = np.hypot(sb[..., 1], sb[..., 2])
        alike = nd.binary_erosion(on["figure"] & true & ~area, iterations=3) & near(one, 110)
        dark = np.hypot(sa[..., 1], sa[..., 2])
        alike &= (dark > 4) & (sa[..., 1] * hue[1] + sa[..., 2] * hue[2] > .85 * dark * np.hypot(*hue[1:]))
        if alike.sum() < 300:
            continue
        one &= (far > 4) & (sb[..., 1] * hue[1] + sb[..., 2] * hue[2] > .7 * far * np.hypot(*hue[1:]))
        seen = np.median(sa[alike], 0)
        if np.abs(seen - hue).max() < 3:
            continue
        beside = nd.binary_erosion(on["figure"] & true & ~area, iterations=3) & near(one, 40)
        if (np.linalg.norm(sa[beside] - hue, axis=-1) < 7).sum() > max(150, .05 * beside.sum()):
            continue                                                 # right beside it lies the same already: a grey plate does not follow the blue coat under it
        # the range from its darkest to its lightest place becomes that of the original cloth
        step = np.clip(seen - hue, (-10, -22, -22), (10, 22, 22)) + (sb[one] - hue) * (np.clip((sa[alike].std(0) + 1) / (sb[one].std(0) + 1), .5, 1.2) - 1)
        field = np.zeros_like(b)
        field[one] = step
        out[one] += (blur(field, 2) / np.maximum(blur(one.astype("float32"), 2)[..., None], .05))[one]
        told[f"cloth {i}"] = [round(float(v), 1) for v in step.mean(0)]
    return out, told


def put_back(new, cur, front):
    """a few pixels changed at the rim of a hand or the face get their old colour and cost no drawing; more of them stay, for the count to see"""
    touched = (np.abs(new - cur).max(-1) > 0) & front
    return np.where(touched[..., None], cur, new) if touched.sum() < .002 * front.sum() else new


def joined(cur, new, off, front, reach=None, mark=None):
    """(the picture with a drawing joined into it where a piece was, how much of each pixel is the drawing's, by how many pixels lines miss each other at the seam).
    With `mark` (bool, the piece in the drawing) also the drawing as it was fitted, and its mark there"""
    was, now = (np.clip(v, 0, 255).round().astype("uint8") for v in (cur, new))
    now = now if now.shape == was.shape else cv2.resize(now, was.shape[1::-1], interpolation=cv2.INTER_AREA)
    front = front & ~off
    cast = layer_paint.thrown_on_things(was, [now], [off], [0], [front]) & ~off & ~front
    if reach:                                                        # a drawing made apart differs all over: only beside the place is that a shadow
        cast &= near(off, reach)
    flat = Image.fromarray
    if mark is not None:                                             # it travels in the lowest step of the opacity
        now = np.dstack([now, np.where(mark, 255, 254).astype("uint8")])
    res, fitted, share, said = draft_join.join(flat(was), flat(now), exclude=flat(off), neighbours=flat(front), goes_too=flat(cast) if cast.any() else None)
    apart = said["line_border_error_px"]
    res, share = np.array(res.convert("RGB")).astype("float32"), 1 - np.asarray(share).astype("float32") / 255
    res[front], share[front] = was[front], 0                         # the join makes a soft edge there: what stays here stays to the pixel
    if mark is None:
        return res, share, apart if isinstance(apart, float) else 0
    return res, share, apart, np.asarray(fitted)[..., :3], np.asarray(fitted)[..., 3] == 255


def lifted(cur, res, off, front, u):
    """(the piece with a clean edge, the shadow it threw as a layer that multiplies, or None), from the picture before and after it was taken off"""
    was, now = (np.clip(v, 0, 255).round().astype("uint8") for v in (cur, res))
    cast = layer_paint.thrown_on_things(was, [now], [off], [0], [front]) & ~off & ~front
    got = layer_rounds.lift(was, now, [{"name": "piece", "mask": off}], [], went=cast)
    if not got["lifted"]:
        return np.dstack([was, off * np.uint8(255)]), None
    rgba = got["lifted"][0]["rgba"].copy()
    rgba[~near(off, 3 * u) | front] = 0                              # farther off only the cloth beneath was drawn anew
    return rgba, next((s["rgba"] for s in got["shades"] if s["blend"] == "multiply"), None)


def gaps_in(was, bare, piece, ground, u):
    """where the marked piece shows what lies behind it: the picture without the piece is the same there, and a true edge runs round it. Cloth that fades into a ground of its own colour has none"""
    drift = (was.astype("float32") - bare) * ground[..., None]       # two pictures that were made apart differ in their ground
    bare = (bare + blur(drift, 40 * u) / (blur(ground.astype("float32"), 40 * u)[..., None] + .02)).clip(0, 255).round().astype("uint8")
    lb, k = nd.label(layer_matte.see_through(was, bare, piece))
    out, seen, off = piece & False, was.astype("int16"), np.abs(was - bare.astype("int16")).max(-1)
    for i, at in enumerate(nd.find_objects(lb), 1):
        at = tuple(np.s_[max(0, s.start - 4):s.stop + 4] for s in at)
        one = lb[at] == i
        deep, beside = nd.distance_transform_edt(one), nd.distance_transform_edt(~one)
        by = nd.distance_transform_edt(~((deep > 0) & (deep <= 2)), return_distances=False, return_indices=True)
        rim = (beside >= 2) & (beside <= 3) & piece[at]
        if rim.any() and np.median(off[at][one]) < 6 and np.median(np.abs(seen[at] - seen[at][tuple(by)]).max(-1)[rim]) >= 8:
            out[at] |= one
    cloth = was.max(-1) >= layer_matte.LINE
    return out & ~(~cloth & near(piece & ~out & cloth, 5 * u))       # its outline can lie on that of the cloth beneath


def beneath(was, bare, work, own, u):
    """in open work, as fringe, lace or net, where the thing behind it shows between the strands: nearer to its colour in any light than to that of the piece.
    `work`: the open work, `own`: the closed part of the piece. The caller names the open work: from the colours alone a white band over a white shirt would be a hole too"""
    if not work.any():
        return work & False
    cloths, seen = item_tone.colours(np.dstack([was, (own & ~near(work, 3 * u)) * np.uint8(255)])), was.astype("float32")
    if not len(cloths):
        return work & False
    def miss(colour, low, high):
        light = ((seen * colour).sum(-1) / np.maximum((colour * colour).sum(-1), 1)).clip(low, high)
        return np.linalg.norm(seen - light[..., None] * colour, axis=-1)
    behind = cv2.GaussianBlur(bare, (0, 0), 2 * u).astype("float32")
    shown = work & (miss(behind, .1, 1.4) < np.min([miss(np.float32(c), .1, 1.4) for c in cloths], 0) + 4)
    shown |= work & (seen.max(-1) < .42 * np.median(seen[own].max(-1)))      # the deep shade between two strands is nobody's thread
    lb, _ = nd.label(shown, np.ones((3, 3)))
    return shown & (np.bincount(lb.ravel())[lb] >= 8 * u ** 2)


def cover_of(piece, front, u):
    """what hangs before a piece and not free beside it: the parts of `front` that cross the space between its two sides"""
    between = np.maximum.accumulate(piece, 1) & np.maximum.accumulate(piece[:, ::-1], 1)[:, ::-1]
    rows = np.flatnonzero(piece.any(1))                              # below a piece can be nothing: an arm runs on over the hem
    between &= np.maximum.accumulate(piece, 0) & (np.arange(len(piece)) <= (rows[-1] if len(rows) else -1))[:, None] | near(piece, 6 * u)
    lb, count = nd.label(front & ~piece)
    if not count:
        return front & False
    share = nd.mean(between, lb, range(1, count + 1))
    size = nd.sum(between, lb, range(1, count + 1))
    return np.isin(lb, 1 + np.flatnonzero((share >= item_opened.ACROSS) & (size > 60 * u ** 2)))


def alone_words(x, view):
    """the piece without its wearer, said as it looks. `alone` of the layer: what the caller says of its sleeves, holes and inside"""
    said = x.get("alone") or ""
    said = said if isinstance(said, str) else " ".join(filter(None, (said.get("all"), said.get(view))))
    return (f"Only {x['say']} is left in the picture, in exactly the same place, size and view, keeping its shape as if an invisible person wore it. "
            f"{said}{' ' if said else ''}No person, no head, no arms, no hands, no legs and no other clothes: plain light grey background all around it. "
            "Same colours, same lines, same style.")


def inside_words(x, view):
    """the finished piece with its inside. `inside` of the layer: what the caller says one sees there, for all views or one; none, no drawing"""
    said = x.get("inside") or ""
    said = said if isinstance(said, str) else said.get(view) or said.get("all") or ""
    return said and (f"{x['say'][:1].upper()}{x['say'][1:]} is worn by nobody. Through its opening one now sees its inside: {said.rstrip('.')}. "
                     "Everything that is already there stays exactly as it is: same place, same size, same view, same front, same colours, same lines, same style. "
                     "No person, no mannequin, no other clothes. Plain light grey background around it.")


def opening(piece, figure, u):
    """where the wearer filled an opening of a piece: between its two front edges, in the neck, in the end of a wide sleeve. Beside it, as between sleeve and body, was ground and not the wearer"""
    across = np.maximum.accumulate(piece, 1) & np.maximum.accumulate(piece[:, ::-1], 1)[:, ::-1]
    r = round(22 * u)
    small = lambda m: cv2.morphologyEx(np.pad(m, r + 1).astype("uint8"), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))[r + 1:-r - 1, r + 1:-r - 1] > 0
    gap = nd.binary_opening((across & figure | small(piece) & near(figure & ~piece, 4 * u)) & ~piece, iterations=2)
    lb, k = nd.label(gap)
    over = np.maximum.accumulate(piece[::-1], 0)[::-1]
    for i, at in enumerate(nd.find_objects(lb), 1):                  # what is wider than high, with nothing of the piece below it, is a curved hem
        one = lb[at] == i
        gap[at] &= ~(one & (one.sum() <= 200 * u ** 2 or one.shape[1] > one.shape[0] and over[at][one].mean() < .5))
    lb, k = nd.label(~piece & across & ~gap)                         # between the legs is ground, but from gap to gap it is the same opening
    for i, at in enumerate(nd.find_objects(lb), 1):
        at = tuple(np.s_[max(0, s.start - 1):s.stop + 1] for s in at)
        one = lb[at] == i
        sides = one & ~np.roll(one, 1, 1), one & ~np.roll(one, -1, 1)
        if all((np.roll(gap[at], d, 1) & side).sum() > .7 * side.sum() for d, side in zip((1, -1), sides)):
            gap[at] |= one
    return gap


def in_opening(piece, gap, u):
    """the small parts of a piece that lie in its opening, on most sides next to it, also where a thin line still holds them"""
    lb, k = nd.label(nd.binary_opening(piece, iterations=max(1, round(4 * u))))
    size, out = np.bincount(lb.ravel(), minlength=k + 1), piece & False
    for i in range(1, k + 1):
        part = near(lb == i, 3 * u) & piece
        ring = near(lb == i, 4 * u) & ~near(lb == i, 2 * u)
        if size[i] < .5 * size[1:].max() and (ring & near(gap, u)).sum() > .6 * ring.sum():
            out |= part & ~near(np.isin(lb, 1 + np.flatnonzero(size[1:] >= .5 * size[1:].max())), 2 * u)
    return out


def armless_words(x):
    """the same view, only the arm before the piece is gone: it keeps the place exactly, but a sleeve of another garment can leave a stub"""
    return (f"Remove the forearm, the hand and everything on them that hang before {x['say']}. Where they were, {x['say']} is seen whole, running on without a break, "
            "with its own lines and edge. Keep the rest of the picture identical.")


def filled(mark, piece, cover):
    """how much of the space between the sides of a piece that its cover took is the piece now"""
    sides = np.maximum.accumulate(piece, 1) & np.maximum.accumulate(piece[:, ::-1], 1)[:, ::-1] & cover
    return round(float((mark & sides).sum() / max(1, sides.sum())), 3)


def worn(rgba, shade, bare, dressed, made):
    """a whole piece put back on the figure without it. What hung before the made part, with its shade, stays in front"""
    on = lambda under, v: under * (1 - v[..., 3:] / 255) + v[..., :3] * (v[..., 3:] / 255)
    if shade is not None:
        a = shade[..., 3:] / 255
        bare = bare * (1 - a + a * shade[..., :3] / 255)
    front = near(made & (rgba[..., 3] > 200) & (np.abs(dressed - rgba[..., :3]).max(-1) > 24), 1.5)
    return np.where(front[..., None], dressed, on(bare, rgba.astype("float32")))


def laid_on(pic, mark, piece, cover):
    """(a piece drawn alone, its mark) in the place and size of the seen piece, without its ground: a drawing alone often fills the sheet more"""
    ground = np.median(pic[mark < 8], 0) if (mark < 8).any() else np.full(3, 190.)
    plain, _ = nd.label((np.abs(pic - ground).max(-1) < 32) | (mark < 8))
    away = np.unique(plain[mark < 8])
    free = np.where(np.isin(plain, away[away > 0]), 0, mark).astype("uint8")
    if (free > 127).sum() > .7 * (mark > 127).sum():                 # more than a rim is no ground: a pale piece on a pale sheet
        mark = free
    if not (mark > 127).any():
        return pic, mark
    box = lambda m: [(v[0], v[-1] + 1) for v in (np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0)))]
    (y0, y1), (x0, x1) = box(piece)
    (v0, v1), (u0, u1) = box(nd.binary_opening(mark > 127, iterations=2) if nd.binary_opening(mark > 127, iterations=2).any() else mark > 127)
    sy, sx = (y1 - y0) / (v1 - v0), (x1 - x0) / (u1 - u0)
    if not (.6 < sy < 1.6 and .6 < sx < 1.6 and .7 < sy / sx < 1.43):
        return pic, mark
    to, size = np.float32([[sx, 0, x0 - sx * u0], [0, sy, y0 - sy * v0]]), mark.shape[::-1]
    laid = cv2.warpAffine(mark, to, size, flags=cv2.INTER_LINEAR)
    if fits_seen(piece, laid > 127, cover) <= fits_seen(piece, mark > 127, cover) + .02:
        return pic, mark
    return cv2.warpAffine(pic.astype("float32"), to, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=[float(v) for v in ground]).clip(0, 255), laid


def fits_seen(piece, mark, cover):
    """how well a piece drawn alone lies on what was seen of it: 1 the same outline outside of the cover"""
    mark = mark & ~cover
    return round(float((mark & piece).sum() / max(1, (mark | piece & ~cover).sum())), 3)


def left_alone(cur, pic, claim):
    """what of a mark lies on other cloth that the drawing left as it was: that is no part of the piece"""
    lb, k = nd.label(claim)
    same = nd.mean(np.abs(blur(cur, 1) - blur(pic, 1)).max(-1) < 24, lb, range(1, k + 1)) if k else []
    return near(np.isin(lb, 1 + np.flatnonzero(np.asarray(same) >= .5)), 2) & (pic.max(-1) >= 40) if k else claim      # a black line there can be its own


def fitted(rgba, pic, mark, cover, u):
    """a piece drawn alone, with its soft mark, joined to the lifted piece: what `joined` gives. Its overall tone is led to what was seen"""
    was, same = rgba[..., :3] * (rgba[..., 3:] / 255) + 190 * (1 - rgba[..., 3:] / 255), (rgba[..., 3] == 255) & (mark > 250) & ~near(cover, 12 * u)
    if same.sum() > 200:                                             # a drawing that is lighter all over is no shadow that left
        step = rgba[..., :3].astype("float32") - pic
        usual = np.median(step[same], 0)
        same = (same & (np.abs(step - usual).max(-1) < 24)).astype("float32")      # its slow drift too, led on over the place the cover hid
        pic = pic + ((blur(step * same[..., None], 40 * u) + .02 * usual) / (blur(same, 40 * u)[..., None] + .02)) * (mark[..., None] / 255)
    return joined(was, pic, near(cover, 3 * u), cover & False, 15 * u, mark > 127)


def made_whole(rgba, draft, res, share):
    """(the lifted piece with what its cover hid of it, which pixels are made). draft: the piece drawn alone, cut out. What was seen stays as it was painted, but for the shade the cover threw on it"""
    new = share > .5
    both = ((rgba[..., 3] == 255) | new) & (draft[..., 3] == 255) & (share > 0)
    out = np.where(new[..., None], draft, rgba)
    out[both, :3] = res[both].round()
    held = out[..., 3] > 0
    out[held & ~touching(held, rgba[..., 3] > 127), 3] = 0           # what hangs on nothing that was seen came along with the drawing
    return out, new & (draft[..., 3] > 127)


def settle(cur, old, new, fresh, x, over, more=None, true=None, other=None, dummy=None, inside=None, trunk=None, hold=None, neck=None):
    """(picture, labels, removed, allowed, facts, pieces still there). old and fresh are the labels of cur and new (0..255)"""
    h, w = cur.shape[:2]
    on = {n: m > 127 for n, m in old.items()}
    off = np.any([on[p] for p in x["parts"] if p in on], 0)
    lost = off.sum() < 60
    if more is not None:
        off |= more
    front = np.any([on[p] for p in over if p in on and p not in x["parts"] and p not in x.get("shows", [])] or [np.zeros((h, w), bool)], 0)
    if x.get("kind") == "hair":                                      # skin goes over into skin: no hard edge along the hairline
        front = nd.binary_erosion(front & ~near(off, 1), iterations=9)      # and the face as it is found contains the beard
    if hold is not None:                                             # below the collar line all but the hair itself stays, whatever was drawn
        front = front | hold & on["figure"] & ~near(off, 6)
    holes = nd.binary_fill_holes(nd.binary_closing(np.pad(off, 9), iterations=3))[9:-9, 9:-9] & ~off
    lb, _ = nd.label(holes)
    off = (off | holes & (np.bincount(lb.ravel())[lb] < 2600)) & ~front
    worn = on["figure"] | off | front                               # a loop that hangs free is not always in the mark of the figure: without it its end counted as ground and came back
    keep = worn & ~near(off, 6)
    if keep.sum() < 2000:
        keep = worn
    m, also, facts = peel_match.align(cur, new, keep)
    now = {n: also(v) > 127 for n, v in fresh.items()}
    body = now["figure"].copy()
    for n in now:
        if n not in x["parts"]:
            body |= now[n]
    # the overall tone of the drawing is led to the picture where neither changed
    a, b = lab(cur), lab(m)
    far = np.abs(blur(a - b, 1.5)).max(-1)
    small = x.get("kind") == "hair"                                  # on a head everything is close together: its own width is the measure
    face = np.flatnonzero(on["face"].any(0)) if small and "face" in on else []
    unit = max(2, round((face[-1] - face[0]) / 36)) if len(face) else 3
    same = (~near(off, 10) & (far < 12)).astype("float32")
    b = b + blur((a - b) * same[..., None], 25) / (blur(same, 25)[..., None] + .02)
    if small:                                                        # skin beside the layer leads the new skin, so that no two tones meet
        step = blur(a - b, 1.5)
        skin = on["face"] & ~near(off, unit) if "face" in on else on["figure"] & ~near(off, unit)
        least = [.8 * np.percentile(v[skin][:, 0], 65) if skin.any() else 0 for v in (a, b)]
        lit = [(v[..., 0] > k) & (np.hypot(v[..., 1], v[..., 2]) > 5) for v, k in zip((a, b), least)]      # a shadow says nothing about the skin
        same = on["figure"] & ~near(off, unit) & (np.abs(step).max(-1) < 24) & lit[0] & lit[1]
        if same.sum() > 200:
            usual, same = np.median(step[same], 0), same.astype("float32")
            b = b + (blur((a - b) * same[..., None], 3 * unit) + .15 * usual) / (blur(same, 3 * unit)[..., None] + .15)
    far = np.abs(blur(a - b, 1.5)).max(-1)
    there = off & False
    if dummy is not None:                                            # the body is the accepted one, whatever the drawing made of it
        want, m_ = lab(dummy[0]), dummy[1]
        there = m_ & near(off, 80) & (np.hypot(b[..., 1], b[..., 2]) < 11) & (np.abs(blur(b[..., 0], 2) - want[..., 0]) < 24)
        for p, v in now.items():
            if p not in ("figure", "face", "hand", *x["parts"]):
                there &= ~near(v, 1)
        there = nd.binary_opening(nd.binary_closing(there, iterations=4) & m_, iterations=4)
        t = np.clip((nd.distance_transform_edt(there) - 2) / 4, 0, 1)[..., None]
        b = (b * (1 - t) + want * t).astype("float32")
        body |= there
        named = np.any([v for p, v in now.items() if p != "figure" and p not in x["parts"]] or [off & False], 0)
        grey = (np.hypot(b[..., 1], b[..., 2]) < 9) & (np.abs(b[..., 0] - np.median(want[..., 0][m_])) < 11)
        clear = lab(bare_ground(cur, worn))
        stray = near(off, 30) & ~near(m_, 1) & ~near(named, 1) & ~front & grey & (np.abs(b - clear).max(-1) > 3)
        stray = near(nd.binary_opening(stray, iterations=2), 3) & ~near(m_, 1) & ~named & ~front
        if inside is not None:
            stray &= ~inside                                         # the body itself, where laid-in cloth was drawn a little shorter
        b = np.where(stray[..., None], clear, b).astype("float32")   # grey that grew beside the accepted body
        body &= ~stray
        far = np.abs(blur(a - b, 1.5)).max(-1)
    # words find too much: a belt also answers to "straps". What another layer claims and the drawing left alone stays there
    found = off.copy()
    quiet = nd.binary_opening(far < 8, iterations=3)
    for p, claim in on.items():
        if p in ("figure", *x["parts"], *over) or claim.sum() > 2 * found.sum():
            continue
        lb, k = nd.label(found & claim)
        for i in range(1, k + 1):
            one = lb == i
            if (quiet & one).sum() > .1 * one.sum():
                off &= ~(one & near(quiet & one, 3))
    off = nd.binary_opening(off, iterations=1) if (off != found).any() else off
    # and too little: what the drawing took away beside it, or in the same colour elsewhere, belongs to the layer as well
    wide = nd.binary_closing(nd.binary_opening(far > 15, iterations=1), iterations=2) & worn & ~front
    strong = wide & ~off
    for other_work in (neck, hold):                                  # a neck that got its skin and what was put back below the collar are no hair, however grey
        strong &= ~other_work if other_work is not None else True
    tight = x.get("kind") != "hair" and not x.get("bare")            # a piece that lies on other clothes: nothing but its own place is drawn anew
    rim = max(4, round(9 * surface.scale(worn)))
    for p, claim in on.items():
        if p not in ("figure", *x["parts"], *over) and claim.sum() <= 2 * found.sum():
            strong &= ~claim
    first = off.copy()
    cast = off & False
    if off.sum() > 60 and not small:                                 # the shadow under a piece that hung free goes with it, though it is dark cloth and not of its colour
        dark = near(off, 3 * rim) & wide & ~off & (b[..., 0] - a[..., 0] > 20)
        for p, claim in on.items():
            if p not in ("figure", *x["parts"], *over) and (claim & ~near(off, 3 * rim)).sum() > 400:
                dark &= ~claim | (a[..., 0] < np.median(a[..., 0][claim & ~near(off, 3 * rim)]) - 20)
        cast = touching(nd.binary_opening(dark, iterations=1), near(off, 3)) & dark
        cast = cast if cast.sum() < .5 * off.sum() else off & False
    if off.sum() > 60:
        tone = np.median(a[off], 0)
        strong &= np.abs(blur(a, 1) - tone).max(-1) < 24
        if tight:                                                    # cloth of another garment that only comes near the piece's colour is not the piece
            seen, mine = blur(a, 2), np.linalg.norm(blur(a, 2) - tone, axis=-1)
            for p, claim in on.items():
                if p not in ("figure", *x["parts"], *over) and (own := claim & ~near(found, 6)).sum() > 400:
                    strong &= ~(claim & (np.linalg.norm(seen - np.median(a[own], 0), axis=-1) < mine))
        lb, k = nd.label(nd.binary_closing(strong, iterations=2) & ~front)
        beside = np.unique(lb[near(off, 8)])
        for i, box in enumerate(nd.find_objects(lb), 1):
            one = lb[box] == i
            if tight and i not in beside and np.abs(np.median(b[box][one], 0) - tone).max() < 14:
                continue                                             # the same colour still: moved by the drawing, not taken off
            if tight and i in beside:                                # grey mail under a grey plate goes on beyond the change: it is taken along by a rim at most
                all_ = lb == i
                edge = near(all_, 8) & ~near(all_, 4) & ~near(off, 4) & ~front
                if edge.sum() > 20 and (np.abs(blur(a, 1)[edge] - tone).max(-1) < 24).mean() > .3:
                    one = one & near(first, rim)[box]
            if one.sum() > 40 and (i in beside or one.sum() > 150 and np.abs(np.median(a[box][one], 0) - tone).max() < 14):
                off[box] |= one
        off = nd.binary_closing(np.pad(off, 9), iterations=2)[9:-9, 9:-9] & ~front
        if tight:                                                    # its edge is no saw
            off = first | (blur(off, 4 * surface.scale(worn)) > .5) & ~front
    off = off | cast
    if tight and off.sum() > 60:                                     # a dark speck that hangs together with nothing of it is a fold or the shadow of something else
        lb, k = nd.label(near(off, 1))
        size, own = np.bincount(lb[off], minlength=k + 1), np.bincount(lb[first], minlength=k + 1)
        off &= ~((size < .01 * off.sum()) & (own == 0))[lb]
    # what may change: the layer, what it stood out with, what comes out beside it, and changes hanging together with it
    area = near(off, unit if small else 3)
    if small:                                                        # the layer's own shadow lies below it
        area |= np.any([np.roll(off, k * unit, 0) for k in range(1, 6)], 0) & on["figure"]
    area |= touching(worn & ~body & near(off, 60) & ~front, off)
    area |= touching(body & ~worn & near(off, 30), off)
    area |= touching(nd.binary_opening(far > 10, iterations=1) & near(off, 2 * unit if small else 14), off)
    if dummy is not None:
        area |= touching(there & (body | near(off, 80)), off)
        area |= near(off, 18) & ~worn & ~near(worn & ~off, 2)        # the shadow of the layer on the ground
    if neck is not None:                                             # drawn anew on purpose: the neck under hair, the seam at an old hem
        area |= neck & ~front
    area = nd.binary_closing(np.pad(area, 9), iterations=3)[9:-9, 9:-9] & ~front
    res = cur
    if tight:                                                        # the shared join finds the seam and the light, and takes the piece's own shade along
        res, soft, facts["seam_apart"] = joined(cur, new, off, front)
        area = soft > .5
        soft = soft[..., None]
    else:
        soft = np.clip(1 - nd.distance_transform_edt(~area) / (2 * unit if small else 7), 0, 1) * ~front
        soft = np.where(area, 1, soft * soft * (3 - 2 * soft))[..., None]
    tinted = {}
    if not tight:
        q = b
        if true is not None:
            drawn = {n: v & area for n, v in now.items() if n not in (*x["parts"], *x.get("shows", []), "hand", "face")}      # a hand was a glove before
            q, tinted = even(b, area, drawn, a, true, {n: v for n, v in on.items() if n not in x["parts"]}, other)
        q = cv2.cvtColor(q.astype("float32"), cv2.COLOR_LAB2RGB) * 255
        res = np.where(soft > 0, cur * (1 - soft) + q * soft, cur).clip(0, 255).round()
    allowed = soft[..., 0] > 0
    facts["strange"] = 0
    if tight:
        new_ = np.zeros_like(off)                                    # a garment that was mostly hidden has nothing beside it to be like
        for n, v in now.items():
            if n in on and n not in ("figure", *x["parts"]) and (on[n] & ~off).sum() < 60 + .25 * v.sum():
                new_ |= v
        facts["strange"] = round(surface.strange(cur, res, near(off, rim) & area & ~new_ & ~front, body, on["figure"] & ~near(off, rim) & ~front)[0], 3)
    res = put_back(res, cur, front)
    # labels of the new picture: drawn ones where it was redrawn, the old ones elsewhere
    row = {n: np.where(area, now.get(n, np.zeros((h, w), bool)), on[n] & ~off) for n in old if n not in x["parts"]}
    row["figure"] = np.where(area, body, worn & ~off)
    kept = nd.binary_erosion(worn & ~area, iterations=3)
    inner = nd.binary_erosion(off if off.sum() > .15 * found.sum() else found, iterations=3) & (far < 6)
    for p in x["parts"]:
        inner &= np.any([now[p] for p in x["parts"] if p in now] or [inner], 0)
    r = lab(res)
    others = np.any([v for n, v in row.items() if n != "figure"] or [np.zeros((h, w), bool)], 0)
    out = nd.binary_erosion(row["figure"] & off & ~near(others, 4), iterations=3)
    rest = nd.binary_opening((np.abs(blur(r - b, 1.5)).max(-1) > 15) & worn & ~front & ~near(off, 4), iterations=2)
    if off.sum() > 60:                                               # still there and in the colour of the layer, though the drawing has it no more
        rest &= np.abs(blur(r, 1) - np.median(a[off], 0)).max(-1) < 14
        for p, claim in on.items():                                  # a brown belt the drawing moved is no rest of a brown strap
            if p not in ("figure", *x["parts"]) and claim.any() and np.abs(np.median(a[claim], 0) - np.median(a[off], 0)).max() < 24:
                rest &= ~near(claim & ~found, 2)
    still = np.any([now[p] for p in x["parts"] if p in now] or [np.zeros((h, w), bool)], 0) & (far < 7) & worn & ~front & ~area
    for p in {*on, *now}:                                            # the same words find it again where nothing was changed
        if p not in ("figure", *x["parts"], *over):
            for claim in (on.get(p), now.get(p)):
                if claim is not None and claim.sum() <= 2 * found.sum():
                    still &= ~near(claim, 3)
    still = nd.binary_opening(still, iterations=2)
    ground, deep = ~near(worn, 40), nd.binary_erosion(worn, iterations=14)
    empty, was = ((np.abs(v - np.median(v[ground], 0)).max(-1) < 7 if ground.sum() > 500 else np.zeros((h, w), bool)) for v in (b, a))
    hole = nd.binary_opening(empty & area & deep, iterations=4)
    if nd.binary_opening(was & deep & ~near(area, 3), iterations=4).sum() > LIMITS["hole"] * worn.sum():
        hole = true_holes(hole, b, np.median(b[ground], 0))                           # the cloth itself is as light as the ground
    if dummy is not None:                                            # between arm and trunk it may be empty
        hole &= dummy[1] & ~there                                     # and a lit dummy is almost as light as the ground
    if inside is not None:                                           # the ground may show beside the accepted body, never in it
        hole &= nd.binary_erosion(inside, iterations=12) & (~body | bool(x.get("flat")))      # a flat layer's outline was not looked for anew
    hole &= nd.binary_fill_holes(nd.binary_closing(np.pad(body & ~hole | front, 40), iterations=30))[40:-40, 40:-40]
    grown = nd.binary_opening((np.abs(r - np.median(b[~near(worn, 40)], 0)).max(-1) > 14) & ~near(worn, 8), iterations=2) if (~near(worn, 40)).sum() > 500 else worn & False
    grown &= near(np.abs(blur(r - a, 1)).max(-1) > 6, 2)             # uneven light on the ground was there before
    gone = []                                                        # a layer the words swallowed must be left alone
    for p, claim in on.items():
        if p not in ("figure", *x["parts"], *x.get("shows", []), *(["face"] if small else [])) and claim.sum() > 400:
            inside = (claim & found).sum()
            if inside > .4 * claim.sum() and inside < .7 * (claim | found).sum() and (far[claim & found] > 12).mean() > .25:
                gone.append(p)
    # how much the drawing altered the face; it is not taken over there, but the skin beside it comes from the same hand
    skin = nd.binary_erosion(on["face"] & ~near(off, 6), iterations=3) if x.get("kind") == "hair" and "face" in on else off & False
    if x.get("kind") == "hair":
        facts["busy"] = busy(res, off & row["figure"])
    elif not x.get("bare"):
        facts["old_lines"] = old_lines(cur, res, off, figure=on["figure"])
        facts["edge_seen"] = surface.edge_seen(res, [area] if area.mean() < .6 else [], row["figure"] & ~front, surface.scale(worn))
        cloths = [(row[n], on[n] & ~near(off, 6) & ~front) for n in on if row.get(n) is not None and n not in ("figure", "face", "hand", *over)]
        facts["tint"] = round(float(surface.tinted(lab(res), a, off & row["figure"] & ~front, nd.binary_erosion(off, iterations=2), cloths, surface.scale(worn)).sum() / max(1, (off & row["figure"] & ~front).sum())), 3)
        facts["skin_between"] = round(float(skin_between(cur, res, old, row, off, x, over).sum() / max(1, off.sum())), 3)
    # what was seen beside the piece and is ground now: a sleeve end or a hem the drawing made narrower
    facts["shrunk"] = round(float(nd.binary_opening(worn & ~off & ~front & ~row["figure"], iterations=max(2, round(3 * surface.scale(worn)))).sum() / worn.sum()), 4)
    facts |= dict(
        face_altered=round(float((far[skin] > 9).mean()), 3) if skin.sum() > 200 else 0,
        still_px=int(still.sum()), colour_led=tinted, grown=0 if x.get("bare") else round(float(grown.sum() / worn.sum()), 4), hole=round(float(hole.sum() / worn.sum()), 4), also_gone=gone, strayed=round(float((wide & ~near(off, 14)).sum() / worn.sum()), 4), leftover=round(float(rest.sum() / max(1, off.sum())), 3), lost=bool(lost), moved=round(float((far[kept] > 14).mean()) if kept.any() else 0, 3),
        left=round(float(inner.sum() / max(1, off.sum())), 3),
        beyond=round(float((body & ~near(worn, 12) & ~(dummy[1] if dummy is not None else body & False)).sum() / worn.sum()), 4),
        coloured=round(float((np.hypot(r[..., 1], r[..., 2])[out] > 12).mean()), 3) if x.get("bare") and out.sum() > 400 else 0,
        foreign=foreign(r, off & row["figure"], near(off, 40) & ~near(off, 4) & row["figure"] & ~near(front, 4)) if x.get("flat") else 0,
        outside_changed=int((np.abs(res - cur).max(-1) > 0)[~allowed].sum()),
        kept_part_changed=int(((np.abs(res - cur).max(-1) > 0) & front).sum()),
        removed_px=int(off.sum()), changed_px=int(allowed.sum()))
    if (x.get("shows") or x.get("glove") and dummy is not None) and off.sum() > 400 * surface.scale(worn) ** 2:
        if x.get("shows"):
            out = np.any([now[p] for p in x["shows"] if p in now] or [off & False], 0) & body
        else:                                                        # the grey hand of the dummy; cloth of the leg behind it is no hand
            tone, seen = np.median(lab(dummy[0])[dummy[1] & near(off, 40)], 0) if (dummy[1] & near(off, 40)).any() else np.zeros(3), lab(res)
            out = body & (np.abs(seen[..., 0] - tone[0]) < 15) & (np.hypot(seen[..., 1], seen[..., 2]) < 12)
        facts["shown"] = round(float((out & off).sum() / off.sum()), 3)
    return res, row, off, allowed, facts, still


def foreign(tones, place, round_it):
    """the share of the place of a flat layer in a colour that no cloth around it has: the drawing put another thing there"""
    from scipy.spatial import cKDTree
    if place.sum() < 400 or round_it.sum() < 400:
        return 0
    away = cKDTree(tones[round_it][::7, 1:]).query(tones[place][:, 1:])[0]
    return round(float((away > 8).mean()), 3)


def true_holes(hole, pic, tone):
    """on cloth as light as the ground only what has an edge round it, or is as calm and as light as the ground; shine fades out softly"""
    step = np.hypot(*(nd.gaussian_filter(pic[..., 0], 1, order=o) for o in ((0, 1), (1, 0))))
    calm = nd.binary_opening(hole & (step < .15) & (np.abs(pic - tone).max(-1) < 2.5), iterations=4)
    lb, k = nd.label(hole)
    out = np.zeros_like(hole)
    for i in range(1, k + 1):
        one = lb == i
        if (calm & one).sum() > 300 or np.median(step[near(one, 3) & ~nd.binary_erosion(one, iterations=1)]) > 3:
            out |= one
    return out


def trim(res, lbl, off, allowed, old, plain, names, u):
    """(picture, labels, allowed): what a piece stood out with goes with it, and its place gets the names of what lies beside it"""
    on = lambda v: v if v.dtype == bool else v > 127
    lbl, reach = {p: on(v).copy() for p, v in lbl.items()}, near(off, 9 * u)
    empty = on(old["figure"]) & ~names["figure"] & reach
    if empty.any():
        edge = near(empty, 2 * u) & ~empty & reach                   # the outline of the new edge
        ghost = near(empty, 5 * u) & ~names["figure"] & reach        # the softened rim of the old outline lies just outside it
        drawn = near(lbl["figure"], 2 * u) if "figure" in lbl else reach      # where the drawing shows the ground already, nothing of the other outline is laid in
        soft = (np.where(empty | ghost, 1, np.clip(blur(edge, .7 * u), 0, 1) * edge) * drawn)[..., None]
        res = (res * (1 - soft) + plain * soft).round()
        allowed = allowed | (soft[..., 0] > 0)
        lbl = {p: v & ~empty for p, v in lbl.items()}
    bare = off & lbl["figure"] & ~np.any([v for p, v in lbl.items() if p != "figure"] or [off & False], 0)
    for p, v in names.items():
        if p != "figure" and (v & bare).any():
            lbl[p] = lbl.get(p, off & False) | v & bare
    return res, lbl, allowed


def astray(pic, old, x, over):
    """places of the piece that carry the mark of another thing: dark cloth between the strands of white hair, slivers of a collar's mark. They are small,
    touch the piece and have its colour; with the wrong mark they would stay as scraps when the piece goes"""
    off, fig = np.any([old[p] > 127 for p in x["parts"] if p in old], 0), old["figure"] > 127
    out, c, u, most = off & False, blur(lab(pic), 1), surface.scale(fig), .005 * fig.sum()
    for p, m in old.items():
        m = m > 127
        if p in ("figure", "face", "hand", *x["parts"]) or m.sum() < 200 * u * u:
            continue
        by = off & near(m, 20 * u)
        if by.sum() < 60 * u * u:
            continue
        own, mine = np.median(c[m], 0), np.median(c[by], 0)
        lb, k = nd.label(m)
        size = np.bincount(lb.ravel())[1:]
        odd = np.isin(lb, 1 + np.flatnonzero(size < min(most, .12 * size.max())))
        if np.linalg.norm(own - mine) > 24:
            odd |= nd.binary_opening(m & near(off, 25 * u) & (np.linalg.norm(c - mine, axis=-1) < .6 * np.linalg.norm(c - own, axis=-1)), iterations=1)
        lb, k = nd.label(odd)
        meets = np.unique(lb[near(off, 2) & odd])
        out |= np.isin(lb, [i for i in meets if i and (lb == i).sum() < most])
    return out


def loose_ends(pic, lbl, ground, by, over):
    """what is left lying about where a piece came off: smaller than half a percent of the figure, away from its outline and from every named piece. It becomes ground.
    returns (picture, labels, place)"""
    flag = {p: v if v.dtype == bool else v > 127 for p, v in lbl.items()}
    fig = flag["figure"]
    lb, k = nd.label(nd.binary_opening((np.abs(blur(pic, 1) - blur(ground, 1)).max(-1) > 16) & by, iterations=1) | fig)
    if k < 2:
        return pic, lbl, fig & False
    size = np.bincount(lb.ravel())
    size[0] = 0
    named = np.unique(lb[np.any([v for p, v in flag.items() if p != "figure" and (p in over or v.sum() > .005 * fig.sum())] or [fig & False], 0)])
    bad = np.isin(lb, [i for i in range(1, k + 1) if i != size.argmax() and size[i] < .005 * fig.sum() and i not in named]) & by
    if not bad.any():
        return pic, lbl, bad
    soft = np.clip(blur(near(bad, 2), 1) * 1.5, 0, 1)[..., None] * ~near(fig & ~bad, 1)[..., None]
    return pic * (1 - soft) + ground * soft, {p: v & ~bad for p, v in flag.items()}, soft[..., 0] > 0


def goes_on(one, off, u, reach=100):
    """does a long narrow piece run on into off when both its ends are drawn on, across what lies over it?"""
    y, x = np.nonzero(one)
    mid, at = np.array([y.mean(), x.mean()]), np.stack([y, x], 1)
    size, way = np.linalg.eigh(np.cov((at - mid).T))
    if len(y) < 20 or size[1] < 2.2 ** 2 * size[0]:                  # not long: it has no direction
        return False
    way = way[:, 1]
    far, wide = (at - mid) @ way, 2 * np.sqrt(max(size[0], 1))
    goal = near(off, .7 * wide)
    for end in (far.min(), far.max()):
        some = at[np.abs(far - end) < .3 * np.ptp(far)]              # a strap over a chest is bent: its end tells where it goes
        lean = np.linalg.eigh(np.cov((some - some.mean(0)).T))[1][:, 1] if len(some) > 20 else way
        lean = lean * np.sign(lean @ way or 1) * np.sign(end or 1)
        tip = some.mean(0) + lean * ((some - some.mean(0)) @ lean).max()
        for k in np.arange(0, reach * u, 2.):
            a, b = np.round(tip + k * lean).astype(int)
            if 0 <= a < len(off) and 0 <= b < off.shape[1] and goal[a, b]:
                return True
    return False


def off_the_arms(marks, arms, x, over):
    """{view: the marks of a flat piece without what lies on an arm}: a ring round a sleeve has the straps' colour and is found by their word, yet it is
    no part of them and stays. What is worn on the arms, or runs on to them from the trunk in the front or the back view, keeps all of it."""
    mine, on = {}, {}
    for a, old in marks.items():
        got = [old[p] > 127 for p in x["parts"] if p in old]
        if got and a in arms:
            mine[a] = np.any(got, 0)
            on[a] = mine[a] & arms[a]
    if not on or not x.get("flat") or sum(m.sum() for m in on.values()) > .5 * sum(m.sum() for m in mine.values()):
        return marks
    runs_on = []
    for a in {"000", "180"} & set(on):
        u = surface.scale(marks[a]["figure"] > 127)
        lb, k = nd.label(nd.binary_opening(on[a], iterations=max(1, round(2 * u))))
        parts, n = nd.label(nd.binary_opening(mine[a] & ~arms[a], iterations=max(1, round(2 * u))))
        trunk = np.isin(parts, [j for j in range(1, n + 1) if (parts == j).sum() > 150 * u * u])      # not the ring's own edge beside the arm's mask
        away = nd.distance_transform_edt(~trunk) if trunk.any() else np.full(trunk.shape, np.inf)
        for i in range(1, k + 1):
            one = lb == i
            if one.sum() > 150 * u * u and away[one].max() > 20 * u:     # no mere edge of what lies beside the arm
                runs_on.append((one & (away <= 3)).sum() / 3 > .6 * 2 * nd.distance_transform_edt(np.pad(one, 1)).max())      # over in its full width
    if runs_on and all(runs_on):                                     # one ring that hangs together with nothing tells what they all are
        return marks
    out = dict(marks)
    for a, ring in on.items():
        if not ring.any():
            continue
        ring = near(ring, 3) & mine[a] & near(arms[a], 3)
        old = {p: np.where(ring, 0, v).astype(v.dtype) if p in x["parts"] else v for p, v in marks[a].items()}
        rest = {p: (near(ring, 14) & arms[a] & ~ring & (v > 127)).sum() for p, v in old.items() if p not in ("figure", *x["parts"], *over)}
        if rest and max(rest.values()) > 0:                          # it belongs to the garment it sits on
            p = max(rest, key=rest.get)
            old[p] = np.where(ring, 255, old[p]).astype(old[p].dtype)
        out[a] = old
    return out


def more_of_it(pic, old, x, over, arm=None):
    """What no word found though it is plainly the same piece: its colour, broad, lying against it or running on into it, and small beside what was found.
    Only a piece with a colour of its own that its surroundings do not have can be told this way; a grey one cannot."""
    on = {n: m > 127 for n, m in old.items()}
    off = np.any([on[p] for p in x["parts"] if p in on] or [on["figure"] & False], 0)
    none, u = off & False, surface.scale(on["figure"])
    c = lab(pic)
    soft = blur(c, 1.2 * u)
    pick = soft[nd.binary_erosion(off, iterations=max(1, round(2 * u)))].astype("float32")
    if x.get("kind") == "hair" or len(pick) < 400 * u * u:
        return none
    cv2.setRNGSeed(1)
    _, own, mid = cv2.kmeans(pick, 3, None, (3, 30, .1), 3, cv2.KMEANS_PP_CENTERS)
    mid = [m for i, m in enumerate(mid) if (own == i).mean() > .15 and np.hypot(*m[1:]) > 9]
    ring = soft[near(off, 45 * u) & ~near(off, 4 * u) & on["figure"]]
    apart = lambda v: np.min([np.linalg.norm((v - m) * (.5, 1.3, 1.3), axis=-1) for m in mid], 0)
    if not mid or len(ring) < 100 or (apart(ring) > 13).mean() < .45:
        return none
    others = [p for p in on if p not in ("figure", *x["parts"]) and on[p].any()]      # what has a name and this colour is another thing
    named = np.any([on[p] for p in others if p in over or on[p].sum() < 1.5 * off.sum() or apart(np.median(c[on[p]], 0)) < 14] or [none], 0)
    if arm is not None:
        named = named | arm                                          # a ring round a sleeve is not the strap over the chest
    alike = nd.binary_opening((apart(soft) < 9) & on["figure"] & ~near(named, 2) & ~off, np.ones((3, 3)), iterations=max(2, round((2 if x.get("flat") else 4) * u)))
    lb, k = nd.label(alike)
    out, touch = none.copy(), near(off, 4 + 3 * u)
    for i, b in enumerate(nd.find_objects(lb), 1):
        one = lb[b] == i
        if one.sum() > (150 if x.get("flat") else 550) * u * u and one.sum() < .5 * off.sum() and ((touch[b] & one).any() or goes_on(lb == i, off, u)):
            out[b] |= one
    return near(out, 2) & on["figure"] & ~named if out.any() else none


def stands_out(old, x):
    """does the piece reach clearly beyond the line that joins the figure above and below it? A thick belt lies flat from the front and stands out in
    profile: there the figure gets another outline without it"""
    fig = old["figure"] > 127
    off, u = np.any([old[p] > 127 for p in x["parts"] if p in old] or [fig & False], 0) & fig, surface.scale(fig)
    if off.sum() < 60:
        return False
    rim = max(4, round(9 * u))
    gap = nd.distance_transform_edt(np.pad(off, 1)).max() + rim      # half of what is open without the piece
    r = int(np.clip(gap ** 2 / (2 * u), 1.2 * gap, 300 * u))         # a circle this wide dips less than u into it
    rest = np.pad(fig & ~near(off, rim), r + 2)
    if not rest.any():
        return False
    joined = nd.distance_transform_edt(nd.distance_transform_edt(~rest) <= r) > r
    return ((nd.distance_transform_edt(~joined)[r + 2:-r - 2, r + 2:-r - 2] > 5 * u) & off).sum() > 60 * u * u


def run_on(cur, old, x, over, inside=None, thin=()):
    """(picture, labels, removed) with the layer taken off and what lies beside it continued over its place.
    inside: the bare body in this view. A piece that stood off the figure leaves only as much cloth there as the clothes beside it stand off it."""
    on = {n: m > 127 for n, m in old.items()}
    off = np.any([on[p] for p in x["parts"] if p in on] or [on["figure"] & False], 0)
    front = np.any([on[p] for p in over if p in on and p not in x["parts"]] or [off & False], 0)
    holes = nd.binary_fill_holes(nd.binary_closing(np.pad(off, 9), iterations=3))[9:-9, 9:-9] & ~off
    lb, _ = nd.label(holes)
    off = (off | holes & (np.bincount(lb.ravel())[lb] < 2600)) & ~front
    figure, u = on["figure"] | off, surface.scale(on["figure"])
    rim = max(4, round(9 * u))
    gone, kept = near(off, rim) & ~front, figure & ~near(off, rim) & ~front
    stays = figure
    if inside is not None and not x.get("flat"):
        out = nd.distance_transform_edt(~inside)
        by = out[kept & near(off, 60 * u) & ~near(~figure, 2) | kept & near(off, 60 * u) & near(~figure, 4)]
        stays = figure & ((out <= max(5 * u, np.percentile(by, 85) if len(by) > 50 else 0)) | ~near(off, 1)) | inside & near(off, 1)
        stays = nd.binary_opening(nd.binary_closing(np.pad(stays, 20), iterations=max(1, round(4 * u))), iterations=max(1, round(5 * u)))[20:-20, 20:-20] & near(off, rim) | stays & ~near(off, rim)
        r = max(1, round(45 * u))                                    # the new outline runs smoothly from the cloth above to the cloth below, without a bite between them
        full = np.pad((stays | kept).astype("uint8"), 2 * r)
        full = cv2.morphologyEx(full, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))[2 * r:-2 * r, 2 * r:-2 * r] > 0
        stays |= full & figure & near(off, rim)
    beside = kept & ~np.any([on[p] for p in thin if p in on] or [off & False], 0)
    if beside.sum() < 400:
        beside = kept
    flat = nd.binary_opening(np.pad(stays, 40), np.ones((3, 3)), iterations=max(1, round(9 * u)))[40:-40, 40:-40]
    stays = stays & (flat | ~gone | near(kept, 2))                   # no thorns where a buckle stood out
    fill = gone & stays
    if fill.any() and (nd.distance_transform_edt(~beside)[fill] > .06 * surface.TALL * u).mean() > .1:
        raise ValueError("too much of it lies far from any surface that was seen")      # a whole jacket: what is under it cannot be guessed from beside it
    names = np.zeros(off.shape, int)
    rest = sorted((p for p in on if p not in ("figure", *x["parts"], *over)), key=lambda p: -on[p].sum())
    for i, p in enumerate(rest, 1):                                  # the smaller name says more
        names[on[p] & ~off] = i
    res = surface.go_on(cur, fill, beside, names)
    empty = gone & ~stays
    if empty.any():
        res = np.where((empty & ~near(kept, 1))[..., None], bare_ground(cur, figure), res)
    edge = kept & near(~figure, 1.6 * u)                             # a new outer edge gets the outline the figure has elsewhere
    line = fill & ~near(kept, 2) & near(~(figure & ~empty), 1.6 * u)
    if edge.sum() > 200 and line.any():
        soft = np.clip(blur(line, .7 * u), 0, 1)[..., None] * fill[..., None]
        res = res * (1 - soft) + np.median(cur[edge], 0) * soft
        jag = gone & near(line, 2.5 * u) & near(~(figure & ~empty), 2.5 * u)
        res = np.where(jag[..., None], blur(res, .9 * u), res)
    to = surface.whose(names, beside, fill, u)
    lbl = {p: on[p] & ~gone | fill & (to == i) for i, p in enumerate(rest, 1)} | {p: on[p] for p in over if p in on and p not in x["parts"]}
    lbl["figure"] = (on["figure"] | fill) & ~empty | front
    return res.round(), {p: v for p, v in lbl.items()}, off


def still_there(cur, pic, off, figure, beside, lines=True):
    """the spots of the piece's place where a drawing still shows it: as it was, darker, or as something that is nowhere beside it.
    lines=False: by its colour only. A crease between arm and trunk or the edge of the next plate lies in both pictures and is no rest"""
    u = surface.scale(figure)
    a, b = lab(cur), blur(lab(pic), 2 * u)
    core = nd.binary_erosion(off, iterations=max(1, round(2 * u)))
    was, by = surface.within(a, core if core.any() else off, 8 * u), surface.within(a, beside, 16 * u)      # the piece here, and the cloth right beside it
    far = cv2.GaussianBlur(beside.astype("float32"), (0, 0), 16 * u) < .03
    by = np.where(far[..., None], surface.within(a, beside, 48 * u), by)      # the middle of a broad piece
    way = (was - by) * (.5, 1.3, 1.3)
    if np.median(np.linalg.norm(way[off][:, 1:], axis=-1)) > 7 and np.median(np.hypot(*was[off][:, 1:].T)) > 9:      # it has a colour of its own: then a darker strap is still a strap
        way = way * (0, 1, 1)
    long = np.linalg.norm(way, axis=-1)
    here = ((b - by) * (.5, 1.3, 1.3) * way).sum(-1) / np.maximum(long, 1) ** 2
    bad = off & (long > 7) & (here > .45) & (cv2.GaussianBlur(beside.astype("float32"), (0, 0), 48 * u) > .03)
    if lines:
        bad = bad | old_lines(cur, pic, off, where=True, figure=figure)
    bad = nd.binary_opening(bad, iterations=max(1, round(2 * u)))
    lb, k = nd.label(nd.binary_closing(np.pad(bad, 9), iterations=max(1, round(4 * u)))[9:-9, 9:-9])
    bad &= np.isin(lb, 1 + np.flatnonzero(nd.sum(bad, lb, range(1, k + 1)) > 350 * u * u)) if k else bad      # a speck is better left than patched
    return near(bad, 9 * u) & near(off, 9 * u) if bad.any() else bad


EMBLEM = {"emblem": "emblem on the chest"}


def skin_like(cur, pic, old, off, over):
    """where a picture has the colour of the figure's face or hand: a neck that comes out under a cape is neither the cape nor a new thing, and no cloth to compare with"""
    u, out = surface.scale(old["figure"] > 127), off & False
    a, b = lab(cur), blur(lab(pic), 1.5 * surface.scale(old["figure"] > 127))
    piece = np.median(a[off], 0) if off.any() else np.zeros(3)
    for p in ("face", "hand"):
        seen = old[p] > 127 if p in old and p in over else out & False
        seen = seen & ~near(off, 3)
        if seen.sum() < 200:
            continue
        tone = np.median(a[seen], 0)
        if np.linalg.norm((tone - piece)[1:]) >= 12:                 # a piece of the colour of skin is not told from it: then nothing is spared
            out |= (np.linalg.norm(b[..., 1:] - tone[1:], axis=-1) < 9) & (np.abs(b[..., 0] - tone[0]) < 28)
    return near(out, 2 * u) if out.any() else out


def skin_between(cur, pic, old, lbl, off, x, over):
    """new skin between two parts of one garment: a sleeve seen at the cuff and at the shoulder goes on between them. Skin that hangs together with skin seen before, a neck or a hand, is none"""
    flag = lambda m: m if m.dtype == bool else m > 127
    u = surface.scale(flag(old["figure"]))
    skin = nd.binary_opening(skin_like(cur, pic, old, off, over) & off, iterations=max(1, round(2 * u)))
    out, seen = skin & False, (np.any([flag(old[p]) for p in over if p in old] or [skin & False], 0) | nd.binary_opening(skin_like(cur, cur, old, off, over) & flag(old["figure"]), iterations=2)) & ~off
    worn = [(flag(old[p]) & ~near(off, 2) & ~seen, flag(m) & off & ~near(skin, 2)) for p, m in lbl.items() if p in old and p != "figure" and p not in over and p not in x["parts"]]
    a, b = lab(cur), lab(pic)
    tones = [np.median(v[m], 0) for kept, new in worn for v, m in ((a, kept), (b, new)) if m.sum() > 40 * u]
    own = [np.median(a[m], 0) for p in ("face", "hand") if p in old and p in over and (m := flag(old[p]) & ~near(off, 3)).sum() > 200]
    lb, k = nd.label(skin)
    for i in range(1, k + 1):
        one = lb == i
        if one.sum() < 150 * u * u:
            continue
        near_to = lambda all_: min((np.linalg.norm(np.median(b[one], 0) - t) for t in all_), default=99)
        if near_to(tones) < 1.5 * near_to(own):                      # brown knitwear, or grey cloth beside a grey hide
            continue
        by, least = near(one, 12 * u), 40 * u
        if (by & seen).sum() < 20 * u and any((by & kept).sum() > least and (by & new).sum() > least for kept, new in worn):
            out |= one
    return out


def cloth_beside(cur, old, beside, place, over):
    """what a drawing is compared with: the cloth beside the piece without the skin, or all of it where hardly any other cloth is near. With nothing to compare with every new thing would pass"""
    u = surface.scale(old["figure"] > 127)
    cloth = beside & ~skin_like(cur, cur, old, place, over)
    return cloth if (cloth & near(place, 45 * u)).sum() >= 400 * u * u else beside


def extra_lines(pics, place, figure):
    """for each drawing the share of the place with much finer detail than most of the others have there: a pattern only this one made up"""
    u = surface.scale(figure)
    light = [lab(p)[..., 0].astype("float32") for p in pics]
    fine = np.array([cv2.GaussianBlur(np.abs(v - cv2.GaussianBlur(v, (0, 0), 2.5 * u)), (0, 0), 6 * u) for v in light])
    usual = np.median(fine, 0)
    return [float(((v > 1.5 * usual) & (v - usual > 1))[place].mean()) if place.any() else 0. for v in fine]


def spotwise(cur, off, figure, beside, tries, plain, names=None, inside=None, made=None, seen=None, fits=None, others=None):
    """(picture, share without the model): the first drawing, and where it still shows the piece or a new thing the same spot of the next one that does not.
    What none of them solved is the plain cloth round it, or where that has a pattern the surface that runs on. That filling stays inside the old outline of the piece.
    made: per drawing the ornaments it made up; seen: a number per pixel for the garment the first drawing shows; fits: where the surface that runs on is of that garment;
    others: where another piece shows as it should, which is never filled over"""
    u, res = surface.scale(figure), tries[0].astype("float32")

    def wrong(pic, i=None, lines=True):
        more = near(made[i], 4 * u) & near(off, 9 * u) if made and i is not None else off & False
        return more | still_there(cur, pic, off, figure, beside, lines) | near(surface.foreign(cur, pic, near(off, 7 * u) & (off | beside | figure), figure, beside, names)[0], 4 * u) & near(off, 9 * u)

    def lay(res, pic, where):
        soft = np.clip(blur(where, 2.5 * u) * 2 - .5, 0, 1)[..., None] * near(where, 3 * u)[..., None]
        return res * (1 - soft) + pic * soft
    bad = wrong(tries[0], 0)
    if made and made[0].any():                                       # an ornament on plain cloth: the cloth itself, not a piece of another drawing
        res, done = surface.calm(res, near(made[0], 7 * u) & near(off, 9 * u) & figure, figure & (off | beside), seen, pattern=True)
        bad = bad & ~done
    for i, pic in enumerate(tries[1:], 1):
        if not bad.any():
            break
        good = bad & ~wrong(pic, i)
        good = nd.binary_opening(good, iterations=max(1, round(4 * u)))
        res, bad = lay(res, pic, good), nd.binary_opening(bad & ~good, iterations=1)
    bad &= off if others is None else off & ~others
    if bad.any():                                                    # lines alone let another drawing win, but no plain filling is better than a good drawing with a crease
        bad &= wrong(res, None, False) | (near(made[0], 4 * u) if made and made[0].any() else off & False)
    if bad.any():
        soft, done = surface.calm(res, bad, figure & (off | beside), names if seen is None else seen)
        lie = bad & ~done & ~still_there(cur, plain, off, figure, beside)      # no patch that is no better than what it covers, and none of another garment
        filled = lay(np.where(done[..., None], soft, res), plain, lie if fits is None else lie & fits)
        filled = np.where((off if others is None else off & ~others)[..., None], filled, res)
        res = filled if inside is None else np.where(inside[..., None], filled, res)      # the outline is that of the drawing, not of the piece
    return res.round(), float((bad & off).sum() / max(1, off.sum()))


def numbered(lbl, over):
    """a number per pixel for the garment that is seen there, the smaller name before the larger"""
    on = {p: v if v.dtype == bool else v > 127 for p, v in lbl.items() if p not in ("figure", *over)}
    out = np.zeros(lbl["figure"].shape, int)
    for i, p in enumerate(sorted(on, key=lambda p: -on[p].sum()), 1):
        out[on[p]] = i
    return out


def busy(pic, place):
    """the share of a bald place that carries fine detail; from behind there is none, a face there has much"""
    if place.sum() < 400:
        return 0
    unit = max(1., float(np.ptp(np.flatnonzero(place.any(0)))) / 36)
    light = lab(pic)[..., 0]
    inner = nd.binary_erosion(place, iterations=max(3, int(3 * unit)))
    return round(float((np.abs(light - blur(light, 2.5 * unit)) > 6)[inner].mean()), 3) if inner.sum() > 200 else 0


def faults(facts, x, view):
    if facts["lost"]:
        return []
    bad = [f"{k} {facts[k]} (at most {LIMITS[k]})" for k in ("shift_px", "moved", "left", "leftover", "strayed", "hole", "grown", "beyond", "coloured", "strange", "foreign", "shrunk") if facts.get(k, 0) > LIMITS[k]]
    if facts["likeness"] < LIMITS["likeness"]:
        bad.append(f"likeness {facts['likeness']} (at least {LIMITS['likeness']})")
    if facts["still_px"] > max(150, .02 * facts["removed_px"]):
        bad.append(f"still found on {facts['still_px']} pixels")
    if facts.get("seam_apart", 0) > 3:
        bad.append(f"lines miss each other by {facts['seam_apart']} pixels at the seam (at most 3)")
    if facts.get("old_lines", 0) > .1 and not x.get("shows"):       # fingers show through a glove, that is no fault
        bad.append(f"its lines are still there: the piece is seen on {facts['old_lines']} of its place (at most 0.1)")
    elif facts.get("old_lines", 0) > .003:
        bad.append(f"lines of what was taken off are still seen on {facts['old_lines']} of its place (at most 0.003)")
    if view == "180" and facts.get("busy", 0) > BUSY:
        bad.append(f"a face or the like on the back of the head: detail on {facts['busy']} of it (at most {BUSY})")
    if facts.get("shown", 1) < SHOWN:
        bad.append(f"missing: what comes out from under it ({', '.join(x.get('shows') or ['the hand of the dummy'])}) is seen on {facts['shown']} of its place (at least {SHOWN})")
    for k, share in facts.get("ends", {}).items():
        if share < SHOWN:
            bad.append(f"missing: the {k} of the figure, seen on {share} of its place (at least {SHOWN})")
    if facts.get("hem_seen", 0) > HEM:
        bad.append(f"the old hem still shows on {facts['hem_seen']} of its line (at most {HEM})")
    if facts.get("skin_between", 0) > .004:
        bad.append(f"skin between two parts of one garment on {facts['skin_between']} of the place: a sleeve seen at both ends goes on between them")
    if facts.get("tint", 0) > .15:                                   # measured: 0 on every clean view, .4 and more where the drawing kept the colour
        bad.append(f"tint of the piece that was taken off on {facts['tint']} of its place (at most 0.15)")
    if facts.get("edge_seen", 0) > EDGE:
        bad.append(f"the edge of the redrawn place shows on {facts['edge_seen']} of the figure's height without a break (at most {EDGE})")
    if facts["also_gone"]:
        bad.append("also gone: " + ", ".join(facts["also_gone"]))
    return bad + [f"{k} {facts[k]}" for k in ("outside_changed", "kept_part_changed") if facts[k]]


SKINS = 5                                                           # colour (a and b of Lab) by which the heads of two drawings may differ: more is seen side by side
BUSY = .12                                                          # detail on the bald place: 2 to 4 % on the back of a head, 25 % and more on a face
STAYS = ("The neck is bare skin down to its base. From there down the plain grey shop dummy stays exactly as it is, one smooth closed grey surface: "
         "shoulders, chest, back and arms are grey.")
BALD_BACK = ("The figure is seen from behind, only the back of the head shows and no face. It is completely bald: one smooth bare scalp in the figure's own "
             "skin colour down to the bare neck, in soft light, round like a natural skull. Both ears are seen from behind.")
HEM = .25                                                           # folds cross the line of a hem here and there
EDGE = .1                                                            # folds and seams cross it here and there, an old hem goes on
SHOWN = .3                                                          # a hand fills most of its glove, the rest is the cuff
PIECE = ("strange", "its lines", "left ")                            # faults of the place alone; the figure is whole
GRAVE = ("skin between", "shrunk", "tint", "strange", "its lines", "left ", "a face", "hole", "grown", "shift_px", "moved", "beyond", "coloured", "foreign", "likeness", "outside_changed", "kept_part_changed", "missing")


def grave(bad, x=None):
    """with one of these a drawing has failed: the piece is still there, the place looks like nothing beside it, the figure moved or changed, a kept part was touched, bare parts without the dummy"""
    return [b for b in bad if b.startswith(GRAVE) and not (x and x.get("kind") == "hair" and b.startswith("left "))]


def held(bad, x):
    """the only faults that refuse a drawing: it shows skin where a garment goes on or where the plain dummy comes out. Every other one is a note beside the picture, and who looks at it decides"""
    return [b for b in bad if b.startswith("skin between") or x.get("bare") and b.startswith(("coloured", "missing"))]


def offers(before, drafts, area, path, also=""):
    """one sheet at 1:1 of a place: as it was, then each draft with its number and its notes. drafts: (name, picture, notes)"""
    from PIL import ImageDraw, ImageFont
    ys, xs = np.nonzero(near(area, 40) if area.any() else np.ones(before.shape[:2], bool))
    box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
    h, w, font = np.ptp(ys) + 1, max(260, np.ptp(xs) + 1), ImageFont.load_default(13)
    told = [("before", before, [f"goes too: {also}"] if also else []), *drafts]
    lines = [[name, *(q for note in notes for q in textwrap.wrap(f"- {note}", max(20, w // 7)))] for name, _, notes in told]
    page = Image.new("RGB", (len(told) * (w + 8), h + 8 + 17 * max(map(len, lines))), "white")
    pen = ImageDraw.Draw(page)
    for i, (_, pic, _) in enumerate(told):
        page.paste(Image.fromarray(np.clip(pic[box], 0, 255).round().astype("uint8")), (i * (w + 8), 0))
        for k, line in enumerate(lines[i]):
            pen.text((i * (w + 8) + 2, h + 4 + 17 * k), line, "black", font)
    with _output(path) as stream:
        page.save(stream, "PNG")


def second_look(before, after, off, x):
    """the vision model that is set up says whether the layer is gone; None when it cannot be asked"""
    import vlm_client
    ys, xs = np.nonzero(near(off, 40))
    box = (max(0, xs.min()), max(0, ys.min()), xs.max() + 1, ys.max() + 1)
    pics = []
    for a in (before, after):
        im = Image.fromarray(a.clip(0, 255).astype("uint8")).crop(box)
        f = max(1, 640 / max(im.size))
        pics.append(im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS))
    try:
        with vlm_client.use_role("vision", within=180):              # another job may hold every slot for hours
            got = vlm_client.ask_json(
                f"The first picture shows a figure before, the second the same place after {x['say']} should have been taken off. "
                "Look at the second picture. Is any piece of it still there, even a small one? And do the shapes of a bare body, "
                "such as chest or belly muscles, show on the clothes, or has another garment appeared that was not there before? "
                'Answer with JSON only: {"gone": true or false, "wrong": true or false, "piece": "what is left or wrong and where, or empty", '
                '"box": [left, top, right, bottom] of the piece in the second picture on a scale from 0 to 1000, or null}', pics, max_tokens=300)
        if not isinstance(got.get("gone"), bool):
            return None
        if got["gone"] and got.get("wrong") is not True:
            return "", None
        b, spot = got.get("box"), None
        if not got["gone"] and isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b) and b[0] < b[2] and b[1] < b[3]:
            w, h = box[2] - box[0], box[3] - box[1]
            spot = np.zeros(off.shape, bool)
            spot[int(box[1] + b[1] * h / 1000):int(box[1] + b[3] * h / 1000), int(box[0] + b[0] * w / 1000):int(box[0] + b[2] * w / 1000)] = True
        return str(got.get("piece") or "something is left"), spot
    except Exception as e:                                           # no model, no answer: the numbers alone decide
        print(json.dumps({"second_look": f"not asked: {type(e).__name__}: {str(e)[:160]}"}), flush=True)
        return None


def own_colours(before, off, after, zone, figure):
    """a function that gives the share of the zone in the colours of the layer that went, without those that are seen elsewhere in the picture"""
    code = lambda pic: ((lab(blur(pic, 1)) + (0, 128, 128)) // (12, 8, 8)).astype(int) @ np.array([1024, 32, 1])
    seen, count = np.unique(code(before)[off], return_counts=True)
    rest = code(after)[near(figure, 30) & ~near(zone, 6)]
    others, many = np.unique(rest, return_counts=True)
    mine = np.setdiff1d(seen[count > .005 * off.sum()], others[many > .001 * max(1, len(rest))])
    return lambda pic: float(np.isin(code(pic), mine)[zone].mean()) if zone.any() else 0.


GREY_HAND = "the grey forearm ends beside the drawn hand at this stage"
WIDE = .2                                                           # so much of the figure a piece covers before the whole figure is drawn
ROUNDS = 4                                                          # so many rounds at most when every drawing of a round shows skin
UNSEEN = "not looked at"
GIVEN = "given"
LOOK = "look here, the vision model thinks something is left: "


def any_left(before, after, off, say):
    """where the vision model sees something left of what was removed; "" when nothing is, None when its answer says neither. ConnectionError when it cannot be asked"""
    import vlm_client
    ys, xs = np.nonzero(near(off, 40))
    box = (max(0, xs.min()), max(0, ys.min()), xs.max() + 1, ys.max() + 1)
    pics = []
    for a in (before, after):
        im = Image.fromarray(a.clip(0, 255).astype("uint8")).crop(box)
        f = max(1, min(1280 / max(im.size), 768 / min(im.size)))     # a narrow strip must still be large enough to see its edge
        pics.append(im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS))
    try:
        with vlm_client.use_role("vision", within=120):
            got = vlm_client.ask_json(f"The first picture shows a figure before {say} was removed, the second the same place afterwards. "
                                      f"Is there anything left of the removed {say} in the second picture, a strip, an edge or a shadow, or is its shape still seen as a torn, "
                                      "smeared or patched spot? The figure's own shadow on the floor does not count. "
                                      'Answer with JSON only: {"left": "yes" or "no", "where": "a few words, or empty"}', pics, max_tokens=200)
        if (told := str(got.get("left")).lower()) not in ("yes", "no", "true", "false"):
            return None
        return (str(got.get("where") or "").strip()[:160] or "place not named") if told in ("yes", "true") else ""
    except Exception as e:
        raise ConnectionError(f"{type(e).__name__}: {str(e)[:160]}") from e


def never_found(x, views):
    """what to say when no view showed the layer at all: it is still on the figure then"""
    if views and all(v.get("not_seen_here") for v in views.values()):
        words_ = ", ".join(f"'{w}'" for w in x["parts"].values())
        return f"layer '{x['id']}' was not found in any view and is still on the figure: change its words in 'parts' (now {words_}), delete its folder in 2-layers and run again"


def cost(facts):
    return 2 * len(facts["also_gone"]) + facts["still_px"] / 300 + sum(facts[k] / LIMITS[k] for k in ("moved", "left", "leftover", "strayed", "hole", "beyond", "coloured", "strange", "foreign", "shrunk") if k in facts) + facts["shift_px"] / 60 + 4 * (min([facts.get("shown", 1), *facts.get("ends", {}).values()]) < SHOWN) + 2 * facts.get("hem_seen", 0) + 4 * facts.get("tint", 0) + 8 * facts.get("face_altered", 0) + min(3, 2000 * facts.get("old_lines", 0)) - facts["likeness"]


# ---------------------------------------------------------------- the base

def wipe(pic, figure, first, before, laid=None):
    """everything outside the figure becomes the empty ground of the dressed picture, without what the clothes left there"""
    t = np.clip(nd.distance_transform_edt(~figure) / 2 - .5, 0, 1)[..., None]
    if laid is not None:                                             # beside the dummy nothing of the old outline stays
        t = np.where(near(laid, 5) & ~figure, 1, t.squeeze(-1))[..., None]
    ground = bare_ground(first, before)
    missed = np.abs(first - blur(ground, 12)).max(-1) > 9            # a strand or a strap end the mask of the dressed figure left out
    return pic * (1 - t) + bare_ground(first, before | nd.binary_opening(missed & ~near(before, 2)) | near(missed & near(before, 30), 2)) * t


def only_hand(pic, hand):
    """the hand without what is left of a cuff at the wrist: lumps that are no skin"""
    p = lab(pic)
    dull = (blur(p[..., 0], 1) < .55 * np.median(p[hand][:, 0]) if hand.any() else hand) | (np.hypot(blur(p[..., 1], 1), blur(p[..., 2], 1)) < 4)
    lb, k = nd.label(hand)
    other = hand & False
    for i, box in enumerate(nd.find_objects(lb), 1):
        one = lb == i
        one[box[0].start + int(.35 * (box[0].stop - box[0].start)):] = False
        lump = nd.binary_opening(one & dull, iterations=2)
        other |= lump if lump.sum() > 40 else other & False
    return hand & ~near(other, 2)


def far_hand(hand, body):
    """the hand of the arm behind the body in a side view: it stands beside the body, and no arm of this view leads to it. The near one lies on the body"""
    lb, k = nd.label(nd.binary_opening(hand, iterations=3))          # they may touch
    if k < 2:
        return hand & False
    iy, ix = nd.distance_transform_edt(lb == 0, return_distances=False, return_indices=True)
    lb = lb[iy, ix] * hand
    size, on = (np.bincount(lb[m], minlength=k + 1)[1:] for m in (hand, hand & body))
    return np.isin(lb, 1 + np.flatnonzero((np.arange(k) != np.argmax(on)) & (on < .5 * size))) & hand


def on_dummy(pic, figure, hand, was, dummy, chin, line=None, jaw=None):
    """the accepted dummy without anything the clothes left on it. The head stays, and the neck down to a neckline.
    With a collar line the dummy begins there, and below it only a jaw that hangs lower stays.
    Returns (picture, figure, where the dummy was laid)"""
    want, m = dummy
    p = lab(pic)
    if line is not None:
        chin = line
    skin = figure & ~near(was, 3) & (np.hypot(blur(p[..., 1], 1), blur(p[..., 2], 1)) > 4)
    skin[:chin] &= False
    skin = nd.binary_fill_holes(nd.binary_opening(skin, iterations=2))
    lb, k = nd.label(skin)
    if line is not None:
        skin = jaw & (np.arange(len(m))[:, None] >= line)
    elif k:
        skin = lb == 1 + np.argmax(np.bincount(lb.ravel())[1:])
        wide = np.array([np.ptp(np.flatnonzero(v)) + 1 if v.any() else 0 for v in skin])
        rows = np.flatnonzero(wide)
        neck = np.percentile(wide[rows[:max(8, len(rows) // 3)]], 20)
        far = rows[wide[rows] > 1.5 * neck]
        if len(far):                                                 # bare shoulders: the skin ends in a shallow bow below the neck
            c = np.mean(np.flatnonzero(skin[far[0]]))
            x = np.abs(np.arange(m.shape[1]) - c) / neck
            skin &= np.arange(len(m))[:, None] < far[0] + .25 * neck * np.sqrt(np.clip(1 - (x / .85) ** 2, 0, 1)) - 1
    fingers = hand & False                                           # beside them the dummy's own hand would show, above them not
    lb, k = nd.label(hand)
    for i, box in enumerate(nd.find_objects(lb), 1):
        cut = box[0].start + int(.35 * (box[0].stop - box[0].start))
        fingers[cut:] |= (lb == i)[cut:]
    lay = m & ~near(skin, 1) & ~near(fingers, 14) & ~near(hand, 2)
    lay |= near(was & ~hand, 3) & m & ~hand                          # where the cuff was
    lay[:chin] = False
    t = np.clip(blur(lay, .8), 0, 1)[..., None] * m[..., None]
    high = np.arange(len(m))[:, None] < chin
    shape = nd.binary_opening(figure & (m | near(skin, 2) | high) & ~(near(was & ~hand, 2) & ~m), iterations=2) | hand | lay
    lb, k = nd.label(shape)
    size = np.bincount(lb.ravel())
    return pic * (1 - t) + want * t, shape & (size[lb] > .004 * size[1:].sum()), lay


def neckline(pic, figure, dummy, chin, side):
    """the edge between the neck and the dummy becomes one calm line instead of the torn edge of a collar"""
    want, m = dummy
    p = lab(pic)
    rows = np.arange(len(m))[:, None]
    grey = figure & m & (np.hypot(blur(p[..., 1], .8), blur(p[..., 2], .8)) < 5) & (np.abs(blur(p[..., 0], 1) - blur(lab(want)[..., 0], 1)) < 14)
    dull, grey = near(grey, 1) & figure, nd.binary_opening(grey, iterations=2)
    low = grey & (rows > chin + .3 * side)
    lb, _ = nd.label(grey)
    grey = np.isin(lb, np.setdiff1d(np.unique(lb[low]), [0]))        # only what hangs together with the trunk
    skin = figure & ~grey & (rows < chin + .3 * side)
    lb, k = nd.label(skin)
    if not k or not grey.any():
        return pic
    skin = lb == 1 + np.argmax(np.bincount(lb.ravel())[1:])
    r = .035 * side
    zone = near(skin, 1.5) & near(grey, 1.5) & (rows > chin - .3 * side)
    zone = near(zone, 2.2 * r) & figure
    even_ = np.where(zone, blur(skin, r) / (blur(skin | grey, r) + 1e-3) > .5, skin)
    more, less = even_ & dull & zone, skin & ~even_ & zone & m
    iy, ix = nd.distance_transform_edt(~nd.binary_erosion(skin & ~dull, iterations=3), return_distances=False, return_indices=True)
    out = np.where(near(more, 1.5)[..., None] & (even_ & zone)[..., None], blur(pic[iy, ix], 1.5), pic)
    out = np.where((near(less, 1.5) & ~even_ & zone & m)[..., None], want, out)
    soft = near(even_ & zone, 1) & near(zone & ~even_ & m, 1) & figure      # one soft pixel between them
    return np.where(soft[..., None], blur(out, .7), out)


def tone(pic, part, lead=None):
    """(median, spread, lightness) of the lit skin in a part of the picture, or lead when there is too little"""
    p = lab(pic)
    lit = p[part & (np.hypot(p[..., 1], p[..., 2]) > 4)]
    if len(lit) < 150:
        return lead
    lit = lit[lit[:, 0] > .75 * np.percentile(lit[:, 0], 65)]        # measured on this skin, light or dark
    mid = np.median(lit[:, 1:], 0)
    return mid, np.median(np.abs(lit[:, 1:] - mid), 0) + .5, float(np.median(lit[:, 0]))


def middle_tone(tones, supplied=()):
    """(tone, [the two views that lie further apart than SKINS, where, and how far]) of {view: tone}"""
    if not tones:
        return None, []
    of = [tones[a] for a in supplied if a in tones] or list(tones.values())
    lead = tuple(np.median([t[k] for t in of], 0) for k in (0, 1)) + (float(np.median([t[2] for t in of])),)
    far = max(((float(np.linalg.norm(tones[a][0] - tones[b][0])), a, b) for a in tones for b in tones if a < b), default=(0, "", ""))
    return lead, [{"views": [far[1], far[2]], "place": "colour of the skin on the head", "difference": round(far[0], 1), "unit": "colour in Lab", "limit": SKINS,
                   "what": "the skin of the two heads differs in colour, the middle of all views was taken"}] if far[0] > SKINS else []


def spots(pic, skin, dummy, side):
    """small light spots a collar left on the skin just above the neckline take the colour of the skin round them"""
    p = lab(pic)
    size = 2 * round(.05 * side) + 1
    iy, ix = nd.distance_transform_edt(~skin, return_distances=False, return_indices=True)
    calm = np.dstack([cv2.medianBlur((p[iy, ix, c] + 100).clip(0, 255).astype("uint8"), size).astype("float32") - 100 for c in range(3)])
    lb, k = nd.label(nd.binary_opening(skin & near(dummy, .12 * side) & (p[..., 0] > calm[..., 0] + 4), iterations=1))
    area = np.bincount(lb.ravel())
    spot = near((lb > 0) & (area[lb] < (.09 * side) ** 2), 2) & skin
    if not spot.any():
        return pic
    t = np.clip(blur(spot, 1), 0, 1)[..., None] * near(skin, 0)[..., None]
    out = cv2.cvtColor((p * (1 - t) + blur(calm, 2) * t).astype("float32"), cv2.COLOR_LAB2RGB) * 255
    return np.where(t > 0, out, pic).clip(0, 255)


def head_edge(pic, figure, head, unit):
    """what the hair left along the edge of a bald head goes: the light line round it and loose strands. Returns (figure, what went, also from the ground beside it)"""
    own, light = tone(pic, head), lab(pic)
    inner = nd.binary_erosion(figure, iterations=max(2, round(1.2 * unit)))
    if own is None or not (inner & head).any() or figure.all():
        return figure, figure & False
    far, (iy, ix) = nd.distance_transform_edt(~inner, return_indices=True)
    pale, light = np.hypot(light[..., 1], light[..., 2]) < .6 * np.hypot(*own[0]), light[..., 0]
    if np.hypot(*own[0]) < 14:                                       # on pale skin a light line and a highlight look alike
        pale = pale & False
    over = light > np.median(light[~near(figure, 3)]) + 3
    line = pale & over & (light > light[iy, ix] + 4)                 # lighter than the ground and than the skin behind it
    line &= ~nd.binary_opening(line, iterations=max(2, round(.5 * unit)))      # a broad light place is a highlight on the skin
    out = figure.copy()
    for _ in range(max(2, round(.8 * unit))):                        # from the outside inwards, no deeper than such a line is wide
        out &= ~(line & head & near(~out, 1.5))
    r = max(1, round(.5 * unit))
    whole = near(nd.binary_opening(np.pad(out, r, mode="edge"), iterations=r)[r:-r, r:-r], 1.5)
    out &= whole | ~head
    return out, figure & ~out | near(head & out, 4) & ~near(figure & ~head, 3) & ~out & over & bool(pale.any())


def one_edge(pic, drawn, kept, head, unit, came=None):
    """where kept skin meets newly drawn skin: over some 10 to 20 pixels the kept skin fades into the same drawing. Eyes, brows and scars stay.
    Returns (picture, how much of each pixel changed hands)"""
    if came is not None:                                             # only beside what the hair covered, not at the collar
        kept = kept | ~near(came, 2)
    rim = near(kept & head, 2) & head                                # the torn edge itself is drawn as well
    kept = nd.binary_opening(kept & head, iterations=2)
    new = head & ~kept
    if min(kept.sum(), new.sum()) < 200:
        return pic, np.zeros(head.shape)
    p, q = lab(pic), lab(drawn)
    lead = nd.binary_erosion(new & ~rim, iterations=1) & (np.abs(blur(p - q, 1)).max(-1) < 24)
    share, close = blur(lead, 2.5 * unit), blur(lead, 2)
    off = blur((p - q) * lead[..., None], 2.5 * unit) / (share[..., None] + 1e-3)      # the light in which the drawing was laid in
    here = np.clip(close / .3, 0, 1)[..., None]                      # and right at the edge exactly that of the next pixels
    off = off * (1 - here) + blur((p - q) * lead[..., None], 2) / (close[..., None] + 1e-3) * here
    ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(1.2 * unit) + 1,) * 2)
    busy_ = lambda v: (np.abs(blur(v, .4 * unit) - blur(v, 2 * unit)).max(-1) > 11) | (cv2.morphologyEx(blur(v[..., 0], .7).astype("float32"), cv2.MORPH_BLACKHAT, ball) > 6)
    iy, ix = nd.distance_transform_edt(~(kept & ~near(new, 2)), return_distances=False, return_indices=True)
    lb, _ = nd.label(busy_(p[iy, ix]) & kept, np.ones((3, 3)))       # the edge itself is no feature
    size = np.bincount(lb.ravel())
    mark = (lb > 0) & (size[lb] > 1.5 * unit * unit)
    mark |= nd.binary_opening((np.hypot(blur(q[..., 1], 1), blur(q[..., 2], 1)) < 4) & head, iterations=2)      # the dummy of the drawing
    far = nd.distance_transform_edt(~new)
    t = np.clip(1 - (far - 2) / float(np.clip(3.5 * unit, 10, 20)), 0, 1) * (kept | rim) * np.clip(share / .1, 0, 1)
    t = t * t * (3 - 2 * t) * np.clip(nd.distance_transform_edt(~mark) / (1.2 * unit), 0, 1)
    out = cv2.cvtColor((p * (1 - t[..., None]) + (q + off) * t[..., None]).astype("float32"), cv2.COLOR_LAB2RGB) * 255
    return np.where((t > 0)[..., None], out, pic).clip(0, 255), t


def strands(pic, drawn, gone, hair, head, other, unit):
    """loose strands the words left beside the hair: darker than anything near this place in the drawing without hair, and in the colour of the hair.
    Returns (picture, where they were)"""
    none = head & False
    if len(hair) < 200 or not gone.any() or np.median(hair[:, 0]) > .55 * np.median(lab(drawn)[gone & head][:, 0]):
        return pic, none                                             # light hair on light skin: a dark line there is a scar or a fold
    beside = near(gone, 10 * unit) & near(head, 4 * unit) & ~near(gone, 1) & ~near(other, 2)
    p, q = blur(lab(pic), .6), blur(lab(drawn), .6)
    calm = beside & (np.abs(p - q).max(-1) < 6)
    if calm.sum() > 100:
        q = q + np.median((p - q)[calm], 0)
    out = beside & (p[..., 0] < nd.minimum_filter(q[..., 0], 2 * round(unit) + 1) - 6) & (p[..., 0] < np.percentile(hair[:, 0], 90) + 30)
    ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(1.2 * unit) + 1,) * 2)
    line = [cv2.morphologyEx(v[..., 0].astype("float32"), cv2.MORPH_BLACKHAT, ball) for v in (p, q)]
    out |= beside & (line[0] > 4) & (nd.maximum_filter(line[1], 2 * round(.6 * unit) + 1) < .5 * line[0])      # a single strand lets the skin shine through
    lb, k = nd.label(nd.binary_closing(out, iterations=1), np.ones((3, 3)))
    size = np.bincount(lb.ravel())
    out = (lb > 0) & (size[lb] > unit * unit)
    if not out.any():
        return pic, none
    here = near(out, 1.3 * unit) & ~near(gone, 0)
    calm = (near(here, 3 * unit) & ~here).astype("float32")
    off = blur((pic - drawn) * calm[..., None], 1.5 * unit) / (blur(calm, 1.5 * unit)[..., None] + .01)
    t = np.clip(blur(here, .5 * unit), 0, 1)[..., None]
    return pic * (1 - t) + (drawn + off.clip(-25, 25)).clip(0, 255) * t, here


def one_skin(pic, part, lead, light=False):
    """the skin of this part gets the colour of the leading skin; its light and dark stay, and so do eyes, brows and scars.
    light: another view of the same head, which becomes as light as the leading one as a whole"""
    own = tone(pic, part)
    if own is None or lead is None:
        return pic
    p = lab(pic)
    off = p[..., 1:] - own[0]
    far = np.hypot(off[..., 0], off[..., 1])
    new = lead[0] + off * np.clip(lead[1] / own[1], .6, 1.4)
    t = np.clip(blur(part, 1.2), 0, 1) * np.clip((26 - far) / 8, 0, 1) * np.clip((np.hypot(p[..., 1], p[..., 2]) - 1.5) / 3, 0, 1)
    p[..., 1:] += (new - p[..., 1:]) * t[..., None]
    if light:                                                        # the whole head alike, with shine and shadow, else it gets blotches
        up = float(np.clip(lead[2] - own[2], -12, 12))
        all_ = np.clip(blur(part, 1.2), 0, 1)
        p[..., 0] += up * all_ * (np.clip((99 - p[..., 0]) / 12, 0, 1) if up > 0 else 1)
        t = np.maximum(t, all_)
    out = cv2.cvtColor(p.astype("float32"), cv2.COLOR_LAB2RGB) * 255
    return np.where((t > 0)[..., None], out, pic).clip(0, 255)


def wrists(pic, figure, hand, reach=130):
    """the forearm of the dummy runs into the drawn hand: its edges are led to those of the hand. Returns (picture, figure)"""
    h, w = figure.shape
    yy, xx = np.mgrid[:h, :w].astype("float32")
    lb, k = nd.label(nd.binary_opening(hand, iterations=2))
    mx, my, past = xx.copy(), yy.copy(), hand & False
    for i in range(1, k + 1):
        one = lb == i
        if one.sum() < 400:
            continue
        c = np.array(nd.center_of_mass(one))
        size = np.sqrt(one.sum())
        arm = figure & ~near(hand, 3) & (np.hypot(yy - c[0], xx - c[1]) < size + reach) & (yy < c[0])
        whole = nd.label(near(arm | one, 5))[0]
        arm = arm & (whole == whole[tuple(np.argwhere(one)[0])])
        if arm.sum() < 200:
            continue
        up = np.array(nd.center_of_mass(arm)) - c
        up /= np.hypot(*up)
        u, v = (yy - c[0]) * up[0] + (xx - c[1]) * up[1], (yy - c[0]) * -up[1] + (xx - c[1]) * up[0]
        near_ = np.hypot(yy - c[0], xx - c[1]) < size * 2 + reach * 1.5
        top = np.percentile(u[one], 97)
        end = one & (u > top - 12) & (u < top - 2)
        if end.sum() < 20:
            continue
        c0, c1 = np.percentile(v[end], (3, 97))
        mid = (c0 + c1) / 2
        us, lo, hi = np.arange(int(top) - 4, int(top) + reach + 1), [], []
        first_ = top + 9                                             # below it lies the ragged end of the sleeve
        for x in us:
            row = arm & (np.abs(u - x) < .8) if x >= first_ else arm & False
            lo.append(v[row].min() if row.sum() > 4 else np.nan)
            hi.append(v[row].max() if row.sum() > 4 else np.nan)
        lo, hi = np.array(lo), np.array(hi)
        good = np.isfinite(lo)
        if good.sum() < 20:
            continue
        lo, hi = (nd.gaussian_filter1d(np.interp(us, us[good], e[good]), 3) for e in (lo, hi))      # below, the last whole row goes on
        t = 1 - np.clip((us - top) / reach, 0, 1)
        want0, want1 = lo + (c0 - lo) * t, hi + (c1 - hi) * t
        beside = near(arm | one, 10 + abs((c0 + c1 - lo[0] - hi[0]) / 2))
        zone = near_ & beside & ~(figure & ~near(arm | hand, 6)) & (u >= us[0]) & (u <= us[-1]) & ~one & (np.abs(v - mid) < 2.2 * (c1 - c0))
        a, b, a2, b2 = (np.interp(u[zone], us, e) for e in (lo, hi, want0, want1))
        vv = v[zone]
        src = np.where(vv < a2, vv - a2 + a, np.where(vv > b2, vv - b2 + b, a + (vv - a2) * (b - a) / np.maximum(b2 - a2, 1)))
        lift = np.maximum(first_ - u[zone], 0)
        my[zone] += (src - vv) * -up[1] + lift * up[0]
        mx[zone] += (src - vv) * up[0] + lift * up[1]
        past |= beside & ~one & (u < top - 2) & (u > top - 40) & near(arm, 30) & ~near(one, 1)
    out = cv2.remap(pic.astype("float32"), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    moved = (np.abs(mx - xx) + np.abs(my - yy)) > .01
    shape = cv2.remap(figure.astype("float32"), mx, my, cv2.INTER_LINEAR) > .5
    return np.where((moved & ~hand)[..., None], out, pic), np.where(moved & ~hand, shape, figure) & ~(past & ~hand)


# ---------------------------------------------------------------- the loop

class Peel:
    """2-layers/ID/{without,seen,covered,removed,changed}_VIEW.png with labels/VIEW/, 3-base/{base,cut}_VIEW.png.
    The names are those of docs/artpipe/PEEL.md; what only this loop needs lies in 2-layers/_work."""

    def __init__(self, f, ask=False, source=None):
        from owned_paths import check_tree, component, unlinked
        work = Path(f["work"])
        unlinked(work)
        inputs = [p for k in ("views", "body", "trunk", "arm") for p in (f.get(k) or {}).values()]
        if source:
            inputs.append(source)
        for row in (*f["layers"], *f.get("grown", [])):
            inputs.extend((row.get("without") or {}).values())
            inputs.extend(ROOT / p for p in (row.get("area") or {}).values() if p)
        for folder in ("2-layers", "3-base"):
            check_tree(work / folder)
            output = (work / folder).resolve()
            for path in inputs:
                if path and Path(path).resolve().is_relative_to(output):
                    raise ValueError(f"Move the input {path} outside the Peel output folder {output}.")
        for key in (*f["views"], *f.get("keep", {}), *f.get("body", {})):
            component(key)
        for name in ("peel.json", "layers.json"):
            _ownership(scratch(f) / name)
        for row in f["layers"]:
            component(row["id"])
            for key in row.get("parts", {}):
                component(key)
            for a in f["views"]:
                for kind in ("inside", "shadow"):
                    _ownership(work / "2-layers" / row["id"] / f"{kind}_{a}.png")
                _ownership(scratch(f) / "mend" / f"{row['id']}_{a}_mended.png")
        self.bodies = {}
        self.ask, self.held, self.stop, self.lock = ask, {}, None, threading.RLock()
        self.big, self.laid, self.lies, self.further, self.seam, self.lost = {}, {}, {}, {}, {}, {}
        self.ran, self.redone, self.out, self.hide = {}, {}, {}, {}
        self.arms, self.worn = None, {}
        self.made = {}
        self.hands, self.stands = {}, {}                             # far hands as they were drawn; places where the picture before a drawing is already right
        self.more, self.later, self.side = {}, [], ThreadPoolExecutor(4)
        self.f, self.work = f, Path(f["work"])
        self.book = scratch(f) / "peel.json"
        self.log = json.loads(self.book.read_text()) if self.book.is_file() else {}
        self.log = {"figure": f["figure"], "who": f["who"], "views": f["views"], "body": f["body"]} | self.log
        self.log.setdefault("layers", {})

    def write(self):
        with self.lock:
            text = None
            for _ in range(9):
                try:                                                 # the other chain may add a try at this very moment
                    text = json.dumps(self.log, indent=1)
                    break
                except RuntimeError:
                    time.sleep(.05)
            _text(self.book, text if text is not None else json.dumps(self.log, indent=1))

    def at(self, n):
        return self.work / ("2-layers/_work/00-dressed" if n < 0 else f"2-layers/{self.f['layers'][n]['id']}")

    def picture(self, n, view):
        return self.at(n) / f"{view}.png" if n < 0 else self.at(n) / f"without_{view}.png"

    def labels(self, n, view):
        got = {p.stem: np.array(Image.open(p)) for p in (self.at(n) / "labels" / view).glob("*.png")}
        todo = self.f["layers"][n + 1:]
        # before the first body comes out every place on the figure is a garment: what no word found belongs to the nearest one
        if n >= 0 and got and todo and todo[0].get("bare") and not any(y.get("bare") for y in self.f["layers"][:n + 1]):
            mine = [q for y in todo for q in y["parts"] if q in got]
            named = np.any([v > 127 for q, v in got.items() if q != "figure"], 0)
            free = (got["figure"] > 127) & ~named
            if mine and free.any() and named.any():
                iy, ix = nd.distance_transform_edt(~named, return_distances=False, return_indices=True)
                for q in mine:
                    got[q] = np.where(free & (got[q][iy, ix] > 127), 255, got[q]).astype("uint8")
        return got

    def keep(self, n, view, pic, labels):
        d = self.at(n) / "labels" / view
        from owned_paths import component, spare
        _ownership(self.picture(n, view))
        for key in labels:
            component(key)
        previous = {old: _ownership(old) for old in d.glob("*.png") if old.stem not in labels}
        for key in labels:
            _ownership(d / f"{key}.png")
        for old, finish in previous.items():
            backup = spare(d / "_previous" / old.name)
            backup.parent.mkdir(exist_ok=True)
            old.rename(backup)
            finish()
        for k, v in labels.items():
            save(v if v.dtype != bool else v * 255, d / f"{k}.png")
        save(pic, self.picture(n, view))

    def inside(self, a):
        return np.array(Image.open(self.f["body"][a]).convert("RGBA"))[..., 3] > 127 if a in self.f["body"] else None

    def grey(self, part, a):
        got = self.bodies.get((part, a))
        if got is None:
            got = plain_dummy(self.f[part][a], self.f.get("dummy", SHADE))
            if (own := [p for y in self.f["layers"] if y.get("natural") for p in y["parts"]]) and self.picture(-1, a).is_file():
                old = self.labels(-1, a)
                got = bare_dummy(*got, [old[p] > 127 for p in own if p in old])
            self.bodies[part, a] = got
        return got[0].copy(), got[1].copy()

    def waist(self):
        return waist(self.inside("000")) if "000" in self.f["body"] else .35

    def whole(self, n, a, far=True):
        """(picture, mask, forearm) of the dummy as it stands in this view; far=False leaves out the far arm, a drawn hand comes there"""
        pic, m = self.grey("body", a)
        if a in ("000", "180") and self.line(a):
            m = only_neck(m, self.line(a)[0])
        old = short_hands(self.labels(n - 1, a), self.f["layers"][n])
        rows = np.flatnonzero(m.any(1))
        elbow = rows[0] + int(self.waist() * np.ptp(rows))
        low = np.arange(len(m)) > elbow
        side = a in ("090", "270")
        if a in self.f["trunk"]:                                     # its own hand hangs elsewhere than the drawn one and would leave its fingers on the hip
            off = np.any([old[p] > 127 for p in self.f["layers"][n]["parts"] if p in old] or [m & False], 0)
            if side or off.any() and np.median(np.nonzero(off)[0]) > elbow:
                bare, stands = self.grey("trunk", a)
                bare = lit_on(bare, stands, pic, m, elbow)
                if side:
                    bare, stands = elbows(bare, stands, pic, m, elbow)
                else:
                    bare, stands = sleeved(bare, stands, pic, m, off, elbow)
                soft = np.clip((np.arange(len(m)) - elbow) / (.05 * np.ptp(rows)) + .5, 0, 1)[:, None]      # the light of one runs into that of the other
                soft = np.where(m & stands, soft * soft * (3 - 2 * soft), low[:, None])[..., None]
                pic, m = pic * (1 - soft) + bare * soft, np.where(low[:, None], stands, m)
            elif not side and any(self.f["layers"][k].get("bare") and self.shown(k, a) and self.low(k, a, elbow) for k in range(n)):
                bare, stands = self.grey("trunk", a)      # hips and legs came out before: the same picture of them as then, or a step stays at the waist
                pic = np.where((low[:, None] & stands & m)[..., None], lit_on(bare, stands, pic, m, elbow), pic)
        if side and "hand" in old:
            if far and a in self.f["arm"] and self.far_seen(a) is not False:
                pic, m = far_arm(pic, m, self.grey("arm", a), old["hand"] > 127, low)
            off = np.any([old[p] > 127 for p in self.f["layers"][n]["parts"] if p in old] or [m & False], 0)
            if off.any() and np.percentile(np.nonzero(off)[0], 2) > elbow - .06 * np.ptp(rows):
                return pic, m, m & False                             # trousers, shoes: no sleeve came off whose arm is missing
            return forearm((pic, m), old["hand"] > 127, self.waist(), a in self.f["trunk"])
        if "hand" in old and a in self.f["trunk"] and "hand" in self.f["over"]:
            m = no_fingers(m, self.grey("trunk", a)[1], old["hand"] > 127)
        if not side and "hand" in old and "hand" in self.f["over"]:      # the drawn hand may hang beside that of the dummy: the grey ends at the wrist, where the skin begins
            pic, m = wrists(pic, m, old["hand"] > 127)
        return pic, m, m & False

    def far_seen(self, a):
        """whether the dressed figure shows its far hand in this side view; None when it shows no hand at all, as under gloves or long sleeves"""
        if not self.picture(-1, a).is_file() or "hand" not in (old := self.labels(-1, a)):
            return None
        return second_hand(old["hand"] > 127)

    def low(self, n, a, row):
        """whether the layer hung mostly below this row"""
        old = self.labels(n - 1, a)
        off = np.any([old[p] > 127 for p in self.f["layers"][n]["parts"] if p in old] or [old["figure"] < 0], 0)
        return off.any() and np.median(np.nonzero(off)[0]) > row

    def before(self, n, a):
        """the labels this layer starts from; from the side a half covered far hand belongs to it, and so does a bare forearm"""
        x, file = self.f["layers"][n], self.picture(n - 1, a)
        old = short_hands(self.labels(n - 1, a), x)
        if n and file.is_file():
            old = as_before(old, self.labels(-1, a), self.true(n - 1, a), x["parts"])
        old = scraps(old, x, self.f["over"]) if a in ("090", "270") else old
        first = next((p for p in x["parts"] if p in old), None)
        if first and file.is_file():
            key = n, a, file.stat().st_mtime_ns
            if key not in self.hide:
                self.hide[key] = own_skin(read(file), old, np.any([old[p] > 127 for p in x["parts"] if p in old], 0), self.f["over"]) if x.get("kind") != "hair" else np.zeros(old["figure"].shape, bool)
            if x.get("bare"):
                old = head_whole(old, x, self.hide[key])
            if key not in self.further:
                self.further[key] = more_of_it(read(file), old, x, self.f["over"], self.limbs(x, a)) & ~self.hide[key]
            if self.further[key].any():
                old = old | {first: np.where(self.further[key], 255, old[first]).astype("uint8")}
            if key not in self.redone:
                self.redone[key] = self.guessed(n, a, old) & ~self.hide[key]
            if self.redone[key].any():
                old = old | {first: np.where(self.redone[key], 255, old[first]).astype("uint8")}
            if x.get("bare") and x.get("kind") != "hair":
                if key not in self.lost:
                    self.lost[key] = astray(read(file), old, x, self.f["over"]) & ~self.hide[key]
                if (gone := self.lost[key]).any():
                    old = {p: np.where(gone, 255 if p in (first, "figure") else 0, v).astype("uint8") for p, v in old.items()}
        return old

    def ends(self, n, a, lbl, pic=None, ground=None):
        """{hand, face, feet: share of the place it has on the dressed figure that is still a figure}: whatever came off, an arm does not end in nothing"""
        old, x = self.labels(-1, a), self.f["layers"][n]
        fig, now = old["figure"] > 127, lbl["figure"] if lbl["figure"].dtype == bool else lbl["figure"] > 127
        rows = np.flatnonzero(fig.any(1))
        if not len(rows):
            return {}
        bare = [p for y in self.f["layers"] if "hand" in y.get("shows", []) for p in y["parts"]]
        gloves = bare + [p for y in self.f["layers"] if y.get("glove") for p in y["parts"]]      # under these is the hand of the dummy, which bears no name
        # a glove's label on the dressed figure runs on under the cuff or sleeve over it: that is no place of a hand
        upper = np.any([old[p] > 127 for y in self.f["layers"] for p in y["parts"] if p in old and p not in gloves] or [fig & False], 0) & ~(old["hand"] > 127 if "hand" in old else fig & False)
        where = {"hand": np.any([old[p] > 127 for p in ("hand", *gloves) if p in old] or [fig & False], 0) & fig & ~upper,
                 "face": old["face"] > 127 if "face" in old and x.get("kind") != "hair" else fig & False,
                 "feet": fig & (np.arange(len(fig))[:, None] > rows[-1] - .04 * np.ptp(rows))}
        if pic is not None:                                          # a pale ghost in the ground's own tone is no hand, whatever the label says
            now = now & (np.abs(surface.lab(np.asarray(pic)) - surface.lab(np.asarray(ground))).sum(-1) > 5)
        least, hand = 150 * surface.scale(fig) ** 2, now
        if bare and "hand" in lbl and not any(p in lbl for p in bare):  # bare by now: trousers behind an empty arm are no hand either
            hand = now & (lbl["hand"] if lbl["hand"].dtype == bool else lbl["hand"] > 127)
        return {k: round(float(((hand if k == "hand" else now) & v).sum() / v.sum()), 3) for k, v in where.items() if v.sum() > least}

    def seek(self, n, a, res, lbl, new):
        """the labels with what is found in the finished picture where it was drawn anew: under a flat piece only the names beside it were carried on,
        and a garment that was mostly hidden would keep its small place"""
        x = self.f["layers"][n]
        if not x.get("flat") or x.get("kind") == "hair" or not new.any():
            return lbl
        path = scratch(self.f) / "tries" / x["id"] / f"{a}_kept.png"
        save(res, path)
        what = {p: w for p, w in words(self.f, n).items() if p not in ("figure", *x["parts"], *self.f["over"])}
        now = {p: v > 127 for p, v in label(self.f, f"{n + 1:02d}-{x['id']}-{a}-kept-{hashlib.sha1(path.read_bytes()).hexdigest()[:6]}", {a: path}, what)[a].items()}
        flag = {p: v if v.dtype == bool else v > 127 for p, v in lbl.items()}
        named = np.any(list(now.values()) or [new & False], 0) & new & flag["figure"]
        return {p: np.where(named, now[p], v) if p in now else v for p, v in flag.items()}

    def painted(self, n, a):
        """the picture before this piece comes off, with what an earlier drawing filled in the piece's own colour: left as it is the model would paint it again,
        and a drawing would be compared with something that is not the piece"""
        pic, old, more = read(self.picture(n - 1, a)), self.before(n, a), self.apart(n, a)
        if not more.any():
            return pic
        x, u = self.f["layers"][n], surface.scale(old["figure"] > 127)
        mine = np.any([v > 127 for p, v in old.items() if p in x["parts"]], 0) & ~more
        front = np.any([v > 127 for p, v in old.items() if p in self.f["over"] and p not in x["parts"]] or [more & False], 0)
        soft = np.clip(blur(near(more, u), 1.2 * u), 0, 1)[..., None] * ~front[..., None]
        return pic * (1 - soft) + surface.within(pic, mine, 24 * u) * soft

    def invented(self, n, got):
        """{(view, seed): where a drawing shows an emblem or the like}: what the picture before has already, beside the piece, is none"""
        x = self.f["layers"][n]
        if x.get("bare") or x.get("kind") == "hair":
            return {}
        pics = {f"v{a}n{seed}": Path(pic) for a, rows in got.items() for sid, seed, pic, _ in rows if sid != "body"}
        if not pics:
            return {}
        ask = pics | {f"b{a}": self.picture(n - 1, a) for a in got}
        tag = hashlib.sha1(b"".join(k.encode() + p.read_bytes() for k, p in sorted(ask.items()))).hexdigest()[:6]
        found = {k: v["emblem"] > 127 for k, v in label(self.f, f"{n + 1:02d}-{x['id']}-emblem-{tag}", ask, EMBLEM).items()}
        out = {}
        for a, rows in got.items():
            old = self.before(n, a)
            mine, u = np.any([v > 127 for p, v in old.items() if p in x["parts"]] or [old["figure"] < 0], 0), surface.scale(old["figure"] > 127)
            there = near(found[f"b{a}"] & ~near(mine, 3 * u), 6 * u)
            for sid, seed, *_ in rows:
                if sid != "body":
                    lb, _ = nd.label(found[f"v{a}n{seed}"])
                    out[a, seed] = found[f"v{a}n{seed}"] & ~np.isin(lb, np.unique(lb[there & (lb > 0)]))
        return out

    def apart(self, n, a):
        """what is drawn again with this piece though it is no part of it"""
        old = self.before(n, a)
        got = [v for k, v in self.redone.items() if k[:2] == (n, a)]
        return got[-1] if got else old["figure"] < 0

    def guessed(self, n, a, old):
        """small places beside this piece that an earlier drawing filled: no sheet shows them, so they are drawn again together with it.
        Not the piece itself: they do not go into its own picture"""
        x, mine = self.f["layers"][n], np.any([old[p] > 127 for p in self.f["layers"][n]["parts"] if p in old] or [old["figure"] < 0], 0)
        got = mine & False
        if x.get("kind") == "hair" or any(y.get("bare") for y in self.f["layers"][:n + 1]):
            return got
        shut = np.any([old[p] > 127 for p in (*self.f["over"], *(q for y in self.f["layers"][n + 1:] if y.get("flat") for q in y["parts"])) if p in old and p not in x["parts"]] or [got], 0)
        since = got
        for m in reversed(range(n)):                                 # what a later layer drew once more is settled
            if (file := self.at(m) / f"changed_{a}.png").is_file():
                new = read(file)[..., 0] > 127
                if 0 < new.sum() < .3 * mine.sum():
                    some = new & ~since & ~shut & (old["figure"] > 127) & ~mine
                    got = got | touching(some, near(mine, 4)) & some
                since = since | new
        arm = self.limbs(x, a)
        return got if arm is None else got & ~arm

    def peeks(self, n, a):
        """what the layer covers in part and stands lower than it, like shoes under a trouser leg: its hidden rest has to be drawn"""
        old, layers = self.labels(n - 1, a), self.f["layers"]
        mine = np.any([old[p] > 127 for p in layers[n]["parts"] if p in old] or [old["figure"] < 0], 0)
        if not mine.any():
            return []
        low, tall = np.flatnonzero(mine.any(1)), np.ptp(np.flatnonzero((old["figure"] > 127).any(1)))
        out = []
        for y in layers[n + 1:]:
            it = np.any([old[p] > 127 for p in y["parts"] if p in old] or [mine & False], 0)
            if y.get("kind") != "hair" and it.sum() > 200 and (it & near(mine, 3)).sum() > .02 * tall \
                    and np.mean(np.nonzero(it)[0]) > low[0] + .8 * np.ptp(low):
                out.append(y)
        return out

    def line(self, a):
        """(neck, collar line) as rows of this view: one height of the grey body, seen through the camera of the sheet"""
        if a not in self.f["body"] or "000" not in self.f["body"] or (front := collar(self.inside("000"))) is None:
            return None
        path = self.work / "1-sheet" / "camera.json"
        if path.is_file():
            data = json.loads(path.read_text())
            if a.lstrip("0") in data["views"] or a == "000" and "0" in data["views"]:
                at = [[0, six_steps.height(data, "000", row), 0] for row in front]
                return tuple(int(round(float(v))) for v in six_steps.project(data, a, at)[1])
        one, own = (np.flatnonzero(self.inside(v).any(1)) for v in ("000", a))
        return tuple(int(round(own[0] + (row - one[0]) * len(own) / len(one))) for row in front)

    def stem(self, n, a):
        """(picture, mask) of the dummy below a drawn head"""
        pic, m, _ = self.whole(n, a)
        return pic, throat(m, self.line(a)[1], a == "090") if a in ("090", "270") and self.line(a) else m

    def jaw(self, face, a, pic):
        """the skin of the face as it was found, without crumbs and thin tongues at the neck"""
        p = lab(pic)
        face = face & (np.hypot(blur(p[..., 1], 1), blur(p[..., 2], 1)) > 6)
        return nd.binary_opening(face, iterations=max(2, round(.02 * self.head(a)[2])))

    def naked(self, n):
        """only hair is left on the dummy when this layer comes off"""
        return any(y.get("bare") for y in self.f["layers"][:n]) and all(y.get("kind") == "hair" for y in self.f["layers"][n:])

    def skin(self, n, a):
        """the skin of the face in this view, from behind that of the front"""
        for m, v in ((n, a), (n, "000"), (-1, "000")):
            if self.picture(m, v).is_file() and (face := self.labels(m, v).get("face")) is not None:
                if (got := lit_skin(read(self.picture(m, v)), nd.binary_erosion(face > 127, iterations=2))) is not None:
                    return got
        return None

    def kept_below(self, n, a):
        """what a bald head must not change: {want: the picture before it is drawn, low: below the collar line, out: hair hanging there,
        neck: grey neck that is skin now, figure}. None without a collar line"""
        line = self.line(a)
        if line is None:
            return None
        x, cur, old = self.f["layers"][n], read(self.picture(n - 1, a)), self.labels(n - 1, a)
        off = np.any([old[p] > 127 for p in x["parts"] if p in old], 0)
        low, figure = np.broadcast_to(np.arange(len(off))[:, None] >= line[1], off.shape), old["figure"] > 127
        want, out, neck = cur, off & False, off & False
        if self.naked(n):
            pic, m = self.stem(n, a)
            hand = old.get("hand", old["figure"] * 0) > 127
            out = near(off, 4) & low & ~hand
            want = np.where(out[..., None], np.where(m[..., None], pic, bare_ground(cur, figure)), cur)
            worn = np.any([v > 127 for p, v in old.items() if p not in ("figure", "face")], 0)
            if "face" in old:                                        # its label reaches a little over the seam
                worn |= nd.binary_erosion(old["face"] > 127, iterations=3)
            want, neck = neck_skin(want, (pic, m), line, self.skin(n - 1, a), worn)
            if neck.any():
                want = neck_edge(want, neck, m, line[1])[0]
            figure = np.where(out, m, figure)
        return dict(want=want, low=low, out=out, neck=neck, figure=figure, off=off)

    def bearded(self, off, a):
        """a beard begins below the forehead, hair at the crown however long it is; a jaw comes out where the beard was"""
        face = self.labels(-1, a).get("face")
        if not off.any() or face is None or not (face > 127).any():
            return False
        rows = np.flatnonzero((face > 127).any(1))
        return bool(np.percentile(np.nonzero(off)[0], 5) > rows[0] + .3 * len(rows))

    def lay_large(self, n, a, small):
        """the large head of the stage before with all that differs in this small picture"""
        x0, y0, side = self.head(a)
        cut = np.s_[y0:y0 + side, x0:x0 + side]
        up = lambda v: cv2.resize(v.astype("float32"), (1024, 1024), interpolation=cv2.INTER_LINEAR)
        t = up(np.abs(small - read(self.picture(n - 1, a))).max(-1)[cut] > 0)[..., None]
        return self.large(n - 1, a) * (1 - t) + up(small[cut]) * t

    def put_back(self, n, a, pic, fresh):
        """(picture, labels) of a drawn bald head: below the collar line all is as it was, but for the jaw a beard has hidden"""
        k = self.kept_below(n, a)
        if k is None:
            return pic, fresh
        back = k["low"].copy() if self.naked(n) else k["low"] & ~near(k["off"], 4)      # under hair that lies on clothes the drawing counts
        if self.naked(n) and self.bearded(k["off"], a) and "face" in fresh:
            back &= ~(near(self.jaw(fresh["face"] > 127, a, read(pic)), 1) & near(k["off"], 4))
        old = self.labels(n - 1, a)
        gone = self.f["layers"][n]["parts"]
        fresh = {p: np.where(back, k["figure"] * 255 if p == "figure" else old[p] * (p not in gone) if p in old else 0, v).astype("uint8")
                 for p, v in fresh.items()}
        small, big = Path(pic), read(self.big[str(pic)])
        if big.shape[0] != 1024:
            big = cv2.resize(big, (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
        x0, y0, side = self.head(a)
        t = cv2.resize(back[y0:y0 + side, x0:x0 + side].astype("float32"), (1024, 1024), interpolation=cv2.INTER_LINEAR)[..., None]
        out, large = small.with_name(small.stem + "_kept.png"), small.with_name(small.stem + "_kept_big.png")
        res = np.where(back[..., None], k["want"], read(small))
        if self.naked(n):                                            # the drawing likes to pull the dummy up to the jaw: down to the line the neck is skin
            res, grey = neck_skin(res, self.stem(n, a), self.line(a), self.skin(n - 1, a), old.get("hand", old["figure"] * 0) > 127)
            if grey.any():
                res, grey = neck_edge(res, grey, self.stem(n, a)[1], self.line(a)[1], bare_ground(read(self.picture(n - 1, a)), k["figure"]))
            t = np.maximum(t, cv2.resize(near(grey, 2)[y0:y0 + side, x0:x0 + side].astype("float32"), (1024, 1024), interpolation=cv2.INTER_LINEAR)[..., None])
        save(res, out)
        save(big * (1 - t) + self.lay_large(n, a, res) * t, large)
        self.big[str(out)] = str(large)
        return out, fresh

    def trunk(self, a):
        return np.array(Image.open(self.f["trunk"][a]).convert("RGBA"))[..., 3] > 127 if a in self.f["trunk"] else self.inside(a)

    def dummy(self, n, a):
        x = self.f["layers"][n]
        return self.whole(n, a)[:2] if x.get("bare") and a in self.f["body"] else None

    def behind(self, n):
        """names of the parts that grow on the trunk and are still on the figure: they stand behind the body. What grows on the head stands beside it"""
        old = self.labels(-1, "180") if self.picture(-1, "180").is_file() else {}
        rows = np.flatnonzero((old["figure"] > 127).any(1)) if old else []
        head = rows[0] + .2 * np.ptp(rows) if len(rows) else 0
        return [p for y in self.f["layers"][n + 1:] if y.get("natural") for p in y["parts"] if p in old and (old[p] > 127).any() and np.median(np.nonzero(old[p] > 127)[0]) > head]

    def shown(self, n, a):
        """the dummy without the places where a garment was laid over it"""
        got = self.dummy(n, a)
        return got and (got[0], got[1] & ~self.laid.get((n, a), got[1] & False))

    def limbs(self, x, a):
        """where the drawn arms lie in this view, for a flat piece that is worn on the trunk; None for all others"""
        if not x.get("flat") or x.get("kind") == "hair":
            return None
        with self.lock:
            if self.arms is None:
                got = label(self.f, "arms", {v: self.f["views"][v] for v in self.f["views"]}, {"arm": "arm"})
                self.arms = {v: m["arm"] > 127 for v, m in got.items()}
            if x["id"] not in self.worn:
                on = [(np.any([old[p] > 127 for p in x["parts"] if p in old] or [self.arms[v] & False], 0), self.arms[v]) for v in self.arms
                      if self.picture(-1, v).is_file() and (old := self.labels(-1, v))]
                self.worn[x["id"]] = sum(int((m & k).sum()) for m, k in on) > .5 * max(1, sum(int(m.sum()) for m, _ in on))
        return None if self.worn[x["id"]] else self.arms[a]

    def arm(self, n, a):
        return self.whole(n, a)[2]

    def true(self, n, a):
        """the pixels of a stage that are still those of the original drawing"""
        return np.abs(read(self.picture(n, a)) - read(self.picture(-1, a))).max(-1) == 0

    def samples(self, p, view):
        """colours of one garment in the original drawings of the other views"""
        got = []
        for a in self.f["views"]:
            on = {k: v > 127 for k, v in self.labels(-1, a).items()}
            if a != view and p in on:
                ref = nd.binary_erosion(on[p], iterations=3)
                for q in on:
                    if q not in ("figure", p) and on[q].sum() < on[p].sum():
                        ref &= ~on[q]
                got.append(blur(lab(read(self.picture(-1, a))), 2)[ref])
        return np.concatenate(got) if got else None

    def begin(self):
        """the dressed pictures and their labels"""
        todo = [a for a in self.f["views"] if not self.picture(-1, a).is_file()]
        if not todo:
            return
        what = words(self.f, 0)
        got = label(self.f, "dressed-" + "-".join(todo), {a: self.f["views"][a] for a in todo}, what)
        for a in todo:
            self.keep(-1, a, read(self.f["views"][a]), got[a])
        for x in self.f["layers"]:                                   # a ring round a sleeve is no part of the straps over the chest
            if x.get("flat") and x.get("kind") != "hair" and self.limbs(x, todo[0]) is not None:
                for a, old in off_the_arms(old_ := {a: self.labels(-1, a) for a in todo}, self.arms, x, self.f["over"]).items():
                    if old is not old_[a]:
                        self.keep(-1, a, read(self.f["views"][a]), old)

    def piece(self, n, a, cur, old, off, res=None):
        """the object as far as it is seen, and the places where something else lies over it"""
        x = self.f["layers"][n]
        save(off * 255, self.at(n) / f"removed_{a}.png")
        alone = only_hair(cur, off, self.skin(n, a)) if x.get("kind") == "hair" else off
        over = np.any([old[p] > 127 for p in self.f["over"] if p in old and p not in x["parts"]] or [np.zeros_like(off)], 0)
        rgba, shade = np.dstack([cur, alone * 255]), None
        if res is not None and alone.any() and not x.get("bare") and x.get("kind") != "hair":
            rgba, shade = lifted(cur, res, off, over & ~off, surface.scale(old["figure"] > 127))
        save(rgba, self.at(n) / f"seen_{a}.png")
        _optional(self.at(n) / f"shadow_{a}.png", shade)
        hull = cv2.morphologyEx(np.pad(off, 80).astype("uint8"), cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (121, 121)))[80:-80, 80:-80] > 0
        save((over & hull & ~off) * 255, self.at(n) / f"covered_{a}.png")

    def check_whole(self, n, views):
        """Check all views before even the first cut or optional shadow change."""
        from owned_paths import report_folder
        report_folder(self.at(n) / "cut", "peel-cut", create=False)
        for a in views:
            for kind in ("opening", "whole", "made", "worn", "alone", "shadow", "inside", "whole_drafts", "inside_drafts"):
                _ownership(self.at(n) / f"{kind}_{a}.png")

    def whole_piece(self, n, a, seeds=2):
        """the piece of one view as a layer of its own: as it was lifted, and what an arm before it hides from a drawing of the piece alone"""
        x, old = self.f["layers"][n], self.labels(n - 1, a)
        cur, u = read(self.picture(n - 1, a)), surface.scale(old["figure"] > 127)
        piece = np.array(Image.open(self.at(n) / f"seen_{a}.png"))[..., 3] > 127
        if not piece.any():
            return {"view": a, "whole": False, "why": "nothing of it is seen here"}
        wrong = [m > 127 for m in label(self.f, f"not-{x['id']}-{a}", {a: self.picture(n - 1, a)}, x["not_it"])[a].values()] if x.get("not_it") else []
        for q in (q for y in self.f["layers"][n + 1:] for q in y["parts"] if q in old and q not in x["parts"]):      # a mark that holds the piece too says nothing
            m = old[q] > 127
            wrong += [m] if (m & piece).sum() < .5 * min(m.sum(), piece.sum()) else []
        piece &= ~np.any(wrong or [piece & False], 0)
        arms = label(self.f, "arms", {v: self.f["views"][v] for v in self.f["views"]}, {"arm": "arm"})[a]["arm"] > 127
        hands = np.any([old[p] > 127 for p in self.f["over"] if p in old and p not in ("hair", "face")] or [arms & False], 0)
        front = arms | hands
        cover, said, made = cover_of(piece, nd.binary_closing(front, iterations=3) & ~piece, u), {}, piece & False
        wrong, bare = np.any(wrong or [piece & False], 0), read(self.picture(n, a)).round().astype("uint8")
        def cut(jobs):
            from owned_paths import report_folder
            folder = self.at(n) / "cut"
            finish = report_folder(folder, "peel-cut")
            try:
                return layer_matte.cut_marked(jobs, workdir=folder, priority=int(os.environ.get("PEEL_PRIORITY", 1)))
            finally:
                finish()
        was = cur.round().astype("uint8")
        gaps = gaps_in(was, bare, piece, ~near(piece | (old["figure"] > 127), 6 * u), u)
        if work := [old[q] > 127 for q in x.get("open_work", []) if q in old]:
            gaps |= beneath(was, bare, piece & np.any(work, 0), piece & ~np.any(work, 0), u)
        rgba = cut([{"picture": was, "mask": piece, "front": cover | hands & ~piece | nd.binary_opening(front & ~piece, np.ones((2 * max(3, round(3 * u)) + 1,) * 2)), "others": wrong, "behind": bare, "openings": gaps}])[0]
        piece = rgba[..., 3] > 127
        if cover.any():
            steps = [{"id": f"v{a}s{k}", "kind": "edit", "engine": "klein", "input": str(self.picture(n - 1, a)), "seed": self.f.get("seed", 100) + 1000 * n + int(a) + 32500 + k,
                      "prompt": alone_words(x, a) if k % 2 else armless_words(x)} for k in range(2 * seeds)]
            name = f"whole-{x['id']}-{a}-{hashlib.sha1(json.dumps(steps).encode() + self.picture(n - 1, a).read_bytes()).hexdigest()[:6]}"
            got = art(self.f, name, steps)
            marks, laid, shown, drafts = label(self.f, name, got, x["parts"]), [], [], []
            for t in steps:
                pic, mark = read(got[t["id"]]), np.max(list(marks[t["id"]].values()), 0)
                if pic.shape[:2] != piece.shape:
                    pic, mark = cv2.resize(pic, piece.shape[::-1]), cv2.resize(mark, piece.shape[::-1])
                pic, mark = laid_on(pic, mark, piece, near(cover, 3 * u))
                if (work := np.any([m > 127 for q, m in marks[t["id"]].items() if q in x.get("open_work", [])] or [False], 0)).any():
                    work, on = near(cv2.resize(work.astype("uint8"), piece.shape[::-1]) > 0, 2 * u), mark > 127
                    ground = np.full(pic.shape, np.median(pic[~near(on, 6 * u)], 0).round(), np.uint8)
                    mark = np.where(beneath(pic.clip(0, 255).round().astype("uint8"), ground, work & on, on & ~work, u), 0, mark).astype("uint8")
                laid.append((mark, *fitted(rgba, pic, mark, cover, u)))
                shown.append(near(work, 4 * u) & ~laid[-1][5] if work.any() else piece & False)
            cuts = cut([{"picture": d[4], "mask": d[5], "front": left_alone(was, d[4], d[5] & wrong & ~near(piece, 1)), "cover": near(cover, 3 * u) & ~s, "openings": s} for d, s in zip(laid, shown)])
            for t, (mark, res, share, apart, *_), draft in zip(steps, laid, cuts):
                res, new = made_whole(rgba, draft, res, share)
                fit = fits_seen(piece, mark > 127, near(cover, 3 * u))
                full = filled(mark > 127, piece, cover)
                line_note = f"lines miss by {apart:g} px at the join" if isinstance(apart, (int, float)) else "line mismatch at the join was not measured"
                drafts.append((str(t["seed"]), res, new, [f"lies on what was seen by {fit:.0%}", f"{full:.0%} of what was hidden is there", line_note], fit * full, draft))
            drafts.sort(key=lambda d: -d[4])
            on = lambda v: v[..., :3] * (v[..., 3:] / 255) + 192 * (1 - v[..., 3:] / 255)
            sheet, chosen = self.at(n) / f"whole_drafts_{a}.png", (x.get("take_whole") or {}).get(a)
            takes, panels = {}, []
            for seed, res, new, notes, _, draft in drafts:
                takes[seed] = (seed, "join", res, new, notes)
                takes[f"{seed}-whole"] = (seed, "whole", draft, cover & (draft[..., 3] > 127), notes)
                panels.extend([(seed, on(res.astype("float32")), ["joined", *notes]),
                               (f"{seed}-whole", on(draft.astype("float32")), ["fitted draft taken whole", *notes])])
            offers(on(rgba.astype("float32")), panels, near(piece | cover, 9), sheet)
            chosen = chosen if isinstance(chosen, str) and chosen in takes else None
            seed, mode, rgba, made, notes = takes[chosen or drafts[0][0]]
            said = {"seed": seed, "take": mode, "drafts": str(sheet), "look": "taken by the caller" if chosen else UNSEEN, "notes": notes}
        piece = rgba[..., 3] > 127
        held = x.get("colour_from")
        if held and a != held and (first := self.at(n) / f"whole_{held}.png").is_file():
            rgba = item_tone.hold(rgba, np.array(Image.open(first)))
            said["colour"] = f"led to view {held}"
        gap = opening(rgba[..., 3] > 127, old["figure"] > 127, u)
        if gap.any() and x.get("inside"):                            # scraps of an inside that was seen in part: the drawing of it takes their place
            scraps = in_opening(rgba[..., 3] > 0, gap, u)
            rgba[scraps], gap, made = 0, gap | scraps, made & ~scraps
            piece = piece & ~scraps
        save(gap * 255, self.at(n) / f"opening_{a}.png")
        if gap.any() and not x.get("inside"):
            said["inside"] = "its inside shows here and is missing: say in `inside` what one sees there"
        save(rgba, self.at(n) / f"whole_{a}.png")
        if a in x.get("without", {}) and (shadow := self.at(n) / f"shadow_{a}.png").is_file():      # two given pictures differ in their ground too: that is no shadow
            shade = np.array(Image.open(shadow))
            shade[~(old["figure"] > 127) | piece, 3] = 0
            _optional(shadow, shade)
        save(made * 255, self.at(n) / f"made_{a}.png")
        shade = np.array(Image.open(shadow)).astype("float32") if (shadow := self.at(n) / f"shadow_{a}.png").is_file() else None
        bare = read(x["without"][a]) if a in x.get("without", {}) else read(self.picture(n, a))
        save(worn(rgba, shade, bare, read(self.picture(n - 1, a)), made), self.at(n) / f"worn_{a}.png")
        save(rgba[..., :3] * (rgba[..., 3:] / 255) + 192 * (1 - rgba[..., 3:] / 255), self.at(n) / f"alone_{a}.png")
        return {"view": a, "whole": str(self.at(n) / f"whole_{a}.png"), "made_pixels": int(made.sum()), **said}

    def inner_sides(self, n, views, seeds=2):
        """what one sees inside the whole piece once nobody wears it: a layer behind it, only where the wearer filled an opening"""
        x, steps, gaps = self.f["layers"][n], [], {}
        for a in views:
            words, gap = inside_words(x, a), read(self.at(n) / f"opening_{a}.png")[..., 0] > 127 if (self.at(n) / f"opening_{a}.png").is_file() else None
            _optional(self.at(n) / f"inside_{a}.png")
            if not words or gap is None or not gap.any():
                continue
            gaps[a] = gap
            steps += [{"id": f"i{a}s{k}", "kind": "edit", "engine": "klein", "steps": 4, "sampler": "euler", "scheduler": "flux2", "input": str(self.at(n) / f"alone_{a}.png"),
                       "seed": self.f.get("seed", 100) + 1000 * n + int(a) + 42500 + k, "prompt": words} for k in range(seeds)]
        if not steps:
            return []
        name = f"inside-{x['id']}-{hashlib.sha1(json.dumps(steps).encode() + b''.join((self.at(n) / f'alone_{a}.png').read_bytes() for a in gaps)).hexdigest()[:6]}"
        got, said = art(self.f, name, steps), []
        marks = label(self.f, name, got, x["parts"])
        for a, gap in gaps.items():
            rgba, drafts = np.array(Image.open(self.at(n) / f"whole_{a}.png")), []
            piece, u = rgba[..., 3] > 127, surface.scale(self.labels(n - 1, a)["figure"] > 127)
            for t in (t for t in steps if t["id"].startswith(f"i{a}s")):
                pic, mark = read(got[t["id"]]), np.max(list(marks[t["id"]].values()), 0)
                if pic.shape[:2] != piece.shape:
                    pic, mark = cv2.resize(pic, piece.shape[::-1]), cv2.resize(mark, piece.shape[::-1])
                away = lambda p, by=20: np.abs(p - np.median(p[~near(piece | gap, 12 * u)], 0)).max(-1) > by        # the mark can leave out an inside that lies in shade
                named = near(mark > 127, 2 * u)
                pic, mark = laid_on(pic, np.maximum(mark, nd.binary_opening(away(pic), iterations=1) * np.uint8(255)), piece | gap, gap & False)
                there = (mark > 127) & (away(pic) | named & away(pic, 6)) & near(gap, 3 * u) & (gap | near(piece, 1))         # it reaches a little under the piece
                light = pic.mean(-1) - np.median(pic[~near(piece | gap, 12 * u)])
                there &= (light < 8) | (np.median(light[there]) > 0 if there.any() else True)        # the picture model lays a bright seam around dark things
                lb, k = nd.label(there & gap)                        # a patch that no word found is a shadow on the ground
                there &= near(np.isin(lb, 1 + np.flatnonzero(np.asarray(nd.mean(named, lb, range(1, k + 1))) > .3)) if k else there & False, 2 * u)
                lb, k = nd.label(gap)
                below = np.maximum.accumulate(piece[::-1], 0)[::-1]
                ring = np.isin(lb, 1 + np.flatnonzero(np.asarray(nd.mean(below, lb, range(1, k + 1))) > .8)) & below      # in a neck the back goes down behind the front edge without a gap, however pale it is
                there |= (nd.binary_fill_holes(there | piece) | np.maximum.accumulate(nd.binary_closing(there, iterations=max(1, round(4 * u))) & ring, 0) & ring) & gap
                layer = np.dstack([pic * there[..., None], there * 255.]).round().astype("uint8")
                drafts.append((str(t["seed"]), layer, [f"fills {(there & gap).sum() / gap.sum():.0%} of the opening"], (there & gap).sum()))
            drafts.sort(key=lambda d: -d[3])
            on = lambda under, v: under * (1 - v[..., 3:] / 255) + v[..., :3] * (v[..., 3:] / 255)
            grey, chosen, sheet = np.full((*piece.shape, 3), 192.), (x.get("take_inside") or {}).get(a), self.at(n) / f"inside_drafts_{a}.png"
            offers(on(grey, rgba), [(d[0], on(on(grey, d[1]), rgba), d[2]) for d in drafts], piece | gap, sheet)
            best = next((d for d in drafts if d[0] == chosen), drafts[0])
            _optional(self.at(n) / f"inside_{a}.png", best[1])
            save(on(on(grey, best[1]), rgba), self.at(n) / f"alone_{a}.png")
            said.append({"view": a, "inside": str(self.at(n) / f"inside_{a}.png"), "seed": best[0], "drafts": str(sheet), "look": "taken by the caller" if best[0] == chosen else UNSEEN, "notes": best[2]})
        return said

    def note(self, n):
        """the layer's own record; the pictures of the object alone lie beside it as object_VIEW.png"""
        x = self.f["layers"][n]
        row = self.log["layers"].setdefault(x["id"], {"views": {}})
        row.update(order=n + 1, folder=str(self.at(n).relative_to(self.work)), say=x["say"], parts=x["parts"],
                   body_comes_out=bool(x.get("bare")), without={a: f"without_{a}.png" for a in self.f["views"]})
        rows = []
        for i, y in enumerate(self.f["layers"]):
            open_ = {a: v["open"] for a, v in self.log["layers"].get(y["id"], {}).get("views", {}).items() if v.get("open")}
            if self.log["layers"].get(y["id"], {}).get("open"):
                open_["all"] = [self.log["layers"][y["id"]]["open"]]
            under, first = self.under(i), self.log["layers"].get(y["id"], {}).get("views", {}).get("000", {})
            rows.append(dict(id=y["id"], name=y["say"], kind=y.get("kind", "cloth"), material=y.get("material"),
                             colour=y.get("colour"), under=under, seed=first.get("seed"), **({"open": open_} if open_ else {}),
                             **({"refused": why} if (why := self.log["layers"].get(y["id"], {}).get("refused")) else {}), **y.get("row", {})))
            rows += [dict(under=under, seed=first.get("seed")) | extra for extra in y.get("also", [])]
        with self.lock:
            _text(scratch(self.f) / "layers.json", json.dumps(rows, indent=1))

    def under(self, n):
        """the layers this one lies on: those whose place in the next pictures was under its cut-out"""
        files = {a: self.at(n) / f"removed_{a}.png" for a in self.f["views"]}
        files = {a: p for a, p in files.items() if p.is_file()}
        stamp = tuple((a, p.stat().st_mtime_ns) for a, p in files.items())
        if self.lies.get(n, (None,))[0] == stamp:
            return self.lies[n][1]
        hit = {}
        for a, p in files.items():
            off, now = read(p)[..., 0] > 127, self.labels(n, a)
            for m in range(n + 1, len(self.f["layers"])) if now else ():
                hit[m] = hit.get(m, 0) + sum(int((off & (now[q] > 127)).sum()) for q in self.f["layers"][m]["parts"] if q in now)
        got = [self.at(m).name for m in sorted(hit) if hit[m] > 200] or ["base"]
        self.lies[n] = stamp, got
        return got

    def draw(self, n, views, rnd, seeds):
        x, steps, given, what, plain_, peek, whole = stages(self.f)[n], [], [], words(self.f, n), {}, {}, {}
        for a in views:
            if a in x.get("without", {}):
                given.append({"id": f"v{a}s0", "seed": GIVEN, "input": x["without"][a]})
                continue
            # one other view and no more: beside two pictures of the figure the model draws a sheet of several figures (6 of 6). A bare back is drawn better without
            alone_ = a == "000" or a == "180" and x.get("bare") and a not in x.get("from_front", ()) and x.get("row", {}).get("form") not in ("limb", "close")
            front = [] if alone_ else [str(self.picture(n, "000"))]
            body = []
            if x.get("bare") and a in self.f["body"] and a not in (x.get("stand") or {}):
                plain = scratch(self.f) / f"body_{a}.png"
                plain.is_file() or save(read(self.f["body"][a]) if self.f.get("dummy", SHADE) == SHADE else np.where((got := self.grey("body", a))[1][..., None], got[0], 188), plain)
                body = [str(plain)]
            zone = scratch(self.f) / "tries" / self.at(n).name / f"{a}_place_{rnd}.png"
            free = place(self.before(n, a), x, self.f["over"], self.more.get((n, a)))
            if (arm := self.limbs(x, a)) is not None:
                free = free & ~near(arm, 1)
            save(free * 255, zone)
            start, ready = self.picture(n - 1, a), None
            if x.get("kind") == "hair":                              # drawn large on the head alone
                steps += self.close(n, a, zone, rnd, seeds)
                continue
            if (dummy := self.dummy(n, a)) is not None:
                ready = undress(read(start), self.before(n, a), x, self.f["over"], free, dummy, a in (x.get("stand") or {}) or x.get("beside") == "", read(self.picture(-1, a)), self.behind(n))      # wide shoes too: nothing but the body comes out
                old, mine = self.labels(n - 1, a), free & False
                lent = far_half(old, x, self.f["over"]) if a in ("090", "270") else mine
                if ready is not None and x.get("beside") == "" and lent.any():      # half of the far hand was behind the layer: it is drawn whole, not replaced by the body's own
                    dummy = self.whole(n, a, far=False)[:2]
                    ready = undress(read(start), self.before(n, a), x, self.f["over"], free, dummy, True, read(self.picture(-1, a)), self.behind(n))
                    ready, mine = self.far_hand(n, a, ready, lent, dummy[1])
                if ready is not None and x.get("beside") == "" and (rest := self.peeks(n, a)):
                    clean, tall = ready, np.ptp(np.flatnonzero(dummy[1].any(1)))
                    more_ = " and ".join(y["say"] for y in rest)
                    peek[a] = f"{more_[:1].upper()}{more_[1:]} are seen whole, also where the {x['id']} covered them."
                    shoe = np.any([old[p] > 127 for y in rest for p in y["parts"] if p in old] or [free & False], 0)
                    free = free & near(shoe, .05 * tall)
                    if a in ("090", "270") and shoe.any() and np.flatnonzero(shoe.any(1))[-1] > np.flatnonzero((old["figure"] > 127).any(1))[-1] - .03 * tall:
                        ready, filled = heels(ready, shoe, near(shoe, .09 * tall) & ~(old.get("hand", old["figure"] * 0) > 127), dummy[1], a == "090")
                        free |= near(filled, 4)
                        peek[a] += " They are closed all round: the back part goes up round the heel to the ankle on both feet."
                    save(free * 255, zone)
                    self.stands[n, a] = ~near(free, 6)
                    whole[a] = [p for y in rest for p in y["parts"]], free, dummy[1], clean, mine
                elif ready is not None and x.get("beside") == "":      # nothing but the body comes out: it stands there, nothing is drawn
                    path = zone.with_name(f"{a}_start_{rnd}.png")
                    save(ready, path)
                    self.stands[n, a] = free | True
                    old = self.before(n, a)
                    lbl = {p: old.get(p, np.zeros_like(old["figure"])) * (p not in x["parts"]) for p in what}
                    gone = np.any([old[p] > 127 for p in x["parts"] if p in old], 0)
                    lbl["figure"] = (((old["figure"] > 127) & ~near(gone, 4) | dummy[1] & free | mine) * 255).astype("uint8")
                    if mine.any():
                        lbl["hand"] = np.where(mine, 255, lbl["hand"]).astype("uint8")
                    plain_[a] = [("body", 0, str(path), lbl)]
                    continue
            if ready is not None:
                goes = x.get("rises") or x.get("falls")
                if goes in what and goes in (old := self.labels(n - 1, a)):
                    kept = np.any([old[p] > 127 for p in self.f["over"] if p in old] + [old[p] > 127 for y in self.f["layers"][:n] for p in y["parts"] if p in old] or [free & False], 0)
                    here = np.any([old[p] > 127 for p in x["parts"] if p in old], 0)
                    ready, laid = rise(ready, old, goes, dummy[1], self.waist(), ~kept & ~self.arm(n, a)) if x.get("rises") \
                        else fall(ready, old, goes, here, dummy[1], ~kept)
                    ready, seam = join_on(ready, old[goes] > 127, laid, ~kept & ~self.arm(n, a), surface.scale(old["figure"] > 127))
                    self.laid[n, a], self.seam[n, a] = laid, seam
                    if laid.any():                                   # the body itself is not drawn, only where the garments go on
                        rim = np.any([near(old[p] > 127, 26) for y in self.f["layers"][n + 1:] for p in y["parts"]
                                      if p in old and p != goes and (old[p] > 127).sum() > 60 and y["id"] != "hair"] or [free & False], 0)
                        first = np.any([old[p] > 127 for p in self.f["over"] if p in old] or [free & False], 0)
                        free = free & near(laid | seam, 16) | rim & near(here, 12) & ~first
                        for y in self.f["layers"][n + 1:]:           # what lies closer to the body and was covered gets its own colour already
                            for p in y["parts"]:
                                if p in old and p != goes and y.get("colour"):
                                    lost = (old[p] > 127) & here & near(dummy[1], 8) & ~first
                                    if 200 < lost.sum() < .1 * here.sum():
                                        tone = np.float32([int(y["colour"][i:i + 2], 16) for i in (1, 3, 5)])
                                        soft = np.clip(blur(near(lost, 2) & ~first, 1.5), 0, 1)[..., None]
                                        ready = ready * (1 - soft) + tone * soft
                        save(free * 255, zone)
                start, front, body = zone.with_name(f"{a}_start_{rnd}.png"), [], []
                save(ready, start)
            seen = not x.get("bare") and self.can_run_on(n, a)       # what lies under it is seen right beside it
            if ready is None and self.apart(n, a).any():
                start = zone.with_name(f"{a}_start_{rnd}.png")
                save(self.painted(n, a), start)
            # a wide piece over other clothes: within its outline alone the model keeps its colour and leaves a step where it ended; the first time the whole figure is drawn
            free_hand = rnd < 2 and a not in x.get("from_front", ()) and ready is None and not seen and not x.get("bare") and (free & (self.labels(n - 1, a)["figure"] > 127)).sum() > WIDE * (self.labels(n - 1, a)["figure"] > 127).sum()
            for s in range(seeds):
                led = bool(front) and not seen and (s % 2 == 0 or a in x.get("from_front", ()))
                refs = (front if led else []) + body      # every second draft without them: they can bring their own pattern along
                steps.append({"id": f"v{a}s{rnd * seeds + s}", "kind": "edit", "engine": "klein", "input": str(start),
                              **({} if free_hand else {"mask": str(zone)}), "seed": self.f.get("seed", 100) + 1000 * n + 10 * int(a) + rnd * seeds + s + self.turn(n, a),
                              "prompt": (bare_words(x) if seen else prompt(self.f, n, a, led, bool(body), ready is not None, peek.get(a))) + (f" {t}" if (t := self.asked(n, a).get(rnd)) else ""),
                              # with a reference the whole picture is drawn: into a cut-out the model would paint a whole figure
                              **({"references": refs, "crop_context": None} if refs else {})})
        if not steps and not given:
            return plain_
        seen = [Path(v) for t in (*steps, *given) for v in (t["input"], *([t["mask"]] if "mask" in t else []), *t.get("references", []))]
        tag = hashlib.sha1(json.dumps(steps + given).encode() + b"".join(p.read_bytes() for p in seen)).hexdigest()[:6]
        name = f"{n + 1:02d}-{x['id']}-{'-'.join(views)}-r{rnd}-{tag}"
        got = (art(self.f, name, steps) if steps else {}) | {t["id"]: Path(t["input"]) for t in given}
        steps += given
        if x.get("kind") == "hair":
            got = {k: self.back_in(n, k[1:4], v, rnd) for k, v in got.items()}
        found, new = {}, {}
        for t in steps:
            if self.seen_from(n, a := t["id"][1:4]).get("flat"):     # lies flat on other clothes: outline and labels stay as they were
                old = self.labels(n - 1, a)
                found[t["id"]] = {p: old.get(p, np.zeros_like(old["figure"])) * (p not in x["parts"]) for p in what}
            else:
                new[t["id"]] = got[t["id"]]
        if new:
            found |= label(self.f, name, new, what, x["id"])
        for t in steps:
            if (a := t["id"][1:4]) in whole:                         # a hem or a sock the drawing brought along does not count
                pic, found[t["id"]] = only_these(read(got[t["id"]]), whole[a][3], found[t["id"]], *whole[a][:3])
                if whole[a][4].any():
                    found[t["id"]] |= {p: np.where(whole[a][4], 255, found[t["id"]][p]).astype("uint8") for p in ("figure", "hand")}
                got[t["id"]] = Path(t["input"]).with_name(f"{t['id']}_only.png")
                save(pic, got[t["id"]])
        return plain_ | {a: [(t["id"], t["seed"], got[t["id"]], found[t["id"]])
                    for t in steps if t["id"].startswith("v" + a)] for a in views if a not in plain_}

    def far_hand(self, n, a, ready, lent, body):
        """the picture with the far hand drawn whole behind the body, and where it is; as it was when no drawing fits the half that was seen"""
        cur, old = read(self.picture(n - 1, a)), self.labels(n - 1, a)
        off = np.any([old[p] > 127 for p in self.f["layers"][n]["parts"] if p in old], 0)
        d = scratch(self.f) / "tries" / self.at(n).name
        pic, (x0, y0, size) = half_hand(cur, lent, off)
        save(pic, d / f"{a}_hand.png")
        arm = old.get("forearm", old["figure"] * 0) > 127            # a bit of the far arm above the hand goes with it
        lb, _ = nd.label((arm | lent) & ~body)
        gone_ = lent | arm & np.isin(lb, np.setdiff1d(np.unique(lb[lent]), [0])) & near(lent, int(.8 * np.ptp(np.nonzero(lent)[0])))
        front = body | (old["figure"] > 127) & ~near(off, 1) & ~near(gone_, 2)
        lb, k = nd.label(front & ~body)                              # crumbs between sleeve and hand are neither
        front &= body | (np.bincount(lb.ravel(), minlength=k + 1) > 200)[lb]
        say, best = HAND.format(thumb="left" if a == "090" else "right"), (0, None)      # it points where the figure looks

        def judged(raw):
            nonlocal best
            new, m, fit = alone(raw, size, (x0, y0), lent)
            if fit and fit * seamless(raw) > best[0]:
                best = fit * seamless(raw), (new, m), raw
        if (other := self.hands.get((n, "270" if a == "090" else "090"))) is not None:      # the other hand from its own side: the same picture mirrored
            judged(other[:, ::-1])
        for rnd in range(2):
            if best[0] > .3:
                break
            steps = [{"id": f"h{a}s{2 * rnd + s}", "kind": "edit", "engine": "klein", "input": str(d / f"{a}_hand.png"), "seed": self.f.get("seed", 100) + 1000 * n + 10 * int(a) + 5 + 2 * rnd + s, "prompt": say} for s in (0, 1)]
            tag = hashlib.sha1((d / f"{a}_hand.png").read_bytes() + say.encode()).hexdigest()[:6]
            for p in art(self.f, f"{n + 1:02d}-{self.at(n).name}-hand-{a}-r{rnd}-{tag}", steps).values():
                judged(read(p))
        if best[1] is None:
            self.log["layers"].setdefault(self.at(n).name, {}).setdefault("far_hand_open", []).append(a)
            return ready, lent
        self.hands[n, a] = best[2]
        out = ready.copy()
        h, w = lent.shape
        ax, ay, bx, by = max(0, x0), max(0, y0), min(w, x0 + size), min(h, y0 + size)
        cut, inn = np.s_[ay:by, ax:bx], np.s_[ay - y0:by - y0, ax - x0:bx - x0]
        gone = near(gone_, 2) & ~front                               # the half that was there, with its rim
        out = np.where(gone[..., None], bare_ground(ready, front | near(gone_, 3)), out)
        t = np.zeros(lent.shape, "float32")
        t[cut] = np.clip(blur(best[1][1], .8), 0, 1)[inn]
        t *= ~front
        laid = np.zeros_like(out)
        laid[cut] = best[1][0][inn]
        out = out * (1 - t[..., None]) + laid * t[..., None]
        return own_hand(out, t > .5, lent, cur), t > .5

    def head(self, a):
        """the square round head and neck, the same in every layer: (x0, y0, side)"""
        front, own = self.labels(-1, "000"), self.labels(-1, a)
        face = np.flatnonzero((front["face"] > 127).any(1)) if "face" in front else []
        fig = own["figure"] > 127
        top = np.flatnonzero(fig.any(1))[0]
        if not len(face):                                            # a closed helmet: the head ends where the neck of the dummy begins
            ends, rows = self.line("000"), np.flatnonzero((front["figure"] > 127).any(1))
            face = [ends[0] if ends else rows[0] + int(.14 * np.ptp(rows))]
        none = own["figure"] * 0
        chin = max(face[-1], np.flatnonzero((front["beard"] > 127).any(1))[-1]) if "beard" in front and (front["beard"] > 127).any() else face[-1]
        side = int((chin - top) * 1.45) + 24
        body = self.inside(a)
        look = body if body is not None else fig
        rows = slice(np.flatnonzero(look.any(1))[0], np.flatnonzero(look.any(1))[0] + int(.7 * (chin - top)))
        skin = (own.get("face", none) > 127) | (own.get("hair", none) > 127)
        near_top = np.flatnonzero((skin[top:chin] & fig[top:chin]).sum(0) > .25 * (chin - top))
        c = np.mean(near_top[[0, -1]]) if len(near_top) else np.mean(np.flatnonzero(look[rows].any(0))[[0, -1]])
        h, w = fig.shape
        return int(np.clip(c - side / 2, 0, w - side)), int(max(0, top - 16)), side

    def large(self, n, a):
        """the head of a stage in 1024 pixels: as it was drawn when it was drawn large, else enlarged"""
        for m in range(n, -1, -1):
            if self.f["layers"][m].get("kind") == "hair" and (p := self.at(m) / "_head" / f"{a}.png").is_file():
                return read(p)
        x0, y0, side = self.head(a)
        return cv2.resize(read(self.picture(n, a))[y0:y0 + side, x0:x0 + side], (1024, 1024), interpolation=cv2.INTER_LANCZOS4).clip(0, 255)

    def close(self, n, a, zone, rnd, seeds):
        x = self.f["layers"][n]
        x0, y0, side = self.head(a)
        cur, old = read(self.picture(n - 1, a)), self.labels(n - 1, a)
        off = np.any([old[p] > 127 for p in x["parts"] if p in old], 0)
        # what hangs down below the head lies over the dummy: there the dummy or the ground is laid in, nothing is drawn
        out = near(off, 4)
        out[y0:y0 + side, x0:x0 + side] = False
        k, small = self.kept_below(n, a), None
        if k:
            small = k["want"]
            if self.bearded(off, a):                                 # a beard cut off at the line would leave no room for the chin
                small = np.where(k["out"][..., None], cur, small)
            elif self.naked(n):
                pic, m, _ = self.whole(n, a)
                small = np.where((out & ~k["low"])[..., None], np.where(m[..., None], pic, bare_ground(cur, old["figure"] > 127)), small)
            save(small, zone.with_name(f"{a}_start_{rnd}.png"))
        elif a in self.f["body"]:
            pic, m, _ = self.whole(n, a)
            under = np.where(m[..., None], pic, bare_ground(cur, old["figure"] > 127))
            save(np.where(out[..., None], under, cur), zone.with_name(f"{a}_start_{rnd}.png"))
        else:
            save(cur, zone.with_name(f"{a}_start_{rnd}.png"))
        big = zone.with_name(f"{a}_head_{rnd}.png")
        save(self.large(n - 1, a) if small is None else self.lay_large(n, a, small), big)
        say = f"Remove {x.get('short') or x['say']}. {x.get('under_' + a) or (BALD_BACK if a == '180' else x['under'])} {STAYS + ' ' if self.naked(n) else ''}It stays the same picture in the same style with the same lines, colours and light. Change nothing else."
        return [{"id": f"v{a}s{rnd * seeds + s}", "kind": "edit", "engine": "klein", "input": str(big),      # no mask: skin and style stay in one piece
                 "seed": self.f.get("seed", 100) + 1000 * n + 10 * int(a) + rnd * seeds + s + self.turn(n, a), "prompt": say} for s in range(seeds)]

    def back_in(self, n, a, big, rnd):
        """the large head laid back into the whole figure, for the checks"""
        x0, y0, side = self.head(a)
        out = read(scratch(self.f) / "tries" / self.at(n).name / f"{a}_start_{rnd}.png")
        out[y0:y0 + side, x0:x0 + side] = cv2.resize(read(big), (side, side), interpolation=cv2.INTER_AREA)
        p = Path(big).with_name(Path(big).stem + "_whole.png")
        p = scratch(self.f) / "tries" / self.at(n).name / f"{a}_{p.parent.name[:8]}_{p.name}"
        save(out, p)
        self.big[str(p)] = str(big)
        return p

    def keep_large(self, n, a, pic, res, allowed):
        """the head as it was drawn, only where the layer was"""
        x0, y0, side = self.head(a)
        cut = np.s_[y0:y0 + side, x0:x0 + side]
        was, new = self.large(n - 1, a), read(self.big[str(pic)])
        new = cv2.resize(new, (1024, 1024), interpolation=cv2.INTER_LANCZOS4) if new.shape[0] != 1024 else new
        cur = read(self.picture(n - 1, a))
        up = lambda m: cv2.resize(m.astype("float32"), (1024, 1024), interpolation=cv2.INTER_LINEAR)
        yy, xx = np.mgrid[:cur.shape[0], :cur.shape[1]].astype("float32")      # bent into place like the small one, else a second outline stands beside the head
        there = np.zeros(allowed.shape, bool)
        there[cut] = nd.binary_erosion(allowed, iterations=2)[cut]
        whole = read(pic)
        still = (self.labels(n - 1, a)["figure"] > 127) & ~near(allowed, 1)
        ways = [lambda v: v] + [peel_match.align(to, whole, m)[1] for to, m in ((cur, still), (res, there)) if m.sum() > 2000]
        light = lambda v: (g := lab(v)[..., 0]) - blur(g, 6)
        want = light(res)
        also = min(ways, key=lambda w: np.abs(light(np.dstack([w(whole[..., c]) for c in range(3)])) - want)[there].mean() if there.any() else 0)
        k = 1024 / side
        new = cv2.remap(new.astype("float32"), (up(also(xx)[cut]) - x0 + .5) * k - .5, (up(also(yy)[cut]) - y0 + .5) * k - .5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        t = up(blur(nd.binary_erosion(allowed, iterations=2)[cut], 1.5))[..., None]
        out = was * (1 - t) + new * t
        # the light of the laid-in picture is the one that counts
        out += up(blur(res[cut] - cv2.resize(out, (side, side), interpolation=cv2.INTER_AREA), 5))
        save(out, self.at(n) / "_head" / f"{a}.png")

    def chain(self, group, last, tries, seeds):
        """one group of views through all layers: the others follow the front, which never waits for them"""
        try:
            for n in range(last + 1):
                while group != ["000"] and not self.picture(n, "000").is_file():
                    if self.stop:
                        return
                    time.sleep(1)
                self.stage(n, group, tries, seeds * 2 if group == ["000"] else seeds)      # everything hangs on the front
        except BaseException as e:
            self.stop = self.stop or e
            raise

    def all(self, last, tries, seeds):
        self.retry_left()
        self.through(last, tries, seeds)
        self.agree()                                                 # says what does not fit between views and stages. Nothing is drawn anew for it
        self.left_over(last)

    def through(self, last, tries, seeds):
        sides = [a for a in self.f["views"] if a != "000"]
        for n, x in enumerate(stages(self.f)):                       # a second pass that an earlier, stopped run still owes
            for a, v in self.log["layers"].get(x["id"], {}).get("views", {}).items():
                if v.pop("owes_mend", None) and self.picture(n, a).is_file() and (self.at(n) / f"removed_{a}.png").is_file():
                    off = read(self.at(n) / f"removed_{a}.png")[..., 0] > 127
                    self.later.append(self.side.submit(self.mend, n, a, read(self.picture(n - 1, a)), self.labels(n - 1, a),
                                                       read(self.picture(n, a)), off, np.zeros_like(off)))
        with ThreadPoolExecutor(2) as pool:
            for job in [pool.submit(self.chain, g, last, tries, seeds) for g in (["000"], sides) if g]:
                job.exception()
        if self.stop:
            raise self.stop
        for job in self.later:
            if job.exception():
                print(json.dumps({"mend": f"{type(job.exception()).__name__}: {str(job.exception())[:200]}"}), flush=True)
        self.carry()

    def words(self, n):
        """what a layer is told to do, in short: other words are a new try"""
        return hashlib.sha256(json.dumps({k: v for k, v in stages(self.f)[n].items() if k not in ("area", "less")}, sort_keys=True, default=str).encode()).hexdigest()[:12]

    def retry_left(self):
        """a view that was left dressed is tried again when somebody changed the words of the layer or deleted what was made of it. True when something is to be drawn"""
        some = False
        for n, x in enumerate(stages(self.f)):
            row = self.log["layers"].get(x["id"], {})
            for a, of in list(row.get("left_on", {}).items()):
                kept = isinstance(of, dict) and of.get("words") == self.words(n)
                if kept and (self.picture(n, a).is_file() or a not in row.get("views", {})):
                    continue
                some = True
                del row["left_on"][a]
                row.setdefault("retried", {})[a] = row.get("retried", {}).get(a, 0) + 1      # other seeds: the finished drawings of the last try would come back from the store
                self.move_away(n, a, scratch(self.f) / "aside" / f"{x['id']}_{a}_left")
                for later in stages(self.f)[n + 1:]:                 # perhaps only this one was in their way
                    self.log["layers"].get(later["id"], {}).get("left_on", {}).pop(a, None)
                self.write()
        return some

    def leave(self, n, a, why):
        """the picture before it stays, the piece is still on the figure and named"""
        x, cur, old = stages(self.f)[n], read(self.picture(n - 1, a)), self.labels(n - 1, a)
        row = self.log["layers"][x["id"]]
        self.piece(n, a, cur, old, np.any([old[p] > 127 for p in x["parts"] if p in old] or [np.zeros(cur.shape[:2], bool)], 0))
        save(np.zeros(cur.shape[:2]), self.at(n) / f"changed_{a}.png")
        self.keep(n, a, cur, {k: v for k, v in old.items() if k not in x["parts"]})
        row.setdefault("left_on", {})[a] = {"why": why, "words": self.words(n)}
        row["views"].setdefault(a, {}).update({"ok": False, "stays": True, "open": [f"it did not come off here and is still on the figure: {why}"]})
        print(json.dumps({"stage": x["id"], "view": a, "ok": False, "stays": why}), flush=True)

    def stage(self, n, group, tries, seeds):
        x = stages(self.f)[n]
        row = self.log["layers"].setdefault(x["id"], {"views": {}})
        todo = [a for a in group if not self.picture(n, a).is_file()]
        for a in list(todo):                                     # nothing of this layer is seen from here: nothing to draw
            old = self.labels(n - 1, a)
            if sum(int((old[p] > 127).sum()) for p in x["parts"] if p in old) < 60:
                cur = read(self.picture(n - 1, a))
                self.piece(n, a, cur, old, np.zeros(cur.shape[:2], bool))
                save(np.zeros(cur.shape[:2]), self.at(n) / f"changed_{a}.png")
                self.keep(n, a, cur, {k: v for k, v in old.items() if k not in x["parts"]})
                row["views"][a] = {"ok": True, "not_seen_here": True, "tries": []}
                print(json.dumps({"stage": x["id"], "view": a, "ok": True, "not_seen_here": True}), flush=True)
                todo.remove(a)
        for a in [a for a in todo if a in row.get("left_on", {})]:      # it was left on the figure: something redrawn beneath changes nothing about that
            self.leave(n, a, row["left_on"][a]["why"])
            todo.remove(a)
        drafts, rnd = {a: [] for a in todo}, 0
        while wait := [a for a in todo if rnd < max(tries, *(k + 1 for k in self.asked(n, a)), 1) or rnd < ROUNDS and all(held(t["notes"], x) for t in drafts[a])]:
            got = self.draw(n, wait, rnd, seeds)
            self.made |= self.invented(n, got)
            for a in wait:
                drafts[a] += self.settled(n, a, got[a])
                row["views"].setdefault(a, {})["rounds"] = rnd + 1
            rnd += 1
        for a in todo:
            v, usable = row["views"][a], [t for t in drafts[a] if not held(t["notes"], x)]
            v["tries"] = [{"seed": t["seed"], **t["facts"], "faults": t["notes"]} for t in drafts[a]]
            if not usable:                                           # skin in every one of them: the surface beside it runs on, or the piece stays on the figure, named
                why = "; ".join(held(drafts[a][0]["notes"], x))
                if not self.go_on(n, a, why):
                    self.leave(n, a, why)
                continue
            if usable[0]["seed"] == GIVEN:                           # nothing was drawn, there is nothing to choose
                self.use(n, a, usable[0])
                continue
            best, more, plain = self.rank(n, a, usable)
            told = [(str(t["seed"]), t["res"], t["notes"]) for t in [*usable, *more]]
            offers(read(self.picture(n - 1, a)), [*told, *([("plain", plain, ["without the model: the surface beside it goes on"])] if plain is not None else [])],
                   near(best["off"], 9), self.at(n) / f"drafts_{a}.png", goes_too(x))
            for t in (*usable, *more):
                self.store(n, a, t)
            v["drafts"] = [name for name, *_ in told] + ["plain"] * (plain is not None)
            v["look"] = UNSEEN
            if best["seed"] == "plain":
                self.go_on(n, a, "; ".join(grave(usable[0]["notes"], x)))
            else:
                self.use(n, a, best)
        with self.lock:
            if all(self.picture(n, a).is_file() for a in self.f["views"]):
                row.pop("open", None)
                if (said := never_found(x, {a: row["views"].get(a, {}) for a in self.f["views"]})):
                    row["open"] = said
                    print(json.dumps({"stage": x["id"], "ok": False, "open": [said]}), flush=True)
                row["done"] = time.strftime("%F %T")
                self.note(n)
        self.write()

    def asked(self, n, a):
        """{round: words} of what the caller said was wrong with the drawings before"""
        return {k: w for k, w in self.log["layers"].get(stages(self.f)[n]["id"], {}).get("asked", {}).get(a, [])}

    def settled(self, n, a, got):
        """each drawing of a round set into the picture before it, with what was measured on it as notes"""
        x, cur, old, out = stages(self.f)[n], read(self.picture(n - 1, a)), self.before(n, a), []
        k = self.kept_below(n, a) if x.get("kind") == "hair" else None
        for sid, seed, pic, fresh in got:
            if k:
                pic, fresh = self.put_back(n, a, pic, fresh)
            res, lbl, off, allowed, facts, still = settle(cur, old, read(pic), fresh, self.seen_from(n, a), self.f["over"], self.more.get((n, a)),
                                                          self.true(n - 1, a), lambda p, a=a: self.samples(p, a), self.shown(n, a), self.inside(a), self.trunk(a) if a in self.f["body"] else None,
                                                          *((k["low"], k["neck"]) if k else (None, self.seam.get((n, a)))))
            res, lbl, allowed, facts = self.tidy(n, a, cur, old, res, lbl, off, allowed, facts)
            if (n, a) in self.stands:                                # body and far hand stand there already: no colour is led to anything
                res = np.where((allowed & self.stands[n, a])[..., None], read(pic), res)
            if not x.get("bare") and x.get("kind") != "hair" and self.dummy(n, a) is None and self.can_run_on(n, a):
                there, arm = self.plain(n, a), self.limbs(x, a)
                res, lbl, allowed = trim(res, lbl, off, allowed, old, *there[:2], surface.scale(old["figure"] > 127))
                front, worn = np.any([old[p] > 127 for p in self.f["over"] if p in old and p not in x["parts"]] or [off & False], 0), old["figure"] > 127
                if arm is not None:                                  # the piece lies on the trunk: nothing on an arm changes
                    res, allowed, off, front = np.where(arm[..., None], cur, res), allowed & ~arm, off & ~arm, front | arm
                    lbl = {p: np.where(arm, old[p] > 127, v) if p in old and p not in x["parts"] else v & ~arm for p, v in lbl.items()}
                if facts.get("strange"):                             # judged by what is left of it, and by all of the garment it lies on
                    facts["strange"] = min(facts["strange"], round(surface.strange(cur, res, off & lbl["figure"] & ~front, worn, worn & ~near(off, 9 * surface.scale(worn)) & ~front,
                                                                                  names=numbered(there[1], self.f["over"]))[0], 3))
            out.append(dict(seed=seed, res=res, lbl=lbl, off=off, allowed=allowed, facts=facts, notes=faults(facts, x, a), pic=str(pic), still=still, cost=cost(facts)))
            save(read(pic), scratch(self.f) / "tries" / self.at(n).name / f"{a}_{seed}_drawn.png")
            save(res, scratch(self.f) / "tries" / self.at(n).name / f"{a}_{seed}_set.png")
        return out

    def rank(self, n, a, drafts):
        """(the draft that is taken when nobody looks, drafts put together from several, the place without the model). An order and no verdict: it only says which comes first"""
        x, cur, old = stages(self.f)[n], read(self.picture(n - 1, a)), self.before(n, a)
        most = max(1, *(t["facts"]["removed_px"] for t in drafts))    # of two equally clean ones the one that took more away
        drafts.sort(key=lambda t: (bool(grave(t["notes"], x)), t["cost"] - 4 * t["facts"]["removed_px"] / most))
        if x.get("bare") or x.get("kind") == "hair" or not self.can_run_on(n, a):
            return drafts[0], [], None
        plain, names, whole = self.plain(n, a)
        good = [t for t in drafts if not [b for b in grave(t["notes"], x) if not b.startswith(PIECE)]]      # the figure itself is whole in these
        if not good:
            return drafts[0], [], plain
        whole = whole & ~near(~names["figure"], 2 * surface.scale(old["figure"] > 127))      # where it only stood out there is nothing left to judge
        front = np.any([old[p] > 127 for p in self.f["over"] if p in old and p not in x["parts"]] or [whole & False], 0)
        if (arm := self.limbs(x, a)) is not None:
            front = front | arm
        figure, kinds = old["figure"] > 127, numbered(names, self.f["over"])
        beside = figure & ~near(whole, 9 * surface.scale(figure)) & ~front
        beside = cloth_beside(cur, old, beside, whole, self.f["over"])
        # the run-on picture fills the whole outline of the piece. Where a drawing shows the ground beside its own figure, or skin, a cape that hung free is simply gone
        ends = lambda t: t["lbl"]["figure"] if t["lbl"]["figure"].dtype == bool else t["lbl"]["figure"] > 127
        was, u = self.painted(n, a), surface.scale(figure)
        for t in good:
            t["skin"] = skin_like(cur, t["res"], old, whole, self.f["over"])
            t["place"] = whole & ~front & ~near(~ends(t), 2 * u) & ~t["skin"]
            t["odd"] = self.made.get((a, t["seed"]), whole & False) & t["place"]
            t["seen"] = still_there(was, t["res"], t["place"], figure, beside)
            t["new"] = surface.foreign(was, t["res"], near(t["place"], 7 * u) & ends(t) & ~front & ~t["skin"], figure, beside, kinds)[0]
        least, speck = min(t["facts"].get("strange") or 0 for t in good), 350 * u ** 2
        for t, fuss in zip(good, extra_lines([t["res"] for t in good], near(whole, 7 * u) & names["figure"] & ~front, figure)):
            t["rest"] = t["seen"] | t["new"] | t["odd"]
            t["order"] = (bool(grave(t["notes"], x)), any(not b.startswith("lines of") for b in t["notes"]), int(t["rest"].sum() / speck), fuss > .06,
                          (t["facts"].get("strange") or 0) > max(.15, least + .03), t["cost"])
        best = min(good, key=lambda t: t["order"])
        best["facts"]["new_things"] = round(float(best["new"].sum() / max(1, whole.sum())), 3)
        if not best["rest"].any():
            return best, [], plain
        told = {p: v if v.dtype == bool else v > 127 for p, v in self.seek(n, a, best["res"], best["lbl"], best["allowed"]).items() if p not in ("figure", *self.f["over"])}
        here = best["place"]
        fits = np.any([names[p] & v for p, v in told.items() if p in names] or [here & False], 0) | ~np.any(list(told.values()) or [here & False], 0)
        made, share = spotwise(was, here, figure, beside, [t["res"] for t in good], plain, kinds, ends(best), [t["odd"] for t in good],
                               numbered(told | {"figure": figure}, self.f["over"]), fits, self.rightly(cur, best["res"], old, best["lbl"], whole, x))
        left = best["odd"].any() and (np.abs(made - best["res"]).max(-1) < 2)[best["odd"]].mean() > .5
        res = np.where((near(whole, 13 * u) & ~front)[..., None], made, best["res"])
        facts = best["facts"] | {"spots_without_model": round(share, 3), "strange": round(surface.strange(cur, res, here, figure, beside, names=kinds)[0], 3),
                                 "old_lines": old_lines(was, res, here, figure=figure)}
        mixed = best | dict(seed=f"{best['seed']}-mixed", res=res, allowed=best["allowed"] | (res != cur).any(-1), facts=facts, notes=faults(facts, x, a) + (
            [f"{share:.0%} of its place was continued without the model, plain"] if share > .02 else []) + (["an ornament the picture before does not show"] if left else []))
        if (stop := grave(mixed["notes"], x)) and all(b.startswith(PIECE) for b in stop):      # the piece itself still shows: the plain surface comes first where it shows less of it
            count = lambda p: (still_there(was, p, whole & ~front, figure, beside) | surface.foreign(
                was, p, near(whole, 7 * u) & names["figure"] & ~front, figure, beside, kinds)[0]).sum()
            if count(res) >= count(plain) and not (all(b.startswith("its lines") for b in stop) and not still_there(was, res, whole & ~front, figure, beside, False).any()):
                return dict(seed="plain", off=best["off"]), [mixed], plain
        return mixed, [mixed], plain

    def store(self, n, a, t):
        """a draft with all it needs to be taken later without a card"""
        flag = lambda m: np.asarray(m) if np.asarray(m).dtype == bool else np.asarray(m) > 127
        path = self.offer(n, a, t["seed"])
        with _output(path) as stream:
            np.savez_compressed(stream, res=np.clip(t["res"], 0, 255).round().astype("uint8"), off=t["off"], allowed=t["allowed"], still=t["still"], pic=t["pic"], big=str(self.big.get(t["pic"], "")),
                                said=json.dumps({"facts": t["facts"], "notes": t["notes"]}, default=float), **{f"lbl_{p}": flag(m) for p, m in t["lbl"].items()})

    def offer(self, n, a, seed):
        from owned_paths import component
        return scratch(self.f) / "tries" / self.at(n).name / component(f"{a}_{seed}.npz")

    def use(self, n, a, t):
        """one draft becomes the picture of this view"""
        x, cur, old, v = stages(self.f)[n], read(self.picture(n - 1, a)), self.before(n, a), self.log["layers"][stages(self.f)[n]["id"]]["views"][a]
        res, lbl, off, allowed = t["res"], t["lbl"], t["off"], t["allowed"]
        if (n, a) in self.laid:                                      # what was laid in keeps its name
            goes, tone = x.get("rises") or x.get("falls"), lab(res)
            have = lbl[goes] if lbl[goes].dtype == bool else lbl[goes] > 127
            if have.any():
                lbl[goes] = have | self.laid[n, a] & (np.abs(blur(tone, 1) - np.median(tone[have], 0)).max(-1) < 22)
        lent = (self.labels(n - 1, a).get("hand", off) > 127) & ~(old.get("hand", off) > 127)
        if "hand" in lbl and a in ("090", "270") and not x.get("bare"):
            res = own_hand(res, (lbl["hand"] if lbl["hand"].dtype == bool else lbl["hand"] > 127) & allowed, lent, read(self.picture(-1, a)))
        self.keep(n, a, res, self.seek(n, a, res, lbl, allowed))
        if t["pic"] in self.big:
            self.keep_large(n, a, t["pic"], res, allowed)
        self.piece(n, a, cur, old, off & ~lent & ~self.apart(n, a), res)  # the hand is no part of the garment's own picture
        save(allowed * 255, self.at(n) / f"changed_{a}.png")
        if (line := self.outline(n, a)):
            v["outline_against_body"] = line
        v.pop("without_model", None)
        v |= {"seed": t["seed"], "ok": True, "open": t["notes"], "owes_mend": t["seed"] != GIVEN}
        print(json.dumps({"stage": x["id"], "view": a, "seed": t["seed"], "ok": True, "look": v.get("look", GIVEN if t["seed"] == GIVEN else UNSEEN), "notes": t["notes"], **t["facts"]}, default=float), flush=True)
        if t["seed"] != GIVEN:
            self.later.append(self.side.submit(self.mend, n, a, cur, old, res, off, t["still"]))
        self.write()

    def number(self, layer, a):
        names = [x["id"] for x in stages(self.f)]
        if layer not in names or a not in self.f["views"]:
            raise SystemExit(json.dumps({"ok": False, "why": f"no layer '{layer}' in view '{a}'", "layers": names, "views": list(self.f["views"])}))
        return names.index(layer)

    def take(self, layer, a, name):
        """the caller has looked at the drafts of a view and takes one. No card: what was drawn on another one goes, and the next run draws it anew"""
        n = self.number(layer, a)
        v = self.log["layers"].get(layer, {}).get("views", {}).get(a, {})
        if name not in v.get("drafts", []):
            raise SystemExit(json.dumps({"ok": False, "why": f"no draft '{name}' of {layer} {a}", "drafts": v.get("drafts", [])}))
        if name != ("plain" if v.get("without_model") else str(v.get("seed"))):
            kept = {p: p.read_bytes() for p in (self.at(n) / f"drafts_{a}.png",) if p.is_file()}
            self.move_away(n, a, scratch(self.f) / "aside" / f"{layer}_{a}")
            for p, data in kept.items():
                with _output(p) as stream:
                    stream.write(data)
            v = self.log["layers"][layer]["views"][a] = {k: v[k] for k in ("tries", "rounds", "drafts") if k in v}
            v["look"] = "taken by the caller"
            if name == "plain":
                self.go_on(n, a, "taken by the caller")
            else:
                with np.load(self.offer(n, a, name)) as d:
                    said = json.loads(str(d["said"]))
                    if str(d["big"]):
                        self.big[str(d["pic"])] = str(d["big"])
                    self.use(n, a, dict(seed=name, res=d["res"].astype("float32"), off=d["off"], allowed=d["allowed"], still=d["still"], pic=str(d["pic"]),
                                           lbl={k[4:]: d[k] for k in d.files if k.startswith("lbl_")}, **said))
        v["look"] = "taken by the caller"
        self.write()

    def ask_again(self, layer, a, words):
        """the caller says what is wrong with the drafts of a view: the next run draws one more round with these words, and all drafts lie on the sheet again"""
        n = self.number(layer, a)
        row = self.log["layers"].setdefault(layer, {"views": {}})
        row.setdefault("asked", {}).setdefault(a, []).append([max(1, row["views"].get(a, {}).get("rounds", 1)), words])
        row.get("left_on", {}).pop(a, None)
        self.move_away(n, a, scratch(self.f) / "aside" / f"{layer}_{a}")
        self.write()

    def tidy(self, n, a, cur, old, res, lbl, off, allowed, facts):
        """after a drawing is set in: the seam at an old hem is evened out and measured, loose rests become ground, and the ends of the figure are looked for"""
        x, u = stages(self.f)[n], surface.scale(old["figure"] > 127)
        if x.get("kind") == "hair":
            return res, lbl, allowed, facts
        flag = lambda v: v if v.dtype == bool else v > 127
        seam, goes = self.seam.get((n, a)), x.get("rises") or x.get("falls")
        if seam is not None and seam.any() and goes in lbl:
            seen = old[goes] > 127
            fresh = (seam | self.laid[n, a] & flag(lbl[goes])) & flag(lbl["figure"])
            whole = (fresh | seen) & flag(lbl["figure"])
            new = (np.abs(np.asarray(res, "float32") - cur).sum(-1) > 6) & whole
            for _ in range(2):                                      # the second pass takes what the first left at the ends
                res = surface.level_hem(res, whole, seen, 40 * u, new, u)
            allowed = allowed | (res != cur).any(-1)
            facts = facts | {"hem_seen": surface.hem_seen(res, whole, seen, new, u)}
        fixed = np.any([old[p] > 127 for p in self.f["over"] if p in old and p not in x["parts"] and p not in x.get("shows", [])] or [off & False], 0)
        pic, lbl, rest = loose_ends(res, lbl, bare_ground(cur, (old["figure"] > 127) | off), near(off, 40 * u) & ~fixed, self.f["over"])
        if rest.any():
            res, allowed = np.where(fixed[..., None], res, pic), allowed | rest & ~fixed
        if a in ("090", "270") and "hand" in lbl and "hand" not in (*x["parts"], *x.get("shows", [])) and self.far_seen(a) is False:
            made = made_hand(flag(lbl["hand"]), old["hand"] > 127) if "hand" in old else off & False
            if made.any():                                           # a finger tip beside the sash, where the dressed figure shows none: the next layer would make a whole hand of it
                soft = np.clip(blur(near(made, 2), 1) * 1.5, 0, 1)[..., None] * ~near((old["hand"] > 127), 1)[..., None]
                res = res * (1 - soft) + bare_ground(cur, (old["figure"] > 127) | off) * soft
                lbl, allowed = {p: flag(v) & ~made for p, v in lbl.items()}, allowed | (soft[..., 0] > 0)
        return res, lbl, allowed, facts | {"ends": self.ends(n, a, lbl, res, bare_ground(cur, (old["figure"] > 127) | off))}

    def seen_from(self, n, a):
        """the layer as it is in this view: a piece that stands out from the figure here is not flat, whatever it is elsewhere"""
        x = stages(self.f)[n]
        if not x.get("flat") or x.get("kind") == "hair":
            return x
        key = n, a, self.picture(n - 1, a).stat().st_mtime_ns
        if key not in self.out:
            self.out[key] = stands_out(self.before(n, a), x)
        return x | {"flat": not self.out[key]}

    def can_run_on(self, n, a):
        x = stages(self.f)[n]
        if x.get("shows"):                                           # a hand comes out of a glove: nothing beside it says how that looks
            return False
        if x.get("kind") == "hair" or self.dummy(n, a) is not None:
            return x.get("kind") != "hair"
        try:
            self.plain(n, a)
        except ValueError:
            return False
        return True

    def plain(self, n, a):
        key = n, a, self.picture(n - 1, a).stat().st_mtime_ns
        if key not in self.ran:
            try:
                self.ran[key] = self.ran_on(n, a)
            except ValueError as e:
                self.ran[key] = e
        if isinstance(self.ran[key], ValueError):
            raise self.ran[key]
        return self.ran[key]

    def ran_on(self, n, a):
        x = stages(self.f)[n]
        cur, old = read(self.picture(n - 1, a)), self.before(n, a)
        res, lbl, off = run_on(cur, old, self.seen_from(n, a), self.f["over"], self.inside(a), [p for y in self.f["layers"][n + 1:] if y.get("flat") for p in y["parts"]])
        if (arm := self.limbs(x, a)) is not None:
            res, off = np.where(arm[..., None], cur, res), off & ~arm
            lbl = {p: np.where(arm, old[p] > 127, v) if p in old else v for p, v in lbl.items()}
        return res, lbl, off

    def cloth_under(self, n):
        """a garment comes out under this layer beside the bare body. `beside` says which, an empty one says that there is none"""
        x = stages(self.f)[n]
        return bool(re.sub(r"Both hands are bare[^.]*\.", "", x["beside"]).strip()) if "beside" in x else any(y.get("kind") != "hair" for y in stages(self.f)[n + 1:])

    def go_on(self, n, a, why):
        """the piece taken off without the model: what lies beside it runs on, or the accepted body stands there. Plain, clean, and named as a fault"""
        x, cur, old = stages(self.f)[n], read(self.picture(n - 1, a)), self.before(n, a)
        if x.get("kind") == "hair" or x.get("bare") and self.cloth_under(n):
            return False                                             # the body laid in would swallow the garment that lies there too
        dummy, gone = self.dummy(n, a), [p for p in x["parts"] if p in old]
        off = np.any([old[p] > 127 for p in gone] or [old["figure"] < 0], 0)
        if dummy is not None:
            res = undress(cur, old, x, self.f["over"], near(off, 80), dummy, True, read(self.picture(-1, a)), self.behind(n))
            if res is None:
                return False
            lbl = {p: v > 127 for p, v in old.items() if p not in gone}
            lbl["figure"] = lbl["figure"] & ~near(off, 4) | dummy[1] & near(off, 5)
        elif x.get("shows"):
            return False                                             # an arm without its hand is no result
        else:
            try:
                res, lbl, off = self.plain(n, a)
            except ValueError as e:
                print(json.dumps({"stage": x["id"], "view": a, "run_on": str(e)}), flush=True)
                return False
        changed = np.abs(res - cur).max(-1) > 0
        self.keep(n, a, res, self.seek(n, a, res, lbl, changed) if dummy is None else lbl)
        self.piece(n, a, cur, old, off & ~self.apart(n, a))
        save(changed * 255, self.at(n) / f"changed_{a}.png")
        v = self.log["layers"][x["id"]]["views"][a]
        v |= {"ok": True, "without_model": True, "open": [f"no drawing held ({why}): " + ("the body was laid in" if dummy is not None else "the surface beside it was continued") + " without the model, plain"]}
        v.pop("owes_mend", None)
        print(json.dumps({"stage": x["id"], "view": a, "ok": True, "without_model": True, "why": why}), flush=True)
        self.write()
        return True

    def mend(self, n, a, before, old, res, off, missed):
        """one second pass at the place that is left, while the chain runs on; its patch is carried into the later stages at the end"""
        x, spot, said = stages(self.f)[n], missed, None
        # where the body came out the accepted dummy was laid in; the model takes it for leggings
        if self.ask and not x.get("bare") and (got := second_look(before, res, off, x)) is not None:
            said, box = got
            if box is not None:
                spot = spot | box & (old["figure"] > 127) & (self.labels(n, a)["figure"] > 127)
        v = self.log["layers"][x["id"]]["views"][a]
        if x.get("kind") == "hair":                                  # beside a bald head a new drawing puts a second head; the base clears its edge
            spot = spot & False
        if spot.sum() < 60:
            v.pop("owes_mend", None)
        if said is not None:
            v["second_look"] = said or "gone"
        if spot.sum() < 60:
            self.write()
            return
        front = np.any([old[p] > 127 for p in self.f["over"] if p in old and p not in x["parts"] and p not in x.get("shows", [])] or [np.zeros_like(spot)], 0)
        zone = near(spot, 26) & near(old["figure"] > 127, 20) & ~front
        share = own_colours(before, off, res, zone, old["figure"] > 127)
        had = share(res)
        if had < .01 and missed.sum() < 60:                          # nothing in the colours of the layer is there: a wrong alarm
            v.pop("owes_mend", None)
            self.write()
            return
        # the garment is not named: a small picture and its name make the model draw it again
        new = self.patch(n, a, res, zone, f"Finish this place so that it looks like what is round it. {x.get('under_' + a) or x['under']} Change nothing else.")
        has = share(new)
        v["mended"] = {"share_before": round(had, 3), "share_after": round(has, 3), "taken": has < .5 * had}
        if has >= .5 * had:                                          # it did not help: the piece stays named as open
            _optional(scratch(self.f) / "mend" / f"{x['id']}_{a}_mended.png")
            v["open"] = [*v.get("open", []), "a piece is left, the second pass did not take it away"]
        v.pop("owes_mend", None)
        self.write()

    def patch(self, n, a, pic, zone, say, more=0):
        """draws one place of a finished picture again. carry() lays it into this and all later stages"""
        x, d = stages(self.f)[n], scratch(self.f) / "mend"
        save(zone * 255, d / f"{x['id']}_{a}_place.png")
        save(pic, d / f"{x['id']}_{a}_from.png")
        step = {"id": "mend", "kind": "edit", "engine": "klein", "input": str(d / f"{x['id']}_{a}_from.png"), "mask": str(d / f"{x['id']}_{a}_place.png"),
                "seed": self.f.get("seed", 100) + 1000 * n + 10 * int(a) + 9 + 7 * more, "prompt": say}
        tag = hashlib.sha1(say.encode() + pic.tobytes() + zone.tobytes() + bytes(more)).hexdigest()[:6]
        new = read(art(self.f, f"mend-{x['id']}-{a}-{tag}", [step])["mend"])
        if new.shape != pic.shape:
            new = cv2.resize(new, pic.shape[1::-1], interpolation=cv2.INTER_LANCZOS4)
        soft = np.clip(blur(nd.binary_erosion(zone, iterations=5), 3) * 1.0, 0, 1)[..., None] * zone[..., None]
        out = np.where(soft > 0, pic * (1 - soft) + new * soft, pic).round()
        _optional(d / f"{x['id']}_{a}_mended.png", out)
        return out

    def spot(self, layer, a, box, say):
        """a second pass at a place someone named: box = x0, y0, x1, y1 in the picture"""
        n = [x["id"] for x in stages(self.f)].index(layer)
        pic, zone = read(self.picture(n, a)), np.zeros(read(self.picture(n, a)).shape[:2], bool)
        zone[box[1]:box[3], box[0]:box[2]] = True
        figure = self.labels(n, a)["figure"] > 127
        zone &= figure
        light = bare_ground(pic, zone | ~figure)                     # the light of the cloth round the place runs on through it
        keep = scratch(self.f) / "mend" / f"{layer}_{a}_mended.png"
        for more in range(3):
            new = self.patch(n, a, pic, zone, f"{say} Change nothing else.", more)
            inner = nd.binary_erosion(zone, iterations=8)
            if same_lines(pic, new, inner) < .4:
                share = np.maximum(blur(inner * 1., 9), 1e-3)[..., None]
                plain = light + new - blur(new * inner[..., None], 9) / share
                t = np.clip(blur(nd.binary_erosion(inner, iterations=4), 3), 0, 1)[..., None] * inner[..., None]
                _optional(keep, np.where(t > 0, pic * (1 - t) + plain * t, pic).round())
                self.log["layers"][layer]["views"][a]["mended_by_hand"] = {"box": list(box), "say": say}
                self.write()
                self.carry()
                return True
        _optional(keep)                                              # it did not help: the picture stays as it was
        return False

    def agree(self):
        """what no single drawing shows: a piece that one view has and the opposite one lacks, a hand seen twice, bits of the removed cloth on the grey body.
        A stage with one of these is refused; nothing may be built from it. Returns {(stage, view): how far beyond the limits}"""
        said, old, shown, under, most = {}, {}, {}, {}, peel_views.MOST
        left = lambda n, a: n >= 0 and self.log["layers"].get(stages(self.f)[n]["id"], {}).get("views", {}).get(a, {}).get("stays")      # left on the figure on purpose: named already
        tell = lambda n, a, share, limit, why: share > limit and not left(n, a) and said.setdefault((n, a), []).append((float(share / limit), why))
        for n in range(-1, len(stages(self.f))):
            x = stages(self.f)[n] if n >= 0 else {}
            if x.get("kind") == "hair" or not all(a in self.f["body"] and self.picture(n, a).is_file() for a in ("000", "180")):
                continue
            seen = {a: self.labels(n, a) for a in self.f["views"] if a in self.f["body"] and self.picture(n, a).is_file()}
            whole, hands = ({a: v.get(p, v["figure"] * 0) > 127 for a, v in seen.items()} for p in ("figure", "hand"))
            for a, b in (("000", "180"), ("180", "000"), ("090", "270"), ("270", "090")):
                if a not in seen or b not in seen:
                    continue
                gone = peel_views.missing(whole[a], self.inside(a), whole[b], self.inside(b), hands[a])[1]
                new = nd.binary_opening(gone & ~near(old.get(a, gone & False), 10), iterations=2)      # what the sheet itself drew differently is not this stage's fault
                if not x.get("bare"):                                # clothes that come out are drawn a little wider here than there: a sliver along the outline is no piece
                    broad = near(~new, .008 * peel_views.tall(whole[b])[1])
                    new = new & near(new & ~broad, .012 * peel_views.tall(whole[b])[1])
                if a in old:
                    tell(n, a, new.sum() / whole[b].sum(), most["missing"], f"something hangs beside the body that {b} does not show")
                old[a] = gone
            for a in {"090", "270"} & set(seen):
                if n < 0:
                    shown[a], under[a] = hands[a], hands[a] & False
                elif a in shown:
                    was = self.labels(n - 1, a)
                    under[a] = np.any([under[a]] + [was[p] > 127 for p in x["parts"] if p in was], 0)
                    tell(n, a, peel_views.second(hands[a], shown[a], under[a]), most["second"], "a second hand shows that the sheet does not have")
            for a, share, name in self.drifted(n, seen) if n >= 0 else ():
                tell(n, a, share, most["drift"], f"{name} has another colour than where it was seen before")
            for a in seen if x.get("bare") else ():
                pic, was, on = read(self.picture(n, a)), read(self.picture(n - 1, a)), self.labels(n - 1, a)
                ground = bare_ground(was, on["figure"] > 127)
                if a in ("000", "180"):
                    v = self.log["layers"].get(x["id"], {}).get("views", {}).get(a, {})      # the base leads the arm to the hand and is judged itself
                    v["open"] = [w for w in v.get("open", []) if w != GREY_HAND] + [GREY_HAND] * (peel_views.stub(pic, hands[a], self.trunk(a), ground) > most["stub"])
                    if not v["open"]:
                        del v["open"]
                off = np.any([on[p] > 127 for p in x["parts"] if p in on] or [hands[a] & False], 0)
                but = np.any([v > 127 for p, v in seen[a].items() if p != "figure"] or [hands[a] & False], 0)
                tell(n, a, peel_views.rests(was, pic, off, self.inside(a), whole[a], but, ground) or 0, most["rests"], "bits of the removed cloth are left beside the grey body")
        for n, x in enumerate(stages(self.f)):
            if (row := self.log["layers"].get(x["id"])) is not None:
                row.pop("refused", None)
                if why := [f"{a}: {w}" for (m, a), found in said.items() if m == n for _, w in found]:
                    row["refused"] = why
                    print(json.dumps({"stage": x["id"], "ok": False, "refused": why}), flush=True)
        self.write()
        for n in range(len(self.f["layers"])):
            if all(self.picture(n, a).is_file() for a in self.f["views"]):
                self.note(n)
        return {k: sum(v for v, _ in found) for k, found in said.items()}

    def rightly(self, cur, pic, old, lbl, whole, x):
        """where another piece shows in the place of the one that came off, in the colour it has beside it. A rest that only bears its name has another"""
        out, a, b = whole & False, lab(cur), lab(pic)
        for p, m in lbl.items():
            if p not in ("figure", *self.f["over"], *x["parts"]) and p in old:
                m = m if m.dtype == bool else m > 127
                if peel_views.drift(b, m & whole, a, (old[p] > 127) & ~whole) <= peel_views.MOST["drift"]:
                    out |= m & whole
        return out

    def drifted(self, n, seen):
        """(view, how far, name) of the cloth whose colour moved most in each view of a stage. It is held against the sheet, and where that shows only a strip of it against the finished front"""
        own, front = {"figure", *self.f["over"], *self.f["keep"]}, self.picture(n, "000")
        sheet = {a: self.labels(-1, a) for a in seen}
        for a, now in seen.items():
            if not (made := self.at(n) / f"changed_{a}.png").is_file():
                continue
            changed, pic, first, found = read(made)[..., 0] > 127, lab(read(self.picture(n, a))), lab(read(self.picture(-1, a))), []
            for p, m in now.items():
                fresh = (m > 127) & changed
                if p in own or fresh.sum() < .02 * (m > 127).sum() or fresh.sum() < 150:
                    continue
                here, best = sheet[a].get(p, m * 0) > 127, seen["000"].get(p, m * 0) > 127
                if here.sum() >= max(240, .05 * best.sum()):
                    found.append((peel_views.drift(pic, fresh, first, here), p))
                elif a != "000":
                    found.append((peel_views.drift(pic, fresh, lab(read(front)), best), p))
            if found:
                yield a, *max(found)

    def turn(self, n, a):
        """added to the seeds of a view that is tried again after it was left dressed"""
        return 10000000 * self.log["layers"].get(stages(self.f)[n]["id"], {}).get("retried", {}).get(a, 0)

    def files(self, n, a):
        """what this program made for one view of a stage; the things drawn alone lie in the same folder and are not its own"""
        d, name = self.at(n), stages(self.f)[n]["id"]
        return [p for p in [*(d / f"{k}_{a}.png" for k in ("without", "seen", "removed", "changed", "covered", "drafts")),
                            *(d / "labels" / a).glob("*.png"), d / "_head" / f"{a}.png",
                            *(scratch(self.f) / "mend" / f"{name}_{a}_{kind}.png" for kind in ("from", "place", "mended"))] if p.exists()]

    def move_away(self, n, a, to):
        """one view of a stage and of all that was drawn on it goes into another folder: the log entries of it"""
        from owned_paths import spare
        to = spare(to)
        moves = [(p, _ownership(p)) for m in range(n, len(stages(self.f))) for p in self.files(m, a)]
        for p, finish in moves:
            target = to / p.relative_to(self.work)
            target.parent.mkdir(parents=True, exist_ok=True)
            p.rename(target)
            finish()
        views = {}
        for m in range(n, len(stages(self.f))):
            name = stages(self.f)[m]["id"]
            if a in self.log["layers"].get(name, {}).get("views", {}):
                views[name] = self.log["layers"][name]["views"].pop(a)
            for state in ("laid", "stands", "more", "hands"):      # else the new round starts on the old picture
                getattr(self, state, {}).pop((m, a), None)
        return views

    def left_over(self, last):
        """The vision model that is set up is asked once per stage and view whether something is left: torn strips and grey cloth on the grey body
        no number finds. Its yes marks the place for a look and refuses nothing. When it cannot be asked once, the other questions wait for the next run."""
        away = []
        def ask(n, a):
            x, v = stages(self.f)[n], self.log["layers"][stages(self.f)[n]["id"]]["views"].get(a, {})
            now = hashlib.sha256(self.picture(n, a).read_bytes()).hexdigest()[:16]
            if v.get("not_seen_here") or v.get("asked") == now or not (self.at(n) / f"removed_{a}.png").is_file():
                return
            off = read(self.at(n) / f"removed_{a}.png")[..., 0] > 127
            if off.sum() < 60 or away:
                return
            try:
                said = any_left(read(self.picture(n - 1, a)), read(self.picture(n, a)), off, x["say"])
            except ConnectionError as e:                             # each question would wait two minutes for a place
                away.append(str(e))
                return
            if said is None:
                return
            v["asked"] = now
            v["open"] = [w for w in v.get("open", []) if not w.startswith(LOOK)] + ([f"{LOOK}{said}"] if said else [])
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda k: ask(*k), [(n, a) for n in range(last + 1) for a in self.f["views"] if self.picture(n, a).is_file()]))
        if away:
            print(json.dumps({"left_over": f"not asked: {away[0]}"}), flush=True)
        self.write()
        for n in range(last + 1):
            if all(self.picture(n, a).is_file() for a in self.f["views"]):
                self.note(n)

    def carry(self):
        """each patch goes into its own stage and every later one, wherever the pixels are still those it was made for"""
        for n, x in enumerate(stages(self.f)):
            for a in self.f["views"]:
                p = scratch(self.f) / "mend" / f"{x['id']}_{a}_mended.png"
                if not p.is_file():
                    continue
                was, now = read(p.with_name(f"{x['id']}_{a}_from.png")), read(p)
                for m in range(n, len(self.f["layers"])):
                    if self.picture(m, a).is_file():
                        pic = read(self.picture(m, a))
                        here = (np.abs(pic - was).max(-1) < 1) & (np.abs(now - was).max(-1) > 0)
                        if here.any():
                            save(np.where(here[..., None], now, pic), self.picture(m, a))

    def outline(self, n, a):
        """last layer: how far the drawn outline below the head lies from the accepted body"""
        if a not in self.f["body"] or n + 1 < len(self.f["layers"]):
            return None
        want = np.array(Image.open(self.f["body"][a]).convert("RGBA"))[..., 3] > 127
        now = {k: v > 127 for k, v in self.labels(n, a).items()}
        have, low = now["figure"], np.flatnonzero(now["face"].any(1)) if "face" in now else []
        top = low[-1] + 12 if len(low) else np.flatnonzero(want.any(1))[0] + int(.16 * np.ptp(np.flatnonzero(want.any(1))))
        rim = lambda m: m & ~nd.binary_erosion(m)
        ra, rb = rim(want), rim(have)
        da, db = nd.distance_transform_edt(~ra), nd.distance_transform_edt(~rb)
        ra[:top] = rb[:top] = False
        d = np.concatenate([da[rb], db[ra]])
        tall = np.ptp(np.flatnonzero(want.any(1)))
        return dict(mean_px=round(float(d.mean()), 1), p95_px=round(float(np.percentile(d, 95)), 1),
                    mean_percent_of_height=round(100 * float(d.mean() / tall), 2))

    def against_start(self):
        """the last picture against the dressed one: what no removed layer covered must be the same pixels"""
        n, out = len(self.f["layers"]) - 1, {}
        for a in self.f["views"]:
            first, last = read(self.picture(-1, a)), read(self.picture(n, a))
            was, now = self.labels(-1, a), self.labels(n, a)
            gone = np.any([read(self.at(i) / f"removed_{a}.png")[..., 0] > 127 for i in range(n + 1)], 0)
            d = np.abs(first - last).max(-1)
            side = lambda m: np.flatnonzero((m > 127).any(0))
            face = (was["face"] > 127) & ~gone if "face" in was else gone & False
            free = (was["figure"] > 127) & ~gone
            rows = np.flatnonzero((was["figure"] > 127).any(1))
            tall = np.ptp(rows)
            band = slice(rows[0] + int(.17 * tall), rows[0] + int(.27 * tall))        # the height of the shoulders
            one = dict(face_px=int(face.sum()), face_changed_px=int((d[face] > 0).sum()),
                       uncovered_px=int(free.sum()), uncovered_changed_px=int((d[free] > 0).sum()),
                       uncovered_changed_much_px=int((d[free] > 24).sum()),
                       height_px=[int(tall), int(np.ptp(np.flatnonzero((now["figure"] > 127).any(1))))],
                       shoulder_width_px=[int(np.ptp(side(was["figure"][band]))), int(np.ptp(side(now["figure"][band])))])
            if (was.get("hand", first[..., 0] * 0) > 127).any() and (now.get("hand", first[..., 0] * 0) > 127).any():
                mid = lambda m: np.array(nd.center_of_mass(m > 127))
                one["hands_moved_px"] = round(float(np.hypot(*(mid(was["hand"]) - mid(now["hand"])))), 1)
            out[a] = one
        return out

    def loose(self, a, pic, head, other, unit):
        """(picture, strands beside the hair that were taken from the drawing without hair, the last such drawing, what those layers changed)"""
        none, last, came = head & False, None, head & False
        for n, x in enumerate(self.f["layers"]):
            seed = self.log["layers"].get(x["id"], {}).get("views", {}).get(a, {}).get("seed")
            drawn, off = scratch(self.f) / "tries" / x["id"] / f"{a}_{seed}_drawn.png", self.at(n) / f"removed_{a}.png"
            if x.get("kind") == "hair" and drawn.is_file() and off.is_file():
                gone = read(off)[..., 0] > 127
                was = self.labels(-1, a)
                hair = lab(read(self.picture(-1, a)))[gone & np.any([was[q] > 127 for q in x["parts"] if q in was] or [none], 0)]
                last = read(drawn)
                came |= read(self.at(n) / f"changed_{a}.png")[..., 0] > 127
                rows = lambda m: np.mean(np.nonzero(m)[0]) if m.any() else 0
                if rows(gone) > rows(was.get("face", was["figure"]) > 127):             # a beard: beside it lie scars and the shadows of the cheeks
                    continue
                pic, line = strands(pic, last, gone, hair, head, other, unit)
                none = none | line
        return pic, none, last, came

    def scalp(self):
        """the parts of the hair on the head, no beard"""
        return [q for n, x in enumerate(self.f["layers"]) if x.get("kind") == "hair" and self.picture(n, "000").is_file()
                and not self.bearded(read(self.at(n) / "removed_000.png")[..., 0] > 127, "000") for q in x["parts"]]

    def close_cloth(self):
        """(layer that comes off the back last, its rows in this view) by view: under a shirt the back runs like the shirt"""
        got = {}
        for a in {"090", "270"} & set(self.f["body"]):
            top, h = peel_base.tall(self.inside(a))
            best = None
            for n, x in enumerate(self.f["layers"]):
                off = self.at(n) / f"removed_{a}.png"
                if x.get("bare") and x.get("kind") != "hair" and off.is_file():
                    m = read(off)[..., 0] > 127
                    if m[top + int(.2 * h):top + int(.32 * h)].any(1).mean() > .9:
                        best = n, m
            if best:
                rows = np.flatnonzero(best[1].sum(1) > .03 * h)
                got[a] = best[0], (max(rows[0], top + int(.1 * h)), min(rows[-1] - int(.05 * h), top + int(.5 * h)))
        return got

    def finish(self, a, pic, shape, hand, ends):
        """(picture, figure) with the plain feet, back, throat and waist of a shop dummy"""
        p = lab(pic)
        grey = shape & ~near(hand, 1) & (np.hypot(blur(p[..., 1], .8), blur(p[..., 2], .8)) < 7)
        ground = bare_ground(pic, near(shape, 8))
        def lay(got):
            nonlocal pic, shape, grey
            new, zone = got
            was = shape
            pic, shape = peel_base.reform(pic, shape, new, zone, ground, grey)
            grey = grey & shape | shape & ~was
        lay(peel_base.feet(shape, grey))
        if a in ("090", "270"):
            tube = self.inside(a) & ~throat(self.inside(a), ends[1], a == "090") if ends else shape & False
            if tube.sum() > 60:                                      # the body's own chin was cut away there and left a straight edge
                lay(peel_base.throat(shape, shape & ~near(grey, 1) | near(shape & (np.hypot(p[..., 1], p[..., 2]) > 9), 1) & shape, ends[1], a == "090"))
            cloths = self.close_cloth()
            if a in cloths:
                gaps = [g for v, (n, rows) in cloths.items() if (g := peel_base.back_gap(self.inside(v), self.labels(n - 1, v)["figure"] > 127, rows, v == "270")) is not None]
                n, rows = cloths[a]
                lay(peel_base.back(shape, self.labels(n - 1, a)["figure"] > 127, rows, a == "270", np.mean(gaps) if gaps else None))
        else:
            off = peel_base.lumps(shape, self.trunk(a), hand, grey)
            lay((shape & ~off, near(off, 1)))
        if ends and a in ("090", "270"):
            p = lab(pic)
            skin = shape & (np.hypot(blur(p[..., 1], .8), blur(p[..., 2], .8)) > 7)
            shape, zone = peel_base.nape(shape, ends[1], a == "270")
            if zone.any():
                pic = peel_base.reskin(pic, shape, zone, ground, skin)
        crumbs, k = nd.label(~near(shape, 2) & (np.abs(pic - ground).max(-1) > 12))
        size = np.bincount(crumbs.ravel())
        stray = near((crumbs > 0) & (size[crumbs] < 400), 1.5) & ~near(shape, 1)
        return np.where(stray[..., None], ground, pic), shape

    def middle_skin(self, n):
        """(the tone all views of the head are led to, which drawings disagree about it). It is the middle of what every view shows, or that of a picture the user supplied, which stays as it is"""
        tones = {}
        for a in self.f["views"]:
            names, (_, y0, side) = self.labels(n, a), self.head(a)
            shape, hand = names["figure"] > 127, names.get("hand", names["figure"] * 0) > 127
            if got := tone(read(self.picture(n, a)), shape & ~near(hand, 3) & (np.arange(len(shape))[:, None] < y0 + 1.1 * side)):
                tones[a] = got
        return middle_tone(tones, self.f.get("supplied", ()))

    def base(self):
        n = len(self.f["layers"]) - 1
        out = self.work / "3-base"
        lead, apart = self.middle_skin(n)
        skins, chins, wrong = {}, {}, []
        worn = {a: np.any([self.labels(-1, a).get(q, self.labels(-1, a)["figure"] * 0) > 127 for q in self.scalp()] or [self.labels(-1, a)["figure"] < 0], 0) for a in self.f["views"]}
        skulls = peel_views.skulls({a: (self.labels(n, a)["figure"] > 127, m) for a, m in worn.items()}) if any(m.any() for m in worn.values()) else {}
        for a in self.f["views"]:
            pic, lab_ = read(self.picture(n, a)), self.labels(n, a)
            shape, ends = lab_["figure"] > 127, None
            hand = lab_.get("hand", np.zeros_like(lab_["figure"])) > 127
            x0, y0, side = self.head(a)
            if "face" not in self.f["keep"] and a in self.f["body"]:  # nobody has seen this head: the base is the dummy from top to toe
                want, m = self.whole(n, a)[:2]
                own = np.any([hand] + [lab_.get(q, lab_["figure"] * 0) > 127 for x in self.f["grown"] for q in x["parts"]], 0)
                pic, shape = np.where(m[..., None] & ~own[..., None], want, np.where(own[..., None], pic, bare_ground(pic, shape | m))), m | own
                pic = wipe(pic, shape, read(self.picture(-1, a)), self.labels(-1, a)["figure"] > 127, m & ~own)
                save(pic, out / f"base_{a}.png")
                save(cv2.resize(pic[y0:y0 + side, x0:x0 + side].astype("float32"), (1024, 1024), interpolation=cv2.INTER_LINEAR), out / f"head_{a}.png")
                self.log.setdefault("head", {})[a] = {"x": x0, "y": y0, "side": side, "scale": round(1024 / side, 4)}
                save(np.dstack([pic, blur(shape * 255.0, .8)]), out / f"cut_{a}.png")
                continue
            if a in self.f["body"]:                                  # beside the accepted body only head, neck and hands belong to it
                want, m = self.stem(n, a)
                if a in ("090", "270") and (far := far_hand(hand, self.trunk(a))).any():      # only the near hand counts, whatever the sheet shows
                    m = m & near(self.trunk(a), 1)                   # the dummy was given that hand too
                    gone = (near(far, 5) | near(far, 16) & ~near(m, 2)) & ~near(hand & ~far, 1)      # with what is left of its cuff
                    clean = self.grey("trunk" if a in self.f["trunk"] else "body", a)[0]
                    want = np.where(near(far, 16)[..., None], clean, want)
                    pic = np.where(gone[..., None], np.where(m[..., None], want, bare_ground(pic, shape)), pic)
                    hand, shape = hand & ~far, shape & ~(gone & ~m)
                was, hand = hand, peel_base.whole_hand(only_hand(pic, hand), hand)
                ends, face = self.line(a), lab_.get("face", lab_["figure"] * 0) > 127
                pic, shape, laid = on_dummy(pic, shape, hand, was, (want, m), y0 + 16 + int((side - 24) / 1.45), ends and ends[1], self.jaw(face, a, pic))
                if ends and self.f["layers"][n].get("kind") != "hair":      # with the hair the neck was drawn already
                    pic, neck = neck_skin(pic, self.stem(n, a), ends, self.skin(n, a), face)
                    shape = shape | neck
            else:
                laid = shape & False
            head = shape & ~laid & ~near(hand, 3) & (np.arange(len(shape))[:, None] < y0 + 1.1 * side)
            pic, line, drawn, came = self.loose(a, pic, head, laid | hand, side / 36 / 1.45)
            faded = np.zeros(shape.shape)
            if a != "180" and drawn is not None:                     # from behind nothing of a face was kept
                pic, faded = one_edge(pic, drawn, self.true(n, a) & ~line, head, side / 36 / 1.45, came)
            if a in self.f["body"] and not ends:
                pic = neckline(pic, shape, self.whole(n, a)[:2], y0 + 16 + int((side - 24) / 1.45), side)
            if a != "180" and (face := lab_.get("face", hand) > 0).any():
                chins[a] = int(np.flatnonzero(face.sum(1) > 6)[-1])
            lb, k = nd.label(near(hand, 2))
            for part in ([] if a in self.f.get("supplied", ()) else [head]) + [lb == i for i in range(1, k + 1)]:
                was_, pic = tone(pic, part), one_skin(pic, part, lead, part is head)
                now_ = tone(pic, part)
                if was_ and now_:
                    skins.setdefault(a, []).append({"colour_was": [round(float(v), 1) for v in was_[0]], "colour": [round(float(v), 1) for v in now_[0]]})
            if a not in self.f["body"] or not self.arm(n, a).any():  # in the side views the forearm already leads to the hand
                pic, shape = wrists(pic, shape, hand)
            plain = self.whole(n, a) if a in self.f["body"] else None
            whole = near(head, 4) & ~shape & ~near(laid | hand, 3) & (np.arange(len(shape))[:, None] < (ends[1] if plain and ends else y0 + side))
            whole &= np.abs(pic - bare_ground(pic, near(shape, 6))).max(-1) > 14      # an ear or the skull a little wider than it was found
            whole = nd.binary_opening(shape | whole, iterations=1) & whole
            head, shape = head | whole, shape | whole
            bald = head & ~(plain[1] & (np.abs(pic - plain[0]).max(-1) < 24)) if plain else head
            shape, cut = head_edge(pic, shape, bald, side / 36 / 1.45)
            if plain:
                pic = spots(pic, bald & ~near(~shape, 2), nd.binary_opening(plain[1] & shape & ~bald, iterations=max(3, side // 30)), side)
            pic = wipe(pic, shape, read(self.picture(-1, a)), self.labels(-1, a)["figure"] > 127, laid | cut)
            if a in self.f["body"]:
                pic, shape = self.finish(a, pic, shape, hand, ends)
                if a in ("000", "180"):
                    wrong += [f"{a}: {w} in the finished base" for w in peel_base.hands_wrong(hand, peel_views.stub(pic, hand, self.trunk(a), bare_ground(pic, near(shape, 6))))]
            for part in (q for x in self.f["grown"] for q in x["parts"]):      # what grows on the body goes into the base as it was drawn
                if (own := lab_.get(part, lab_["figure"] * 0) > 127).any():
                    pic, shape = np.where(own[..., None], read(self.picture(n, a)), pic), shape | own
            drawn_in = pic
            if a in skulls:
                pic, shape = peel_views.lowered(pic, skulls[a]), peel_views.lowered(shape * 255., skulls[a]) > 127
            save(pic, out / f"base_{a}.png")
            big, up = self.large(n, a), lambda m: cv2.resize(m.astype("float32"), (1024, 1024), interpolation=cv2.INTER_LINEAR)
            step = drawn_in - read(self.picture(n, a))
            big = big + up(step[y0:y0 + side, x0:x0 + side])
            t = np.clip(up(blur(near(laid | cut, 4) & ~(shape & ~laid) | ~near(shape, 1), .7)[y0:y0 + side, x0:x0 + side]), 0, 1)[..., None]      # dummy and ground as in the base
            t = np.maximum(t, up(blur(np.clip(3 * nd.maximum_filter(faded, 5), 0, 1), 1)[y0:y0 + side, x0:x0 + side])[..., None])
            big = big * (1 - t) + up(drawn_in[y0:y0 + side, x0:x0 + side]) * t
            if a in skulls:
                big = peel_views.lowered(big, skulls[a], (x0, y0), 1024 / side)
            save(big, out / f"head_{a}.png")
            self.log.setdefault("head", {})[a] = {"x": x0, "y": y0, "side": side, "scale": round(1024 / side, 4)}
            save(np.dstack([pic, blur(shape * 255.0, .8)]), out / f"cut_{a}.png")
        bare = [k for k, x in enumerate(self.f["layers"]) if x.get("bare")]
        if bare and self.log["layers"].get(self.f["layers"][bare[-1]]["id"]):
            row = self.log["layers"][self.f["layers"][bare[-1]]["id"]]
            why = [w for w in row.pop("refused", []) if not w.endswith("in the finished base")] + wrong
            if why:
                row["refused"] = why
                print(json.dumps({"stage": "3-base", "ok": False, "refused": wrong}), flush=True) if wrong else None
            self.note(bare[-1])
        camera = self.work / "1-sheet" / "camera.json"
        if camera.is_file():
            with _output(out / "camera.json") as stream, camera.open("rb") as source:
                shutil.copyfileobj(source, stream)
        self.log["base"] = {a: f"3-base/base_{a}.png" for a in self.f["views"]}
        self.log["skin"] = {"middle": [round(float(v), 1) for v in lead[0]] if lead else None, "led": skins}
        legs = [{"views": [a], "place": f"the legs under {x['id']}", "difference": None, "unit": None, "limit": None, "what": f"this view has a stance of its own, somebody wrote: {said}"} for x in self.f["layers"] for a, said in (x.get("stand") or {}).items()]
        self.log["drawings_disagree"], self.log["needs_review"] = apart + legs, bool(apart + legs)
        self.log["chin_row"] = chins
        self.log["base_against_start"] = self.against_start()
        print(json.dumps({k: self.log[k] for k in ("skin", "drawings_disagree", "needs_review", "chin_row", "base_against_start")}), flush=True)
        self.write()

    def sheet(self, out=None):
        out = Path(out or self.work / "2-layers" / "sheet.png")
        views = list(self.f["views"])
        rows = [n for n in range(-1, len(stages(self.f))) if self.picture(n, "000").is_file()]
        w, h = 260, 380
        page = Image.new("RGB", (w * len(rows), h * len(views)), "white")
        for i, n in enumerate(rows):
            for j, a in enumerate(views):
                if self.picture(n, a).is_file():
                    page.paste(Image.open(self.picture(n, a)).resize((w, h), Image.LANCZOS), (i * w, j * h))
        with _output(out) as stream:
            page.save(stream, "PNG")
        return out


def main():
    if sys.argv[1:2] == ["--label"]:
        return label_now(sys.argv[2])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("figure")
    p.add_argument("--until", help="stop after this layer")
    p.add_argument("--tries", type=int, default=1, help="rounds of new seeds for each view")
    p.add_argument("--seeds", type=int, default=2, help="drawings per view and round")
    p.add_argument("--take", nargs=3, metavar=("LAYER", "VIEW", "DRAFT"), help="take this draft of drafts_VIEW.png; run again to draw what lies under it")
    p.add_argument("--again", nargs=3, metavar=("LAYER", "VIEW", "WORDS"), help="none of the drafts will do: say what is wrong or what is to be seen, the next run draws one more round")
    p.add_argument("--ask", action="store_true", help="also ask the vision model that is set up whether the layer is gone")
    p.add_argument("--marks", action="store_true", help="only find the garments in the dressed pictures and stop")
    p.add_argument("--spot", nargs=4, metavar=("LAYER", "VIEW", "X0,Y0,X1,Y1", "WORDS"),
                   help="draw one place of a finished picture again and lay it into all later ones; WORDS say what is to be seen there")
    p.add_argument("--whole", metavar="LAYER", help="make this piece whole in every view, as a layer in the colours of the picture: whole_VIEW.png")
    p.add_argument("--sheet", action="store_true", help="only write the sheet of what is there")
    o = p.parse_args()
    cv2.setNumThreads(3)
    f = load(o.figure)
    if o.spot and o.spot[1] not in f["views"]:
        raise ValueError("Unknown repair view")
    run = Peel(f, o.ask, source=o.figure)
    if not (o.spot or o.whole or o.take or o.again or o.marks):
        _ownership(run.work / "2-layers" / "sheet.png")
    if o.spot:
        layer, a, box, say = o.spot
        if not run.spot(layer, a, [int(v) for v in box.split(",")], say):
            raise SystemExit(json.dumps({"ok": False, "spot": f"{layer} {a}", "why": "what was to go is still there in three drawings, the picture stays as it was",
                                         "next": "Say what the place looks like without it, or make the box larger"}))
        return print(json.dumps({"ok": True, "spot": f"{layer} {a}", "next": "Look at it. Run the figure again to rebuild 3-base"}))
    if o.whole:
        n = run.number(o.whole, "000")
        views = [a for a in f["views"] if (run.at(n) / f"seen_{a}.png").is_file()]
        if not views:
            raise SystemExit(json.dumps({"ok": False, "why": f"{o.whole} was not taken off yet", "next": f"--until {o.whole}"}))
        run.check_whole(n, views)
        views.sort(key=lambda a: a != f["layers"][n].get("colour_from"))      # the view whose colours hold comes first
        got = [run.whole_piece(n, a) for a in views] + run.inner_sides(n, views)
        return print(json.dumps({"ok": True, "whole": got, "next": "Look at each one alone and over the figure. Use `take_whole` such as {\"090\":\"SEED\"} for the join or {\"090\":\"SEED-whole\"} for the fitted draft. Run --whole again."}))
    if o.take or o.again:
        (run.take if o.take else run.ask_again)(*(o.take or o.again))
        for job in run.later:
            job.exception()
        run.carry()
        return print(json.dumps({"ok": True, "next": "Run the figure again: later layers of this view are drawn on what was chosen"}))
    if not o.sheet:
        run.begin()
        if o.marks:
            return print(json.dumps({"ok": True, "marks": str(run.at(-1) / "labels")}))
        names = [x["id"] for x in f["layers"]]
        last = names.index(o.until) if o.until else len(names) - 1
        run.all(last, o.tries, o.seeds)
        if last == len(names) - 1:
            run.base()
    missing = [v["open"] for v in run.log["layers"].values() if v.get("open")]
    unseen = [str(run.at(n) / f"drafts_{a}.png") for n, x in enumerate(stages(f)) for a, v in run.log["layers"].get(x["id"], {}).get("views", {}).items() if v.get("look") == UNSEEN]
    print(json.dumps({"ok": not missing, **({"open": missing} if missing else {}), **({UNSEEN.replace(" ", "_"): unseen, "next": "Look at each sheet. --take LAYER VIEW DRAFT takes one, also the one that was used; --again LAYER VIEW WORDS asks for more"} if unseen else {}), "figure": f["figure"], "sheet": str(run.sheet()), "record": str(run.book)}))


if __name__ == "__main__":
    main()
