"""The border of a repeating picture drawn anew: shifted by half, both seams form a cross that Klein paints over."""
import numpy as np

import gapfill

BAND = .19              # width of each arm of the cross, share of that side
TRIES = 4
FULL = .4               # detail in the cross compared with the rest, below which the model left it blank
LEFT = .002             # share of the cross that may still show the cover
SAME = .7                # difference along the cut from which the drawing does not line up with the picture
WORDS = (
    (gapfill.LOUD, "This is one single surface{what}. A flat magenta cross covers its middle. Take the cross away and paint what "
     "lies behind it: more of the same, just as dense, with whole pieces or motifs of the same kinds, sizes, spacing, colours "
     "and light. Those cut off by the cross are completed. No magenta is left."),
    (gapfill.GREY, "Replace the flat grey cross in the middle with the missing part of this surface{what}. The pieces or motifs cut "
     "off at both sides of the cross are completed, and between them lie whole ones of the same size, shape, spacing, colour "
     "and light, just as dense. No cross, no border and no edge is left."),
)


def words(j, attempt):
    cover, text = WORDS[attempt % len(WORDS)]
    what = j.get("prompt", "").strip().rstrip(".")
    return cover, text.format(what=": " + what if what else "")


def _redraw_opts(j):
    return dict(engine=j.get("edit_engine") or "klein", steps=j.get("steps", gapfill.STEPS),
                sampler=j.get("sampler"), scheduler=j.get("scheduler"), cfg=j.get("cfg"))


def preview(j):
    """The drawing step for checks before a run, when the input may not exist yet."""
    return gapfill.step((1024, 1024), words(j, 0)[1], j.get("seed", 0), j["input"], j.get("model"), wrap=True, **_redraw_opts(j))


def cross(shape):
    height, width = shape
    gap = np.zeros(shape, bool)
    for axis, n in enumerate((height, width)):
        half = max(2, round(n * BAND / 2))
        where = [slice(None)] * 2
        where[axis] = slice(n // 2 - half, n // 2 + half)
        gap[tuple(where)] = True
    return gap


def run(j, rgb, dest, resolve, render):
    """(repeating picture, notes). The picture is None when no try was good, and the notes say so."""
    height, width = rgb.shape[:2]
    shift = height // 2, width // 2
    turned = np.roll(rgb, shift, axis=(0, 1))
    gap = cross((height, width))
    for attempt in range(TRIES):
        cover, prompt = words(j, attempt)
        out, seen = gapfill.fill(turned, gap, prompt, j.get("seed", 0) + attempt // len(WORDS), dest / "redraw" / str(attempt + 1),
                                 resolve, render, model=j.get("model"), wrap=True, cover=cover, **_redraw_opts(j))
        if seen["left"] <= LEFT and seen["detail"] >= FULL and seen["miss"] <= SAME:
            return np.roll(out, (-shift[0], -shift[1]), axis=(0, 1)), []
    return None, [f"The model did not fill the border in {TRIES} tries, so it was cut where that shows least. The tries are in redraw/. "
                  "Say in prompt what the picture shows, or use another seed."]


def warnings(dest):
    import json

    path = dest / "notes.json"
    return json.loads(path.read_text()) if path.is_file() else []
