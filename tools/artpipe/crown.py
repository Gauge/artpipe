"""Mark the bare head in a character's four straight views, so that the crown is measured there.

python tools/artpipe/crown.py FOLDER     writes 1-sheet/head_A.png, or 1-sheet/_new/head_A.png when the step is stamped

Needed when a hat, a bun, horns, a shell or a weapon rises above the head. Uses SAM 3 on the card. A view that does not show the
head, for example a back under a shell, gets no mask. CROWN_THROUGH puts a command in front of the card job, CROWN_KEEP names a
folder for the raw labels; labels that lie there already are used again.
"""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
from scipy import ndimage as nd

import callers
import six_steps as six

WORDS = {"head": "head", "hair": "hair", "horns": "horns", "hat": "hat"}
HAIR = .011      # of the figure's height: how thick close hair lies on the skull
KNOB = .56      # of the head's inner radius: what is narrower than twice this and stands off the head is a bun, a tuft or a spike


def shrink(mask, r):
    """What lies more than r pixels inside; the picture's edge counts as outside."""
    return nd.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] > r


def inner(mask):
    """Radius of the largest circle inside: long hair and a muzzle do not change it."""
    return float(nd.distance_transform_edt(np.pad(mask, 1)).max())


def rounded(mask, r):
    """Without everything narrower than 2 r."""
    core = shrink(mask, r)
    return nd.distance_transform_edt(~core) <= r if core.any() else core


def largest(mask):
    marks, n = nd.label(mask)
    return marks == 1 + np.argmax(np.bincount(marks.ravel())[1:]) if n else mask


def bare(found, figure):
    """The head without horns, hat and hair. Where hair hides the skull, its close dome less the thickness of hair."""
    none = np.zeros_like(figure)
    part = {k: found.get(k, none) & figure for k in WORDS}
    head = largest(part["head"] & ~part["horns"] & ~part["hat"])
    if not head.any():
        return none
    top = lambda m: int(np.flatnonzero(m.any(1))[0])
    tall = int(np.ptp(np.flatnonzero(figure.any(1)))) + 1
    whole = (head | part["hair"]) & ~part["horns"] & ~part["hat"]
    skin = head & ~part["hair"]
    r = max(1, round(KNOB * inner(nd.binary_fill_holes(whole))))
    solid = rounded(nd.binary_fill_holes(whole | part["horns"] | part["hat"]), r)      # what covers the head still holds up its edge there
    dome = largest(solid & whole)
    face = largest(solid & skin)      # specks the hair label left out are no scalp
    if part["hair"].any() and dome.any() and (not face.any() or top(face) > top(dome) + 2):
        return shrink(dome, max(1, round(HAIR * tall)))
    return face


def heads(found, figures):
    """Only views that really show the head: a sliver beside a shell says nothing about the crown."""
    out = {a: bare(found[a], figures[a]) for a in figures}
    size = {a: inner(m) for a, m in out.items()}
    return {a: m for a, m in out.items() if m.any() and size[a] >= .55 * max(size.values())}


def label(batch):
    import gpu_cards
    gpu_cards.bind()
    import segment
    segment.segment_batch(json.loads(Path(batch).read_text()), engine="sam3", mask_mode="soft", overlap="allow", clip_foreground="none")


def main(argv):
    if argv[:1] == ["--label"]:
        return label(argv[1])
    if len(argv) != 1:
        sys.exit(__doc__)
    folder = Path(argv[0]) / "1-sheet"
    figures = {a: np.asarray(six.picture(folder / f"cut_{a}.png", alpha=True)) > 127 for a in six.ANGLES}
    with tempfile.TemporaryDirectory() as temp:
        temp = os.environ.get("CROWN_KEEP") or temp
        Path(temp).mkdir(parents=True, exist_ok=True)
        ask = Path(temp) / "ask.json"
        ask.write_text(json.dumps([{"image": str((folder / f"view_{a}.png").resolve()), "out": str(Path(temp) / a), "parts": WORDS} for a in six.ANGLES]))
        if not all(any((Path(temp) / a).rglob("*.png")) for a in six.ANGLES):
            done = subprocess.run(shlex.split(os.environ.get("CROWN_THROUGH", "")) + [os.environ.get("ARTPIPE_ML_PYTHON") or sys.executable, str(Path(__file__).resolve()), "--label", str(ask)],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=callers.environment(os.environ))
            if done.returncode:
                sys.exit(f"The label run failed: {done.stdout[-600:]}")
        found = {a: {k: np.asarray(Image.open(p).convert("L")) > 127 for k in WORDS if (p := next((Path(temp) / a).rglob(f"{k}.png"), None))} for a in six.ANGLES}
    masks = heads(found, figures)
    to = folder / "_new" if (folder / "step.json").exists() else folder
    to.mkdir(exist_ok=True)
    for a, m in masks.items():
        Image.fromarray(np.dstack([np.full((*m.shape, 3), 255, "uint8"), m.astype("uint8") * 255]), "RGBA").save(to / f"head_{a}.png")
    print(json.dumps({"ok": "000" in masks and len(masks) > 1, "heads": sorted(masks), "folder": str(to),
                      "next": "Look at the masks. Then stamp 1-sheet" if to == folder else "Look at the masks. Then take them over with --take 1-sheet"}))


if __name__ == "__main__":
    main(sys.argv[1:])
