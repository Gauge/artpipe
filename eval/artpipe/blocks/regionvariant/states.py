"""Pictures drawn in two known states (CC0, procedural): the region, the pixels that must not change and the right
second state are all exact. Five subject groups, four styles."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layers"))
import layer_scenes as ls  # noqa: E402

SIZE = (512, 384)
STYLES = {"flat": "flat_vector", "cel": "cel_anime", "soft": "toon_3d", "textured": "painterly"}
E, P, R, U, L = ls._ellipse, ls._poly, ls._rect, ls._union, ls._limb
SKIN, INK = (235, 195, 165), (40, 30, 40)

# subject -> (group, shared shapes below, first state, second state, shapes above, region box)
# A shape is (colour, draw). The region box is drawn tight around both states, except `hat`: see `ROOM`.
SUBJECTS = {
    "door": ("scenery", [((200, 170, 130), R(60, 60, 460, 384)), ((90, 60, 50), P([(30, 60), (260, 5), (490, 60)])),
                          ((120, 160, 190), R(110, 130, 190, 210))],
             [((150, 50, 45), R(270, 180, 360, 370)), ((230, 200, 90), E(346, 280, 6, 6))],
             [((35, 30, 40), R(270, 180, 360, 370)), ((130, 42, 38), P([(270, 180), (298, 196), (298, 384), (270, 370)]))],
             [], (262, 172, 368, 384)),
    "sign": ("objects", [((110, 110, 120), R(246, 200, 266, 384)), ((70, 75, 85), R(120, 60, 392, 220))],
             [((95, 95, 105), R(140, 80, 372, 200)), ((60, 60, 70), R(180, 125, 332, 155))],
             [((255, 225, 120), R(140, 80, 372, 200)), ((210, 60, 40), R(180, 125, 332, 155))], [], (134, 74, 378, 206)),
    "hat": ("clothing", [((70, 90, 150), P([(150, 384), (190, 300), (322, 300), (362, 384)])), (SKIN, E(256, 220, 70, 85)),
                          (INK, U(E(230, 215, 7, 9), E(282, 215, 7, 9)))],
            [((60, 120, 90), U(E(256, 150, 74, 14), P([(206, 150), (214, 110), (298, 110), (306, 150)])))],
            [((130, 60, 110), U(E(256, 152, 130, 20), P([(196, 150), (212, 50), (300, 50), (316, 150)])))],
            [], (178, 104, 334, 168)),
    "cat_eye": ("animals", [((205, 150, 95), U(E(256, 220, 150, 120), P([(130, 160), (140, 40), (220, 115)]),
                                               P([(382, 160), (372, 40), (292, 115)]))),
                            ((200, 90, 100), P([(242, 250), (270, 250), (256, 268)]))],
                [((90, 180, 90), U(E(200, 200, 26, 30), E(312, 200, 26, 30))), (INK, U(E(200, 200, 7, 24), E(312, 200, 7, 24)))],
                [(INK, U(L(178, 204, 222, 204, 4), L(290, 204, 334, 204, 4)))], [], (166, 162, 346, 238)),
    "mouth": ("faces", [((90, 60, 50), E(256, 170, 150, 150)), (SKIN, E(256, 200, 118, 140)),
                         (INK, U(E(212, 180, 12, 16), E(300, 180, 12, 16)))],
              [((170, 70, 75), L(230, 272, 282, 272, 4))],
              [((110, 30, 40), E(256, 274, 30, 24)), ((235, 235, 230), R(238, 254, 274, 262))], [], (216, 240, 296, 306)),
}
ROOM = {"hat": 64}        # growth in px that gives the second state room; without it the new thing is cut off


def _paint(canvas, shapes, style, rng):
    for rgb, draw in shapes:
        rgba = ls._paint(ls._alpha(SIZE, draw), rgb, style, rng)
        a = rgba[..., 3:4].astype(np.float32) / 255
        canvas = canvas * (1 - a) + rgba[..., :3] * a
    return canvas


@lru_cache(maxsize=4)
def pair(subject, style, seed=0):
    """(first state, second state, region mask) as uint8 arrays; the two pictures differ only where drawn."""
    group, below, first, second, above, box = SUBJECTS[subject]
    out = []
    for shapes in (first, second):
        rng = np.random.default_rng(seed)
        canvas = ls._background(SIZE, "stripes" if style == "flat" else "gradient", rng,
                                ((170, 200, 215), (225, 230, 220)))[..., :3].astype(np.float32)
        canvas = _paint(canvas, below, style, rng)
        canvas = _paint(canvas, shapes, style, np.random.default_rng(seed + 1))
        out.append(np.clip(np.rint(_paint(canvas, above, style, np.random.default_rng(seed + 2))), 0, 255).astype(np.uint8))
    mask = np.zeros(SIZE[::-1], np.uint8)
    mask[box[1]:box[3], box[0]:box[2]] = 255
    return out[0], out[1], mask
