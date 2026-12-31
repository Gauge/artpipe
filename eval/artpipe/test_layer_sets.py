"""What belongs together: container rows found by outline. Small drawn masks, no model."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_sets  # noqa: E402

H, W = 200, 300


def box(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def scene(*things):
    """Rows and tree rows from (name, mask, words, parent); what no thing holds is the wall."""
    free = np.ones((H, W), bool)
    for _, mask, _, _ in things:
        free &= ~mask
    rows, parts = [], []
    depth = np.full((H, W), .5, np.float32)
    for name, mask, words, parent in (("wall", free, {"wall": .9}, None), *things):
        rows.append({"name": name, "word": next(iter(words)), "words": words, "mask": mask, "role": "scene" if name == "wall" else "object",
                     "source": "vocabulary", "depth": [float(depth[mask].min()), float(depth[mask].max())], "parent": parent})
        parts.append({"name": name, "parent": parent, "role": rows[-1]["role"]} | ({"of": parent} if parent else {}))
    return rows, parts


def outline(word, mask, score=.9):
    return {"word": word, "score": score, "mask": mask}


class Groups(unittest.TestCase):
    def test_pieces_that_fill_a_found_outline_get_it_as_their_carrier(self):
        house = box(20, 20, 200, 180) & ~box(100, 60, 160, 180)
        rows, parts = scene(("house", house, {"house": .9}, None), ("plank_1", box(100, 60, 130, 180), {"plank": .8}, "house"),
                                   ("plank_2", box(130, 60, 160, 180), {"board": .8}, "house"))
        made = layer_sets.groups(rows, parts, [outline("door", box(100, 60, 160, 180))])
        self.assertEqual([(g["name"], g["parent"], g["members"]) for g in made], [("door_group", "house", ["plank_1", "plank_2"])])
        by_name = {p["name"]: p for p in parts}
        self.assertEqual({by_name[n]["parent"] for n in ("plank_1", "plank_2")}, {"door_group"})
        self.assertEqual(by_name["door_group"]["box"], [100, 60, 160, 180])
        self.assertTrue(all(r["parent"] in (None, "house") for r in rows), "the rows keep what they lie on")

    def test_an_outline_a_carrier_already_is_makes_no_second_one(self):
        door = box(100, 60, 160, 180)
        rows, parts = scene(("door", door & ~box(110, 70, 120, 80), {"door": .9}, None), ("knob", box(110, 70, 120, 80), {"knob": .8}, "door"))
        self.assertEqual(layer_sets.groups(rows, parts, [outline("door", door)]), [])

    def test_unsure_or_half_filled_outlines_say_nothing(self):
        two = ("a", box(20, 20, 40, 40), {"box": .8}, None), ("b", box(200, 20, 220, 40), {"cup": .8}, None)
        rows, parts = scene(*two)
        found = [outline("shelf", box(20, 20, 220, 40)), outline("set", box(20, 20, 40, 40) | box(200, 20, 220, 40), .3)]
        self.assertEqual(layer_sets.groups(rows, parts, found), [])

    def test_a_word_or_nearness_alone_groups_nothing(self):
        rows, parts = scene(("one", box(20, 20, 60, 60), {"rock": .9}, None), ("two", box(62, 20, 100, 60), {"rock": .9}, None))
        self.assertEqual(layer_sets.groups(rows, parts, []), [])

    def test_groups_of_an_earlier_proposal_come_back_and_empty_ones_go(self):
        parts = [{"name": "door_group", "parent": None, "found": "group"}, {"name": "old_group", "parent": None, "found": "group"}, {"name": "plank", "parent": None}]
        layer_sets.regroup(parts, {"plank": {"parent": "door_group", "of": "door_group"}})
        self.assertEqual([(p["name"], p["parent"]) for p in parts], [("door_group", None), ("plank", "door_group")])

    def test_regroup_keeps_a_distinct_raster_parent(self):
        parts = [
            {"name": "door_group", "parent": None, "found": "group"},
            {"name": "hinge", "parent": None},
            {"name": "handle", "parent": "hinge"},
        ]
        layer_sets.regroup(parts, {"handle": {"of": "door_group"}})
        handle = next(part for part in parts if part["name"] == "handle")
        self.assertEqual((handle["parent"], handle["of"]), ("hinge", "door_group"))


if __name__ == "__main__":
    unittest.main()
