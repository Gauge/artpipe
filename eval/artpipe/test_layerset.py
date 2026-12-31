"""artpipe.layerset/1 model: validation, visible and hidden masks, lint, PNG-stack and ORA export."""

from __future__ import annotations

from pathlib import Path
import json
import shutil
import sys
import tempfile
import unittest
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import compose  # noqa: E402
import layerset  # noqa: E402


def _rgba(h, w, box, colour, alpha=255):
    out = np.zeros((h, w, 4), np.uint8)
    y0, x0, y1, x1 = box
    out[y0:y1, x0:x1, :3] = colour
    out[y0:y1, x0:x1, 3] = alpha
    return out


def _stack(h=24, w=32):
    ls = layerset.LayerSet(w, h, profile="rig")
    ls.add("background", _rgba(h, w, (0, 0, h, w), (20, 40, 60)), role="background")
    ls.add("face_base", _rgba(h, w, (4, 4, 20, 20), (210, 180, 150)), group=("face",), role="part")
    ls.add("hair_front", _rgba(h, w, (2, 2, 9, 26), (40, 30, 70), alpha=200), group=("front_hair",), role="part")
    return ls


class ModelTests(unittest.TestCase):
    def test_well_formed_set_validates(self):
        ls = _stack()
        self.assertEqual(ls.validate(), [])
        self.assertEqual([l.name for l in ls.ordered()], ["background", "face_base", "hair_front"])
        self.assertEqual(ls.get("face_base").part, "face_base")
        self.assertEqual(ls.get("face_base").bbox(), [4, 4, 20, 20])

    def test_structural_problems_are_reported(self):
        ls = _stack()
        with self.assertRaises(ValueError):
            ls.add("face_base", np.zeros((24, 32, 4), np.uint8))
        with self.assertRaises(ValueError):
            ls.add("small", np.zeros((10, 10, 4), np.uint8))
        ls.add("face", _rgba(24, 32, (0, 0, 2, 2), (1, 2, 3)), role="part")        # folder name clash
        ls.get("hair_front").blend = "overlay"
        ls.get("face_base").completed = np.ones((24, 32), bool)                  # outside alpha, not hidden
        ls.add("empty", np.zeros((24, 32, 4), np.uint8), z=ls.get("background").z)
        problems = " | ".join(ls.validate())
        for words in ("folder and layer share the name face", "blend 'overlay'", "completed pixels outside",
                      "not hidden by layers above", "layer empty: empty", "z values are not unique"):
            self.assertIn(words, problems)

    def test_visible_masks_match_the_compose_resplit(self):
        ls = _stack()
        mine = ls.visible_masks()
        specs = [{"image": l.rgba, "name": l.name, "x": 0, "y": 0, "z": i} for i, l in enumerate(ls.ordered())]
        ref = compose.re_split(specs, size=[ls.width, ls.height])
        for row in ref["layers"]:
            theirs = row["visible_mask"].px[..., 0].astype(np.float64) / 255.0
            np.testing.assert_allclose(mine[row["name"]], theirs, atol=1 / 255 + 1e-9, err_msg=row["name"])
        total = sum(mine.values())
        np.testing.assert_allclose(total, ls.composite()[..., 3] / 255.0, atol=1 / 255 + 1e-9)

    def test_strip_composite_matches_reference_across_strip_edges(self):
        rng = np.random.default_rng(18)
        base = rng.integers(0, 256, (131, 17, 4), dtype=np.uint8)
        base[..., 3] = 255
        shadow = rng.integers(0, 256, (131, 9, 4), dtype=np.uint8)
        shadow[::3, ::2, 3] = 0
        specs = [
            {"image": base, "x": 1, "y": 117, "z": 0, "opacity": 1.0, "blend": "normal", "name": "base"},
            {"image": shadow, "x": 4, "y": 123, "z": 1, "opacity": 0.7, "blend": "multiply", "name": "shadow"},
        ]
        for space in ("srgb", "linear"):
            with self.subTest(space=space):
                layer_set = layerset.LayerSet(23, 261, space=space)
                reference, _, _ = compose.compose_layers(specs, size=[23, 261], space=space, background="transparent")
                np.testing.assert_array_equal(layer_set._composite_strips(specs), reference.px)

    def test_hidden_masks_and_shadows(self):
        ls = _stack()
        ls.add("shadow_face", _rgba(24, 32, (0, 0, 24, 32), (90, 60, 100), alpha=255), role="shadow", blend="multiply")
        hidden = ls.hidden_masks()
        # hair (alpha 200) covers face rows 4..8; the multiply shadow on top hides nothing.
        self.assertTrue(hidden["face_base"][4:9, 4:20].all())
        self.assertFalse(hidden["face_base"][9:20].any())
        self.assertFalse(hidden["hair_front"].any())

    def test_lint_rig_conventions(self):
        ls = _stack()
        hair = ls.get("hair_front")
        hair.rgba[20, 30] = (40, 30, 70, 255)                 # speck
        ls.add("ribbon_odd", _rgba(24, 32, (12, 24, 16, 30), (200, 0, 0)), role="part", blend="screen")
        rules = {(f["layer"], f["rule"]) for f in ls.lint()}
        self.assertIn(("hair_front", "islands"), rules)
        self.assertIn(("ribbon_odd", "blend"), rules)
        self.assertIn(("ribbon_odd", "schema"), rules)
        self.assertIn(("face_base", "bleed"), rules)
        bled = layerset.bleed_colour(ls.get("face_base").rgba, 2)
        np.testing.assert_array_equal(bled[..., 3], ls.get("face_base").alpha)
        self.assertTrue(np.all(bled[3, 4:20, :3] == (210, 180, 150)))
        ls.get("face_base").rgba = bled
        ls.add("lash_l", _rgba(24, 32, (12, 8, 13, 12), (0, 0, 0)), role="part")   # black ink needs no bleed
        found = {(f["layer"], f["rule"]) for f in ls.lint()}
        self.assertNotIn(("face_base", "bleed"), found)
        self.assertNotIn(("lash_l", "bleed"), found)

    def test_select_and_schema(self):
        ls = _stack()
        self.assertEqual([l.name for l in ls.select(group="face")], ["face_base"])
        self.assertEqual([l.name for l in ls.select(match="*_front")], ["hair_front"])
        with self.assertRaises(KeyError):
            ls.select(["nope"])
        self.assertEqual(layerset.schema_part("ribbon_2"), None)
        self.assertEqual(layerset.schema_part("accessory_2"), "accessory")
        names = [p for p, _, _ in layerset.RIG_PARTS]
        groups = {g for _, path, _ in layerset.RIG_PARTS for g in path}
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse(groups & set(names), "a folder may not share a part's name")


class FileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_png_stack_round_trip(self):
        ls = _stack()
        hid = ls.hidden_masks()
        ls.get("face_base").completed = hid["face_base"]
        ls.get("face_base").source = {"kind": "segment", "engine": "sam3", "seed": 17}
        path = ls.save(self.tmp / "out")
        doc = json.loads(path.read_text())
        self.assertEqual(doc["schema"], "artpipe.layerset/1")
        self.assertEqual(doc["layers"][1]["completed_pixels"], int(hid["face_base"].sum()))
        for row in doc["layers"]:
            self.assertTrue((path.parent / row["image"]).is_file())
            self.assertTrue((path.parent / row["mask"]).is_file())
        back = layerset.load(path)
        self.assertEqual(back.validate(), [])
        for a, b in zip(ls.ordered(), back.ordered()):
            np.testing.assert_array_equal(a.rgba, b.rgba)
            self.assertEqual((a.name, a.group, a.z, a.blend, a.role, a.source), (b.name, b.group, b.z, b.blend, b.role, b.source))
        np.testing.assert_array_equal(back.get("face_base").completed, hid["face_base"])
        # A changed raster no longer matches its digest.
        from PIL import Image
        img = path.parent / doc["layers"][1]["image"]
        arr = np.asarray(Image.open(img)).copy()
        arr[10, 10, 0] ^= 1
        Image.fromarray(arr, "RGBA").save(img)
        with self.assertRaises(ValueError):
            layerset.load(path)

    def test_ora_export_keeps_groups_and_pixels(self):
        ls = _stack()
        ora = ls.export_ora(self.tmp / "ora")
        with zipfile.ZipFile(ora) as z:
            stack = z.read("stack.xml").decode()
        self.assertIn('name="face"', stack)
        self.assertIn('name="hair_front"', stack)
        from PIL import Image
        with Image.open(self.tmp / "ora" / "composite.png") as im:
            np.testing.assert_array_equal(np.asarray(im.convert("RGBA")), ls.composite())

    def test_trimmed_parts_export_positions_and_pivots(self):
        from PIL import Image

        ls = _stack()
        h, w = 24, 32
        ls.add("neck", _rgba(h, w, (18, 10, 23, 14), (200, 170, 140)), group=("body",), role="part",
               z=ls.get("background").z + 0.5)
        ls.renumber()
        path = ls.export_parts(self.tmp / "parts", pad=1)
        doc = json.loads(path.read_text())
        rows = {r["name"]: r for r in doc["parts"]}
        self.assertEqual([r["draw_order"] for r in doc["parts"]], list(range(len(doc["parts"]))))
        face = rows["face_base"]
        self.assertEqual((face["x"], face["y"], face["width"], face["height"]), (3, 3, 18, 18))
        with Image.open(path.parent / face["image"]) as im:
            crop = np.asarray(im.convert("RGBA"))
        canvas = np.zeros((h, w, 4), np.uint8)
        canvas[face["y"]:face["y"] + face["height"], face["x"]:face["x"] + face["width"]] = crop
        np.testing.assert_array_equal(canvas, ls.get("face_base").rgba)
        # The face pivots where it meets its parent, the neck, near the chin.
        self.assertEqual(face["pivot"]["source"], "joint")
        self.assertEqual(face["pivot"]["parent"], "neck")
        self.assertGreater(face["pivot"]["y"], 16)
        self.assertEqual(rows["background"]["pivot"]["source"], "centre")
        self.assertNotIn("confidence", face["pivot"])

    def test_supplied_pivots_override_by_name_and_change_nothing_else(self):
        ls = _stack()
        plain = json.loads(ls.export_parts(self.tmp / "plain").read_text())
        given, skipped = layerset.supplied_pivots({"pivots": {
            "face_base": {"x": 5, "y": 7, "source": "keypoint", "confidence": 0.8},
            "background": {"x": "bad"}, "tail": {"x": 1, "y": 1}}})
        self.assertEqual(skipped, ["background"])
        doc = json.loads(ls.export_parts(self.tmp / "given", pivots=given).read_text())
        rows = {r["name"]: r for r in doc["parts"]}
        self.assertEqual(rows["face_base"]["pivot"], {"x": 5.0, "y": 7.0, "source": "keypoint", "parent": None,
                                                      "confidence": 0.8})
        self.assertNotIn("tail", rows)
        for old in plain["parts"]:
            if old["name"] != "face_base":
                self.assertEqual(rows[old["name"]], old)
        self.assertEqual(layerset.supplied_pivots({"face_base": {"x": 1, "y": 2}})[0]["face_base"]["source"],
                         "supplied")

    def test_old_layerset_without_tree_loads_and_saves_without_new_fields(self):
        ls = _stack()
        path = ls.save(self.tmp / "old")
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotIn("tree", doc)
        self.assertNotIn("tree_sha256", doc)
        self.assertFalse((path.parent / "tree.json").exists())
        self.assertFalse((path.parent / "depth").exists())
        for row in doc["layers"]:
            for new_key in ("made", "made_sha256", "ways", "depth", "depth_sha256"):
                self.assertNotIn(new_key, row)
        back = layerset.load(path)
        self.assertIsNone(back.tree)
        self.assertEqual(back.validate(), [])
        for layer in back.layers:
            self.assertIsNone(layer.made)
            self.assertEqual(layer.ways, [])
            self.assertIsNone(layer.depth)
        # Re-saving produces byte-identical layerset.json.
        path2 = back.save(self.tmp / "old2")
        self.assertEqual(path.read_bytes(), path2.read_bytes())

    def test_tree_made_ways_depth_round_trip_and_digests(self):
        from PIL import Image

        ls = _stack()
        hid = ls.hidden_masks()
        face = ls.get("face_base")
        face.made = hid["face_base"].astype(np.uint8)
        face.completed = hid["face_base"]
        face.ways = [{"way": "redraw", "engine": "klein", "seed": 17, "why": "under hair"}]
        face.depth = np.linspace(0.4, 0.6, ls.height * ls.width, dtype=np.float32).reshape(ls.height, ls.width)
        ls.get("background").depth = np.full((ls.height, ls.width), 5000, dtype=np.uint16)
        ls.tree = {
            "schema": "artpipe.parttree/1", "width": ls.width, "height": ls.height,
            "parts": [
                {"name": "background", "role": "scene", "parent": None},
                {"name": "face_base", "role": "character", "parent": None},
                {"name": "hair_front", "role": "character", "parent": "face_base"},
            ],
        }
        self.assertEqual(ls.validate(), [])
        path = ls.save(self.tmp / "new")
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(doc["tree"], "tree.json")
        self.assertTrue((path.parent / "tree.json").is_file())
        self.assertTrue((path.parent / "depth").is_dir())
        back = layerset.load(path)
        self.assertEqual(back.validate(), [])
        self.assertEqual(back.tree, ls.tree)
        b_face = back.get("face_base")
        np.testing.assert_array_equal(b_face.made, face.made)
        np.testing.assert_array_equal(b_face.completed, face.completed)
        self.assertEqual(b_face.ways, face.ways)
        np.testing.assert_array_equal(b_face.depth, face.depth)
        self.assertEqual(b_face.depth.dtype, np.uint16)
        np.testing.assert_array_equal(back.get("background").depth, ls.get("background").depth)

        # Tampering with tree.json, made.png or depth PNG fails digest check on load.
        tree_file = path.parent / "tree.json"
        orig_tree = tree_file.read_bytes()
        tree_file.write_bytes(orig_tree + b" ")
        with self.assertRaisesRegex(ValueError, "tree.*digest"):
            layerset.load(path)
        tree_file.write_bytes(orig_tree)

        made_file = path.parent / doc["layers"][1]["made"]
        orig_made = made_file.read_bytes()
        arr = np.asarray(Image.open(made_file)).copy()
        arr[0, 0] ^= 1
        Image.fromarray(arr, "L").save(made_file)
        with self.assertRaisesRegex(ValueError, "made.*digest"):
            layerset.load(path)
        made_file.write_bytes(orig_made)

        dep_file = path.parent / doc["layers"][1]["depth"]
        darr = np.asarray(Image.open(dep_file), dtype=np.uint16).copy()
        darr[0, 0] ^= 1
        Image.fromarray(darr).save(dep_file)
        with self.assertRaisesRegex(ValueError, "depth.*digest"):
            layerset.load(path)

    def test_made_validation_and_hidden_face_exception(self):
        ls = _stack()
        hid = ls.hidden_masks()
        face = ls.get("face_base")
        # Made pixel referencing missing way index + visible made pixel + mismatch with completed.
        bad = np.zeros((ls.height, ls.width), dtype=np.uint8)
        bad[10, 10] = 2  # visible (not covered by hair) and way 2 does not exist
        face.made = bad
        face.completed = hid["face_base"]
        face.ways = [{"way": "continue"}]
        probs = " | ".join(ls.validate())
        self.assertIn("completed mask does not match made > 0", probs)
        self.assertIn("made pixels are not hidden at rest", probs)
        self.assertIn("made references way 2", probs)

        # Hidden face (visible=False) counts as hidden at rest for made/completed.
        ls2 = _stack()
        back_face = _rgba(24, 32, (6, 6, 16, 16), (90, 60, 40))
        m = (back_face[..., 3] > 0).astype(np.uint8)
        ls2.add("face_back", back_face, visible=False, made=m, ways=[{"way": "alone"}])
        ls2.tree = {
            "schema": "artpipe.parttree/1", "width": 32, "height": 24,
            "parts": [
                {"name": "background", "role": "scene", "parent": None},
                {"name": "face_base", "role": "character", "parent": None, "faces": {"back": "face_back"}},
                {"name": "hair_front", "role": "character", "parent": "face_base"},
            ],
        }
        self.assertEqual(ls2.validate(), [])


if __name__ == "__main__":
    unittest.main()
