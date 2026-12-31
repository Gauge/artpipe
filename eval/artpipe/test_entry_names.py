"""Portable names and local rasters in saved art assets."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import flatlit
import layerset
import paths
import refbrief
import refcheck


class EntryNames(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_portable_components(self):
        for name in ("Füße 左", "one.two", "console", "com10", "a" * 120):
            self.assertEqual(paths.entry_name(name, "layer"), name)
        for name in ("", ".", "..", "a/b", "a\\b", "a:b", "a\n", "a\x7f", "a\x85", "x.", "x ",
                     "CON", "con.txt", "Nul", "aux", "PRN", "Com1", "lpt9.png", "COM²", "x" * 121, None):
            with self.subTest(name=name), self.assertRaises(ValueError) as exc:
                paths.entry_name(name, "layer")
            self.assertIn("layer", str(exc.exception))
            self.assertIn(repr(name), str(exc.exception))

    def test_legacy_stack_and_parts(self):
        stack = layerset.LayerSet(2, 2)
        stack.add("Füße 左", np.full((2, 2, 4), 255, np.uint8))
        path = stack.save(self.root)
        back = layerset.load(path)
        back.export_parts(self.root)
        self.assertTrue((self.root / "parts/000_Füße 左.png").is_file())
        back.layers[0].name = "bad."
        for write in (back.export_parts, back.save):
            with self.assertRaisesRegex(ValueError, "layer.*bad"):
                write(self.root / "invalid")
        row = {"name": "bad.", "image": "unused.png"}
        self.assert_invalid_row(row, "layer.*bad")

    def assert_invalid_row(self, row, message):
        path = self.root / "layerset.json"
        path.write_text(json.dumps(dict(schema="artpipe.layerset/1", canvas=dict(width=2, height=2), layers=[row])))
        with self.assertRaisesRegex(ValueError, message):
            layerset.load(path)

    def test_relative_rasters(self):
        stack = layerset.LayerSet(2, 2)
        stack.add("cape", np.zeros((2, 2, 4), np.uint8))
        path = stack.save(self.root)
        row = json.loads(path.read_text())["layers"][0]
        for key in ("image", "completed"):
            for value in (str(self.root / row["image"]), "C:\\folder\\image.png", "../other.png", ""):
                with self.subTest(key=key, value=value):
                    self.assert_invalid_row(dict(row, **{key: value}), "cape.*" + key)

    def test_linked_raster_must_stay_in_stack(self):
        nested = self.root / "nested"
        nested.mkdir()
        link = nested / "image.png"
        try:
            link.symlink_to(self.root / "outside.png")
        except OSError as exc:
            self.skipTest(str(exc))
        self.root = nested
        self.assert_invalid_row(dict(name="cape", image="image.png"), "cape.*image")

    def test_inventory_before_masks(self):
        path = self.root / "inventory.json"
        for field, what in (("views", "view"), ("elements", "element")):
            doc = dict(views=[dict(id="front")], elements=[])
            doc[field] = [dict(id="bad.")]
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, what + ".*bad"):
                refcheck.load_inventory(path)

    def test_brief_output_names(self):
        path = self.root / "brief.json"
        for refs, roles in (({"sheet": {"views": {"bad.": {}}}}, []), ({}, [{"id": "bad."}])):
            path.write_text(json.dumps(dict(schema=refbrief.SCHEMA, references=refs, roles=roles)))
            with self.assertRaisesRegex(ValueError, "bad"):
                refbrief.load(path)

    def test_turn_mesh_part_names(self):
        import turn3d_mesh

        with self.assertRaisesRegex(ValueError, "part.*bad"):
            turn3d_mesh.export(SimpleNamespace(order=["bad."]), self.root, 10, 10)

    def test_flatlit_names_before_output(self):
        for field, value in (("layers", [SimpleNamespace(name="bad.")]), ("shadows", [{"name": "bad."}]),
                             ("extras", {"glow_masks": {"bad.": None}})):
            split = SimpleNamespace(layers=[], shadows=[], extras={})
            setattr(split, field, value)
            with self.assertRaisesRegex(ValueError, "bad"):
                flatlit.write(self.root, None, split)
