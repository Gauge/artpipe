"""line_split: exact stacking, strokes and fills against known layers, the has_line_art fact and the capability step."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/linesplit"))

import line_scenes  # noqa: E402
import line_split  # noqa: E402


def _bench(block, name="scoring"):
    """A bench module by path: several blocks have a `scoring.py`."""
    spec = importlib.util.spec_from_file_location(f"{block}_{name}", ROOT / "eval/artpipe" / "blocks" / block / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scoring = _bench("linesplit")


def _failed(values):
    ops = {"<=": lambda v, m: v <= m, ">=": lambda v, m: v >= m, "==": lambda v, m: v == m}
    return [c["name"] for c in scoring.checks(values) if not ops[c["op"]](c["value"], c["limit"])]


class LineSplit(unittest.TestCase):
    def _score(self, **kw):
        case = line_scenes.drawn_case(5, size=(224, 224), **kw)
        got = line_split.split(case["image"])
        cell = slice(2, None, 4) if kw["style"] == "pixel_art" else slice(None)
        arrays = (got.lines, got.color, case["image"], case["lines"], case["color"])
        return case, got, scoring.measure(*(a[cell, cell] for a in arrays))

    def test_black_coloured_thin_and_thick_strokes(self):
        for style, ink, width, layer in (("flat_vector", "black", 2, False), ("cel_anime", "brown", 5, True),
                                         ("flat_vector", "navy_on_dark", 3.5, True), ("pixel_art", "black", 4, False)):
            with self.subTest(style=style, ink=ink, width=width, layer=layer):
                _, got, values = self._score(style=style, ink=ink, width=width, layer=layer)
                self.assertTrue(got.facts["has_line_art"], got.facts["reasons"])
                self.assertEqual(_failed(values), [], values)
                self.assertEqual(got.facts["size"], [224, 224])

    def test_layer_alpha_is_kept(self):
        case, got, _ = self._score(style="flat_vector", ink="black", width=3.5, layer=True)
        self.assertEqual(line_split.recomposite_error(got.lines, got.color, case["image"]), {"max": 0, "mean": 0.0, "alpha_max": 0})

    def test_light_lines_mirror_dark_ones(self):
        case = line_scenes.drawn_case(5, style="flat_vector", ink="black", width=3.5, layer=False, size=(160, 160))
        inverse = case["image"].copy()
        inverse[..., :3] = 255 - inverse[..., :3]
        dark, light = line_split.split(case["image"]), line_split.split(inverse, lines="light")
        np.testing.assert_array_equal(dark.support, light.support)
        self.assertEqual(light.facts["recomposite"]["max"], 0)

    def test_scattered_non_ink_edges_are_counted_only_once(self):
        picture = np.full((240, 240, 4), 255, np.uint8)
        # Vary the pen pressure, with some differently coloured marks in the margin.
        for i in range(20):
            picture[8 + 11 * i:11 + 11 * i, 12:215, :3] = 6 + 2 * i
        rng = np.random.default_rng(7)
        picture[230:233, 12:215, :3] = rng.integers(65, 140, (3, 203, 3))
        got = line_split.split(picture)
        self.assertAlmostEqual(got.facts["ink_focus"], got.facts["inks"][0]["share"], delta=.001)
        self.assertTrue(got.facts["split"], got.facts)
        self.assertGreater(got.lines[..., 3].sum(), 0)
        self.assertEqual(got.facts["recomposite"]["max"], 0)

    def test_empty_lines_warn_even_when_forced(self):
        from capabilities.line_split import run

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.new("RGB", (32, 32), "white").save(tmp / "plain.png")
            for force in (False, True):
                step = {"input": "plain.png", "force": force}
                run.run(step, tmp, tmp.joinpath, None)
                self.assertIn("empty", " ".join(run.warnings(step, tmp)))
                self.assertEqual(json.loads((tmp / "lines.json").read_text())["line_pixels"], 0)

    def test_no_line_art_is_a_fact_and_changes_nothing(self):
        yy, xx = np.mgrid[0:200, 0:200]
        picture = np.dstack([xx, yy, 255 - xx, np.full_like(xx, 255)]).astype(np.uint8)
        picture[60:140, 60:140, :3] = (200, 80, 60)
        got = line_split.split(picture)
        self.assertFalse(got.facts["has_line_art"])
        self.assertTrue(got.facts["reasons"])
        self.assertEqual(int(got.lines[..., 3].max()), 0)
        np.testing.assert_array_equal(got.color, picture)

    def test_any_input_stacks_back_exactly_when_forced(self):
        rng = np.random.default_rng(1)
        noise = rng.integers(0, 256, (90, 70, 4), dtype=np.uint8)
        for solids in line_split.SOLIDS:
            facts = line_split.split(noise, force=True, solids=solids).facts
            self.assertEqual((facts["recomposite"]["max"], facts["recomposite"]["alpha_max"]), (0, 0))

    def test_dark_slivers_between_strokes_are_ink_but_a_thin_fill_of_its_own_colour_stays(self):
        picture = np.full((120, 160, 3), (170, 245, 210), np.uint8)
        strokes = np.zeros((120, 160), bool)
        for y, sliver in ((30, (62, 92, 78)), (80, (220, 70, 40))):
            strokes[y:y + 10, 17:143] = True
            strokes[y + 4:y + 6, 20:140] = False
            picture[y + 4:y + 6, 20:140] = sliver
        picture[strokes] = 0
        specks = line_split._ink_specks(picture, strokes, np.ones_like(strokes), strokes * 200.0)
        self.assertTrue(specks[34:36, 20:140].all())
        self.assertEqual(int(specks.sum()), 2 * 120)

    def test_the_colour_layer_has_no_dark_specks_where_strokes_meet(self):
        yy, xx = np.mgrid[0:240, 0:240]
        picture = np.full((240, 240, 4), 255, np.uint8)
        far = np.full((240, 240), 99.0)
        for turn in np.arange(0, np.pi, np.pi / 7):         # a hub of spokes, as on a clock's hands
            far = np.minimum(far, np.abs((xx - 120) * np.sin(turn) - (yy - 120) * np.cos(turn)))
        ink = np.clip(3.2 - far, 0, 1)[..., None] * (np.hypot(yy - 120, xx - 120) < 100)[..., None]
        picture[..., :3] = np.rint((1 - ink) * (170, 245, 210))
        got = line_split.split(picture)
        self.assertTrue(got.facts["has_line_art"], got.facts["reasons"])
        self.assertEqual(got.facts["recomposite"]["max"], 0)
        self.assertEqual(int((got.color[..., 1] < 150).sum()), 0)

    def test_empty_and_tiny_inputs(self):
        for shape in ((1, 1), (3, 40)):
            for value in (0, 255):
                got = line_split.split(np.full((*shape, 4), value, np.uint8))
                self.assertFalse(got.facts["has_line_art"])

    def test_solid_ink_goes_where_asked(self):
        picture = np.full((160, 160, 4), 255, np.uint8)
        picture[20:80, 20:80, :3] = 0
        for y in (100, 115, 130, 145):
            picture[y:y + 3, 10:150, :3] = 0
        self.assertEqual(int(line_split.split(picture, force=True).lines[50, 50, 3]), 0)
        self.assertEqual(int(line_split.split(picture, force=True, solids="line").lines[50, 50, 3]), 255)

    def test_plants_fail_their_check(self):
        case = line_scenes.drawn_case(8, style="cel_anime", ink="brown", width=3.5, layer=False, size=(256, 256))
        for kind, target in scoring.PLANTS.items():
            if target == "decision":
                continue
            lines, color, _ = scoring.plant(kind, case["lines"], case["color"])
            values = scoring.measure(lines, color, case["image"], case["lines"], case["color"])
            self.assertIn(target, _failed(values), kind)

    def test_step_writes_its_files(self):
        case = line_scenes.drawn_case(5, style="flat_vector", ink="black", width=2, layer=True, size=(128, 128))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.fromarray(case["image"]).save(tmp / "in.png")
            Image.fromarray(case["lines"][..., 3]).save(tmp / "mask.png")
            out = line_split.run_step({"input": "in.png", "support": "mask.png"}, tmp, lambda p: tmp / p)
            facts = json.loads((tmp / "lines.json").read_text())
            self.assertEqual(out.name, "lines.png")
            self.assertEqual(facts["recomposite"]["max"], 0)
            self.assertTrue((tmp / "color.png").is_file() and (tmp / "preview.png").is_file())


if __name__ == "__main__":
    unittest.main()
