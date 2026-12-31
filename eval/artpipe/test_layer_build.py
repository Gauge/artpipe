"""Layer discovery assembly, layer building (order, partition, shadows, fill, exact recomposite) and the
truth merge used by the layerise bench. No model runs: element masks come from the answer key."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layers"))

import layer_build  # noqa: E402
import layer_discover  # noqa: E402
import layer_scenes  # noqa: E402
import layer_scoring  # noqa: E402


def _rows_from_truth(truth):
    """Element rows as discovery would return them, from the answer key's visible masks."""
    vis = truth.visible_masks()
    rows = []
    for i, layer in enumerate(truth.ordered()):
        if layer.role == "background":
            continue
        mask = (vis[layer.name] > 0.02).astype(np.float32) if layer.blend == "normal" else (layer.alpha > 20).astype(np.float32)
        rows.append({"name": layer.name, "role": "shadow" if layer.blend == "multiply" else layer.role,
                     "kind": "scene", "mask": mask, "score": 0.9, "figure": None, "part": None, "side": None,
                     "segment_layer": i})
    return rows


class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth = layer_scenes.scene_case(3, size=(128, 80), style="flat", background="gradient", edge="hard").truth
        cls.src = cls.truth.composite()

    def test_build_recomposites_and_validates(self):
        rows = [r for r in _rows_from_truth(self.truth) if r["role"] != "effect"]
        out, report = layer_build.build(self.src, rows)
        comp = out.composite().astype(int)
        self.assertLessEqual(int(np.abs(comp[..., :3] - self.src[..., :3].astype(int)).max()), 2)
        self.assertEqual(out.validate(), [])
        self.assertEqual([l.name for l in out.ordered()][0], "background")
        self.assertIn("restored_pixels", report)
        # The backdrop is completed under the elements.
        bg = out.get("background")
        self.assertEqual(int(bg.alpha.min()), 255)
        self.assertGreater(int(bg.completed.sum()), 100)

    def test_shadow_modes(self):
        rows = [r for r in _rows_from_truth(self.truth) if r["role"] != "effect"]
        kept, rep = layer_build.build(self.src, rows, shadows="layer")
        gone, _ = layer_build.build(self.src, rows, shadows="remove")
        if rep["shadows"]:
            self.assertTrue(any(l.blend == "multiply" for l in kept.layers))
            self.assertFalse(any(l.blend == "multiply" for l in gone.layers))
        with self.assertRaises(ValueError):
            layer_build.build(self.src, rows, shadows="bake")

    def test_depth_order_puts_the_nearer_overlapping_element_in_front(self):
        h, w = 40, 60
        a = np.zeros((h, w), np.float32)
        a[5:30, 5:35] = 1
        b = np.zeros((h, w), np.float32)
        b[10:35, 20:55] = 1
        depth = np.where(b > 0, 0.8, np.where(a > 0, 0.3, 0.1)).astype(np.float32)
        rows = [{"name": "near", "mask": b, "role": "element"}, {"name": "far", "mask": a, "role": "element"}]
        ordered, pairs = layer_build.depth_order(rows, depth)
        self.assertEqual([r["name"] for r in ordered], ["far", "near"])
        self.assertEqual(pairs[0]["front"], "near")

    @staticmethod
    def _band_scene():
        """A blue band around a red figure: its top arc behind the figure, its bottom arc in front."""
        h, w = 64, 80
        yy, xx = np.mgrid[0:h, 0:w]
        fig = (np.abs(xx - 40) < 18) & (yy > 6) & (yy < 60)
        r = np.sqrt(((xx - 40) / 32.0) ** 2 + ((yy - 32) / 12.0) ** 2)
        band = np.abs(r - 1) < 0.3
        src = np.full((h, w, 4), 255, np.uint8)
        src[..., :3] = (200, 200, 190)
        src[band & (yy < 32), :3] = (40, 60, 200)
        src[fig, :3] = (210, 40, 40)
        src[band & (yy >= 32), :3] = (40, 60, 200)
        rows = [{"name": "figure", "role": "figure", "mask": fig.astype(np.float32), "segment_layer": 1},
                {"name": "band", "role": "element", "mask": band.astype(np.float32), "segment_layer": 0}]
        return src, rows

    def test_strata_split_an_element_on_both_sides_of_a_figure(self):
        src, rows = self._band_scene()
        out, report = layer_build.assemble(src, rows, strata=True)
        self.assertEqual([l.name for l in out.ordered()], ["background", "band", "figure", "band_front"])
        self.assertEqual(out.get("band_front").extra, {"stratum_of": "band"})
        self.assertEqual(report["strata"][0]["over"], "figure")
        self.assertTrue((out.composite()[..., :3] == src[..., :3]).all())
        plain, _ = layer_build.assemble(src, rows)
        self.assertNotIn("band_front", [l.name for l in plain.ordered()])

    def test_torn_pieces_go_back_to_their_element_and_openings_stay_open(self):
        rng = np.random.default_rng(2)
        picture = np.empty((200, 200, 3))
        picture[:], wall = (60, 90, 150), np.zeros((200, 200), bool)
        wall[30:180, 40:160] = True
        picture[wall] = (150, 130, 110)
        window, torn = np.zeros_like(wall), np.zeros_like(wall)
        window[60:80, 60:80] = True                    # the sky shows through here
        torn[110:122, 90:102] = torn[150:158, 45:57] = True      # the finder missed these pieces of wall
        picture[window] = (60, 90, 150)
        source = (picture + rng.normal(0, 3, picture.shape)).clip(0, 255).astype(np.uint8)
        row = {"name": "house", "role": "element", "mask": (wall & ~window & ~torn).astype(np.float32)}
        layers, report = layer_build.assemble(source, [row])
        house = layers.get("house").alpha > 127
        self.assertTrue(house[torn].all())
        self.assertFalse(house[window].any())
        self.assertEqual(report["mended"], {"house": int(torn.sum())})
        np.testing.assert_array_equal(layers.composite()[..., :3], source)

    def test_rows_without_a_detection_score_build(self):
        src, rows = self._band_scene()
        rows[0]["score"], rows[1]["score"] = None, 0.51234     # discovery writes null for a row it did not detect
        _, report = layer_build.assemble(src, rows)
        self.assertEqual({r["name"]: r["score"] for r in report["layers"]}, {"figure": 0.0, "band": 0.5123})

    def test_layers_that_share_a_name_are_numbered_and_noted(self):
        import layer_steps
        src = np.zeros((8, 48, 4), np.uint8)
        src[..., 3] = 255
        rows = []
        for i, name in enumerate(["animal", "animal_leg_l", "animal_leg_l", "animal_leg_l_2", "background"]):
            mask = np.zeros((8, 48), np.float32)
            mask[:, 8 * i:8 * i + 8] = 1
            part = name.startswith("animal_")
            rows.append({"name": name, "role": "part" if part else "element", "figure": "animal" if part else None,
                         "part": "leg_l" if part else None, "side": "l" if part else None, "mask": mask, "score": .9})
        out, report = layer_build.assemble(src, rows)
        self.assertEqual(sorted(layer.name for layer in out.layers),
                         ["animal_body", "animal_leg_l", "animal_leg_l_2", "animal_leg_l_3", "background", "background_2"])
        self.assertEqual(sorted((r["was"], r["name"]) for r in report["renamed"]),
                         [("animal_leg_l", "animal_leg_l_3"), ("background", "background_2")])
        self.assertEqual(out.get("animal_leg_l_3").group, ("animal",))
        self.assertEqual(out.validate(), [])
        self.assertIn("animal_leg_l_3", " ".join(layer_steps.renamed_warnings(report)))
        np.testing.assert_array_equal(out.composite(), src)

    def test_an_element_in_front_of_two_others_gets_two_front_rows(self):
        mask = np.zeros((8, 8), np.float32)
        rows = [{"name": n, "role": r, "mask": mask, "segment_layer": i}
                for i, (n, r) in enumerate([("band", "element"), ("one", "figure"), ("two", "figure")])]
        strata = [{"element": "band", "over": o, "front_mask": mask > 0} for o in ("one", "two")]
        names = [r["name"] for r in layer_build.order_elements(rows, strata=strata)]
        self.assertEqual(names, ["band", "one", "band_front", "two", "band_front2"])

    def test_colour_votes_put_the_element_the_source_shows_in_front(self):
        src, rows = self._band_scene()
        h, w = src.shape[:2]
        prop = np.zeros((h, w), bool)
        prop[40:60, 30:70] = True                      # a green box drawn over the figure's legs
        src[prop, :3] = (30, 160, 60)
        rows = [rows[0], {"name": "box", "role": "element", "mask": prop.astype(np.float32), "segment_layer": 0}]
        seg = layer_build.order_elements(rows)
        col = layer_build.order_elements(rows, rgb=src[..., :3], cue="colour")
        self.assertEqual([r["name"] for r in seg if not r.get("_body")], ["box", "figure"])
        self.assertEqual([r["name"] for r in col if not r.get("_body")], ["figure", "box"])
        for cue in ("edge", "both"):     # the box's border is an occlusion edge for the figure, not for the box
            got = layer_build.order_elements(rows, rgb=src[..., :3], cue=cue)
            self.assertEqual([r["name"] for r in got if not r.get("_body")], ["figure", "box"], cue)


    def test_a_given_stratum_stands_above_colour_and_below_the_rank(self):
        src, rows = self._band_scene()
        prop = np.zeros(src.shape[:2], bool)
        prop[40:60, 30:70] = True
        src[prop, :3] = (30, 160, 60)
        box = {"name": "box", "role": "element", "mask": prop.astype(np.float32), "segment_layer": 0}
        for figure_says, box_says, order in (("front", "back", ["box", "figure"]), ("back", "front", ["figure", "box"]), ("front", "none", ["figure", "box"])):
            got = layer_build.order_elements([{**rows[0], "stratum": figure_says}, {**box, "stratum": box_says}], rgb=src[..., :3], cue="colour")
            self.assertEqual([r["name"] for r in got if not r.get("_body")], order)
        one, two = {**box, "name": "one", "stratum": "back"}, {**box, "name": "two", "stratum": "front"}
        for ranks, order in (((None, None), ["one", "two"]), ((9, 2), ["two", "one"])):
            for parts in ([one, two], [two, one]):
                parts = [{**p, "rank": ranks[p["name"] == "two"]} for p in parts]
                self.assertEqual([p["name"] for p in layer_build.part_order(parts, rgb=src[..., :3])[0]], order)


class DiscoverTests(unittest.TestCase):
    def test_vocabulary_and_assembly(self):
        parts, kinds = layer_discover.vocabulary("coarse", elements=["red kite"])
        self.assertIn("s.figure", parts)
        self.assertIn("p.hair", parts)
        self.assertIn("c.red_kite", parts)
        with self.assertRaises(ValueError):
            layer_discover.vocabulary("everything")
        _, named = layer_discover.vocabulary("coarse", elements=["cup / saucer", "cup & saucer", "\u5098", "!!!"])
        names = [v[1] for k, v in named.items() if k.startswith("c.")]
        self.assertEqual(names, ["cup_saucer", "cup_saucer_1", "\u5098", "element_3"])
        # Hands and feet of one animal must not become the same part.
        self.assertEqual(len(set(layer_discover.ANIMAL_PARTS.values())), len(layer_discover.ANIMAL_PARTS))
        h, w = 64, 64
        fig = np.zeros((h, w), np.float32)
        fig[8:60, 20:44] = 1
        arm = np.zeros((h, w), np.float32)
        arm[20:40, 20:24] = 1
        arm[20:40, 40:44] = 1
        dup = fig.copy()
        doc = {"parts": [{"name": "s.figure", "found": True, "confidence": 0.9, "layer": 1},
                         {"name": "s.animal", "found": True, "confidence": 0.5, "layer": 1},
                         {"name": "p.arm", "found": True, "confidence": 0.8, "layer": 2}]}
        rows = layer_discover.assemble(doc, {"s.figure": fig, "s.animal": dup, "p.arm": arm}, kinds, size=(w, h))
        names = sorted(r["name"] for r in rows)
        self.assertEqual(names, ["arm_l", "arm_r", "figure"])     # duplicate animal dropped, arm split by side
        left = next(r for r in rows if r["name"] == "arm_l")
        self.assertGreater(left["box"][0], 32)                      # the figure's left is the image's right

    def test_two_finds_of_one_part_get_two_names(self):
        """An animal's front and hind left leg are two finds of one word on one side."""
        _, kinds = layer_discover.vocabulary("coarse")
        body, front, hind = (np.zeros((64, 64), np.float32) for _ in range(3))
        body[10:60, 4:60] = 1
        front[40:60, 36:42] = 1
        hind[40:60, 50:56] = 1
        doc = {"parts": [{"name": "s.animal", "found": True, "confidence": 0.9, "layer": 1},
                         {"name": "p.leg", "found": True, "confidence": 0.8, "layer": 2}]}
        rows = layer_discover.assemble(doc, {"s.animal": body, "p.leg": front + hind}, kinds, size=(64, 64),
                                       instances={"p.leg": [(front, 0.8), (hind, 0.7)]})
        self.assertEqual([r["name"] for r in rows], ["animal", "leg_l", "leg_l_2"])
        with tempfile.TemporaryDirectory() as folder:
            rows, _ = layer_discover.load_elements(layer_discover.save_elements(rows, folder, size=(64, 64)))
        built, report = layer_build.assemble(np.full((64, 64, 3), 90, np.uint8), rows)
        self.assertTrue({"leg_l", "leg_l_2"} <= {layer.name for layer in built.layers})
        self.assertEqual(report["renamed"], [{"name": "leg_l_2", "was": "leg_l"}])  # so the run still warns


class MatteTests(unittest.TestCase):
    def test_matte_is_used_only_near_the_segment_edge(self):
        import tempfile
        from unittest import mock
        from PIL import Image
        import cutout
        import layer_matte

        h, w = 64, 64
        src = np.zeros((h, w, 4), np.uint8)
        src[..., 3] = 255
        seg = np.zeros((h, w), np.float32)
        seg[16:48, 16:48] = 1
        rows = [{"name": "figure", "role": "figure", "mask": seg, "box": [16, 16, 48, 48]},
                {"name": "lamp", "role": "element", "mask": seg.copy(), "box": [16, 16, 48, 48]}]

        def fake(items, **kw):
            for n, item in enumerate(items):
                with Image.open(item["input"]) as im:
                    cw, ch = im.size
                a = np.zeros((ch, cw), np.uint8)
                if n == 0:      # a soft-edged matte of the same square, plus a stray blob far away
                    a[17:47, 17:47] = 255
                    a[16, 16:48] = a[47, 16:48] = 128
                    a[0:4, 0:4] = 255
                Image.fromarray(a, "L").save(item["out_mask"])
            return {"items": []}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cutout, "extract_batch", fake):
            report = layer_matte.refine([(src, rows)], engine="birefnet_matting", workdir=tmp)
        fig = rows[0]["alpha"]
        self.assertEqual(float(fig[30, 30]), 1.0)            # core stays solid
        self.assertEqual(float(fig[2, 2]), 0.0)              # the stray blob is outside the band
        self.assertLess(float(fig[16, 30]), 1.0)             # the edge takes the matte
        self.assertNotIn("alpha", rows[1])                   # an empty matte disagrees and is ignored
        self.assertEqual(report[0]["kept"][0]["name"], "lamp")


    def test_trimap_engines_get_the_mask_band(self):
        import tempfile
        from unittest import mock
        from PIL import Image
        import cutout
        import layer_matte

        src = np.zeros((64, 64, 4), np.uint8)
        src[..., 3] = 255
        seg = np.zeros((64, 64), np.float32)
        seg[16:48, 16:48] = 1
        seen = {}

        def fake(items, **kw):
            for item in items:
                with Image.open(item["trimap"]) as im:
                    tri = np.asarray(im)
                seen["values"] = sorted(set(tri.ravel().tolist()))
                band = np.where(seg > 0.5, 200, 50)          # the crop is the whole picture here
                Image.fromarray(np.where(tri == 128, band, tri).astype(np.uint8)).save(item["out_mask"])

        for engine, where in (("vitmatte_base", (layer_matte, "vitmatte")), ("pixelmatte", (cutout, "extract_batch"))):
            rows = [{"name": "figure", "role": "figure", "mask": seg, "box": [16, 16, 48, 48]}]
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp, mock.patch.object(*where, fake), \
                 mock.patch.object(layer_matte, "pixelmatte_ram_fits", return_value=(True, 64000)):      # little free memory changes the engine
                report = layer_matte.refine([(src, rows)], engine=engine, workdir=tmp)
                self.assertEqual(seen.pop("values"), [0, 128, 255])
                self.assertEqual(report[0]["refined"][0]["name"], "figure")
                self.assertEqual(float(rows[0]["alpha"][32, 32]), 1.0)
                self.assertAlmostEqual(float(rows[0]["alpha"][14, 32]), 50 / 255, places=3)
                self.assertAlmostEqual(float(rows[0]["alpha"][17, 32]), 200 / 255, places=3)
                self.assertEqual(float(rows[0]["alpha"][12, 32]) > 0, engine == "pixelmatte")     # a wider band

class MergeTests(unittest.TestCase):
    def test_finer_prediction_merges_to_truth(self):
        truth = layer_scenes.scene_case(4, size=(128, 80), style="flat", background="flat", edge="hard").truth
        self.assertEqual(layer_scoring.score(truth, layer_scoring.merge_to_truth(truth, truth), recolour=False,
                                             seams=False)["recomposite_max"], 0)
        # Split the backdrop into two layers: merging restores the answer key's granularity.
        split = truth.copy()
        bg = split.get("background")
        top = bg.rgba.copy()
        top[:, : truth.width // 2, 3] = 0
        bg.rgba[:, truth.width // 2:, 3] = 0
        split.add("backdrop_right", top, z=bg.z + 0.5, role="element")
        merged = layer_scoring.merge_to_truth(truth, split)
        self.assertEqual(sorted(l.name for l in merged.layers), sorted(l.name for l in truth.layers))
        m = layer_scoring.score(truth, merged, recolour=False, seams=False)
        self.assertGreaterEqual(m["visible_iou_min"], 0.99)



class FigurePartOrder(unittest.TestCase):
    """The order of a figure's parts comes from a field or from the picture, never from what a part is called."""

    NAMES = (("leg", "face", "hair"), ("bein", "gesicht", "haar"), ("p_01", "p_02", "p_03"), ("hair", "leg", "face"))

    def figure(self, names, ranks=None, flat=False):
        def box(y0, y1, x0, x1):
            m = np.zeros((120, 120), np.float32)
            m[y0:y1, x0:x1] = 1
            return m

        # Three plates, each over the one before; the masks claim the hidden pixels too.
        masks = [box(10, 60, 10, 70), box(30, 90, 30, 90), box(50, 110, 50, 110)]
        rgb = np.full((120, 120, 3), 90, np.uint8)
        for m, c in zip(masks, ((200, 40, 40), (40, 180, 60), (50, 60, 210))):
            rgb[m > 0] = (90, 90, 90) if flat else c
        rows = [{"name": "one", "role": "figure", "mask": box(5, 115, 5, 115), "segment_layer": 1, "figure": None}]
        rows += [{"name": n, "role": "part", "figure": "one", "part": None, "mask": m, "score": .9, **({"rank": r} if r is not None else {})}
                 for n, m, r in zip(names, masks, ranks or [None]*3)]
        return rgb, rows

    def places(self, names, rows, **more):
        got = [r["name"] for r in layer_build.order_elements(rows, **more) if r["role"] == "part"]
        return [names.index(n) for n in got]

    def test_the_picture_decides_and_no_name_changes_it(self):
        for names in self.NAMES:
            for turn in (1, -1):
                rgb, rows = self.figure(names)
                with self.subTest(names=names, turn=turn):
                    asked = []
                    self.assertEqual(self.places(names, [rows[0], *rows[1:][::turn]], rgb=rgb, asked=asked), [0, 1, 2])
                    self.assertEqual(asked, [])

    def test_the_callers_field_decides_before_the_picture(self):
        for names in self.NAMES:
            rgb, rows = self.figure(names, ranks=(30, 20, 10))
            self.assertEqual(self.places(names, rows, rgb=rgb), [2, 1, 0])

    def test_what_neither_says_is_asked(self):
        rgb, rows = self.figure(("p_01", "p_02", "p_03"), flat=True)
        layers, report = layer_build.assemble(rgb, rows)
        self.assertEqual({frozenset(q["about"]) for q in report["questions"]},
                         {frozenset(p) for p in (("p_01", "p_02"), ("p_02", "p_03"), ("p_01", "p_03"))})
        self.assertTrue(all(q["why"] == "order" and q["took"] in q["choices"] for q in report["questions"]))

    def test_a_part_in_the_hole_of_another_is_not_swallowed(self):
        rgb, rows = self.figure(("p_01", "p_02", "p_03"), flat=True)
        small = np.zeros((120, 120), np.float32)
        small[70:80, 70:80] = 1
        rows[3]["mask"] = rows[3]["mask"] * (1 - small)
        rows = [rows[0], {**rows[1], "mask": small}, rows[3]]
        layers, report = layer_build.assemble(rgb, rows)
        self.assertTrue((layers.get("p_01").alpha[small > 0] == 255).all())
        self.assertNotIn("questions", report)

    def test_the_place_survives_the_file(self):
        import tempfile
        import layer_discover

        rgb, rows = self.figure(("p_01", "p_02", "p_03"), ranks=(3, 2, 1))
        with tempfile.TemporaryDirectory() as tmp:
            path = layer_discover.save_elements(rows, tmp, size=(120, 120))
            self.assertEqual([r.get("rank") for r in layer_discover.load_elements(path)[0]], [None, 3, 2, 1])


if __name__ == "__main__":
    unittest.main()
