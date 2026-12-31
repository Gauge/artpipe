"""Known geometry and bench-loader round trips for the rendered fixtures."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lightkeys.bench import rendered_suite  # noqa: E402
from lightkeys.build_cases import ROOT, build, flatlit, geometry, harness, holdout_rig, layerset, rig  # noqa: E402
from lightkeys.compare import albedo_alignment  # noqa: E402
from lightkeys.blocks import element_rows, rough_rows, score_edge, score_find, score_order, shadow_bench  # noqa: E402
from lightkeys.scene import Ellipsoid  # noqa: E402
from lightkeys import variety  # noqa: E402


class LightKeysTest(unittest.TestCase):
    def test_forward_ellipsoid_hit(self):
        solid = Ellipsoid((0, 0, 0), (2, 1, .5), (150, 100, 30))
        origin = np.array([[0., 0., 4.], [2., 0., 4.], [2.1, 0., 4.], [0., 0., 0.]])
        t, normals = solid.intersect(origin, np.array([0., 0., -1.]))
        np.testing.assert_allclose(t, [3.5, 4, np.inf, .5])
        np.testing.assert_allclose(normals[[0, 1, 3]], [[0, 0, 1], [1, 0, 0], [0, 0, -1]])

    def test_parallel_box_hit_and_varied_antialias(self):
        box = variety.Box((0, 0, 0), (1, 1, .5), (140, 80, 40))
        t, n = box.intersect(np.array([[0., 0., 4.], [2., 0., 4.]]), np.array([0., 0., -1.]))
        np.testing.assert_allclose(t, [3.5, np.inf])
        np.testing.assert_allclose(n[0], [0, 0, 1])
        style, _, rig_id, elements, fields, floor, details = variety.geometry(10, (96, 80), 5800)
        lit, split = variety.render_antialiased(elements, fields, floor, rig(rig_id), style, (96, 80))
        self.assertEqual(details["samples"], 4)
        self.assertTrue(any(((l.alpha > 0) & (l.alpha < 255)).any() for l in lit.layers))
        self.assertTrue(np.any(lit.get("lamp").alpha))
        self.assertTrue(any("emission" in surface for _, _, surface in fields))
        error = flatlit.recomposite_error(flatlit.stack(split).composite(), lit.composite(),
                                           [l.alpha for l in split.layers])
        self.assertLessEqual(error["p99_interior"], 1)
        visible = element_rows(lit, visible=True)
        self.assertEqual(score_find(visible, visible)[0]["mask_iou_mean"], 1)
        rough = rough_rows(visible, lit.width)
        ideal = [{**r, "alpha": oracle["mask"]} for r, oracle in zip(rough, visible)]
        self.assertEqual(score_edge(visible, rough, ideal)[0]["boundary_f_min"], 1)
        self.assertEqual(score_order(lit, [l.name for l in lit.ordered()])[0]["z_order"], 1)
        with patch("layer_shadow.detect", return_value=[]) as detect:
            _, shadow, checks = shadow_bench(lit, lit.composite())
        self.assertEqual([r["name"] for r in detect.call_args.args[1]], [r["name"] for r in visible])
        self.assertEqual(shadow["estimated"], [])
        self.assertTrue(any(not c["pass"] for c in checks))

    def test_holdout_varies_lights_and_layout(self):
        source = holdout_rig(7800)
        self.assertEqual(source, holdout_rig(7800))
        self.assertNotEqual(source, holdout_rig(7801))
        self.assertNotIn(source, [rig(i) for i in range(4)])
        np.testing.assert_allclose(np.linalg.norm(source["key"]["direction"]), 1)
        normal = variety.geometry(0, (64, 48), 7800)[3]
        heldout = variety.geometry(0, (64, 48), 7800, holdout=True)[3]
        self.assertNotEqual(normal, heldout)
        self.assertEqual([element.name for element in normal], [element.name for element in heldout])

    def test_albedo_gain_is_shared_per_image(self):
        pred = np.full((6, 6, 3), (82, 117, 146), dtype=np.uint8)
        target = np.full((6, 6, 3), (117, 101, 168), dtype=np.uint8)
        key = {"visible": np.ones((6, 6)), "alpha": np.full((6, 6), 255), "albedo": target}
        split = SimpleNamespace(layers=[SimpleNamespace(name="test", albedo=pred)])
        metrics = albedo_alignment({"test": key}, {"test": "element"}, split)
        self.assertGreater(metrics["albedo_de_global"], 1)
        self.assertEqual(metrics["albedo_de_global_rgb"], 0)

    def test_all_layouts_have_consistent_draw_order(self):
        for index in range(24):
            with self.subTest(index=index):
                *_, fields, floor = geometry(index, (80, 64), 4800 + index)
                depth = np.zeros(floor.shape)
                overlaps = 0
                for name, role, field in fields:
                    mask = field["alpha"] > 0
                    self.assertTrue(mask.any(), name)
                    self.assertTrue(np.all(field["depth"][mask] >= depth[mask]), name)
                    if role == "figure":
                        overlaps += np.count_nonzero(mask & (depth > fields[0][2]["depth"]))
                    depth[mask] = field["depth"][mask]
                self.assertGreater(overlaps, 0)

    def test_bench_formats_and_relight(self):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            manifest = build(folder, size=(100, 80), count=2)
            rows = json.loads(manifest.read_text())["cases"]
            self.assertEqual({c["style"] for c in rows}, {"cel_anime", "painterly"})
            for block in ("lightsplit", "layers"):
                cases = harness.load_cases(folder, block=block)
                suite = rendered_suite(block)
                ctx = {"cases": {c["id"]: c for c in cases}}
                items = list(suite.items(cases, ctx))
                self.assertEqual(len({i["case"] for i in items}), 2)
                if block == "lightsplit":
                    self.assertEqual({i["engine"] for i in items}, {"cpu", "marigold"})
                controls = [i for i in items if i["variant"] in ("answer_key", "oracle")]
                for item in controls:
                    checks = suite.run(item, ctx)["checks"]
                    self.assertTrue(all(harness.score(check)["pass"] for check in checks), checks)

            import light_scenes

            for case in cases:
                dest = Path(case["image"]).parent
                self.assertEqual(flatlit.check(dest), [])
                lit = layerset.load(case["files"]["layerset"])
                keys, doc = light_scenes.load_truth(case["files"])
                source = np.asarray(Image.open(case["image"]))
                np.testing.assert_array_equal(lit.composite(), source)
                self.assertEqual(doc["draw_order"], [layer.name for layer in lit.ordered()])
                self.assertGreater(keys["reeds"]["hidden"].sum(), 0)
                self.assertTrue(np.any(keys["reeds"]["albedo"][keys["reeds"]["hidden"]] > 0))
                for ls in doc["layers"]:
                    key = keys[ls]
                    maps = flatlit.load_maps(dest, ls)
                    np.testing.assert_allclose(maps["depth"], key["depth"], atol=1 / 65535)
                    np.testing.assert_allclose(np.linalg.norm(key["normal"], axis=-1), 1, atol=1e-6)
                    np.testing.assert_array_equal(key["alpha"], lit.get(ls).alpha)
                for shadow in doc["shadows"]:
                    self.assertIn(shadow["caster"], keys)
                    self.assertEqual(shadow["receiver"], "background")
                    self.assertGreater(np.asarray(Image.open(dest / shadow["file"]))[..., 3].sum(), 0)
                images = [np.asarray(Image.open(dest / lr["reference"])) for lr in doc["relights"]]
                self.assertEqual(len(images), 4)
                self.assertEqual(len({img.tobytes() for img in images + [source]}), 5)

            with self.assertRaises(FileExistsError):
                build(folder, size=(100, 80), count=2)


if __name__ == "__main__":
    unittest.main()
