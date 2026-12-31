"""Exercise the CPU projection on neutral synthetic surfaces."""

from pathlib import Path
from copy import deepcopy
import sys
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_capability_retexture import box  # noqa: E402
from capabilities.charpaint import projection, run, palette, head, plan, register  # noqa: E402
import glb_animation  # noqa: E402
from capabilities.charpaint import pieces  # noqa: E402
from capabilities.retexture import mesh  # noqa: E402


class CharacterPaint(unittest.TestCase):
    def test_unillustrated_back(self):
        pair = dict(front="front.png", left="side.png")
        plan.validate(dict(pair, head="off"))
        with self.assertRaises(ValueError):
            plan.validate(pair)
        with self.assertRaises(ValueError):
            plan.validate(dict(pair, head="off", right="r.png"))
        p = np.array([[0, 0, 1], [10, 5, 0], [5, 10, 0], [8, 1, 0]], "f")
        n = np.array([[0, 0, 1], [1, 0, 0], [0, 0, -1], [0, 0, -1]], "f")
        rgb = np.repeat(np.array([[40], [145], [30], [50]], "f"), 3, axis=1)
        run.plain_reverse(p, n, rgb, rgb[1:2])
        np.testing.assert_array_equal(rgb[:, 0], [40, 145, 145, 145])
        with self.assertRaises(ValueError):
            run.plain_reverse(p * [1, 1, 10], n, rgb, rgb[1:2])

    def test_missing_cutout_holes_do_not_bend_a_belt(self):
        rgba = np.zeros((256, 256, 4), "uint8")
        rgba[16:240, 32:224] = 255
        solid = rgba[:, :, 3] > 0
        rgba[85:160, 60:80] = rgba[85:160, 176:196] = 0
        rgba[110:116, 90:166, 0] = 0
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cut.png"
            Image.fromarray(rgba).save(path)
            aligned = projection.align(path, solid)
        self.assertGreater((aligned[110:116, 95:161, 0] < 128).mean(), 0.95)

    def test_register_shifted_panels(self):
        mask = np.zeros((256, 256), bool)
        mask[20:236, 32:224] = True
        model = np.full((256, 256, 3), 140, "uint8")
        model[~mask] = 0
        model[64:192, 85:106] = [40, 10, 70]
        model[128:192, 106:127] = [210, 160, 140]
        drawing = np.roll(model, 4, axis=1)
        drawing[~mask] = 0
        support = np.ones_like(mask, "f")
        aligned = register.register(drawing, model, mask, support)

        def error(im):
            return np.abs(im.astype(float) - model)[64:192, 64:192].sum()

        self.assertLess(error(aligned), 0.8 * error(drawing))
        # Reject inconsistent, oversized and unsupported movement.
        with patch.object(register.cv, "DISOpticalFlow_create") as factory:
            for dx, back, allow in [(4, 4, 1), (15, -15, 1), (4, -4, 0)]:
                vectors = np.zeros((*mask.shape, 2), "f")
                vectors[:, :, 0] = 1
                factory.return_value.calc.side_effect = [vectors * dx, vectors * back]
                result = register.register(drawing, model, mask, support * allow)
                np.testing.assert_array_equal(result, drawing)

    def test_depth_ink(self):
        depth = np.full((128, 128), -1e5, "f")
        depth[10:110, 10:110] = 5
        depth[40:80, 40:80] = 15
        im = np.full((128, 128, 3), 220, "uint8")
        im[10, 10:110] = im[40, 40:80] = im[50, 50:70] = 0
        clean = projection.erase_ink(im, depth)
        self.assertEqual(list(clean[[10, 40, 50], 55, 0]), [220, 220, 0])

    def test_free_sleeve_and_shallow_plate(self):
        for scale in (1, 2):
            depth = np.ones((100 * scale, 100 * scale), "f")
            depth[:, : 40 * scale] += 1.9 * scale
            depth[:, 60 * scale :] += 2.1 * scale
            guard = palette.breaks(depth)
            self.assertFalse(guard[50, 40 * scale])
            self.assertTrue(guard[50, 60 * scale])
            self.assertFalse(guard[50, 60 * scale + 5])

    def test_sleeve_shadow_does_not_tint_robe(self):
        # Same pale material on both sides of a silhouette edge.
        p = np.array([[-10, 0, 1]] * 80 + [[0, 0, 1]] * 20, "f")
        n = np.tile([0, 0, 1], (len(p), 1)).astype("f")
        image = np.full((1024, 1024, 3), 205, np.uint8)
        image[:, 512] = 25
        depth = np.ones((1024, 1024), "f")
        depth[:, 513:] = 100
        rgb, stats = palette.transfer(
            p, n, np.zeros_like(p), {0: (depth, image)}, False
        )
        self.assertAlmostEqual(stats["guarded_fraction"], 0.2)
        np.testing.assert_allclose(rgb, 205, atol=1)

    def test_identical_base_different_visible_regions(self):
        p = np.array([[-100, 0, 1], [100, 0, 1]] * 30, "f")
        n = np.tile([0, 0, 1], (len(p), 1)).astype("f")
        image = np.full((1024, 1024, 3), 255, np.uint8)
        image[:, 512:] = [20, 145, 60]
        views = {0: (np.ones(image.shape[:2]), image)}
        for flat in (True, False):
            rgb, stats = palette.transfer(p, n, np.zeros_like(p), views, flat)
            np.testing.assert_allclose(rgb[:2], [[255] * 3, [20, 145, 60]], atol=1)
            self.assertEqual(stats["observed_fraction"], 1)

    def test_only_head_and_body_preservation(self):
        p = np.array([[0, 430, 30], [0, -350, 30]], "f")
        depth = np.full((1024, 1024), -1e5, "f")
        depth[60:960, 452:572] = 30
        im = np.full((1024, 1024, 3), 200, np.uint8)
        views = {a: (depth, im) for a in range(0, 360, 90)}
        col = np.zeros_like(p)
        head.project_head(p, col, views)
        self.assertEqual(col[:, 0].tolist(), [200, 0])
        head.project_head(p, col, views, True)
        self.assertEqual(col[:, 0].tolist(), [200, 200])

    def test_finished_head(self):
        with self.assertRaisesRegex(ValueError, "body_node"):
            plan.validate({"head": "keep"})
        with TemporaryDirectory() as temp:
            root = Path(temp)
            original = box(
                root / "figure.glb", picture=np.full((96, 96, 3), 55, np.uint8)
            )
            im = Image.new("RGBA", (60, 120))
            im.paste((205, 90, 40, 255), (4, 4, 56, 116))
            im.save(root / "image.png")
            step = dict(
                input=original,
                head="keep",
                head_from=0.75,
                **{key: root / "image.png" for key in projection.VIEWS},
            )
            target = run.run(step, root, Path, None)
            texture = mesh.picture(mesh.load(target), 0)[0]
            self.assertEqual(texture[55, 48, 0], 55)
            self.assertEqual(texture[75, 48, 0], 205)

            doc = mesh.load(original).doc
            buffer = glb_animation.binary_buffer(original, doc)
            doc["nodes"].append(
                dict(name="Head", mesh=1, translation=[0, 1.5, 0], scale=[0.5] * 3)
            )
            doc["scenes"][0]["nodes"].append(1)
            doc["meshes"].append(deepcopy(doc["meshes"][0]))
            doc["meshes"][1]["primitives"][0]["material"] = 1
            doc["materials"].append(deepcopy(doc["materials"][0]))
            joined = root / "joined.glb"
            buffer.write(joined, doc)
            del step["head_from"]
            step.update(body_node="box", input=joined)
            painted = mesh.load(run.run(step, root, Path, None))
            np.testing.assert_array_equal(mesh.picture(painted, 1)[0][:, :, :3], 55)
            self.assertEqual(mesh.picture(painted, 0)[0][72, 48, 0], 205)
            with Image.open(root / "views.png") as views:
                self.assertEqual(views.getpixel((256, 90)), (55, 55, 55))
                self.assertEqual(views.getpixel((256, 340)), (205, 90, 40))

    def test_hidden_material_uses_drawing_not_reference_rgb(self):
        guide = np.repeat([[225, 0, 0], [0, 235, 0]], 24, axis=0).astype("f")
        draw = np.repeat([[30, 30, 46], [110, 133, 85]], 24, axis=0).astype("f")
        w = np.ones(48, "f")
        w[[2, 35]] = 0
        draw[w == 0] = 0
        used = pieces.blind.regions(guide, np.ones(48, bool), draw, w)
        np.testing.assert_array_equal(used, w == 0)
        np.testing.assert_array_equal(draw[[2, 35]], [[30, 30, 46], [110, 133, 85]])

    def test_reference_rejects_opposite_normal(self):
        with TemporaryDirectory() as temp:
            path = box(
                Path(temp) / "guide.glb", picture=np.full((96, 96, 3), 92, np.uint8)
            )
            part = mesh.load(path).parts[0]
            ref = pieces.blind.Reference(path, part.pos)
            point = ref.tree.data[:1, :3]
            normal = ref.tree.data[:1, 3:] / 8
            self.assertGreaterEqual(ref.match(point, normal)[0], 0)
            self.assertEqual(ref.match(point, -normal)[0], -1)

    def test_hidden_colour_fades_into_lining(self):
        p = np.zeros((3, 3), "f")
        p[:, 0] = [0, 4, 42]
        rgb = np.repeat([[120, 80, 30]], 3, axis=0).astype("f")
        rgb[0] = [210, 160, 110]
        weight = np.array([1, 0, 0], "f")
        pieces.blind.fill(
            p, np.zeros_like(p), rgb, weight, weight > 0, None, None, True
        )
        self.assertTrue(120 < rgb[1, 0] < 210)
        np.testing.assert_array_equal(rgb[2], [120, 80, 30])
        pieces.blind.fill(
            p, np.zeros_like(p), rgb, weight, weight > 0, None, None, False
        )
        np.testing.assert_array_equal(rgb[2], rgb[0])

    def test_geometry_edges_and_fallback(self):
        m = np.zeros((128, 128), "i")
        m[:, 32:] = 1
        z = np.zeros_like(m, "f")
        z[:, 64:] = 13
        n = np.zeros((*m.shape, 3), "f")
        n[:, 96:, 0] = 1
        edges = pieces.edges(m, z, n)
        for x in (32, 64, 96):
            self.assertGreater(edges[64, x], 0)
        drawing = np.zeros((*m.shape, 3), "uint8")
        drawing[40:60, 40:60] = 255
        flat = np.zeros_like(z)
        fit = register.register(
            drawing, None, m >= 0, np.ones_like(z), edges=(flat, flat)
        )
        np.testing.assert_array_equal(fit, drawing)

    def test_piece_colours_and_ownership(self):
        with self.assertRaisesRegex(ValueError, "piece_colours"):
            plan.validate({"piece_colours": {"Cuff": "white"}})
        # The two surfaces are within the ordinary depth tolerance.
        p = np.array([[0, 0, 0]], "f")
        n = np.array([[0, 0, 1]], "f")
        d = np.ones((1024, 1024), "f")
        image = np.full((1024, 1024, 3), 123, np.uint8)
        w, _, _ = palette.observations(
            p, n, {0: (d, image)}, owners={0: np.ones_like(d)}, piece=0
        )
        self.assertEqual(w[0], 0)
        main = np.array([80, 90, 70], "f")
        values = np.array([[242, 128, 15], [92, 109, 76], [250, 250, 250]], "f")
        rgb, _, _ = pieces.piece_colour(
            values, np.array([1, 1, 0]), main, False, np.zeros(3)
        )
        np.testing.assert_array_equal(rgb, [main, values[1], main])

    def test_mixed_assembly_with_hidden_layer(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = box(root / "base.glb", picture=np.full((96, 96, 3), 55, np.uint8))
            model = mesh.load(src)
            doc = model.doc
            chart = model.parts[0].uv[model.parts[0].tris]
            doc["nodes"].append(dict(name="Lining", mesh=1, scale=[0.7] * 3))
            doc["scenes"][0]["nodes"].append(1)
            doc["meshes"].append(deepcopy(doc["meshes"][0]))
            prim = doc["meshes"][1]["primitives"][0]
            del prim["attributes"]["TEXCOORD_0"]
            del prim["material"]
            joined = root / "layers.glb"
            glb_animation.binary_buffer(src, doc).write(joined, doc)
            image = Image.new("RGBA", (100, 100))
            image.paste((182, 38, 38, 255), (4, 4, 96, 96))
            image.save(root / "cut.png")
            step = dict(
                input=joined,
                head="off",
                piece_colours={"Lining": "#143c91"},
                **{name: root / "cut.png" for name in projection.VIEWS},
            )
            with patch.object(pieces, "unwrap", return_value=chart) as unwrap:
                painted = mesh.load(run.run(step, root, Path, None))
            self.assertEqual([p.name for p in unwrap.call_args.args[0]], ["Lining"])
            for old, new in zip(mesh.load(joined).parts, painted.parts):
                self.assertEqual(old.name, new.name)
                np.testing.assert_array_equal(old.pos[old.tris], new.pos[new.tris])
                self.assertIsNotNone(new.uv)
                rgb = mesh.picture(painted, new.material)[0][:, :, :3]
                if new.name == "Lining":
                    self.assertTrue(np.all(rgb == [20, 60, 145]))
                else:
                    np.testing.assert_array_equal(rgb[75, 48], [182, 38, 38])
            report = json.loads((root / "paint.json").read_text())
            self.assertEqual(report["pieces"]["Lining"]["observed_fraction"], 0)
            step["piece_colours"] = {"Missing": "#101010"}
            with self.assertRaisesRegex(ValueError, "Unknown piece"):
                run.run(step, root, Path, None)

    def test_glb(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            src = box(root / "figure.glb", picture=np.full((96, 96, 3), 55, np.uint8))
            before = src.read_bytes()
            step = dict(input=src, head="off", outline=True)
            for i, key in enumerate(projection.VIEWS):
                im = Image.new("RGBA", (36 + i * 2, 36))
                im.paste((190, 60, 10, 255), (5, 5, 30, 30))
                step[key] = root / (key + ".png")
                im.save(step[key])
            target = run.run(step, root, Path, None)
            self.assertEqual(before, src.read_bytes())
            saved = mesh.load(target)
            np.testing.assert_array_equal(
                saved.parts[0].pos, mesh.load(src).parts[0].pos
            )
            np.testing.assert_array_equal(
                mesh.picture(saved, 0)[0][72, 48, :3], [190, 60, 10]
            )
            with Image.open(root / "views.png") as views:
                self.assertEqual(views.size, (4096, 1024))
            Image.new("RGBA", (10, 10)).save(step["front"])
            with self.assertRaisesRegex(ValueError, "empty"):
                projection.align(step["front"], np.ones((16, 16), bool))


class PortraitTest(unittest.TestCase):
    def test_landmark_pairs(self):
        pairs = [[[20, 10], [32, 32]], [[40, 20], [80, 32]], [[27, 40], [64, 80]]]
        step = dict(
            head_parts={"Face": "skin"},
            piece_colours={"Face": "#c78877"},
            landmarks={"front": pairs},
            head_front="close.png",
        )
        plan.validate(step)
        self.assertEqual(plan.needs(step)["group"], "blender")
        for change in [
            dict(landmarks={}),
            dict(piece_colours={}),
            dict(landmarks={"front": [pairs[0]] * 3}),
            dict(landmarks={"front": pairs + [[[34, 34], [1024, 54]]]}),
            dict(head_parts={"Face": "missing"}),
        ]:
            with self.assertRaises(ValueError):
                plan.validate({**step, **change})

    def test_warp_hits_anchors(self):
        from capabilities.charpaint.portrait import bend

        im = np.zeros((60, 60, 4), np.uint8)
        pairs = [
            [[20, 10], [32, 32]],
            [[40, 20], [80, 32]],
            [[27, 40], [64, 80]],
            [[55, 52], [95, 96]],
        ]
        for i, ((x, y), _) in enumerate(pairs):
            im[y - 1 : y + 2, x - 1 : x + 2, i] = 255
        warped = bend(im, pairs)
        for i, (_, (x, y)) in enumerate(pairs):
            self.assertGreater(warped[y, x, i], 245)
        with self.assertRaises(ValueError):
            bend(im, [[[i, i], [i, i]] for i in range(3)])

    def test_hair_rejects_skin_and_cloth(self):
        from capabilities.charpaint.portrait import family

        im = np.array(
            [[[200, 130, 95, 255], [30, 31, 34, 255], [196, 196, 196, 255]]], np.uint8
        )
        result = family(im, np.ones((1, 3), bool), "hair", np.full(3, 180.0))
        np.testing.assert_allclose(result[:, 0], result[:, 2])
        self.assertGreater(result.min(), 190)

    def test_pupil_and_white(self):
        from capabilities.charpaint.portrait import eye

        visible = np.zeros((1024, 1024), bool)
        visible[502:523, 487:538] = True
        rgb = eye(
            np.array(
                [[0.0, 0.0, 0.0], [7.0, 0.0, 0.0], [21.0, 0.0, 0.0], [0.0, 10.0, 0.0]]
            ),
            visible,
            np.array([215, 150, 35]),
        )
        self.assertLess(rgb[0].max(), 30)
        self.assertGreater(rgb[1, 0] - rgb[1, 2], 100)
        self.assertGreater(rgb[2].min(), 200)
        self.assertLess(rgb[3].max(), 50)


class ShapeFitTest(unittest.TestCase):
    def test_uniform_frame_and_depth(self):
        from capabilities.charpaint.head_fit import targets

        points = dict(
            crown=[0, 1, 0],
            chin=[0, -1, 0],
            eye=[0.2, 0.2, 0.3],
            ear=[0.5, 0, 0],
            tip=[0, -0.2, 0.45],
        )
        front = {k: [100 + x * 50, 80 - y * 50] for k, (x, y, z) in points.items()}
        left = {k: [150 - z * 75, 125 - y * 75] for k, (x, y, z) in points.items()}
        front["tip"] = [105, 95]
        left["tip"] = [112.5, 147.5]
        spec = dict(points=points, views=dict(front=front, left=left), solids=["face"])
        plan.validate(dict(head_fit=spec))
        out = targets(points, spec["views"])
        np.testing.assert_allclose(out["tip"], [0.1, -0.3, 0.5])
        for key in ("eye", "ear", "chin", "crown"):
            np.testing.assert_allclose(out[key], points[key], atol=1e-9)
        with self.assertRaises(ValueError):
            plan.validate(dict(head_fit={**spec, "rigid": ["unknown"]}))

    def test_bend_stays_shared_and_eyes_move_as_one(self):
        from capabilities.charpaint.head_fit import Bend

        points = dict(
            crown=[0, 1, 0], chin=[0, 0, 0], nose=[0, 0.3, 0.2], eye=[0.2, 0.45, 0.2]
        )
        bend = Bend(points, dict(points, nose=[0, 0.1, 0.2], eye=[0.2, 0.4, 0.2]))
        self.assertEqual(bend.rejected, ["nose"])
        self.assertLess(
            np.linalg.norm(bend([points["nose"]])[0] - points["nose"]), 0.002
        )
        eye = np.array(points["eye"]) + np.vstack([np.eye(3), -np.eye(3)]) * 0.03
        moved = bend(eye, rigid=True)
        np.testing.assert_allclose(moved - moved.mean(0), eye - eye.mean(0), atol=1e-9)
        self.assertAlmostEqual(moved.mean(0)[1], 0.4, delta=0.002)
        np.testing.assert_allclose(bend(eye)[2], bend(eye[2:3])[0])

    def test_fit_saved_positions(self):
        from capabilities.charpaint.head_fit import fit

        points = dict(
            crown=[0, 1, 0],
            chin=[0, -1, 0],
            eye=[0.2, 0.2, 0.3],
            ear=[0.5, 0, 0],
            tip=[1, 1, 1],
        )
        marks = {k: [100 + x * 50, 80 - y * 50] for k, (x, y, z) in points.items()}
        marks["tip"] = [150, 35]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "box.glb"
            box(path)
            model = mesh.load(path)
            result = fit(
                model, dict(points=points, views=dict(front=marks), solids=["box"])
            )
            self.assertLess(result["residuals"]["tip"]["after"], 0.003)
            part = model.parts[0]
            part.atlas = 0
            dest = path.with_name("out.glb")
            mesh.save(model, dest, [dict(picture=np.ones((8, 8, 3), np.uint8))])
            saved = mesh.load(dest).parts[0]
            np.testing.assert_allclose(saved.pos, part.pos, atol=1e-6)
            np.testing.assert_equal(saved.tris, part.tris)
            self.assertAlmostEqual(
                saved.pos[saved.pos.sum(1).argmax(), 1], 0.9, delta=0.003
            )


if __name__ == "__main__":
    unittest.main()
