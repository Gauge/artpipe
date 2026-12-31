from itertools import islice
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.atlasmips import run
import webformats
from atlas_compat_fixture import make_packed_atlas


class MipTests(unittest.TestCase):
    def test_coverage_and_vectors(self):
        rng = np.random.default_rng(17)
        for h, w in ((1, 17), (8, 12), (15, 9), (2, 2)):
            image = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
            normal = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            raw = image.astype(np.float32)
            reduced = run.halve(raw)
            self.assertTrue(np.allclose(raw.mean((0, 1)), reduced.mean((0, 1))))
            for cutoff in (1, 128, 255):
                target = np.mean(image[..., 3] >= cutoff)
                reference = raw
                for page, vectors in run.chain(image, normal, cutoff, None):
                    reference = run.halve(reference)
                    naive = np.mean(np.rint(reference[..., 3]) >= cutoff)
                    self.assertLessEqual(abs(np.mean(page[..., 3] >= cutoff) - target), abs(naive - target))
                    norms = np.linalg.norm(vectors / 127.5 - 1, axis=-1)
                    self.assertLess(np.max(np.abs(norms - 1)), .007)
                self.assertEqual(page.shape, (1, 1, 4))

    def test_no_color_bleed(self):
        image = np.array([[[0, 255, 0, 0], [255, 0, 0, 255]]], dtype=np.uint8)
        pixel, normal = next(run.chain(image, None, 128, 1))
        self.assertEqual(pixel[0, 0, :3].tolist(), [255, 0, 0])
        self.assertIsNone(normal)


class NeighbourTests(unittest.TestCase):
    def test_a_frames_own_extrusion_is_not_reported_as_neighbouring_paint(self):
        import atlaspack
        import sprites

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sprite = root / "dot.png"
            Image.new("RGBA", (3, 3), "red").save(sprite)
            for name, generate in (("atlas", sprites.sprites), ("atlaspack", atlaspack.atlaspack)):
                with self.subTest(packer=name):
                    sheet, dest = root / name, root / f"{name}-mips"
                    sheet.mkdir()
                    dest.mkdir()
                    generate({"kind": name, "frames": [str(sprite)], "preview": False}, sheet, Path, None)
                    step = {"input": str(sheet / "atlas.json"), "cutoff": 128, "levels": 1}
                    mips = run.run(step, dest, Path, None)
                    first = json.loads(mips.read_text())["pages"][0]["levels"][0]
                    self.assertEqual(first["mixed_frames"], 0)
                    self.assertEqual(run.warnings(step, dest), [])

    def levels(self, padding):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            page = Image.new("RGBA", (128, 64))
            rows = []
            for x, width, colour in ((padding, 21, "red"), (2 * padding + 21, 40, "blue")):
                page.paste(colour, (x, padding, x + width, padding + 32))
                rows.append({"frame": {"x": x, "y": padding, "w": width, "h": 32}})
            page.save(root / "atlas.png")
            (root / "atlas.json").write_text(json.dumps({"frames": rows, "meta": {"image": "atlas.png"}}))
            (root / "out").mkdir()
            step = {"input": "atlas.json", "cutoff": 128, "levels": 4}
            run.run(step, root / "out", lambda p: root / p, None)
            rows = json.loads((root / "out/mips.json").read_text())["pages"][0]["levels"]
            return [level["mixed_frames"] for level in rows], run.warnings(step, root / "out")

    def test_the_level_where_neighbouring_frames_mix_is_named(self):
        counts, said = self.levels(2)
        self.assertEqual(counts[0], 0)
        self.assertEqual(counts[-1], 2)
        first = next(i for i, n in enumerate(counts, 1) if n)
        self.assertIn(f"From level {first} on", said[0])
        self.assertEqual(self.levels(2 ** first)[0][first - 1], 0)
        self.assertEqual(self.levels(16), ([0, 0, 0, 0], []))


class MipNumericContractTests(unittest.TestCase):
    def test_odd_color_edges_keep_their_pixel_area(self):
        data = np.stack([np.arange(15, dtype=np.float32).reshape(3, 5), np.ones((3, 5)) * 4], axis=-1)
        np.testing.assert_allclose(run.halve(data), [[[5.8, 4.], [8.2, 4.]]])
        column = np.array([[[2.]], [[5.]], [[8.]], [[11.]]])
        np.testing.assert_array_equal(run.halve(column), [[[3.5]], [[9.5]]])

    def test_alpha_correction_handles_ties_zero_pivots_and_high_alpha_clipping(self):
        examples = [
            ([1., 127.5, 255.], 2 / 3, 128, [1, 128, 255]),
            ([127.5, 200., 0., 120., 127.49], .375, 20, [20, 31, 0, 18, 19]),
            ([0., .5, 127.], .375, 255, [0, 254, 255]),
            ([200., 20.], .1, 1, [0, 0]),
            ([.5, 70.], 1., 128, [128, 255]),
            ([128., 127., 127.49], .5, 128, [128, 127, 127]),
            ([0., 2., 1., 126., 1.], .625, 1, [0, 2, 1, 126, 1]),
            ([0., 20., 127.5, 255.], .75, 128, [0, 128, 255, 255]),
            ([127., 128., .5, 128., 1.], .625, 128, [255, 255, 64, 255, 127]),
            ([0., 0.], .5, 128, [0, 0]),
        ]
        for alpha, coverage, cutoff, expected in examples:
            with self.subTest(alpha=alpha, coverage=coverage, cutoff=cutoff):
                result = run.correct(np.array(alpha, dtype=np.float32), coverage, cutoff)
                self.assertEqual(result.dtype, np.uint8)
                np.testing.assert_array_equal(result, expected)

    def test_chain_uses_unmodified_alpha_weights_and_a_forward_normal_for_invisible_pixels(self):
        image = np.array([
            [[1, 2, 3, 0], [4, 5, 6, 0], [255, 96, 32, 128], [0, 128, 64, 255]],
            [[7, 8, 9, 0], [10, 11, 12, 0], [255, 96, 32, 128], [0, 128, 64, 255]],
        ], dtype=np.uint8)
        normals = np.tile(
            [[0, 0, 0], [255, 255, 255], [255, 128, 128], [128, 255, 128]], (2, 1, 1),
        ).astype(np.uint8)
        levels = list(islice(run.chain(image, normals, 128, None), 4))
        self.assertEqual(len(levels), 2)
        rgba, xyz = levels[0]
        np.testing.assert_array_equal(rgba, [[[0, 0, 0, 0], [85, 117, 53, 192]]])
        np.testing.assert_array_equal(xyz, [[[128, 128, 255], [185, 241, 128]]])
        np.testing.assert_array_equal(levels[1][0], [[[85, 117, 53, 96]]])
        self.assertEqual(len(list(islice(run.chain(image, normals, 128, 1), 4))), 1)
        self.assertEqual(len(list(islice(run.chain(image, normals, 128, 2), 4))), 2)
        self.assertEqual(len(list(islice(run.chain(image[:1, :1], normals[:1, :1], 128, None), 4))), 0)


    def test_low_alpha_keeps_chroma_and_normal_direction(self):
        image = np.zeros((2, 2, 4), dtype=np.uint8)
        image[0, 0] = [200, 60, 10, 1]
        normals = np.tile([255, 128, 128], (2, 2, 1)).astype(np.uint8)
        color, normal = next(run.chain(image, normals, 128, 1))
        np.testing.assert_array_equal(color, [[[200, 60, 10, 0]]])
        np.testing.assert_array_equal(normal, [[[255, 128, 128]]])

    def test_vector_at_normalization_threshold_retains_its_direction(self):
        image = np.zeros((2, 2, 4), dtype=np.uint8)
        normals = np.zeros((2, 2, 3), dtype=np.uint8)
        fields = np.array([[[1.0, 0, 0, 0, 1e-8, 0, 0]]], dtype=np.float32)
        with patch.object(run, "halve", return_value=fields):
            _, normal = next(run.chain(image, normals, 128, 1))
        np.testing.assert_array_equal(normal, [[[255, 128, 128]]])


class MipFileContractTests(unittest.TestCase):
    def test_local_atlas_and_raster_both_pass_input_checks(self):
        import contract
        for source in (self.wide, self.atlas(image=self.wide.name)):
            with self.subTest(source=source):
                step = {"kind": "atlasmips", "id": "mips", "input": source.name}
                contract.step(step, {}, self.resolve, inspect_media=True)

    def test_plan_checks_atlas_page_names_before_the_run(self):
        import contract
        for meta in ({"pages": None}, {"pages": [{}]}, {"image": "../elsewhere.png"},
                     {"pages": []}, {"image": "missing.png"}):
            with self.subTest(meta=meta), self.assertRaisesRegex(ValueError, "atlas"):
                step = {"kind": "atlasmips", "id": "mips", "input": self.atlas(**meta).name}
                contract.step(step, {}, self.resolve, inspect_media=True)

    def test_grey16_midtones_survive_reduction(self):
        Image.fromarray(np.full((2, 2), 128 * 257, dtype=np.uint16)).save(self.wide)
        run.run({"input": self.wide.name, "cutoff": 128}, self.dest, self.resolve, None)
        with Image.open(self.dest / "levels/0-1-image.png") as image:
            self.assertEqual(image.getpixel((0, 0)), (128, 128, 128, 255))

    def test_single_texel_has_no_smaller_level(self):
        Image.new("RGB", (1, 1)).save(self.wide)
        with self.assertRaisesRegex(ValueError, "1x1"):
            run.run({"input": self.wide.name, "cutoff": 128}, self.dest, self.resolve, None)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        self.resolve = lambda ref: self.dest / ref
        self.wide = self.dest / "wide.PNG"
        self.tall = self.dest / "tall.png"
        self.normal = self.dest / "normal.png"
        Image.new("RGBA", (4, 2), (64, 96, 255, 128)).save(self.wide)
        Image.new("RGB", (2, 4), (9, 8, 16)).save(self.tall)
        Image.new("L", (4, 2), 255).save(self.normal)

    def atlas(self, **meta):
        source = self.dest / "atlas.JSON"
        source.write_text(json.dumps({"meta": meta}), encoding="utf-8")
        return source

    def test_page_resolution_and_manifest_validation(self):
        seen = []

        def resolve(path):
            seen.append(path)
            return path

        self.assertEqual(run.pages(self.wide, resolve), [self.wide])
        self.assertEqual(seen, [])
        self.assertEqual(run.pages(self.atlas(image=self.wide.name), resolve), [self.wide])
        self.assertEqual(seen, [self.wide])
        source = self.atlas(pages=[{"image": self.tall.name}, {"image": self.wide.name}])
        self.assertEqual(run.pages(source, resolve), [self.tall, self.wide])
        for image in ("local.jpg", "nested/large.png", r"nested\large.png"):
            with self.subTest(image=image), self.assertRaisesRegex(ValueError, "Expected a sibling atlas PNG"):
                run.pages(self.atlas(image=image), resolve)
        with self.assertRaisesRegex(ValueError, "Empty atlas"):
            run.pages(self.atlas(pages=[]), resolve)

    def test_pipeline_names_levels_and_reports_exact_cutoff_coverage(self):
        source = self.atlas(pages=[{"image": self.wide.name}, {"image": self.tall.name}])
        self.source_pixel(self.wide, (3, 1), (64, 96, 255, 127))
        step = {"input": source.name, "cutoff": 128, "normal": [self.normal.name, None], "levels": 1}
        result = run.run(step, self.dest, self.resolve, None)
        self.assertEqual(result, self.dest / "mips.json")
        self.assertEqual(json.loads(result.read_text()), {
            "cutoff": 128,
            "pages": [
                {"source": self.wide.name, "coverage": .875, "levels": [
                    {"size": [2, 1], "coverage": 1., "image": "levels/0-1-image.png", "normal": "levels/0-1-normal.png"}
                ]},
                {"source": self.tall.name, "coverage": 1., "levels": [
                    {"size": [1, 2], "coverage": 1., "image": "levels/1-1-image.png"}
                ]},
            ],
        })
        self.assertEqual(sorted(path.name for path in (self.dest / "levels").glob("*")),
                         ["0-1-image.png", "0-1-normal.png", "1-1-image.png"])
        for name, mode, size, first_pixel in (
            ("0-1-image.png", "RGBA", (2, 1), (64, 96, 255, 128)),
            ("0-1-normal.png", "RGB", (2, 1), (201, 201, 201)),
            ("1-1-image.png", "RGBA", (1, 2), (9, 8, 16, 255)),
        ):
            with Image.open(self.dest / "levels" / name) as image:
                self.assertEqual((image.mode, image.size, image.getpixel((0, 0))), (mode, size, first_pixel))

    def source_pixel(self, path, xy, pixel):
        with Image.open(path) as source:
            image = source.copy()
        image.putpixel(xy, pixel)
        image.save(path)

    def test_registered_normals_require_page_count_and_both_dimensions(self):
        source = self.atlas(pages=[{"image": self.wide.name}, {"image": self.tall.name}])
        base = {"input": source.name, "cutoff": 128}
        with self.assertRaisesRegex(ValueError, "Supply one normal map per page"):
            run.run(dict(base, normal=[self.normal.name]), self.dest, self.resolve, None)
        wrong_width = self.dest / "wrong-width.png"
        Image.new("RGB", (2, 2)).save(wrong_width)
        with self.assertRaisesRegex(ValueError, "Normal map size differs from atlas"):
            run.run(dict(base, normal=[wrong_width.name, None]), self.dest, self.resolve, None)

    def test_pipeline_defaults_to_unlimited_chain_without_normals(self):
        step = {"input": self.tall.name, "cutoff": 200}
        result = run.run(step, self.dest, self.resolve, None)
        report = json.loads(result.read_text())
        self.assertEqual(report["pages"], [{"source": self.tall.name, "coverage": 1., "levels": [
            {"size": [1, 2], "coverage": 1., "image": "levels/0-1-image.png"},
            {"size": [1, 1], "coverage": 1., "image": "levels/0-2-image.png"},
        ]}])


class AtlasCompatibilityTests(unittest.TestCase):
    def test_rotated_rectangles_distinguish_artpipe_and_texturepacker(self):
        base = Path(__file__).resolve().parents[2] / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            path, _ = make_packed_atlas(Path(folder))
            doc = json.loads(path.read_text(encoding="utf-8"))
            expected = {}
            for row in doc["frames"]:
                box = row["frame"]
                expected.setdefault(row["page"], set()).add(
                    (box["x"], box["y"], box["w"], box["h"])
                )
            # Artpipe's frame rectangles are already packed on-atlas rectangles.
            self.assertEqual(run.frame_layout(path)[0], expected)

            # TexturePacker instead stores unrotated dimensions and swaps them.
            for layout in ("hash", "array"):
                for index, page in enumerate(webformats.to_texturepacker_pages(doc, layout=layout)):
                    tp_path = path.parent / f"tp-{layout}-{index}.json"
                    tp_path.write_text(json.dumps(page), encoding="utf-8")
                    rows = page["frames"].values() if isinstance(page["frames"], dict) else page["frames"]
                    expected_page = set()
                    for row in rows:
                        box = row["frame"]
                        w, h = (box["h"], box["w"]) if row["rotated"] else (box["w"], box["h"])
                        expected_page.add((box["x"], box["y"], w, h))
                    self.assertEqual(run.frame_layout(tp_path), ({0: expected_page}, 0))
