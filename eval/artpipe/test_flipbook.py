"""Self-contained offline unit checks for flipbook conversion, validation, and workflow shape."""

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import contract
import flipbook


def _make_resolver(resolved_log=None):
    def resolve(value):
        p = (ROOT / Path(str(value)).expanduser()).resolve()
        if not p.is_relative_to(ROOT):
            raise ValueError(f"File must be under {ROOT}: {value}")
        if not p.exists():
            raise FileNotFoundError(p)
        if resolved_log is not None:
            resolved_log.append(p)
        return p

    return resolve


def _no_render(*_args, **_kwargs):
    raise AssertionError("flipbook is a CPU step and must not invoke render")


def _build_atlas_doc(
    *,
    count: int = 2,
    cols: int = 2,
    cell: tuple[int, int] = (28, 24),
    pad: int = 2,
    fps: float = 20.0,
    durations: list[int] | None = None,
    pivot: tuple[float, float] = (0.5, 0.5),
    blend: str = "normal",
    loop: bool = True,
    image: str = "atlas.png",
) -> dict:
    w, h = cell
    rows = (count + cols - 1) // cols
    cw, ch = w + 2 * pad, h + 2 * pad
    sheet_w, sheet_h = cols * cw, rows * ch
    if durations is None:
        durations = [round((i + 1) * 1000 / fps) - round(i * 1000 / fps) for i in range(count)]
    frames = []
    for i in range(count):
        x = (i % cols) * cw + pad
        y = (i // cols) * ch + pad
        frames.append(
            {
                "filename": f"{i:04d}.png",
                "frame": {"x": x, "y": y, "w": w, "h": h},
                "duration": durations[i],
                "pivot": {"x": pivot[0], "y": pivot[1]},
                "sourceSize": {"w": w, "h": h},
                "sourceOffset": {"x": 0, "y": 0},
                "rotated": False,
                "trimmed": False,
            }
        )
    return {
        "frames": frames,
        "meta": {
            "image": image,
            "format": "RGBA8888",
            "size": {"w": sheet_w, "h": sheet_h},
            "origin": "top-left",
            "alpha": "straight",
            "blend": blend,
            "padding": pad,
            "fps": fps,
            "loop": loop,
            "columns": cols,
            "rows": rows,
            "durationUnit": "ms",
        },
    }


class FlipbookChecks(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)
        self.dest = self.tmp / "out"
        self.dest.mkdir()

    def _write_fixture(
        self,
        name: str = "fx",
        atlas_doc: dict | None = None,
        png_size: tuple[int, int] | None = None,
        png_name: str | None = "atlas.png",
        raw_bytes: bytes | None = None,
    ) -> Path:
        folder = self.tmp / name
        folder.mkdir(parents=True, exist_ok=True)
        if atlas_doc is None:
            atlas_doc = _build_atlas_doc(
                count=2,
                cols=2,
                cell=(28, 24),
                pad=2,
                fps=20.0,
                durations=[40, 60],
                pivot=(0.5, 1.0),
            )
            # Shift sheet height to 32 (y=2, h=24) so top-left vs bottom-left V differs.
            atlas_doc["meta"]["size"] = {"w": 64, "h": 32}
        if png_name is not None:
            img_path = folder / png_name
            if raw_bytes is not None:
                img_path.write_bytes(raw_bytes)
            else:
                size = png_size or (atlas_doc["meta"]["size"]["w"], atlas_doc["meta"]["size"]["h"])
                Image.new("RGBA", size, (255, 255, 255, 255)).save(img_path)
        atlas_path = folder / "atlas.json"
        atlas_path.write_text(json.dumps(atlas_doc, indent=2) + "\n", encoding="utf-8")
        return atlas_path

    def test_module_interface_and_validate(self):
        self.assertEqual(flipbook.REQUIRED, "input")
        fields = flipbook.FIELDS.split()
        self.assertIn("input", fields)
        self.assertIn("origin", fields)

        flipbook.validate({"id": "fb", "kind": "flipbook", "seed": 1, "input": "@fx/atlas.json"})
        flipbook.validate(
            {
                "input": "path/to/atlas.json",
                "origin": "bottom-left",
                "blend": "additive-src-alpha",
                "loop": False,
                "name": "clip_a",
            }
        )

        bad_jobs = [
            "not-a-dict",
            {"input": ""},
            {"input": 123},
            {"input": "a.json", "origin": "center"},
            {"input": "a.json", "origin": 0},
            {"input": "a.json", "blend": "xor"},
            {"input": "a.json", "loop": 1},
            {"input": "a.json", "loop": "true"},
            {"input": "a.json", "name": "   "},
            {"input": "a.json", "unknown_flag": True},
        ]
        for bad in bad_jobs:
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                flipbook.validate(bad)

    def test_synthetic_atlases_top_and_bottom_origin(self):
        cases = [
            ("uniform_grid", dict(count=8, cols=4, cell=(32, 24), pad=2, fps=8.0, blend="normal", loop=True), 1000, True),
            ("burst_grid", dict(count=24, cols=6, cell=(16, 16), pad=2, fps=30.0, blend="additive-src-alpha", loop=False), 800, False),
            ("unpadded_partial", dict(count=5, cols=3, cell=(20, 12), pad=0, fps=12.0, blend="additive-src-alpha", loop=True), 417, False),
        ]
        for name, cfg, expected_ms, expected_uniform in cases:
            atlas_doc = _build_atlas_doc(**cfg)
            atlas_path = self._write_fixture(name=name, atlas_doc=atlas_doc)
            sheet_w = atlas_doc["meta"]["size"]["w"]
            sheet_h = atlas_doc["meta"]["size"]["h"]

            seen = []
            out_tl = self.dest / f"{name}_tl"
            out_bl = self.dest / f"{name}_bl"
            out_tl.mkdir()
            out_bl.mkdir()

            path_tl = flipbook.flipbook(
                {"id": f"{name}_tl", "kind": "flipbook", "input": str(atlas_path), "origin": "top-left"},
                out_tl,
                _make_resolver(seen),
                _no_render,
            )
            self.assertEqual(path_tl, out_tl / "flipbook.json")
            self.assertEqual(seen, [atlas_path.resolve(), (atlas_path.parent / "atlas.png").resolve()])

            path_bl = flipbook.flipbook(
                {"id": f"{name}_bl", "kind": "flipbook", "input": str(atlas_path), "origin": "bottom-left"},
                out_bl,
                _make_resolver(),
                _no_render,
            )
            tl = json.loads(path_tl.read_text(encoding="utf-8"))
            bl = json.loads(path_bl.read_text(encoding="utf-8"))

            self.assertLess(path_tl.stat().st_size, atlas_path.stat().st_size)
            self.assertEqual(tl["schema"], flipbook.SCHEMA)
            self.assertEqual(tl["name"], name)
            self.assertEqual(tl["image"], "atlas.png")
            self.assertEqual(tl["atlas_size"], [sheet_w, sheet_h])
            self.assertEqual(tl["blend"], cfg["blend"])
            self.assertEqual(tl["loop"], cfg["loop"])
            self.assertEqual(tl["origin"], "top-left")
            self.assertEqual(bl["origin"], "bottom-left")
            self.assertEqual(tl["timeline"]["count"], cfg["count"])
            self.assertEqual(tl["timeline"]["duration_ms"], expected_ms)
            self.assertAlmostEqual(tl["timeline"]["duration_s"], expected_ms / 1000.0, places=9)
            self.assertEqual(tl["timeline"]["uniform"], expected_uniform)
            self.assertNotIn("pivots", tl)
            self.assertNotIn("frame_sizes", tl)

            for src_f, uv_tl, uv_bl in zip(atlas_doc["frames"], tl["uvs"], bl["uvs"]):
                r = src_f["frame"]
                self.assertTrue(0.0 <= uv_tl[0] < uv_tl[2] <= 1.0)
                self.assertTrue(0.0 <= uv_tl[1] < uv_tl[3] <= 1.0)
                self.assertTrue(0.0 <= uv_bl[0] < uv_bl[2] <= 1.0)
                self.assertTrue(0.0 <= uv_bl[1] < uv_bl[3] <= 1.0)
                self.assertAlmostEqual((uv_tl[2] - uv_tl[0]) * sheet_w, r["w"], places=9)
                self.assertAlmostEqual((uv_tl[3] - uv_tl[1]) * sheet_h, r["h"], places=9)
                self.assertAlmostEqual(uv_tl[0], uv_bl[0], places=12)
                self.assertAlmostEqual(uv_tl[2], uv_bl[2], places=12)
                self.assertAlmostEqual(uv_tl[1] + uv_bl[3], 1.0, places=12)
                self.assertAlmostEqual(uv_tl[3] + uv_bl[1], 1.0, places=12)

    def test_origin_pivot_overrides_and_sampling(self):
        atlas_path = self._write_fixture()
        tl_dir = self.dest / "tl"
        bl_dir = self.dest / "bl"
        tl_dir.mkdir()
        bl_dir.mkdir()

        p_tl = flipbook.flipbook(
            {"input": str(atlas_path), "origin": "top-left"},
            tl_dir,
            _make_resolver(),
            _no_render,
        )
        p_bl = flipbook.flipbook(
            {
                "input": str(atlas_path),
                "origin": "bottom-left",
                "blend": "additive-src-alpha",
                "loop": False,
                "name": "feet_clip",
            },
            bl_dir,
            _make_resolver(),
            _no_render,
        )
        tl = json.loads(p_tl.read_text(encoding="utf-8"))
        bl = json.loads(p_bl.read_text(encoding="utf-8"))

        self.assertEqual(tl["pivot"], [0.5, 1.0])
        self.assertEqual(bl["pivot"], [0.5, 0.0])
        self.assertEqual(bl["blend"], "additive-src-alpha")
        self.assertFalse(bl["loop"])
        self.assertEqual(bl["name"], "feet_clip")

        # Frame 0: x=2, y=2, w=28, h=24 on 64x32 (asymmetric vertically to verify Y-flip)
        self.assertEqual(tl["uvs"][0], [2 / 64, 2 / 32, 30 / 64, 26 / 32])
        self.assertEqual(bl["uvs"][0], [2 / 64, 6 / 32, 30 / 64, 30 / 32])

        self.assertEqual(tl["timeline"]["starts_ms"], [0, 40])
        self.assertEqual(tl["timeline"]["ends_ms"], [40, 100])
        self.assertFalse(tl["timeline"]["uniform"])

        # Looping sample wraps cleanly
        self.assertEqual(flipbook.sample(tl, 0)[0], 0)
        self.assertEqual(flipbook.sample(tl, 39.9)[0], 0)
        self.assertEqual(flipbook.sample(tl, 40)[0], 1)
        self.assertEqual(flipbook.sample(tl, 100)[0], 0)
        self.assertEqual(flipbook.sample(tl, 145)[0], 1)
        self.assertEqual(flipbook.sample(tl, -1)[0], 1)

        # One-shot sample clamps at both ends
        self.assertEqual(flipbook.sample(bl, -50)[0], 0)
        self.assertEqual(flipbook.sample(bl, 0)[0], 0)
        self.assertEqual(flipbook.sample(bl, 40)[0], 1)
        self.assertEqual(flipbook.sample(bl, 500)[0], 1)

        with self.assertRaises(ValueError):
            flipbook.sample(tl, float("nan"))
        with self.assertRaises(ValueError):
            flipbook.sample(tl, True)

    def test_sibling_png_containment_and_validation(self):
        # 1. Dimension mismatch between meta.size and actual PNG
        atlas_path = self._write_fixture(png_size=(64, 64))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            flipbook.flipbook({"input": str(atlas_path)}, self.dest, _make_resolver(), _no_render)

        # 2. Corrupt / non-PNG file named atlas.png
        atlas_path = self._write_fixture(raw_bytes=b"not a real png")
        with self.assertRaisesRegex(ValueError, "invalid sibling atlas PNG"):
            flipbook.flipbook({"input": str(atlas_path)}, self.dest, _make_resolver(), _no_render)

        # 3. Missing sibling PNG
        (self.tmp / "fx/atlas.png").unlink()
        with self.assertRaises(FileNotFoundError):
            flipbook.flipbook({"input": str(atlas_path)}, self.dest, _make_resolver(), _no_render)

        # 4. Path traversal / non-sibling meta.image names
        base_doc = json.loads(atlas_path.read_text(encoding="utf-8"))
        for bad_img in [
            "../other/atlas.png",
            "/etc/passwd",
            "@fx/atlas.png",
            "~/atlas.png",
            "sub/atlas.png",
            "a\\atlas.png",
            "atlas.jpg",
            "",
        ]:
            doc = copy.deepcopy(base_doc)
            doc["meta"]["image"] = bad_img
            p = self._write_fixture(atlas_doc=doc, png_size=(64, 32))
            with self.assertRaises(ValueError, msg=f"expected ValueError for image={bad_img!r}"):
                flipbook.flipbook({"input": str(p)}, self.dest, _make_resolver(), _no_render)

        # 5. Symlink escaping atlas directory to another file inside project
        other_png = self.tmp / "other.png"
        Image.new("RGBA", (64, 32), (0, 255, 0, 255)).save(other_png)
        (self.tmp / "fx/atlas.png").unlink()
        os.symlink(other_png, self.tmp / "fx/atlas.png")
        p = self._write_fixture(atlas_doc=base_doc, png_name=None)
        with self.assertRaisesRegex(ValueError, "escapes atlas directory"):
            flipbook.flipbook({"input": str(p)}, self.dest, _make_resolver(), _no_render)

        # 6. Symlink escaping project root must be caught by resolve (scoped inside tmp)
        fake_root = self.tmp / "proj"
        fake_fx = fake_root / "fx"
        fake_fx.mkdir(parents=True)
        outside_png = self.tmp / "outside_root.png"
        Image.new("RGBA", (64, 32), (0, 0, 255, 255)).save(outside_png)
        (fake_fx / "atlas.json").write_text(json.dumps(base_doc, indent=2) + "\n", encoding="utf-8")
        os.symlink(outside_png, fake_fx / "atlas.png")

        def scoped_resolve(value):
            rp = (fake_root / Path(str(value)).expanduser()).resolve()
            if not rp.is_relative_to(fake_root):
                raise ValueError(f"File must be under {fake_root}: {value}")
            if not rp.exists():
                raise FileNotFoundError(rp)
            return rp

        with self.assertRaisesRegex(ValueError, "must be under"):
            flipbook.flipbook({"input": "fx/atlas.json"}, self.dest, scoped_resolve, _no_render)

    def test_non_uniform_pivots_and_frame_sizes(self):
        doc = _build_atlas_doc(count=2, cols=2, cell=(40, 40), pad=2, fps=10.0)
        doc["frames"][1]["frame"]["w"] = 20
        doc["frames"][1]["pivot"] = {"x": 0.25, "y": 0.75}
        out = flipbook.convert(doc, origin="bottom-left", name="mixed")
        self.assertEqual(out["frame_size"], [40, 40])
        self.assertEqual(out["frame_sizes"], [[40, 40], [20, 40]])
        self.assertEqual(out["pivot"], [0.5, 0.5])
        self.assertEqual(out["pivots"], [[0.5, 0.5], [0.25, 0.25]])

    def test_invalid_rects_durations_pivots_and_meta(self):
        base = _build_atlas_doc(count=8, cols=4, cell=(32, 32), pad=2, fps=8.0)

        doc = copy.deepcopy(base)
        doc["frames"][0]["frame"]["x"] = doc["meta"]["size"]["w"] - 10
        with self.assertRaisesRegex(ValueError, "exceeds atlas"):
            flipbook.convert(doc)

        for field, val in [("w", 0), ("y", -1), ("x", True), ("h", 12.5)]:
            doc = copy.deepcopy(base)
            doc["frames"][0]["frame"][field] = val
            with self.assertRaises(ValueError):
                flipbook.convert(doc)

        for bad_dur in [0, -5, 16.5, True, None, "33"]:
            doc = copy.deepcopy(base)
            doc["frames"][0]["duration"] = bad_dur
            with self.assertRaises(ValueError):
                flipbook.convert(doc)

        for bad_piv in [{"x": -0.1, "y": 0.5}, {"x": 0.5, "y": 1.1}, {"x": True, "y": 0.5}, None]:
            doc = copy.deepcopy(base)
            doc["frames"][0]["pivot"] = bad_piv
            with self.assertRaises(ValueError):
                flipbook.convert(doc)

        doc = copy.deepcopy(base)
        doc["frames"][0]["rotated"] = True
        with self.assertRaisesRegex(ValueError, "rotated"):
            flipbook.convert(doc)

        doc = copy.deepcopy(base)
        doc["frames"][0]["trimmed"] = True
        with self.assertRaisesRegex(ValueError, "trimmed"):
            flipbook.convert(doc)

        doc = copy.deepcopy(base)
        doc["meta"]["durationUnit"] = "s"
        with self.assertRaisesRegex(ValueError, "durationUnit"):
            flipbook.convert(doc)

        doc = copy.deepcopy(base)
        doc["meta"]["columns"] = 2
        doc["meta"]["rows"] = 2
        with self.assertRaisesRegex(ValueError, "smaller than frame count"):
            flipbook.convert(doc)

        doc = copy.deepcopy(base)
        doc["frames"] = []
        with self.assertRaisesRegex(ValueError, "non-empty frames"):
            flipbook.convert(doc)

        bad_json = self.tmp / "nan_atlas.json"
        bad_json.write_text('{"frames": [{"pivot": {"x": NaN, "y": 0.5}}], "meta": {}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            flipbook.flipbook({"input": str(bad_json)}, self.dest, _make_resolver(), _no_render)

    def test_workflow_recipe_shape(self):
        wf_path = ROOT / "workflows/artpipe/flipbook.json"
        doc = json.loads(wf_path.read_text(encoding="utf-8"))
        self.assertIsInstance(doc, dict)
        self.assertLessEqual(set(doc), {"steps", "name", "description", "seed", "version"})
        self.assertIs(type(doc["seed"]), int)
        steps = doc["steps"]
        self.assertGreaterEqual(len(steps), 2)
        self.assertEqual(steps[0]["kind"], "particles")

        part_step = {**steps[0], "seed": doc["seed"]}
        contract.step(part_step, {}, _make_resolver())

        used = {steps[0]["id"]}
        origins = set()
        for step in steps[1:]:
            self.assertEqual(step["kind"], "flipbook")
            flipbook.validate(step)
            inp = step["input"]
            self.assertTrue(inp.startswith("@"))
            ref_id, sep, tail = inp[1:].partition("/")
            self.assertIn(ref_id, used)
            self.assertEqual(sep, "/")
            self.assertEqual(tail, "atlas.json")
            origins.add(step.get("origin", "top-left"))
            used.add(step["id"])
        self.assertEqual(origins, {"top-left", "bottom-left"})

        # Execute chained flipbook steps against a tiny synthetic atlas matching step 0
        src_id = steps[0]["id"]
        synth_doc = _build_atlas_doc(
            count=steps[0]["count"],
            cols=steps[0]["columns"],
            cell=(16, 16),
            pad=2,
            fps=float(steps[0]["fps"]),
            blend="additive-src-alpha",
            loop=steps[0].get("loop", True),
        )
        synth_atlas = self._write_fixture(name=src_id, atlas_doc=synth_doc)

        def step_resolve(value):
            val = str(value)
            if val == f"@{src_id}/atlas.json":
                return synth_atlas.resolve()
            return _make_resolver()(val)

        for step in steps[1:]:
            out_dir = self.dest / step["id"]
            out_dir.mkdir()
            res = flipbook.flipbook(step, out_dir, step_resolve, _no_render)
            data = json.loads(res.read_text(encoding="utf-8"))
            self.assertEqual(data["name"], src_id)
            self.assertEqual(data["origin"], step.get("origin", "top-left"))
            self.assertEqual(data["timeline"]["count"], steps[0]["count"])
            self.assertEqual(data["blend"], "additive-src-alpha")


if __name__ == "__main__":
    unittest.main()
