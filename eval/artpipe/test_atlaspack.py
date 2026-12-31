"""Offline unit tests for MaxRects atlaspack, flipbook paged/trimmed support and grid compatibility."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import atlaspack
import contract
import flipbook
import main
import runs
import sprites
import steer
import vid2sheet


def _no_render(*_args, **_kwargs):
    raise AssertionError("atlaspack/flipbook must not invoke GPU render")


def _make_resolver(base: Path):
    base = base.resolve()

    def resolve(value):
        p = Path(str(value))
        if not p.is_absolute():
            p = base / p
        p = p.resolve()
        if not p.is_relative_to(base):
            raise ValueError(f"File must be under {base}: {value}")
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    return resolve


def _make_patterned_sprite(
    canvas_size: tuple[int, int],
    box: tuple[int, int, int, int],
    seed: int = 0,
    alpha_val: int = 255,
) -> Image.Image:
    """Create an RGBA sprite with unique non-symmetric pixel colors inside `box`."""
    w, h = canvas_size
    x0, y0, x1, y1 = box
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    bw, bh = x1 - x0, y1 - y0
    yy, xx = np.mgrid[0:bh, 0:bw]
    arr[y0:y1, x0:x1, 0] = ((xx * 13 + seed * 37 + 17) % 251 + 4).astype(np.uint8)
    arr[y0:y1, x0:x1, 1] = ((yy * 19 + seed * 53 + 29) % 251 + 4).astype(np.uint8)
    arr[y0:y1, x0:x1, 2] = (((xx + 2 * yy) * 7 + seed * 71 + 11) % 251 + 4).astype(np.uint8)
    arr[y0:y1, x0:x1, 3] = alpha_val
    return Image.fromarray(arr, mode="RGBA")


def _reconstruct_frame(atlas_dir: Path, doc: dict, entry: dict) -> Image.Image:
    """Reconstruct the untrimmed source image from atlas JSON and page PNG."""
    page_info = doc["meta"]["pages"][entry["page"]]
    with Image.open(atlas_dir / page_info["image"]) as page_img:
        r = entry["frame"]
        crop = page_img.crop((r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"])).copy()
    if entry["rotated"]:
        crop = crop.transpose(Image.Transpose.ROTATE_90)
    src_w = entry["sourceSize"]["w"]
    src_h = entry["sourceSize"]["h"]
    out = Image.new("RGBA", (src_w, src_h), (0, 0, 0, 0))
    out.paste(crop, (entry["sourceOffset"]["x"], entry["sourceOffset"]["y"]))
    return out


def _assert_no_overlap(tc: unittest.TestCase, doc: dict) -> None:
    """Verify every frame and its extruded box lie within its page and never overlap."""
    meta = doc["meta"]
    extrude = meta["extrude"]
    padding = meta["padding"]
    pages = meta["pages"]
    by_page: dict[int, list[tuple[int, int, int, int, int]]] = {p["page"]: [] for p in pages}

    for idx, entry in enumerate(doc["frames"]):
        p_idx = entry["page"]
        tc.assertIn(p_idx, by_page)
        pw = pages[p_idx]["size"]["w"]
        ph = pages[p_idx]["size"]["h"]
        r = entry["frame"]
        ex0 = r["x"] - extrude
        ey0 = r["y"] - extrude
        ex1 = r["x"] + r["w"] + extrude
        ey1 = r["y"] + r["h"] + extrude
        tc.assertGreaterEqual(ex0, padding, f"frame {idx} left margin violates padding")
        tc.assertGreaterEqual(ey0, padding, f"frame {idx} top margin violates padding")
        tc.assertLessEqual(ex1 + padding, pw, f"frame {idx} right margin exceeds page width")
        tc.assertLessEqual(ey1 + padding, ph, f"frame {idx} bottom margin exceeds page height")
        by_page[p_idx].append((ex0, ey0, ex1, ey1, idx))

    for p_idx, boxes in by_page.items():
        for i in range(len(boxes)):
            ax0, ay0, ax1, ay1, ai = boxes[i]
            for j in range(i + 1, len(boxes)):
                bx0, by0, bx1, by1, bi = boxes[j]
                separated = (
                    ax1 + padding <= bx0
                    or bx1 + padding <= ax0
                    or ay1 + padding <= by0
                    or by1 + padding <= ay0
                )
                tc.assertTrue(
                    separated,
                    f"page {p_idx}: frames {ai} {boxes[i][:4]} and {bi} {boxes[j][:4]} "
                    f"violate extrude/padding separation {padding}",
                )


class AtlasPackCoreTests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.resolve = _make_resolver(self.root)

    def _dir(self, name: str) -> Path:
        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _save_sprites(self, folder_name: str, specs: list[tuple[tuple[int, int], tuple[int, int, int, int]]]):
        folder = self._dir(folder_name)
        paths = []
        originals = []
        for idx, (canvas, box) in enumerate(specs):
            img = _make_patterned_sprite(canvas, box, seed=idx + 1)
            path = folder / f"{idx:04d}.png"
            img.save(path, format="PNG")
            paths.append(path)
            originals.append(img)
        return folder, paths, originals

    def test_oriented_frame_fits_cell_without_clipping(self):
        from PIL import ImageOps

        frame = self.root / "tête 1.png"
        source = Image.new("RGB", (5, 2), "red")
        source.putpixel((0, 0), (0, 255, 0))
        exif = Image.Exif()
        exif[274] = 6
        source.save(frame, exif=exif)
        sprites._pack({"preview": False, "padding": 0}, self.root, [frame])
        with Image.open(frame) as original, Image.open(self.root / "atlas.png") as sheet:
            expected = ImageOps.exif_transpose(original).convert("RGBA")
            self.assertEqual(sheet.size, expected.size)
            self.assertEqual(sheet.tobytes(), expected.tobytes())

    def test_gray16_frame_retains_midtones_in_both_packers(self):
        frame = self.root / "odd.png"
        Image.fromarray(np.array([[0, 32768, 65535]], dtype=np.uint16)).save(frame)
        sprites._pack({"preview": False, "padding": 0}, self.root, [frame])
        packed = self._dir("packed")
        path = atlaspack.atlaspack({"frames": [frame.name], "preview": False}, packed, self.resolve, _no_render)
        doc = json.loads(path.read_text())
        with Image.open(self.root / "atlas.png") as sheet:
            for img in (sheet, _reconstruct_frame(packed, doc, doc["frames"][0])):
                with self.subTest(image=img):
                    self.assertEqual(img.convert("L").tobytes(), bytes([0, 128, 255]))

    def test_deterministic_packing_and_no_overlap(self):
        specs = [
            ((64, 64), (10, 8, 42, 54)),
            ((64, 64), (4, 12, 58, 30)),
            ((48, 80), (6, 10, 38, 66)),
            ((96, 48), (12, 6, 80, 42)),
            ((64, 64), (20, 20, 44, 44)),
            ((50, 50), (5, 5, 37, 41)),
            ((72, 36), (8, 4, 64, 30)),
            ((40, 90), (2, 14, 34, 78)),
        ]
        src_dir, _, _ = self._save_sprites("det_src", specs)

        out1 = self._dir("det_out1")
        out2 = self._dir("det_out2")
        job = {
            "kind": "atlaspack",
            "input": str(src_dir),
            "trim": True,
            "extrude": 2,
            "padding": 3,
            "max_size": [256, 256],
            "allow_rotation": True,
            "preview": False,
        }
        p1 = atlaspack.atlaspack(job, out1, self.resolve, _no_render)
        p2 = atlaspack.atlaspack(job, out2, self.resolve, _no_render)

        self.assertEqual(p1.name, "atlas.json")
        self.assertEqual(p1.read_bytes(), p2.read_bytes())
        doc = json.loads(p1.read_text(encoding="utf-8"))
        _assert_no_overlap(self, doc)
        for page in doc["meta"]["pages"]:
            b1 = (out1 / page["image"]).read_bytes()
            b2 = (out2 / page["image"]).read_bytes()
            self.assertEqual(b1, b2, f"page {page['image']} was not byte-identical across runs")

    def test_trim_extrude_padding_and_pivot_offset_round_trip(self):
        specs = [
            ((64, 64), (12, 18, 44, 58)),  # asymmetric margins
            ((80, 48), (6, 4, 70, 26)),    # wide strip
            ((48, 80), (14, 10, 30, 74)),  # tall strip
            ((32, 32), (0, 0, 32, 32)),    # already tight (trimmed=False)
        ]
        src_dir, paths, originals = self._save_sprites("rt_src", specs)
        # Add a 5th completely transparent frame to verify empty-frame handling.
        empty = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
        empty_path = src_dir / "0004.png"
        empty.save(empty_path, format="PNG")
        originals.append(empty)

        for allow_rot in (False, True):
            with self.subTest(allow_rotation=allow_rot):
                out = self._dir(f"rt_out_rot_{allow_rot}")
                pivot = [0.25, 0.875]
                atlas_path = atlaspack.atlaspack(
                    {
                        "kind": "atlaspack",
                        "input": str(src_dir),
                        "trim": True,
                        "extrude": 2,
                        "padding": 3,
                        "pivot": pivot,
                        "allow_rotation": allow_rot,
                        "fps": 12,
                        "preview": False,
                    },
                    out,
                    self.resolve,
                    _no_render,
                )
                doc = json.loads(atlas_path.read_text(encoding="utf-8"))
                _assert_no_overlap(self, doc)
                self.assertEqual(len(doc["frames"]), 5)
                self.assertFalse(doc["frames"][3]["trimmed"])
                self.assertTrue(doc["frames"][0]["trimmed"])
                self.assertTrue(doc["frames"][4]["trimmed"])

                for idx, (orig, entry) in enumerate(zip(originals, doc["frames"])):
                    self.assertEqual(entry["filename"], f"{idx:04d}.png")
                    self.assertEqual(entry["sourceSize"], {"w": orig.width, "h": orig.height})
                    self.assertEqual(entry["pivot"], {"x": pivot[0], "y": pivot[1]})
                    # Verify spriteSourceSize matches sourceOffset and unrotated trimmed dims.
                    tw = entry["frame"]["h"] if entry["rotated"] else entry["frame"]["w"]
                    th = entry["frame"]["w"] if entry["rotated"] else entry["frame"]["h"]
                    self.assertEqual(
                        entry["spriteSourceSize"],
                        {"x": entry["sourceOffset"]["x"], "y": entry["sourceOffset"]["y"], "w": tw, "h": th},
                    )
                    # Verify pivot round-trip: sourceOffset + trimmed-local pivot == source pivot.
                    src_pivot_x = entry["pivot"]["x"] * entry["sourceSize"]["w"]
                    src_pivot_y = entry["pivot"]["y"] * entry["sourceSize"]["h"]
                    local_px = src_pivot_x - entry["sourceOffset"]["x"]
                    local_py = src_pivot_y - entry["sourceOffset"]["y"]
                    self.assertAlmostEqual(entry["sourceOffset"]["x"] + local_px, orig.width * pivot[0], places=9)
                    self.assertAlmostEqual(entry["sourceOffset"]["y"] + local_py, orig.height * pivot[1], places=9)

                    # Pixel-exact round-trip reconstruction back onto full untrimmed canvas.
                    rebuilt = _reconstruct_frame(out, doc, entry)
                    self.assertEqual(rebuilt.size, orig.size)
                    np.testing.assert_array_equal(np.asarray(rebuilt), np.asarray(orig))

                # Verify extrusion edge pixels and transparent padding gutter on page 0.
                page_arr = np.asarray(Image.open(out / doc["meta"]["pages"][0]["image"]))
                e = doc["meta"]["extrude"]
                for entry in doc["frames"]:
                    r = entry["frame"]
                    x, y, w, h = r["x"], r["y"], r["w"], r["h"]
                    content = page_arr[y : y + h, x : x + w]
                    # Left and right extruded strips match border columns.
                    for d in range(1, e + 1):
                        np.testing.assert_array_equal(page_arr[y : y + h, x - d], content[:, 0])
                        np.testing.assert_array_equal(page_arr[y : y + h, x + w - 1 + d], content[:, -1])
                        np.testing.assert_array_equal(page_arr[y - d, x : x + w], content[0, :])
                        np.testing.assert_array_equal(page_arr[y + h - 1 + d, x : x + w], content[-1, :])
                    # Corners match content corners.
                    np.testing.assert_array_equal(page_arr[y - e, x - e], content[0, 0])
                    np.testing.assert_array_equal(page_arr[y - e, x + w - 1 + e], content[0, -1])
                    np.testing.assert_array_equal(page_arr[y + h - 1 + e, x - e], content[-1, 0])
                    np.testing.assert_array_equal(page_arr[y + h - 1 + e, x + w - 1 + e], content[-1, -1])
                    # Pixel immediately outside extruded box (in padding gutter) is transparent.
                    self.assertEqual(int(page_arr[y - e - 1, x, 3]), 0)
                    self.assertEqual(int(page_arr[y, x - e - 1, 3]), 0)

    def test_rotation_allows_fitting_non_square_frame(self):
        # Frame is 100x30 opaque inside 100x30; max_size is 64x128.
        src_dir, _, originals = self._save_sprites("rot_src", [((100, 30), (0, 0, 100, 30))])
        with self.assertRaisesRegex(ValueError, "exceeds max_size"):
            atlaspack.atlaspack(
                {
                    "kind": "atlaspack",
                    "input": str(src_dir),
                    "extrude": 0,
                    "padding": 0,
                    "max_size": [64, 128],
                    "allow_rotation": False,
                    "preview": False,
                },
                self._dir("rot_fail"),
                self.resolve,
                _no_render,
            )
        out = self._dir("rot_ok")
        atlas_path = atlaspack.atlaspack(
            {
                "kind": "atlaspack",
                "input": str(src_dir),
                "extrude": 0,
                "padding": 0,
                "max_size": [64, 128],
                "allow_rotation": True,
                "preview": False,
            },
            out,
            self.resolve,
            _no_render,
        )
        doc = json.loads(atlas_path.read_text(encoding="utf-8"))
        entry = doc["frames"][0]
        self.assertTrue(entry["rotated"])
        self.assertEqual((entry["frame"]["w"], entry["frame"]["h"]), (30, 100))
        self.assertEqual((entry["spriteSourceSize"]["w"], entry["spriteSourceSize"]["h"]), (100, 30))
        rebuilt = _reconstruct_frame(out, doc, entry)
        np.testing.assert_array_equal(np.asarray(rebuilt), np.asarray(originals[0]))

    def test_oversized_single_frame_rejected_with_clear_error(self):
        # 60x60 opaque sprite with extrude=2, padding=2 needs 68x68 > 64x64.
        src_dir, _, _ = self._save_sprites("big_src", [((80, 80), (10, 10, 70, 70))])
        with self.assertRaisesRegex(ValueError, r"0000\.png.*60x60.*68x68.*64x64"):
            atlaspack.atlaspack(
                {
                    "kind": "atlaspack",
                    "input": str(src_dir),
                    "trim": True,
                    "extrude": 2,
                    "padding": 2,
                    "max_size": [64, 64],
                    "preview": False,
                },
                self._dir("big_out"),
                self.resolve,
                _no_render,
            )

        # Untrimmed 80x80 fails against 64x64 even with extrude=0, padding=0.
        with self.assertRaisesRegex(ValueError, r"0000\.png.*80x80.*64x64"):
            atlaspack.atlaspack(
                {
                    "kind": "atlaspack",
                    "input": str(src_dir),
                    "trim": False,
                    "extrude": 0,
                    "padding": 0,
                    "max_size": [64, 64],
                    "preview": False,
                },
                self._dir("big_untrimmed"),
                self.resolve,
                _no_render,
            )

    def test_multipage_splitting_and_power_of_two(self):
        # 10 sprites each 50x50 opaque inside 64x64 -> with extrude=1, padding=2 each slot is 54x54.
        # In max_size=[128, 128], at most 4 fit per page (2*54+2=110 <= 128), so 10 sprites -> 3 pages.
        specs = [((64, 64), (7, 7, 57, 57)) for _ in range(10)]
        src_dir, _, originals = self._save_sprites("mp_src", specs)

        out_free = self._dir("mp_free")
        p_free = atlaspack.atlaspack(
            {
                "kind": "atlaspack",
                "input": str(src_dir),
                "trim": True,
                "extrude": 1,
                "padding": 2,
                "max_size": [128, 128],
                "power_of_two": False,
                "preview": False,
            },
            out_free,
            self.resolve,
            _no_render,
        )
        doc_free = json.loads(p_free.read_text(encoding="utf-8"))
        _assert_no_overlap(self, doc_free)
        self.assertGreaterEqual(len(doc_free["meta"]["pages"]), 3)
        for page in doc_free["meta"]["pages"]:
            self.assertRegex(page["image"], r"^atlas-\d{2}\.png$")
            img_path = out_free / page["image"]
            self.assertTrue(img_path.is_file())
            with Image.open(img_path) as im:
                self.assertEqual(im.size, (page["size"]["w"], page["size"]["h"]))
                self.assertLessEqual(im.width, 128)
                self.assertLessEqual(im.height, 128)
        # Round-trip every single frame across all pages.
        for orig, entry in zip(originals, doc_free["frames"]):
            rebuilt = _reconstruct_frame(out_free, doc_free, entry)
            np.testing.assert_array_equal(np.asarray(rebuilt), np.asarray(orig))

        # Power-of-two mode: every page dimension must be a power of two <= max_size.
        out_pot = self._dir("mp_pot")
        p_pot = atlaspack.atlaspack(
            {
                "kind": "atlaspack",
                "input": str(src_dir),
                "trim": True,
                "extrude": 1,
                "padding": 2,
                "max_size": [128, 128],
                "power_of_two": True,
                "preview": False,
            },
            out_pot,
            self.resolve,
            _no_render,
        )
        doc_pot = json.loads(p_pot.read_text(encoding="utf-8"))
        _assert_no_overlap(self, doc_pot)
        self.assertGreaterEqual(len(doc_pot["meta"]["pages"]), 3)
        for page in doc_pot["meta"]["pages"]:
            pw, ph = page["size"]["w"], page["size"]["h"]
            self.assertTrue(pw >= 1 and (pw & (pw - 1)) == 0, f"width {pw} not power of two")
            self.assertTrue(ph >= 1 and (ph & (ph - 1)) == 0, f"height {ph} not power of two")
            self.assertLessEqual(pw, 128)
            self.assertLessEqual(ph, 128)
            with Image.open(out_pot / page["image"]) as im:
                self.assertEqual(im.size, (pw, ph))

    def test_flipbook_supports_paged_trimmed_rotated_atlas(self):
        specs = [
            ((64, 64), (10, 8, 58, 34)),   # 48x26
            ((64, 64), (4, 16, 56, 40)),   # 52x24
            ((64, 64), (12, 6, 36, 58)),   # 24x52
            ((64, 64), (8, 10, 56, 56)),   # 48x46
            ((64, 64), (6, 6, 58, 56)),    # 52x50
            ((64, 64), (4, 4, 60, 60)),    # 56x56
            ((64, 64), (6, 8, 58, 58)),    # 52x50
            ((112, 32), (2, 2, 110, 30)),  # 108x28 -> encourages rotation/second page
        ]
        src_dir, _, _ = self._save_sprites("fb_src", specs)
        pack_dir = self._dir("fb_pack")
        atlas_path = atlaspack.atlaspack(
            {
                "kind": "atlaspack",
                "input": str(src_dir),
                "trim": True,
                "extrude": 1,
                "padding": 2,
                "max_size": [128, 128],
                "power_of_two": True,
                "allow_rotation": True,
                "pivot": [0.5, 1.0],
                "fps": 10,
                "preview": False,
            },
            pack_dir,
            self.resolve,
            _no_render,
        )
        doc = json.loads(atlas_path.read_text(encoding="utf-8"))
        self.assertGreater(len(doc["meta"]["pages"]), 1)

        fb_tl_dir = self._dir("fb_tl")
        fb_bl_dir = self._dir("fb_bl")
        p_tl = flipbook.flipbook(
            {"id": "tl", "kind": "flipbook", "input": str(atlas_path), "origin": "top-left"},
            fb_tl_dir,
            self.resolve,
            _no_render,
        )
        p_bl = flipbook.flipbook(
            {"id": "bl", "kind": "flipbook", "input": str(atlas_path), "origin": "bottom-left"},
            fb_bl_dir,
            self.resolve,
            _no_render,
        )
        tl = json.loads(p_tl.read_text(encoding="utf-8"))
        bl = json.loads(p_bl.read_text(encoding="utf-8"))

        self.assertEqual(len(tl["pages"]), len(doc["meta"]["pages"]))
        self.assertEqual(tl["page_indices"], [f["page"] for f in doc["frames"]])
        self.assertEqual(tl["extrude"], 1)
        self.assertEqual(tl["pivot"], [0.5, 1.0])
        self.assertEqual(bl["pivot"], [0.5, 0.0])
        self.assertEqual(len(tl["source_offsets"]), len(specs))
        self.assertEqual(len(tl["source_sizes"]), len(specs))

        for idx, entry in enumerate(doc["frames"]):
            page = doc["meta"]["pages"][entry["page"]]
            pw, ph = page["size"]["w"], page["size"]["h"]
            r = entry["frame"]
            self.assertAlmostEqual(tl["uvs"][idx][0], r["x"] / pw, places=12)
            self.assertAlmostEqual(tl["uvs"][idx][1], r["y"] / ph, places=12)
            self.assertAlmostEqual(tl["uvs"][idx][2], (r["x"] + r["w"]) / pw, places=12)
            self.assertAlmostEqual(tl["uvs"][idx][3], (r["y"] + r["h"]) / ph, places=12)
            self.assertAlmostEqual(tl["uvs"][idx][1] + bl["uvs"][idx][3], 1.0, places=12)
            self.assertAlmostEqual(tl["uvs"][idx][3] + bl["uvs"][idx][1], 1.0, places=12)
            # Check bottom-left source_offset Y inversion.
            ox, oy = entry["sourceOffset"]["x"], entry["sourceOffset"]["y"]
            sh = entry["sourceSize"]["h"]
            th = entry["spriteSourceSize"]["h"]
            self.assertEqual(tl["source_offsets"][idx], [ox, oy])
            self.assertEqual(bl["source_offsets"][idx], [ox, sh - (oy + th)])

        # Playback sampling works identically on paged flipbook.
        self.assertEqual(flipbook.sample(tl, 0)[0], 0)
        self.assertEqual(flipbook.sample(tl, 250)[0], 2)

        # Exercise malformed metadata without writing or decoding new pages.
        pages = doc["meta"]["pages"]
        with self.assertRaisesRegex(ValueError, "duplicate page image"):
            flipbook.convert({**doc, "meta": {**doc["meta"], "pages": [pages[0], {**pages[0], "page": 1}]}})
        for bad, message in (({"page": len(pages)}, "out of range"),
                             ({"sourceOffset": {"x": 1000, "y": 0}}, "sourceOffset"),
                             ({"spriteSourceSize": None}, "spriteSourceSize")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                flipbook.convert({**doc, "frames": [{**doc["frames"][0], **bad}, *doc["frames"][1:]]})

        # Corrupting page 1 PNG must be caught by flipbook validation.
        bad_dir = self._dir("fb_bad_page")
        (pack_dir / doc["meta"]["pages"][1]["image"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "invalid sibling atlas PNG"):
            flipbook.flipbook(
                {"id": "bad", "kind": "flipbook", "input": str(atlas_path)},
                bad_dir,
                self.resolve,
                _no_render,
            )

    def test_trim_alpha_frames_list_and_preview(self):
        folder = self._dir("ta_src")
        # Sprite with faint alpha=4 halo around a 16x16 opaque core.
        arr = np.zeros((48, 48, 4), dtype=np.uint8)
        arr[8:40, 8:40] = (100, 100, 100, 4)
        arr[16:32, 16:32] = (200, 50, 30, 255)
        p0 = folder / "a.png"
        p1 = folder / "b.png"
        Image.fromarray(arr, mode="RGBA").save(p0)
        _make_patterned_sprite((48, 48), (12, 12, 36, 36), seed=9).save(p1)

        out_strict = self._dir("ta_strict")
        j0 = atlaspack.atlaspack(
            {"kind": "atlaspack", "frames": [str(p0), str(p1)], "trim_alpha": 0, "preview": True},
            out_strict,
            self.resolve,
            _no_render,
        )
        doc0 = json.loads(j0.read_text(encoding="utf-8"))
        self.assertEqual((doc0["frames"][0]["frame"]["w"], doc0["frames"][0]["frame"]["h"]), (32, 32))
        self.assertTrue((out_strict / "preview.webp").is_file())

        out_thresh = self._dir("ta_thresh")
        j1 = atlaspack.atlaspack(
            {"kind": "atlaspack", "frames": [str(p0), str(p1)], "trim_alpha": 4, "preview": False},
            out_thresh,
            self.resolve,
            _no_render,
        )
        doc1 = json.loads(j1.read_text(encoding="utf-8"))
        self.assertEqual((doc1["frames"][0]["frame"]["w"], doc1["frames"][0]["frame"]["h"]), (16, 16))
        self.assertEqual(doc1["frames"][0]["sourceOffset"], {"x": 16, "y": 16})
        self.assertFalse((out_thresh / "preview.webp").exists())

    def test_existing_grid_export_is_byte_identical(self):
        """Existing grid atlas and flipbook output must stay byte-identical when new options are unused."""
        specs = [
            ((32, 24), (4, 2, 28, 22)),
            ((24, 24), (2, 2, 22, 22)),
            ((32, 20), (0, 0, 32, 20)),
            ((28, 24), (6, 4, 24, 20)),
        ]
        src_dir, paths, originals = self._save_sprites("grid_src", specs)
        out = self._dir("grid_out")
        atlas_png = sprites.sprites(
            {
                "kind": "atlas",
                "input": str(src_dir),
                "fps": 12,
                "padding": 2,
                "columns": 2,
                "pivot": [0.5, 1.0],
                "preview": False,
            },
            out,
            self.resolve,
            _no_render,
        )
        self.assertEqual(atlas_png, out / "atlas.png")
        doc = json.loads((out / "atlas.json").read_text(encoding="utf-8"))
        # Build exact expected grid reference independently.
        w, h, pad, cols, rows = 32, 24, 2, 2, 2
        cw, ch = w + 2 * pad, h + 2 * pad
        ref_sheet = Image.new("RGBA", (cols * cw, rows * ch))
        ref_frames = []
        durs = [round((i + 1) * 1000 / 12) - round(i * 1000 / 12) for i in range(4)]
        for i, (orig, path) in enumerate(zip(originals, paths)):
            dx, dy = round((w - orig.width) * 0.5), round((h - orig.height) * 1.0)
            cell = Image.new("RGBA", (w, h))
            cell.paste(orig, (dx, dy))
            x, y = (i % cols) * cw, (i // cols) * ch
            tile = np.pad(np.asarray(cell), ((pad, pad), (pad, pad), (0, 0)), mode="edge")
            ref_sheet.paste(Image.fromarray(tile), (x, y))
            ref_frames.append(
                {
                    "filename": path.name,
                    "frame": {"x": x + pad, "y": y + pad, "w": w, "h": h},
                    "duration": durs[i],
                    "pivot": {"x": 0.5, "y": 1.0},
                    "sourceSize": {"w": w, "h": h},
                    "sourceOffset": {"x": 0, "y": 0},
                    "rotated": False,
                    "trimmed": False,
                }
            )
        ref_meta = {
            "image": "atlas.png",
            "format": "RGBA8888",
            "size": {"w": cols * cw, "h": rows * ch},
            "origin": "top-left",
            "alpha": "straight",
            "blend": "normal",
            "padding": pad,
            "fps": 12.0,
            "loop": True,
            "columns": cols,
            "rows": rows,
            "durationUnit": "ms",
        }
        ref_dir = self._dir("grid_ref")
        ref_sheet.save(ref_dir / "atlas.png")
        (ref_dir / "atlas.json").write_text(
            json.dumps({"frames": ref_frames, "meta": ref_meta}, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        self.assertEqual((out / "atlas.png").read_bytes(), (ref_dir / "atlas.png").read_bytes())
        self.assertEqual((out / "atlas.json").read_bytes(), (ref_dir / "atlas.json").read_bytes())

        # Flipbook output on grid atlas must contain no new packed-only keys.
        fb_dir = self._dir("grid_fb")
        fb_path = flipbook.flipbook(
            {"id": "fb", "kind": "flipbook", "input": str(out / "atlas.json")},
            fb_dir,
            self.resolve,
            _no_render,
        )
        fb_doc = json.loads(fb_path.read_text(encoding="utf-8"))
        for key in ("pages", "page_indices", "extrude", "source_sizes", "source_offsets", "rotated", "trimmed"):
            self.assertNotIn(key, fb_doc)

    def test_validate_rejects_invalid_options(self):
        bad_jobs = [
            "not-a-dict",
            {"unknown": 1},
            {"trim": 1},
            {"trim_alpha": -1},
            {"trim_alpha": 255},
            {"trim_alpha": True},
            {"extrude": -1},
            {"extrude": True},
            {"padding": -1},
            {"padding": 1.5},
            {"power_of_two": "yes"},
            {"allow_rotation": 0},
            {"max_size": 0},
            {"max_size": [128]},
            {"max_size": [128, -1]},
            {"max_size": [300, 300], "power_of_two": True},
            {"max_size": [4, 4], "extrude": 1, "padding": 2},
            {"fps": 0},
            {"fps": 1001},
            {"pivot": [0.5]},
            {"pivot": [-0.1, 0.5]},
            {"loop": 1},
            {"preview": "false"},
            {"blend": "xor"},
            {"durations_ms": []},
            {"durations_ms": [0]},
            {"frames": ["a.png", "b.png"], "durations_ms": [50]},
        ]
        for bad in bad_jobs:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                atlaspack.validate(bad)


class ParticleTests(unittest.TestCase):
    def test_a_burst_plays_once_and_the_others_loop(self):
        for effect, loop in (("burst", False), ("embers", True)):
            with tempfile.TemporaryDirectory() as tmp:
                sprites._particles({"effect": effect, "size": [32, 32], "count": 3, "preview": False}, Path(tmp))
                self.assertIs(json.loads((Path(tmp) / "atlas.json").read_text())["meta"]["loop"], loop)

    def test_a_burst_wider_than_its_cell_ends_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            sprites._particles({"effect": "burst", "size": [64, 64], "count": 6, "amount": 300, "radius": 2,
                               "intensity": 1.5, "seed": 5, "fps": 18}, Path(tmp))
            flash = np.asarray(Image.open(Path(tmp) / "frames/0000.png"))[..., 3]
        self.assertGreater(flash[32, 32], 240)
        self.assertGreater(flash[32, 8], 40)
        self.assertLess(max(flash[6, 6], flash[6, 57], flash[57, 6], flash[57, 57]), 4)


class AtlasPackIntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def _run_job(self, job: dict) -> dict:
        with (
            mock.patch.object(main, "ROOT", self.root),
            mock.patch.object(main, "OUT", self.root / "output/artpipe"),
            mock.patch("execution.fingerprint", return_value={}),
            mock.patch.object(main, "api", side_effect=_no_render),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return main.run(job)

    def test_contract_describe_route_and_stdlib_planning(self):
        desc = contract.describe()["atlaspack"]
        self.assertEqual(desc["fields"], atlaspack.FIELDS.split())
        self.assertEqual(desc["defaults"], atlaspack.DEFAULTS)
        self.assertEqual(steer.runtime_packages([{"kind": "atlaspack"}]), ["PIL", "numpy"])
        route = steer.route("atlaspack", main.KINDS, main.ROUTE)
        self.assertEqual(route["steps"], ["atlaspack"])
        self.assertEqual(route["required"], ["input or frames"])
        self.assertIn("docs/artpipe/kinds/atlaspack.md", route["guides"])

        # Planning must work without PIL or numpy (stdlib-only).
        recipe = json.loads((ROOT / "workflows/artpipe/atlaspack.json").read_text(encoding="utf-8"))
        with mock.patch.dict(sys.modules, {"PIL": None, "numpy": None}):
            planned = main.plan(recipe)
        self.assertTrue(planned["ok"])
        self.assertEqual(planned["needs"], ["cpu"])
        self.assertEqual([s["kind"] for s in planned["steps"]], ["particles", "atlaspack", "flipbook"])

        # Mutual exclusivity of input vs frames.
        with self.assertRaisesRegex(ValueError, "exclusively"):
            main.plan({"steps": [{"id": "p", "kind": "atlaspack", "input": "a", "frames": ["b.png"]}]})
        with self.assertRaisesRegex(ValueError, "exclusively"):
            main.plan({"steps": [{"id": "p", "kind": "atlaspack"}]})

    def test_example_recipe_run_bundle_and_recovery(self):
        recipe = json.loads((ROOT / "workflows/artpipe/atlaspack.json").read_text(encoding="utf-8"))
        # Also test multi-page splitting in bundle & recovery by tightening max_size on a copy.
        job = json.loads(json.dumps(recipe))
        job["steps"][0]["count"] = 4
        job["steps"][1]["max_size"] = [128, 128]

        result = self._run_job(job)
        self.assertTrue(result["ok"])
        atlas_path = self.root / result["results"]["packed"]
        fb_path = self.root / result["results"]["packed_fb"]
        doc = json.loads(atlas_path.read_text(encoding="utf-8"))
        fb = json.loads(fb_path.read_text(encoding="utf-8"))
        _assert_no_overlap(self, doc)
        self.assertEqual(len(doc["frames"]), 4)
        self.assertEqual(fb["timeline"]["count"], 4)
        self.assertGreater(len(doc["meta"]["pages"]), 1)
        self.assertEqual(len(fb["pages"]), len(doc["meta"]["pages"]))

        # Bundle both atlaspack and flipbook steps; every page PNG must be staged.
        record = runs.Run(self.root, result["manifest"], home=self.root)
        with self.assertRaisesRegex(ValueError, "unique step IDs"):
            record.bundle(["packed", "packed"])
        bundled = record.bundle(["packed", "packed_fb"])
        review_dir = (self.root / bundled["review"]).parent
        expected_pages = {p["image"] for p in doc["meta"]["pages"]}
        self.assertTrue(expected_pages <= {p.name for p in (review_dir / "packed").iterdir()})
        self.assertTrue((review_dir / "packed/atlas.json").is_file())
        self.assertTrue(expected_pages <= {p.name for p in (review_dir / "packed_fb").iterdir()})
        self.assertTrue((review_dir / "packed_fb/flipbook.json").is_file())

        # Recovery before flipbook must verify all atlaspack page PNGs.
        record.state["state"] = "failed"
        record.done.pop("packed_fb")
        pending = record.remaining()
        with mock.patch.object(main, "ROOT", self.root), mock.patch.dict(sys.modules, {"PIL": None}):
            self.assertTrue(main.plan(pending)["ok"])

        # Tampering with any page PNG must fail recovery verification.
        last_page = doc["meta"]["pages"][-1]["image"]
        record.verified("packed", last_page).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "changed output"):
            record.remaining()

    def test_vid2sheet_frames_json_handoff_to_atlaspack(self):
        # Build a valid vid2sheet frames.json + sibling frames directory directly.
        seq_dir = self.root / "clip"
        frames_dir = seq_dir / "frames"
        frames_dir.mkdir(parents=True)
        for i in range(4):
            _make_patterned_sprite((40, 40), (8 + i, 6, 30 + i, 34), seed=i + 10).save(
                frames_dir / f"{i:04d}.png", format="PNG"
            )
        seq_meta = {
            "schema": vid2sheet.SCHEMA,
            "count": 4,
            "fps": 12.0,
            "loop": True,
            "blend": "additive-src-alpha",
            "size": [40, 40],
            "anchor": [20, 36],
            "anchor_mode": "bottom-center",
        }
        seq_json = seq_dir / "frames.json"
        seq_json.write_text(json.dumps(seq_meta, indent=2) + "\n", encoding="utf-8")

        result = self._run_job(
            {
                "steps": [
                    {
                        "id": "pack",
                        "kind": "atlaspack",
                        "input": "clip/frames.json",
                        "extrude": 1,
                        "padding": 2,
                        "preview": False,
                    }
                ]
            }
        )
        doc = json.loads((self.root / result["results"]["pack"]).read_text(encoding="utf-8"))
        _assert_no_overlap(self, doc)
        self.assertEqual(doc["meta"]["fps"], 12.0)
        self.assertEqual(doc["meta"]["blend"], "additive-src-alpha")
        self.assertTrue(doc["meta"]["loop"])
        self.assertEqual(doc["frames"][0]["pivot"], {"x": 0.5, "y": 36 / 40})


if __name__ == "__main__":
    unittest.main()
