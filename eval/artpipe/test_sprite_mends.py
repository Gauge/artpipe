"""Regression tests for the square-grid, outline, and pixelicon audit finding."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import flat_pixel  # noqa: E402
import pixelize  # noqa: E402
import sprites  # noqa: E402
import webformats  # noqa: E402
import transform_grid  # noqa: E402
from capabilities.pixelicon import run  # noqa: E402


def _upscale(rgba, factor):
    return np.repeat(np.repeat(rgba, factor, axis=0), factor, axis=1)


def _flat_lantern_rgba():
    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba[4:28, 8:24] = (240, 128, 0, 255)
    rgba[8:24, 12:20] = (255, 220, 0, 255)
    rgba[12:20, 14:18] = (180, 40, 20, 255)
    rgba[28:30, 10:22] = (80, 80, 80, 255)
    return rgba


def _flat_lantern_rgb():
    return _flat_lantern_rgba()[..., :3]


class Finding6Tests(unittest.TestCase):
    def test_mixed_grid_frame_sizes_survive_texturepacker(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inputs, originals = [], []
            for i, size in enumerate(((11, 13), (23, 17), (9, 15))):
                picture = Image.new("RGBA", size, (100, i * 50, 150, 190))
                picture.putpixel((0, 0), (250, 120, 20, 255))
                path = root / f"{i}.png"
                picture.save(path)
                inputs.append(str(path))
                originals.append(picture)
            dest = root / "out"
            dest.mkdir()
            sprites.sprites({"kind": "atlas", "frames": inputs, "texturepacker": "both", "preview": False,
                             "pivot": [0.5, 1.0]}, dest, Path, None)
            atlas = json.loads((dest / "atlas.json").read_text())
            for entry, picture in zip(atlas["frames"], originals):
                self.assertEqual((entry["frame"]["w"], entry["frame"]["h"]), picture.size)
                self.assertEqual(entry["sourceOffset"], {"x": 0, "y": 0})
            for leaf in ("atlas.tp.json", "atlas.tp-array.json"):
                doc = json.loads((dest / leaf).read_text())
                got = webformats.reconstruct_texturepacker_frames(doc, dest / "atlas.png")
                for i, picture in enumerate(originals):
                    self.assertEqual(got[f"{i}.png"].size, picture.size)
                    self.assertEqual(got[f"{i}.png"].tobytes(), picture.tobytes())

    def test_detect_grid_16x_sprite_has_square_cells(self):
        # Horizontal colour changes occur every cell, while vertical changes occur in
        # four-cell bands.  This is the harmonic case which previously returned 32x8.
        rng = np.random.default_rng(0)
        base = np.zeros((32, 32, 4), dtype=np.uint8)
        for y in range(0, 32, 4):
            for x in range(32):
                base[y : y + 4, x, :3] = rng.integers(20, 230, 3)
                base[y : y + 4, x, 3] = 255
        mask = np.zeros((32, 32), dtype=bool)
        mask[4:28, 8:24] = True
        mask[8:24, 12:20] = True
        base[~mask] = 0
        grid = transform_grid.detect_grid(_upscale(base, 16))
        self.assertTrue(grid["detected"])
        self.assertEqual((grid["w"], grid["h"]), (32, 32))
        self.assertEqual((grid["cell_w"], grid["cell_h"]), (16.0, 16.0))

        for step in (7, 9, 11, 16):
            with self.subTest(lantern_step=step):
                lantern_grid = transform_grid.detect_grid(_upscale(_flat_lantern_rgba(), step))
                self.assertEqual((lantern_grid["w"], lantern_grid["h"]), (32, 32))
                self.assertEqual((lantern_grid["cell_w"], lantern_grid["cell_h"]), (float(step), float(step)))

        opaque_lantern = _flat_lantern_rgba()
        opaque_lantern[..., 3] = 255
        opaque_grid = transform_grid.detect_grid(_upscale(opaque_lantern, 16))
        self.assertEqual((opaque_grid["w"], opaque_grid["h"]), (32, 32))
        self.assertEqual((opaque_grid["cell_w"], opaque_grid["cell_h"]), (16.0, 16.0))

    def test_detect_grid_does_not_claim_square_cells_for_oblong_ones(self):
        # The cells are 7 px wide and `high` px high. At 7 px the rows explain nothing, so no square grid is there.
        rng = np.random.default_rng(11)
        cells = rng.integers(20, 230, (40, 50, 3), dtype=np.uint8)
        for high, found in ((11, False), (7, True)):
            with self.subTest(high=high):
                rgba = np.zeros((120, 140, 4), dtype=np.uint8)
                rgba[..., 3] = 255
                y, x = np.mgrid[:120, :140]
                rgba[..., :3] = cells[((y - 5) // high) % 40, ((x - 2) // 7) % 50]
                grid = transform_grid.detect_grid(rgba)
                self.assertEqual(grid["detected"], found)
                if found:       # each axis has its own phase
                    self.assertEqual((grid["cell_w"], grid["cell_h"], grid["offset_x"], grid["offset_y"]), (7.0, 7.0, 2, 5))

    def test_exact_grid_recovers_7_9_11_and_16(self):
        for step in (7, 9, 11, 16):
            with self.subTest(step=step):
                rgb = _upscale(_flat_lantern_rgb(), step)
                found = flat_pixel._detect_exact_grid(rgb)
                self.assertEqual(found[0], step, found)

    def test_outline_at_border_is_reported_without_resizing(self):
        rgba = np.zeros((16, 16, 4), dtype=np.uint8)
        rgba[:] = (200, 60, 60, 255)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "edge.png"
            Image.fromarray(rgba, "RGBA").save(source)
            dest = root / "out"
            pixelize.pixelize(
                {
                    "input": str(source),
                    "size": 16,
                    "palette": ["#c83c3c"],
                    "outline": "#141018",
                },
                dest,
                Path,
                None,
            )
            meta = json.loads((dest / "pixelize.json").read_text())
            self.assertEqual(meta["size"], {"w": 16, "h": 16})
            self.assertTrue(meta["outline_clipped"])
            self.assertTrue(any("clipped" in note.lower() for note in pixelize.warnings(dest)))

    def test_flat_backdrop_removes_enclosed_inner_sheet(self):
        # The light sheet is enclosed by the dark outer backdrop.  The established
        # flat cutout removes that sheet while retaining the red subject.
        rgba = np.full((100, 120, 4), 255, dtype=np.uint8)
        rgba[..., :3] = 20
        rgba[17:79, 22:104, :3] = (223, 224, 225)
        rgba[26:66, 42:76, :3] = (170, 50, 38)
        image = Image.fromarray(rgba, "RGBA")
        subject = run.flat_backdrop(image)
        self.assertEqual(subject.getpixel((0, 0))[-1], 0)
        self.assertEqual(subject.getpixel((30, 30))[-1], 0)
        self.assertEqual(subject.getpixel((50, 50))[-1], 255)

        ring = np.full((96, 96, 4), 255, dtype=np.uint8)
        ring[..., :3] = 255
        ring[20:76, 20:76, :3] = (200, 60, 60)
        ring[36:60, 36:60, :3] = 255
        ring_subject = run.flat_backdrop(Image.fromarray(ring, "RGBA"))
        self.assertEqual(ring_subject.getpixel((25, 25))[-1], 255)
        self.assertEqual(ring_subject.getpixel((48, 48))[-1], 0)

    def test_flat_backdrop_removes_hole_when_subject_touches_border(self):
        rgba = np.full((96, 96, 4), 255, dtype=np.uint8)
        rgba[20:80, 20:76, :3] = (200, 60, 60)
        rgba[80:96, 45:51, :3] = (200, 60, 60)  # stem reaches the bottom edge
        rgba[36:60, 36:60, :3] = 255  # enclosed white hole
        subject = run.flat_backdrop(Image.fromarray(rgba, "RGBA"))
        self.assertEqual(subject.getpixel((0, 0))[-1], 0)
        self.assertEqual(subject.getpixel((25, 25))[-1], 255)
        self.assertEqual(subject.getpixel((48, 90))[-1], 255)
        self.assertEqual(subject.getpixel((48, 48))[-1], 0)


if __name__ == "__main__":
    unittest.main()
