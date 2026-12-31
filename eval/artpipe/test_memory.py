"""Regression tests for sprite preview and animation QA memory bounds."""

import gc
import math
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import atlaspack
import animqa_metrics as qa
import sprites


class MemoryTestCase(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)


class AtlasMemoryTests(MemoryTestCase):
    def test_preview_releases_sources_and_reconstructs_trimmed_frames(self):
        specs = [
            ((20, 16), (3, 4, 11, 12), (20, 40, 60)),
            ((12, 24), (1, 2, 9, 20), (80, 30, 10)),
            ((16, 8), (2, 1, 14, 7), (10, 90, 50)),
        ]
        paths = []
        for i in range(len(specs)):
            path = self.root / f"{i}.png"
            path.write_bytes(b"")
            paths.append(path.name)
        refs = []

        def read(path):
            size, box, color = specs[int(Path(path).stem)]
            image = Image.new("RGBA", size, (0, 0, 0, 0))
            image.paste((*color, 255), box)
            refs.append(weakref.ref(image))
            return image

        real_pack = atlaspack.pack_rects

        def check_pack(items, **kwargs):
            gc.collect()
            self.assertTrue(all(ref() is None for ref in refs),
                            "full-resolution sources are retained during packing")
            return real_pack(items, **kwargs)

        out = self.root / "out"
        out.mkdir()
        durations = [30, 60, 90]
        saved = []
        original_save = Image.Image.save

        def save(image, path, *args, **options):
            if Path(path).suffix == ".webp":
                saved.append(options)
            return original_save(image, path, *args, **options)

        with mock.patch.object(sprites, "_read", new=read), \
                mock.patch.object(atlaspack, "pack_rects", new=check_pack), \
                mock.patch.object(Image.Image, "save", new=save):
            atlaspack.atlaspack(
                {"frames": paths, "trim": True, "preview": True, "extrude": 0,
                 "padding": 0, "max_size": [64, 64], "pivot": [.25, .75],
                 "durations_ms": durations, "loop": False},
                out, self.root.joinpath, None,
            )
        self.assertEqual(saved[0]["duration"], durations)
        self.assertEqual(saved[0]["loop"], 1)

        canvas_w = max(spec[0][0] for spec in specs)
        canvas_h = max(spec[0][1] for spec in specs)
        with Image.open(out / "preview.webp") as preview:
            self.assertEqual(preview.n_frames, 3)
            self.assertEqual(preview.info.get("loop"), 1)
            for i, (size, box, color) in enumerate(specs):
                preview.seek(i)
                source = Image.new("RGBA", size, (0, 0, 0, 0))
                source.paste((*color, 255), box)
                dx = round((canvas_w - source.width) * .25)
                dy = round((canvas_h - source.height) * .75)
                expected = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
                expected.paste(source, (dx, dy))
                expected.thumbnail((384, 384), Image.Resampling.LANCZOS)
                np.testing.assert_array_equal(
                    np.asarray(preview.convert("RGBA")), np.asarray(expected),
                    err_msg=f"preview frame {i} does not match its source canvas",
                )


class AnimQaMemoryTests(MemoryTestCase):
    def test_direction_frames_are_released_before_next_direction(self):
        size = (2, 2)
        count = 4
        source = SimpleNamespace(
            count=count, size=size, loop=False, fps=20, pivots=None, durations=None,
            images=lambda: iter([Image.new("RGBA", size) for _ in range(count)]),
        )
        options = {"directions": 2, "alpha_threshold": 128, "check_contacts": False}
        refs = []

        def direction(frames, *_args):
            refs.append([weakref.ref(frame) for frame in frames])
            return {}

        def timing(*_args):
            gc.collect()
            self.assertTrue(all(ref() is None for ref in refs[-1]),
                            "direction frames remained alive after _direction returned")
            return {}

        with mock.patch.object(qa, "_direction", new=direction), \
                mock.patch.object(qa, "_timing", new=timing):
            qa.analyze(source, None, options)

    def test_many_directions_reflow_below_the_diagnostic_side_limit(self):
        directions = 4097
        sprite = Image.new("RGBA", (1, 1))
        source = SimpleNamespace(count=directions * 2, size=sprite.size, loop=False,
                                 fps=20, pivots=None, durations=None,
                                 images=lambda: iter([sprite] * (directions * 2)))
        options = {"directions": directions, "alpha_threshold": 128, "check_contacts": False, "timing_tolerance_ms": 1}
        positions = []

        def direction(_frames, _pivots, _loop, _rendered, _options, _issue, _sheets, cells, **_kw):
            positions.extend(cells)
            return {}

        with mock.patch.object(qa, "_direction", new=direction):
            report, sheets = qa.analyze(source, None, options)
        self.assertEqual(len(set(positions)), source.count)
        self.assertLessEqual(max(sheets[0].size), 4096)
        self.assertLessEqual(math.prod(sheets[0].size), 8 * 1024**2)
        self.assertEqual(report["diagnostic_grid"]["order"], "direction_then_frame")

    def test_large_diagnostic_sheets_downscale_thumbnails(self):
        size = (512, 512)
        count = 64
        directions = 8
        source = SimpleNamespace(
            count=count, size=size, loop=False, fps=20, pivots=None, durations=None,
            images=lambda: iter([None] * count),
        )
        options = {
            "directions": directions, "alpha_threshold": 128, "check_contacts": False,
            "max_pivot_jitter_px": 100, "min_iou": .4, "max_slide_px": 2,
            "max_pop": 1, "asked": [],
        }
        pasted = []

        class Sheet:
            def __init__(self, mode, sheet_size):
                self.mode = mode
                self.size = sheet_size

            def paste(self, image, position):
                pasted.append((image.mode, image.size, position))

        def new(mode, sheet_size):
            return Sheet(mode, sheet_size)

        rgba = np.zeros((*size[::-1], 4), dtype=np.uint8)
        rgba[:, :, 3] = 255
        gray = np.zeros(size[::-1], dtype=np.uint8)
        mask = np.ones(size[::-1], dtype=bool)

        def frame(*_args):
            return SimpleNamespace(
                rgba=rgba, gray=gray, mask=mask, area=size[0] * size[1],
                center=(256., 256.), bottom=511, height=512, box=[0, 0, 512, 512], contact=None,
            )

        def flow_image(_flow, frame_mask):
            return Image.fromarray(np.zeros((*frame_mask.shape, 3), dtype=np.uint8))

        def noop(*_args):
            return None

        image_api = SimpleNamespace(new=new, fromarray=Image.fromarray,
                                    Resampling=Image.Resampling)
        with mock.patch.object(qa, "Image", new=image_api), \
                mock.patch.object(qa, "Frame", new=frame), \
                mock.patch.object(qa, "_flow", new=lambda *_args: np.zeros((*size[::-1], 2), dtype=np.float32)), \
                mock.patch.object(qa, "_delta", new=lambda *_args: 0.), \
                mock.patch.object(qa, "_flow_image", new=flow_image), \
                mock.patch.object(qa, "_timing", new=lambda *_args: {}), \
                mock.patch.object(qa.anim_faults, "blinks", new=lambda _values: []), \
                mock.patch.object(qa.anim_faults, "backdrop", new=lambda _frames: False), \
                mock.patch.object(qa.anim_faults, "find", new=noop), \
                mock.patch.object(qa.anim_faults, "figure", new=lambda _frames: False):
            report, sheets = qa.analyze(source, None, options)

        self.assertEqual((report["columns"], report["rows_per_direction"]), (8, 1))
        self.assertTrue(pasted)
        for sheet in sheets:
            self.assertLessEqual(max(sheet.size), 4096)
            self.assertLessEqual(math.prod(sheet.size), 8 * 1024**2)
        self.assertTrue(
            all(width < size[0] and height < size[1]
                for _mode, (width, height), _position in pasted),
            "large diagnostic frames were pasted at full resolution",
        )


if __name__ == "__main__":
    unittest.main()
