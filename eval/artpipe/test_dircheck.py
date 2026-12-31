"""Unit and contract tests for tools/artpipe/dircheck.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

import contract  # noqa: E402
import dircheck  # noqa: E402
import main  # noqa: E402
import runs  # noqa: E402
import steer  # noqa: E402


def _forbid_render(*_args, **_kwargs):
    raise AssertionError("dircheck is local-only and must never submit ComfyUI renders")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_sprite(
    size: tuple[int, int] = (96, 96),
    *,
    rect: tuple[int, int, int, int] = (32, 20, 64, 84),
    color: tuple[int, int, int] = (90, 140, 170),
    extra_rect: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    w, h = size
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    x0, y0, x1, y1 = rect
    arr[y0:y1, x0:x1, :3] = color
    arr[y0:y1, x0:x1, 3] = 255
    if extra_rect is not None:
        ex0, ey0, ex1, ey1 = extra_rect
        arr[ey0:ey1, ex0:ex1, :3] = color
        arr[ey0:ey1, ex0:ex1, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def _make_normal(
    size: tuple[int, int] = (96, 96),
    *,
    rect: tuple[int, int, int, int] = (32, 20, 64, 84),
    rgb: tuple[int, int, int] = (128, 128, 255),
) -> Image.Image:
    w, h = size
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[:, :, :3] = (128, 128, 255)
    x0, y0, x1, y1 = rect
    arr[y0:y1, x0:x1, :3] = rgb
    arr[y0:y1, x0:x1, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


class DircheckContractTests(unittest.TestCase):
    def test_dinov3_budget_covers_both_measured_extractors(self):
        self.assertEqual(dircheck.DINOV3_GPU_BUDGET_MIB, 746 + 654)

    def test_identity_weights_follow_the_configured_runtime(self):
        import paths

        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as folder:
            home = Path(folder)
            relative = "models/clip_vision/dino_v3_vit_l.safetensors"
            weights = home / "shared" / relative
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"fixture")
            with mock.patch.object(paths, "runtime_home", home / "empty"):
                self.assertIsNone(dircheck.find_dinov3_weights())
                self.assertEqual(dircheck.find_dinov3_weights(home / "shared"), weights)
            with mock.patch.object(paths, "runtime_home", home / "shared"):
                self.assertEqual(dircheck.find_dinov3_weights(), weights)

    def test_identity_weights_use_the_locked_comfyui_path(self):
        import block_needs
        import paths

        relative = "comfyui/models/clip_vision/dino_v3_vit_l.safetensors"
        self.assertEqual(block_needs.DINO, relative)
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            weights = home / relative
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"fixture")
            with mock.patch.object(paths, "runtime_home", home):
                self.assertEqual(dircheck.find_dinov3_weights(), weights)

    def test_module_contract_and_describe(self):
        self.assertEqual(dircheck.REQUIRED, "input")
        self.assertIn("max_pivot_drift_px", dircheck.FIELDS.split())
        self.assertIn("max_palette_drift", dircheck.FIELDS.split())
        self.assertIn("identity_check", dircheck.FIELDS.split())

        desc = contract.describe()["dircheck"]
        self.assertEqual(desc["required"], ["input"])
        self.assertEqual(desc["fields"], dircheck.FIELDS.split())
        self.assertEqual(desc["defaults"], dircheck.DEFAULTS)

        route = steer.route("dircheck", main.KINDS, main.ROUTE)
        self.assertEqual(route["steps"], ["dircheck"])
        self.assertEqual(route["guides"], ["docs/artpipe/kinds/dircheck.md"])

        self.assertEqual(steer.runtime_packages([{"kind": "dircheck"}]), ["PIL", "numpy"])
        self.assertEqual(
            steer.runtime_packages([{"kind": "dircheck", "identity_check": True}]),
            ["PIL", "numpy", "torch", "safetensors"],
        )

    def test_validate_accepts_valid_and_rejects_bad_options(self):
        dircheck.validate({"input": "@views/atlas.json"})
        dircheck.validate({
            "input": "@views/frames",
            "normals": "@norm/frames",
            "directions": 8,
            "layout": "frame-major",
            "anchor": "centroid",
            "alpha_threshold": 64,
            "mirror_pairs": [["E", "W"], ["NE", "NW"]],
            "max_height_drift_ratio": 0.1,
            "max_pivot_drift_px": 3.5,
            "min_mirror_iou": 0.75,
            "max_palette_drift": 0.08,
            "normal_unit_tol": 0.2,
            "max_bad_normal_ratio": 0.05,
            "max_timing_drift_ms": 2.0,
            "identity_check": True,
            "min_identity_similarity": 0.55,
            "identity_device": "cpu",
            "strict": True,
        })
        dircheck.validate({"input": "$sheet", "mirror_pairs": []})

        bad_jobs = [
            "not-a-dict",
            {"input": "a.json", "unknown_flag": 1},
            {"input": ""},
            {"normals": ""},
            {"directions": 1},
            {"directions": 65},
            {"directions": ["N"]},
            {"directions": ["N", "N"]},
            {"layout": "diagonal"},
            {"columns": 0},
            {"rows": -1},
            {"anchor": "top-left"},
            {"alpha_threshold": 0},
            {"alpha_threshold": 256},
            {"alpha_threshold": True},
            {"mirror_pairs": "E-W"},
            {"mirror_pairs": [["E"]]},
            {"mirror_pairs": [["E", "E"]]},
            {"mirror_pairs": [[0, "E"]]},
            {"max_height_drift_ratio": -0.1},
            {"max_height_drift_ratio": 1.2},
            {"max_pivot_drift_px": -1},
            {"min_mirror_iou": 1.1},
            {"max_palette_drift": float("nan")},
            {"normal_unit_tol": 0.0},
            {"max_bad_normal_ratio": -0.01},
            {"max_timing_drift_ms": -0.5},
            {"identity_check": "yes"},
            {"min_identity_similarity": 1.5},
            {"identity_device": "tpu"},
            {"strict": 1},
        ]
        for bad in bad_jobs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    dircheck.validate(bad)

    def test_example_workflow_plans_and_bundle_rejects_dircheck(self):
        doc = main.read_job("workflows/artpipe/dircheck-3d.json")
        planned = main.plan(doc, brief=True)
        self.assertTrue(planned["ok"])
        self.assertEqual(planned["steps"], 3)
        self.assertIn("blender", planned["needs"])
        self.assertIn("cpu", planned["needs"])

        # dircheck is report-only and cannot be promoted/bundled as a game asset.
        run_obj = object.__new__(runs.Run)
        with self.assertRaisesRegex(ValueError, "report"):
            list(run_obj.delivery({"id": "qa", "kind": "dircheck"}))


class DircheckSyntheticTests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def _write_dir_frames(self, folder: Path, images: list[Image.Image], names: list[str] | None = None) -> list[Path]:
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, im in enumerate(images):
            fname = f"{names[i]}.png" if names else f"{i:04d}.png"
            p = folder / fname
            im.save(p)
            paths.append(p)
        return paths

    def test_clean_8dir_directory_and_grid_sheet_pass(self):
        frames_dir = self.root / "clean8"
        imgs = [_make_sprite() for _ in range(8)]
        paths = self._write_dir_frames(frames_dir, imgs)
        digests_before = {p.name: _sha(p) for p in paths}

        out_dir = self.root / "out_clean"
        out_dir.mkdir()
        out = dircheck.dircheck(
            {"id": "qa", "kind": "dircheck", "input": str(frames_dir)},
            out_dir,
            lambda x: Path(x),
            _forbid_render,
        )
        self.assertEqual(out, out_dir / "dircheck.json")
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["direction_count"], 8)
        self.assertEqual(report["hard_failures"], [])
        self.assertEqual(report["metrics"]["mirror"]["pair_count"], 3)
        self.assertAlmostEqual(report["metrics"]["mirror"]["min_iou"], 1.0, places=4)
        self.assertEqual(report["metrics"]["palette"]["max_delta_e"], 0.0)
        self.assertFalse(report["metrics"]["normals"]["present"])
        self.assertFalse(report["metrics"]["identity"]["checked"])
        # Read-only guarantee: input frames unchanged.
        self.assertEqual({p.name: _sha(p) for p in paths}, digests_before)

        # Also test 4x2 grid PNG sheet slicing.
        sheet = Image.new("RGBA", (96 * 4, 96 * 2), (0, 0, 0, 0))
        for i, im in enumerate(imgs):
            sheet.paste(im, ((i % 4) * 96, (i // 4) * 96))
        sheet_path = self.root / "sheet.png"
        sheet.save(sheet_path)
        grid_report = dircheck.inspect_directions(sheet_path, directions=8, columns=4)
        self.assertTrue(grid_report["ok"], grid_report)
        self.assertEqual(grid_report["direction_count"], 8)

    def test_height_pivot_mirror_and_palette_failures(self):
        # 1. Height drift
        d_height = self.root / "height_bad"
        imgs = [_make_sprite(rect=(32, 20, 64, 84)) for _ in range(8)]
        imgs[3] = _make_sprite(rect=(32, 4, 64, 84))  # height 80 vs 64 (+25%)
        self._write_dir_frames(d_height, imgs)
        rep = dircheck.inspect_directions(d_height, max_height_drift_ratio=.08)
        self.assertFalse(rep["ok"])
        self.assertIn("height_drift", {f["code"] for f in rep["hard_failures"]})

        # 2. Pivot drift (8 px shift)
        d_pivot = self.root / "pivot_bad"
        imgs = [_make_sprite(rect=(32, 20, 64, 84)) for _ in range(8)]
        imgs[2] = _make_sprite(rect=(40, 20, 72, 84))  # +8 px X shift
        self._write_dir_frames(d_pivot, imgs)
        rep = dircheck.inspect_directions(d_pivot, max_pivot_drift_px=4)
        self.assertFalse(rep["ok"])
        codes = {f["code"] for f in rep["hard_failures"]}
        self.assertIn("pivot_drift", codes)
        self.assertAlmostEqual(rep["directions"]["dir_02"]["pivot_drift_px"], 8.0, places=2)

        # 3. Mirror IoU failure + opt-out via mirror_pairs=[]
        d_asym = self.root / "mirror_bad"
        names = ["S", "SW", "W", "NW", "N", "NE", "E", "SE"]
        imgs = [_make_sprite(rect=(32, 20, 64, 84)) for _ in range(8)]
        # Make E wider on one side so E vs flipped W drops IoU sharply
        imgs[6] = _make_sprite(rect=(32, 20, 64, 84), extra_rect=(64, 30, 88, 70))
        self._write_dir_frames(d_asym, imgs, names=names)
        rep = dircheck.inspect_directions(d_asym, min_mirror_iou=.8)
        self.assertFalse(rep["ok"])
        self.assertIn("mirror_iou", {f["code"] for f in rep["hard_failures"]})
        rep_optout = dircheck.inspect_directions(d_asym, mirror_pairs=[], min_mirror_iou=.8)
        self.assertNotIn("mirror_iou", {f["code"] for f in rep_optout["hard_failures"]})
        self.assertFalse(rep_optout["metrics"]["mirror"]["checked"])

        # 4. Palette drift (Oklab)
        d_pal = self.root / "palette_bad"
        imgs = [_make_sprite(color=(80, 140, 170)) for _ in range(8)]
        imgs[5] = _make_sprite(color=(210, 70, 90))
        self._write_dir_frames(d_pal, imgs)
        rep = dircheck.inspect_directions(d_pal)
        self.assertTrue(rep["ok"], rep)
        self.assertIsNone(rep["thresholds"]["max_palette_drift"])
        self.assertIn("palette_drift", rep["summary"]["skipped_checks"])
        self.assertGreater(rep["metrics"]["palette"]["max_delta_e"], 0.06)
        rep = dircheck.inspect_directions(d_pal, max_palette_drift=0.06)
        self.assertFalse(rep["ok"])
        self.assertIn("palette_drift", {f["code"] for f in rep["hard_failures"]})
        self.assertGreater(rep["directions"]["dir_05"]["palette_drift"], 0.06)

    def test_a_long_shape_passes_and_a_limit_the_caller_sets_still_fails(self):
        # Seen from the side a long animal is low, seen from the front it is tall.
        images = [_make_sprite(rect=(38, 34, 58, 84)) if i % 2 == 0 else
                  _make_sprite(rect=(20, 50, 76, 84), extra_rect=(20, 44, 30, 50) if i == 1 else (66, 44, 76, 50)) for i in range(4)]
        for i, picture in enumerate(images):  # each side has its own drawing
            picture.paste((40 * i, 200, 90, 255), (42, 60, 54, 80))
        self._write_dir_frames(self.root / "long", images)
        job = {"input": str(self.root / "long"), "directions": 4}

        def run(name, **extra):
            out = dircheck.dircheck({**job, **extra}, self.root / name, Path, _forbid_render)
            return json.loads(out.read_text()), dircheck.warnings(self.root / name)

        plain, said = run("plain")
        self.assertEqual((plain["ok"], plain["hard_failures"], said), (True, [], []))
        self.assertTrue(plain["notes"])
        self.assertIn("silhouette_height", plain["summary"]["skipped_checks"])
        asked, said = run("asked", max_height_drift_ratio=.08)
        self.assertIn("height_drift", {f["code"] for f in asked["hard_failures"]})
        self.assertIn("silhouette height", said[0])

    def test_a_mirror_pair_is_judged_by_shape_and_not_by_where_it_stands(self):
        images = [_make_sprite() for _ in range(8)]
        images[2] = _make_sprite(rect=(41, 20, 73, 84))
        self._write_dir_frames(self.root / "moved", images)
        report = dircheck.inspect_directions(self.root / "moved", min_mirror_iou=.8, max_pivot_drift_px=4)
        codes = {f["code"] for f in report["hard_failures"]}
        self.assertIn("pivot_drift", codes)
        self.assertNotIn("mirror_iou", codes)

    def test_normal_map_sanity_and_failures(self):
        color_dir = self.root / "norm_color"
        good_norm_dir = self.root / "norm_good"
        bad_len_dir = self.root / "norm_bad_len"
        bad_nz_dir = self.root / "norm_bad_nz"

        self._write_dir_frames(color_dir, [_make_sprite() for _ in range(4)])
        self._write_dir_frames(good_norm_dir, [_make_normal(rgb=(128, 128, 255)) for _ in range(4)])
        rep_ok = dircheck.inspect_directions(color_dir, normals=good_norm_dir)
        self.assertTrue(rep_ok["ok"], rep_ok)
        self.assertTrue(rep_ok["metrics"]["normals"]["checked"])
        self.assertAlmostEqual(rep_ok["directions"]["dir_00"]["normals"]["mean_length"], 1.0, delta=0.02)

        # Bad unit length: (128, 128, 128) -> (0, 0, 0), length 0
        bad_len_imgs = [_make_normal(rgb=(128, 128, 255)) for _ in range(4)]
        bad_len_imgs[1] = _make_normal(rgb=(128, 128, 128))
        self._write_dir_frames(bad_len_dir, bad_len_imgs)
        rep_len = dircheck.inspect_directions(color_dir, normals=bad_len_dir)
        self.assertFalse(rep_len["ok"])
        self.assertIn("normal_unit_length", {f["code"] for f in rep_len["hard_failures"]})

        # Negative nz: (128, 128, 10) -> nz ~ -0.92
        bad_nz_imgs = [_make_normal(rgb=(128, 128, 255)) for _ in range(4)]
        bad_nz_imgs[2] = _make_normal(rgb=(128, 128, 10))
        self._write_dir_frames(bad_nz_dir, bad_nz_imgs)
        rep_nz = dircheck.inspect_directions(color_dir, normals=bad_nz_dir)
        self.assertFalse(rep_nz["ok"])
        self.assertIn("normal_nz_positive", {f["code"] for f in rep_nz["hard_failures"]})

    def test_frame_count_and_timing_consistency_and_strict_mode(self):
        clip_dir = self.root / "clip"
        clip_dir.mkdir()
        for d_name in ("S", "W", "N", "E"):
            for f_idx in range(3):
                _make_sprite().save(clip_dir / f"{d_name}_{f_idx:02d}.png")

        # Passing animated manifest
        manifest_ok = clip_dir / "ok.json"
        manifest_ok.write_text(
            json.dumps({
                "fps": 12,
                "directions": {
                    d: {"frames": [f"{d}_00.png", f"{d}_01.png", f"{d}_02.png"], "durations_ms": [83, 83, 84]}
                    for d in ("S", "W", "N", "E")
                },
            }),
            encoding="utf-8",
        )
        rep = dircheck.inspect_directions(manifest_ok)
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["metrics"]["timing"]["expected_frame_count"], 3)
        self.assertTrue(rep["metrics"]["timing"]["consistent"])

        # Mismatched frame count (E has 2 frames) + mismatched timing (W has different durations)
        manifest_bad = clip_dir / "bad.json"
        manifest_bad.write_text(
            json.dumps({
                "fps": 12,
                "directions": {
                    "S": {"frames": ["S_00.png", "S_01.png", "S_02.png"], "durations_ms": [83, 83, 84]},
                    "W": {"frames": ["W_00.png", "W_01.png", "W_02.png"], "durations_ms": [120, 120, 120]},
                    "N": {"frames": ["N_00.png", "N_01.png", "N_02.png"], "durations_ms": [83, 83, 84]},
                    "E": {"frames": ["E_00.png", "E_01.png"], "durations_ms": [83, 83]},
                },
            }),
            encoding="utf-8",
        )
        rep_bad = dircheck.inspect_directions(manifest_bad)
        self.assertFalse(rep_bad["ok"])
        codes = {f["code"] for f in rep_bad["hard_failures"]}
        self.assertIn("frame_count_mismatch", codes)
        self.assertIn("timing_mismatch", codes)

        # strict=True writes dircheck.json and raises ValueError
        strict_out = self.root / "strict_out"
        strict_out.mkdir()
        with self.assertRaisesRegex(ValueError, "dircheck failed"):
            dircheck.dircheck(
                {"id": "qa", "kind": "dircheck", "input": str(manifest_bad), "strict": True},
                strict_out,
                lambda x: Path(x),
                _forbid_render,
            )
        self.assertTrue((strict_out / "dircheck.json").is_file())
        blocked = json.loads((strict_out / "dircheck.json").read_text())
        self.assertFalse(blocked["ok"])
        self.assertEqual(blocked["ranking"], [])
        self.assertEqual(blocked["takes"]["qa"]["hard_failures"], ["hard_failure_count"])
        self.assertEqual(blocked["takes"]["qa"]["metrics"]["hard_failure_count"],
                         len(blocked["hard_failures"]))
        self.assertEqual(blocked["options"], blocked["thresholds"])

    def test_identity_drift_scoring_and_threshold(self):
        frames_dir = self.root / "id_unit"
        self._write_dir_frames(frames_dir, [_make_sprite() for _ in range(4)])
        fake_weights = self.root / "dino_v3_vit_l.safetensors"
        fake_weights.write_bytes(b"stub")

        # 3 aligned unit vectors + 1 orthogonal outlier at dir_02.
        emb = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.98, 0.199, 0.0],
                [0.0, 0.0, 1.0],
                [0.98, -0.199, 0.0],
            ],
            dtype=np.float32,
        )
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        with mock.patch.object(dircheck, "_compute_dinov3_embeddings", return_value=(emb, "cpu")):
            rep = dircheck.inspect_directions(
                frames_dir,
                identity_check=True,
                min_identity_similarity=0.60,
                weights_path=fake_weights,
            )
        self.assertFalse(rep["ok"])
        self.assertTrue(rep["metrics"]["identity"]["checked"])
        self.assertIn("identity_drift", {f["code"] for f in rep["hard_failures"]})
        self.assertIn("identity_drift", rep["directions"]["dir_02"]["failures"])
        self.assertNotIn("identity_drift", rep["directions"]["dir_00"]["failures"])
        self.assertEqual(len(rep["metrics"]["identity"]["similarity_matrix"]), 4)


class DirectionReportContractTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"

    def put(self, path, value):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value))
        return target

    def image(self, path, color=(100, 145, 200), size=(8, 10), normal=False):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        frame = _make_normal(size, rect=(2, 3, 6, 9), rgb=color) if normal else _make_sprite(
            size, rect=(2, 3, 6, 9), color=color)
        frame.save(target)
        return target

    def test_direction_inputs_and_thresholds_accept_exact_bounds(self):
        import refcheck

        valid = {"input": "source.png", "directions": 64, "mask_threshold": 1.0,
                 "mask_min_threshold": 1.0, "checks": [next(iter(refcheck.CHECKS))],
                 "tolerances": {}, "identity_device": "cpu", "mirror_pairs": [[0, 63]]}
        self.assertIsNone(dircheck.validate(valid))
        dircheck.validate(dict(valid, directions=2))
        for args, error in (
            ({"direction_names": ["east"]}, "unsupported dircheck keys"),
            ({"directions": ["east", "", "west"]}, "non-empty strings"),
            ({"directions": 65}, "2..64"),
            ({"mirror_pairs": [[-1, 1]]}, "two distinct direction"),
            ({"checks": []}, "list of distinct names"),
            ({"checks": "timing"}, "list of distinct names"),
            ({"tolerances": []}, "object of limits"),
            ({"mask_threshold": 0}, "mask_threshold"),
            ({"mask_threshold": 1.5}, "mask_threshold"),
            ({"mask_min_threshold": -0.1}, "mask_min_threshold"),
            ({"mask_min_threshold": 1.5}, "mask_min_threshold"),
        ):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, error):
                dircheck.validate(dict(valid, **args))
        a = self.put("views.json", {"views": [], "elements": []})
        dircheck.check_path(a)
        with self.assertRaisesRegex(ValueError, "needs 'frames'"):
            dircheck.check_path(self.put("incomplete.json", {"views": []}))
        with self.assertRaisesRegex(ValueError, "PNG directory"):
            dircheck.check_path(self.put("other.txt", {}))
        header = mock.Mock()
        image = self.image("sample.png")
        dircheck.check_path(image, image_header=header)
        header.assert_called_once_with(image)

    def test_direction_atlas_tags_preserve_order_bounds_and_local_normal_maps(self):
        rows = [
            {"frame": {"x": 0, "y": 0, "w": 4, "h": 8}, "duration": 30, "direction": "east"},
            {"frame": {"x": 4, "y": 0, "w": 4, "h": 8}, "duration": 36, "direction": "west"},
            {"frame": {"x": 8, "y": 0, "w": 4, "h": 8}, "duration": 42, "direction": "east"},
        ]
        sheet = Image.new("RGBA", (12, 8), (178, 30, 80, 255))
        sheet.paste((20, 153, 192, 255), (4, 0, 8, 8))
        sheet.paste((90, 122, 56, 255), (8, 0, 12, 8))
        sheet.save(self.root / "sheet.png")
        normal = Image.new("RGBA", (12, 8), (128, 128, 255, 255))
        normal.save(self.root / "norm.png")
        self.put("normal.json", {"meta": {"image": "norm.png"}, "frames": rows})
        path = self.put("atlas.json", {"meta": {"image": "sheet.png", "fps": 23.125, "normals": "normal.json"},
                                       "frames": rows})
        entries = dircheck.load_source(path, directions=["west", "east"])
        self.assertEqual([(row["name"], row["fps"], row["durations_ms"]) for row in entries],
                         [("west", 23.125, [36.]), ("east", 23.125, [30., 42.])])
        np.testing.assert_array_equal(entries[0]["frames"][0][0, 0], [20, 153, 192, 255])
        self.assertEqual(len(entries[1]["normals"]), 2)
        np.testing.assert_array_equal(entries[1]["normals"][1][0, 0], [128, 128, 255, 255])
        with self.assertRaisesRegex(ValueError, "does not match tagged directions"):
            dircheck.load_source(path, directions=["east", "south"])
        bad = [dict(rows[0], frame={"x": 9, "y": 0, "w": 4, "h": 8})]
        with self.assertRaisesRegex(ValueError, "rect out of bounds"):
            dircheck.load_source(self.put("bad-atlas.json", {"meta": {"image": "sheet.png"}, "frames": bad}))

    def test_direction_flat_manifest_groups_prefixes_and_frame_offsets(self):
        names = ["N_0010.png", "S_0002.png", "N_0001.png", "S_0003.png"]
        for i, leaf in enumerate(names, 1):
            self.image(leaf, color=(i, i * 2, i * 3))
        spec = self.put("frames.json", {"frames": names, "durations_ms": [9, 16, 19, 24], "fps": 12})
        entries = dircheck.load_source(spec)
        self.assertEqual([(e["name"], e["durations_ms"]) for e in entries], [("N", [19., 9.]), ("S", [16., 24.])])
        self.assertEqual([e[5, 5, 0] for e in entries[0]["frames"]], [3, 1])
        interleaved = dircheck.load_source(spec, directions=["front", "back"], layout="frame-major")
        self.assertEqual([r["durations_ms"] for r in interleaved], [[9., 19.], [16., 24.]])
        self.image("dirs/FR/003.png")
        self.image("dirs/FL/003.png")
        dirs = self.root / "dirs"
        found = dircheck.load_source(dirs, directions=["FR", "FL"])
        self.assertEqual([d["name"] for d in found], ["FR", "FL"])
        with self.assertRaisesRegex(ValueError, "expected 3 direction subdirectories, found 2"):
            dircheck.load_source(dirs, directions=3)
        with self.assertRaisesRegex(ValueError, "missing direction subdirectories"):
            dircheck.load_source(dirs, directions=["FR", "BR"])

    def test_direction_mixed_manifest_and_grid_layouts_preserve_fps(self):
        self.image("one.png")
        self.image("flat.png", size=(12, 8))
        self.image("sub/sheets/flat.png", size=(12, 8))
        self.image("normal.png", color=(128, 128, 255), normal=True)
        self.put("sub/atlas.json", {"meta": {"image": "sheets/flat.png", "fps": 11}, "frames": [
            {"frame": {"x": 0, "y": 0, "w": 6, "h": 8}, "duration": 33},
            {"frame": {"x": 6, "y": 0, "w": 6, "h": 8}, "duration": 42},
        ]})
        manifest = self.put("mixed.json", {"fps": 24, "directions": [
            {"name": "side", "frames": "sub", "normals": ["normal.png"]},
            ["one.png"], {"image": "one.png", "fps": 60},
        ]})
        rows = dircheck.load_source(manifest)
        self.assertEqual([(r["name"], r["fps"], r["durations_ms"]) for r in rows],
                         [("side", 24., [33., 42.]), ("dir_01", 24., None), ("dir_02", 60., None)])
        self.assertEqual(len(rows[0]["normals"]), 1)
        alternative = self.put("implicit.json", {"directions": {"first": {"frames": "sub/atlas.json"},
                                                                "second": {"image": "one.png"}}})
        self.assertEqual(dircheck.load_source(alternative)[0]["fps"], 11.)
        cells = dircheck.load_source(self.root / "flat.png", columns=3, directions=5)
        self.assertEqual(len(cells), 5)
        self.assertEqual(cells[-1]["frames"][0].shape, (4, 4, 4))
        with self.assertRaisesRegex(ValueError, "requires 'directions' or 'columns'"):
            dircheck.load_source(self.root / "flat.png")

    def test_direction_mirror_pairs_and_silhouette_masks_use_exact_coordinates(self):
        self.assertEqual(dircheck.resolve_mirror_pairs(["FR", "FL", "ESE", "WSW"], None), [(2, 3), (0, 1)])
        self.assertEqual(dircheck.resolve_mirror_pairs(["0", "90", "180", "270", "225"], None), [(1, 3)])
        self.assertEqual(dircheck.resolve_mirror_pairs(["one", "two", "three"], None), [])
        self.assertEqual(dircheck.resolve_mirror_pairs(["A", "B"], [["A", "b"], [1, 0]]), [(0, 1)])
        with self.assertRaisesRegex(ValueError, "out of range"):
            dircheck.resolve_mirror_pairs(["A", "B"], [[0, 2]])
        with self.assertRaisesRegex(ValueError, "not found"):
            dircheck.resolve_mirror_pairs(["A", "B"], [["A", "C"]])
        pixels = np.zeros((6, 7, 4), dtype=np.uint8)
        for anchor in ("bottom-center", "bbox-center", "centroid"):
            empty = dircheck._silhouette_stats(pixels, 127, anchor)
            self.assertTrue(empty["empty"])
            self.assertIn("mask", empty)
            self.assertIsNone(empty["pivot"])
        pixels[3, 0, 3] = 255
        pixels[4, 4, 3] = 127
        for key, pivot in (("bottom-center", (2.5, 5.)), ("bbox-center", (2.5, 4.)),
                           ("centroid", ((.5 * 255 + 4.5 * 127) / 382, (3.5 * 255 + 4.5 * 127) / 382))):
            stats = dircheck._silhouette_stats(pixels, 127, key)
            self.assertEqual((stats["pivot"], stats["touches_edge"], stats["foreground_pixels"]), (pivot, True, 2))
        mask = pixels[..., 3] > 0
        expected = np.zeros_like(mask)
        expected[4, 4] = True
        np.testing.assert_array_equal(dircheck._flip_mask_about_x(mask, 4.5), expected)
        self.assertEqual(dircheck._mask_iou(np.ones((4, 2), dtype=bool), np.ones((2, 3), dtype=bool)), .4)

    def test_direction_normal_timing_and_report_diagnostics_show_exact_fields(self):
        color = np.zeros((3, 4, 4), dtype=np.uint8)
        normal = np.zeros((3, 4, 4), dtype=np.uint8)
        normal[1, 2] = [128, 128, 255, 128]
        stats = dircheck._check_normal_frames([color], [normal], alpha_threshold=128, normal_unit_tol=.05,
                                              max_bad_normal_ratio=.01)
        self.assertEqual((stats["foreground_pixels"], stats["mean_length"], stats["alpha_mask_iou"]), (1, 1., 0.))
        self.assertTrue(stats["unit_ok"])
        normal[:] = 0
        stats = dircheck._check_normal_frames([color], [normal], alpha_threshold=128, normal_unit_tol=.05,
                                              max_bad_normal_ratio=.01)
        self.assertEqual((stats["foreground_pixels"], stats["mean_length"], stats["min_nz"]), (0, 0., 0.))
        image = self.image("left.png")
        self.image("right.png")
        manifest = self.put("timing.json", {"directions": {
            "left": {"image": image.name, "fps": 12.34567}, "right": {"image": "right.png"},
        }})
        report = dircheck.inspect_directions(manifest, min_mirror_iou=0)
        row = report["directions"]["left"]
        self.assertEqual((row["frame_count"], row["silhouette_height_px"], row["pivot_px"], row["touches_edge"]),
                         (1, 6., [4., 9.], False))
        self.assertEqual((row["fps"], row["durations_ms"]), (12.3457, [81.]))
        self.assertIn("warnings", report)
        self.assertIn("identity", report["summary"]["skipped_checks"])
        self.assertIn("timing_mismatch", [f["code"] for f in report["hard_failures"]])

    def test_direction_inventory_dispatch_preserves_stage_and_failure_columns(self):
        import refcheck

        inv = self.put("inventory.json", {"views": [], "elements": []})
        final = self.out / "refcheck" / "pass"
        self.put("out/refcheck/pass/report.json", {"views": ["side"], "elements": ["cape"], "summary": {"warnings": 0},
                                                  "findings": [], "tolerances": {"match": 0.7}})
        failure = {"check": "presence", "view": "side", "element": "cape", "metric": "count", "value": 0, "limit": 1}
        snap = {"pass": 0, "ok": False, "failing": 1, "summary": {}, "actions": [], "sheet": None, "cells": ["cape"]}
        result = {"ok": False, "final": str(final), "passes": [snap]}
        inv_state = mock.Mock(masks_backend="inventory")
        with (mock.patch.object(refcheck, "load_inventory", return_value=inv_state) as load,
              mock.patch.object(refcheck, "run", return_value=result) as compute,
              mock.patch.object(refcheck, "failing", return_value=[failure])):
            output = dircheck.dircheck({"input": inv.name, "mask_threshold": .42, "mask_min_threshold": .17,
                                        "accept": ["cape:presence:front"]}, self.out, self.root.joinpath, _forbid_render)
        self.assertEqual((load.call_args.kwargs["mask_threshold"], load.call_args.kwargs["mask_min_threshold"]), (.42, .17))
        self.assertEqual(compute.call_args.kwargs["accept"], ["cape:presence:front"])
        text = output.read_text()
        self.assertTrue(text.endswith("\n"))
        doc = json.loads(text)
        self.assertEqual((doc["media"], doc["masks_backend"], doc["summary"], doc["final"], doc["failing"]),
                         ("reference", "inventory", {"warnings": 0}, "refcheck/pass", ["cape"]))
        self.assertEqual(doc["hard_failures"], [dict(failure, message="presence side cape count=0 (limit 1)")])

    def test_direction_input_errors_distinguish_types_and_inclusive_range(self):
        import refcheck

        name = next(iter(refcheck.CHECKS))
        with self.assertRaisesRegex(ValueError, "list of distinct names"):
            dircheck.validate({"checks": [name, name]})
        with self.assertRaisesRegex(ValueError, "fix_passes must be an integer"):
            dircheck.validate({"fix_passes": 9})
        with self.assertRaisesRegex(ValueError, r"max_height_drift_ratio must be in \[0\.0, 1\.0\]"):
            dircheck.validate({"max_height_drift_ratio": 1.25})
        self.assertEqual(dircheck.resolve_mirror_pairs(["A", "B"], [[0, 1]]), [(0, 1)])
        self.assertEqual([item["name"] for item in dircheck._group_flat_frames(
            ["left", "right"], names_hint=["WSW_1", "ESE_1"])], ["WSW", "ESE"])
        folder = self.root / "packed"
        Image.new("RGBA", (16, 8), "red").save(self.image("packed/assets/sheets/atlas.png"))
        self.put("packed/atlas.json", {"meta": {"image": "assets/sheets/atlas.png"}, "frames": [
            {"frame": {"x": 0, "y": 0, "w": 8, "h": 8}},
            {"frame": {"x": 8, "y": 0, "w": 8, "h": 8}},
        ]})
        self.assertEqual(len(dircheck.load_source(folder)), 2)

    def test_direction_normal_threshold_and_mirror_alignment_distinguish_pixels_from_metadata(self):
        color = np.zeros((3, 4, 4), dtype=np.uint8)
        normal = np.zeros((3, 4, 4), dtype=np.uint8)
        color[1, 0, 3] = 128
        color[1, 1, 3] = 240
        normal[1, 0] = [128, 128, 128, 0]
        normal[1, 1] = [128, 128, 255, 250]
        report = dircheck._check_normal_frames([color], [normal], alpha_threshold=128, normal_unit_tol=.05,
                                               max_bad_normal_ratio=.01)
        self.assertEqual((report["foreground_pixels"], report["bad_unit_ratio"], report["alpha_mask_iou"]), (2, .5, .5))

        folder = self.root / "pair"
        folder.mkdir()
        _make_sprite((16, 16), rect=(4, 3, 8, 10)).save(folder / "left.png")
        _make_sprite((16, 16), rect=(5, 5, 9, 12)).save(folder / "right.png")
        report = dircheck.inspect_directions(folder, min_mirror_iou=0)
        pair, = report["metrics"]["mirror"]["pairs"]
        self.assertEqual(pair, {"left": "right", "right": "left", "iou": .5556,
                                "pivot_aligned_iou": 1., "passed": True})
        _make_sprite((16, 16), rect=(5, 3, 9, 15)).save(folder / "right.png")
        report = dircheck.inspect_directions(folder, max_height_drift_ratio=.1)
        self.assertIn(.2632, [f["value"] for f in report["hard_failures"] if f["code"] == "height_drift"])
        Image.new("RGBA", (16, 16)).save(folder / "right.png")
        report = dircheck.inspect_directions(folder, min_mirror_iou=0)
        self.assertEqual(report["directions"]["right"]["pivot_drift_px"], 0.)

    def test_direction_runtime_reports_count_and_timing_failures_for_a_single_take(self):
        left = self.image("left.png")
        self.image("right.png")
        self.image("n.png", color=(128, 128, 255), normal=True)
        spec = self.put("manifest.json", {"directions": {
            "left": {"frames": [left.name, left.name], "normals": "n.png"},
            "right": {"image": "right.png"},
        }})
        out = dircheck.dircheck({"input": spec.name, "min_mirror_iou": 0}, self.out,
                                self.root.joinpath, _forbid_render)
        doc = json.loads(out.read_text())
        self.assertEqual((doc["media"], set(doc["takes"])), ("directions", {"directions"}))
        self.assertIn("timing", doc["summary"]["failed_checks"])
        expected = {"code": "normal_count_mismatch", "direction": "left", "value": 1, "threshold": 2,
                    "message": "left: normal frame count 1 != color frame count 2"}
        self.assertIn(expected, doc["hard_failures"])


class DirectionEmbeddingContractTests(unittest.TestCase):
    @staticmethod
    def torch_modules():
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            raise unittest.SkipTest("DINO identity checks require the optional torch runtime")
        import torch
        import torch.nn as nn
        import torch.nn.functional as functional
        import safetensors.torch

        return torch, nn, functional, safetensors.torch

    def test_direction_embedding_preprocesses_alpha_and_uses_model_components_on_cpu(self):
        import host_info
        import setup_settings

        torch, nn, functional, safe = self.torch_modules()
        test = self
        expected_state = {"fixture": "read only"}
        base = nn.Module
        checked = []

        class FixedTokens(base):
            def forward(self, pixels):
                return torch.tensor([[[3., 4., 0.], [0., 0., 1.]]], device="cpu").expand(len(pixels), -1, -1)

        class FixtureModule(base):
            def load_state_dict(self, state, strict=True, assign=False):
                test.assertEqual((state, strict, assign), (expected_state, True, True))
                test.assertEqual(self.embeddings.cls_token.shape, (1, 1, 1024))
                test.assertEqual(self.embeddings.mask_token.shape, (1, 1, 1024))
                test.assertEqual(self.embeddings.register_tokens.shape, (1, 4, 1024))
                test.assertEqual(self.embeddings.patch_embeddings.weight.shape, (1024, 3, 16, 16))
                test.assertEqual(len(self.layer), 24)
                test.assertIsNotNone(self.layer[0].mlp.down_proj.bias)
                checked.append("weights")

            def to(self, *args, **kwargs):
                test.assertEqual(kwargs["device"].type, "cpu")
                test.assertEqual(kwargs["dtype"], torch.float32)
                return self

            def forward_fixture(self, pixels):
                test.assertEqual(pixels.shape, (1, 3, 224, 224))
                mean = np.array([.485, .456, .406])
                std = np.array([.229, .224, .225])
                np.testing.assert_allclose(pixels[0, :, 112, 112].numpy(),
                                           (np.array([164, 114, 69]) / 255 - mean) / std, atol=5e-7)
                np.testing.assert_allclose(pixels[0, :, 112, 0].numpy(), (128 / 255 - mean) / std, atol=5e-7)

                block = self.layer[0]
                block.norm1 = block.norm2 = block.layer_scale1 = block.layer_scale2 = nn.Identity()
                attn = block.attention
                attn.q_proj = attn.k_proj = attn.v_proj = attn.o_proj = nn.Identity()
                attn.heads, attn.head_dim = 2, 2
                x = torch.tensor([[[1., 4., 2., 3.], [5., 8., 6., 7.], [9., 10., 11., 12.]]], device="cpu")
                cos = torch.zeros((1, 2), device="cpu")
                sin = torch.ones((1, 2), device="cpu")
                expected_q = x.view(1, 3, 2, 2).transpose(1, 2).clone()
                expected_q[:, :, -1, 0] = -expected_q[:, :, -1, 1]
                expected_q[:, :, -1, 1] = x[:, -1, [0, 2]]
                attended = expected_q.transpose(1, 2).reshape_as(x)

                def attention(q, k, v):
                    torch.testing.assert_close(q, expected_q)
                    torch.testing.assert_close(k, expected_q)
                    torch.testing.assert_close(v, x.view(1, 3, 2, 2).transpose(1, 2))
                    return q

                block.mlp.up_proj = block.mlp.down_proj = nn.Identity()
                with mock.patch.object(functional, "scaled_dot_product_attention", side_effect=attention):
                    torch.testing.assert_close(block(x, cos, sin), x + attended + functional.gelu(x + attended))
                self.inv_freq = torch.tensor([1., .5], device="cpu")
                rope_cos, rope_sin = self._rope(32, 16, torch.device("cpu"), torch.float32)
                torch.testing.assert_close(rope_cos[0], torch.tensor([-1., 0., 1., 1.] * 2, device="cpu"), atol=1e-6, rtol=0)
                torch.testing.assert_close(rope_sin[0], torch.tensor([0., -1., 0., 0.] * 2, device="cpu"), atol=1e-6, rtol=0)
                self.embeddings = FixedTokens()
                self.layer = nn.ModuleList()
                self.norm = nn.Identity()
                return self.forward(pixels)

            def __call__(self, *args, **kwargs):
                if type(self).__name__ == "_DINOv3ViTL":
                    return self.forward_fixture(*args, **kwargs)
                return super().__call__(*args, **kwargs)

        frame = np.tile([200, 100, 10, 127], (8, 4, 1)).astype(np.uint8)
        with (torch.device("meta"), mock.patch.object(nn, "Module", FixtureModule),
              mock.patch.object(safe, "load_file", return_value=expected_state) as load,
              mock.patch.object(host_info, "resolve_runtime_device", return_value=("cpu", None)),
              mock.patch.object(setup_settings, "configured_gpu_device", return_value=None),
              mock.patch.object(torch.cuda, "is_available", return_value=False),
              mock.patch.object(torch, "get_num_threads", return_value=1),
              mock.patch.object(torch, "set_num_threads") as threads,
              mock.patch.object(torch.cuda, "empty_cache") as cache):
            emb, device = dircheck._compute_dinov3_embeddings([frame], Path("fixture.safetensors"), "cpu")
        np.testing.assert_allclose(emb, [[.6, .8, 0.]])
        self.assertEqual(device, "cpu")
        self.assertEqual(checked, ["weights"])
        load.assert_called_once_with("fixture.safetensors", device="cpu")
        threads.assert_called_once_with(1)
        cache.assert_not_called()

    def test_direction_embedding_cuda_preflight_checks_memory_before_reading_weights(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        import host_info
        import render_lock
        import setup_settings

        torch, _, _, safe = self.torch_modules()
        frame = np.zeros((8, 8, 4), dtype=np.uint8)
        with (mock.patch.object(torch, "device", return_value=SimpleNamespace(type="cuda")),
              mock.patch.object(torch.cuda, "is_available", return_value=True),
              mock.patch.object(torch.cuda, "device_count", return_value=2),
              mock.patch.object(torch.cuda, "mem_get_info", return_value=(1399 * 1048576, 4000 * 1048576)) as mem,
              mock.patch.object(torch.cuda, "empty_cache") as cache,
              mock.patch.object(host_info, "resolve_runtime_device", return_value=("cuda:1", 1)) as select,
              mock.patch.object(setup_settings, "configured_gpu_device", return_value="cuda:1"),
              mock.patch.object(render_lock, "render_lock", return_value=nullcontext()) as lock,
              mock.patch.object(safe, "load_file", side_effect=AssertionError("memory is checked first")) as load):
            with self.assertRaisesRegex(RuntimeError, "require 1400 MiB free VRAM"):
                dircheck._compute_dinov3_embeddings([frame], Path("fixture.safetensors"))
        select.assert_called_once_with("auto", cuda_count=2, configured="cuda:1")
        mem.assert_called_once_with(1)
        lock.assert_called_once()
        load.assert_not_called()
        cache.assert_called_once()


    def test_direction_embedding_releases_cuda_model_before_clearing_cache(self):
        from contextlib import nullcontext
        import weakref
        import host_info
        import render_lock
        import setup_settings

        torch, nn, _, safe = self.torch_modules()
        models = []

        class FixtureModule(nn.Module):
            def __init__(self):
                super().__init__()
                if type(self).__name__ == "_DINOv3ViTL":
                    models.append(weakref.ref(self))

            def load_state_dict(self, state, strict=True, assign=False):
                return None

            def to(self, *args, **kwargs):
                return self

            def __call__(self, pixels):
                return torch.from_numpy(np.array([[.6, .8]], dtype=np.float32))

        def clear_cache():
            self.assertEqual(len(models), 1)
            self.assertIsNone(models[0]())

        frame = np.zeros((8, 8, 4), dtype=np.uint8)
        with (torch.device("meta"),
              mock.patch.object(nn, "Module", FixtureModule),
              mock.patch.object(torch.Tensor, "to", new=lambda self, *args, **kwargs: self),
              mock.patch.object(torch.cuda, "is_available", return_value=True),
              mock.patch.object(torch.cuda, "device_count", return_value=1),
              mock.patch.object(torch.cuda, "mem_get_info", return_value=(1800 * 1048576, 4000 * 1048576)),
              mock.patch.object(torch.cuda, "empty_cache", side_effect=clear_cache) as cache,
              mock.patch.object(host_info, "resolve_runtime_device", return_value=("cuda:0", 0)),
              mock.patch.object(setup_settings, "configured_gpu_device", return_value=None),
              mock.patch.object(render_lock, "render_lock", return_value=nullcontext()),
              mock.patch.object(safe, "load_file", return_value={})):
            emb, device = dircheck._compute_dinov3_embeddings([frame], Path("fixture.safetensors"))
        np.testing.assert_allclose(emb, [[.6, .8]])
        self.assertEqual(device, "cuda:0")
        cache.assert_called_once()


if __name__ == "__main__":
    unittest.main()
