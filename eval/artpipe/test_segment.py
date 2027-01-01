"""Fast weight-free unit tests for the unified `segment` building block (block 4)."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import sys
import time
import tempfile
import unittest
from unittest import mock
from unittest.mock import MagicMock, Mock, mock_open, patch

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from capabilities.segment import plan as seg_plan  # noqa: E402
from capabilities.segment import run as seg_run  # noqa: E402
import element_crop  # noqa: E402
import registry  # noqa: E402
import segment  # noqa: E402
from startup_env import REPORTING_OFF  # noqa: E402
import worker_run  # noqa: E402,F401  (segment imports it late, where a test has replaced sys.flags)


class SegmentRuntimeTests(unittest.TestCase):
    def test_optional_rss_does_not_require_proc_or_resource(self):
        with (patch.object(segment, "open", create=True, side_effect=FileNotFoundError),
              patch.dict(sys.modules, {"resource": None})):
            self.assertIsNone(segment._rss_mib())

    def test_model_mask_size_checked_before_clipping(self):
        with self.assertRaisesRegex(ValueError, "mask size"):
            segment.select_instances([("item", [.9], [np.ones((2, 3), bool)])], fg=np.ones((5, 7), bool))

    def test_model_mask_must_fit_input(self):
        entry = {"image": str(self.first), "out": str(self.dest), "parts": {"item": {"prompt": "item"}}}
        with self.assertRaisesRegex(ValueError, "mask size"):
            segment.segment_batch([entry], predictor=lambda image, phrases: [
                ([.9], [np.ones((2, 3), bool)]) for _ in phrases])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.frames = self.root / "frames"
        self.frames.mkdir()
        self.dest = self.root / "out"
        self.dest.mkdir()
        self.first = self.frame("01.png", (7, 5))
        self.second = self.frame("02.png", (7, 5))

    def frame(self, name, size):
        path = self.frames / name
        Image.new("RGB", size).save(path)
        return path

    def execute(self, **fields):
        return seg_run.run(fields, self.dest, self.root.__truediv__, None)

    def assert_document(self, path, expected):
        raw = path.read_text()
        self.assertEqual(json.loads(raw), expected)
        self.assertEqual(raw, json.dumps(expected, indent=2) + "\n")

    def test_still_request_forwards_settings_and_preserves_runtime_metrics(self):
        result = {"parts_found": 1, "parts_requested": 1}
        stats = {"wall_s": .125}
        for fields, args in (
            ({}, dict(engine="sam3", threshold=.45, min_threshold=.15, mask_threshold=.5, mask_mode="hard",
                      overlap="over_under", clip_foreground="auto", feather=0, find_unnamed=False, instances=False,
                      min_unnamed_share=.01, device="auto", sam2_variant="large", dino_variant="mm_large")),
            (dict(engine="grounded_sam2", threshold=.68, min_threshold=.34, mask_threshold=.61, mask_mode="soft",
                  overlap="disjoint", clip_foreground="none", feather=2, unnamed=True, instances=True, min_unnamed_share=.08,
                  device="cpu", sam2_variant="small", dino_variant="swint"), None),
        ):
            with self.subTest(fields=fields), mock.patch.object(segment, "segment_batch",
                                                              return_value=([result.copy()], stats)) as batch:
                supplied = bool(fields)
                inputs = {"parts": {"core": "core"}}
                if supplied:
                    inputs.update(yaw=35., vocabulary=["ring"])
                path = self.execute(input="frames/01.png", **inputs, **fields)
                entry = {"image": str(self.first), "out": str(self.dest), "yaw": 0.0} | inputs
                if args is None:
                    args = {("find_unnamed" if key == "unnamed" else key): val for key, val in fields.items()}
                batch.assert_called_once_with([entry], **args, return_metrics=True, priority=1)
                self.assertEqual(path, self.dest / "parts.json")
                self.assert_document(path, {**result, "runtime": stats})
                normalized = segment.normalize_parts(inputs.get("parts"), inputs.get("vocabulary"))
                provenance = {key: args[key] for key in ("engine", "sam2_variant", "dino_variant",
                                                         "mask_mode", "overlap", "clip_foreground")}
                provenance.update(block="segment", input=str(self.first), support=segment.check_engine_support(
                    args["engine"], normalized, has_vocabulary=supplied, mask_mode=args["mask_mode"]))
                actual = json.loads((self.dest / "inputs.json").read_text())
                self.assertEqual(actual, provenance)
                self.assertEqual(seg_run.measure({}, path), {"has_parts": True, "parts_found": 1})

    def test_unsupported_request_reports_facts_before_running_backend(self):
        with mock.patch.object(segment, "segment_batch") as batch, self.assertRaises(ValueError) as error:
            self.execute(input="frames/01.png", engine="sam2", vocabulary=["wheel"])
        expected = segment.check_engine_support("sam2", [], has_vocabulary=True)
        self.assertEqual(str(error.exception), json.dumps(expected, separators=(",", ":")))
        batch.assert_not_called()

    def test_measure_distinguishes_missing_parts_from_an_empty_request(self):
        path = self.dest / "parts.json"
        for report, expected in (({}, True), ({"parts_found": 0, "parts_requested": 1}, False),
                                 ({"parts_found": 1, "parts_requested": 4}, True)):
            with self.subTest(report=report):
                path.write_text(json.dumps(report))
                self.assertEqual(seg_run.measure({}, path), {"has_parts": expected, "parts_found": report.get("parts_found", 0)})

    def test_tracking_validates_frame_sizes_boxes_and_grounded_results(self):
        with self.assertRaisesRegex(ValueError, "no PNG frames found"):
            self.execute(input="out", engine="sam2", parts={"fixed": {"box": [0, 0, 1, 1]}})
        extra = self.frame("03.png", (7, 6))
        with self.assertRaisesRegex(ValueError, "equal-size PNG frames"):
            self.execute(input="frames", engine="sam2", parts={"fixed": {"box": [0, 0, 1, 1]}})
        extra.unlink()
        with self.assertRaisesRegex(ValueError, "outside frame"):
            self.execute(input="frames", engine="sam2", parts={"outside": {"box": [2, 1, 6, 6]}})
        with (
            mock.patch.object(segment, "segment_image", return_value={"parts": [
                {"name": "gone", "found": False, "box": [0, 0, 1, 1]},
                {"name": "no_box", "found": True},
            ]}),
            self.assertRaisesRegex(
                ValueError,
                r"no valid first-frame boxes found to track for 'gone' \('gone'\), 'no_box' \('no box'\).*supply a first-frame 'box'",
            ),
        ):
            self.execute(input="frames", engine="grounded_sam2", parts={"gone": "gone", "no_box": "no box"})

    def test_words_only_tracking_passes_real_normalize_parts_without_empty_points(self):
        captured = {}

        def fake_batch(batch, **kwargs):
            captured["normalized"] = segment.normalize_parts(batch[0].get("parts"), batch[0].get("vocabulary"))
            return [{"parts": [{"name": "ball", "found": False}]}]

        with (
            mock.patch.object(segment, "segment_batch", side_effect=fake_batch),
            self.assertRaisesRegex(
                ValueError,
                r"no valid first-frame boxes found to track for 'ball' \('orange ball', 'ball'\).*min_threshold",
            ),
        ):
            self.execute(input="frames", engine="sam3", parts={"ball": "orange ball"}, track=True)
        self.assertEqual(len(captured["normalized"]), 1)
        self.assertEqual(captured["normalized"][0]["id"], "ball")
        self.assertEqual(captured["normalized"][0]["points"], [])
        self.assertEqual(captured["normalized"][0]["phrases"], ["orange ball", "ball"])

    def test_normalize_parts_handles_empty_point_and_phrase_lists(self):
        with self.assertRaisesRegex(ValueError, "points must be a non-empty list"):
            segment.normalize_parts({"ball": {"points": []}})
        with self.assertRaisesRegex(ValueError, "phrases must be a non-empty list"):
            segment.normalize_parts({"ball": []})
        with self.assertRaisesRegex(ValueError, "phrases must be a non-empty list"):
            segment.normalize_parts({"ball": {"phrases": []}})
        by_words = segment.normalize_parts({"ball": {"phrases": ["red ball"], "points": [], "negative_points": []}})
        self.assertEqual((by_words[0]["phrases"], by_words[0]["points"], by_words[0]["negative_points"]),
                         (["red ball", "ball"], [], []))
        by_box = segment.normalize_parts({"ball": {"box": [1, 2, 5, 6], "points": [], "phrases": []}})
        self.assertEqual((by_box[0]["box"], by_box[0]["points"], by_box[0]["phrases"]),
                         ([1.0, 2.0, 5.0, 6.0], [], []))

    def test_tracking_process_exports_labels_tracks_and_grounding_provenance(self):
        parts = {"fixed": {"box": [0, 0, 7, 5]}, "grounded": {"points": [[2, 2]], "prompt": "rim"},
                 "absent": "absent"}
        grounded_box = [1., 1., 4., 4.]
        names = ["fixed", "grounded"]
        boxes = [[0, 0, 7, 5], grounded_box]
        result = {"parts": [{"name": "grounded", "found": True, "box": grounded_box},
                            {"name": "absent", "found": False, "box": [0, 0, 1, 1]}]}
        a = Image.new("L", (7, 5))
        a.paste(128, (1, 2, 4, 4))
        b = Image.new("L", (7, 5))
        b.paste(255, (2, 3, 5, 5))
        empty = Image.new("L", a.size)

        def worker(argv, *, check, env):
            program, isolated, command, script, cfg_file, out_file = argv
            self.assertEqual((program, isolated, command), ("fixture-python", "-I", "-c"))
            self.assertTrue(check)
            self.assertEqual(env.pop("ARTPIPE_CALLERS").count('"pid"'), 1)     # the tracker ends with this process
            self.assertEqual(env, {"OFFLINE": "1", **REPORTING_OFF})
            self.assertEqual(Path(cfg_file).name, "track_in.json")
            self.assertEqual(Path(out_file).name, "track_out.json")
            cfg = json.loads(Path(cfg_file).read_text())
            self.assertEqual(cfg, dict(paths=paths, boxes=boxes, names=names, variant="large", device=backend,
                                       dest=str(self.dest)))
            with mock.patch.object(sys, "argv", [command, cfg_file, out_file]), mock.patch.object(sys, "path", sys.path.copy()):
                exec(script, {})

        for source, track, device, paths, backend in (
            ("frames", False, "auto", [str(self.first), str(self.second)], "cpu"),
            ("frames/01.png", True, "cpu", [str(self.first)], "cpu"),
            ("frames/01.png", True, "cuda", [str(self.first)], "cuda"),
        ):
            frames = [[a, b], [empty, a]][:len(paths)]
            with (
                self.subTest(source=source),
                mock.patch.object(segment, "segment_image", return_value=result) as ground,
                mock.patch.object(segment, "ml_python", return_value="fixture-python"),
                mock.patch.object(segment, "_worker_env", return_value={"OFFLINE": "1"}),
                mock.patch.object(segment, "_ensure_ml_sys_path"),
                mock.patch.object(segment, "track_frames_in_process", return_value=frames) as track_frames,
                mock.patch.object(seg_run.subprocess, "run", side_effect=worker),
            ):
                path = self.execute(input=source, engine="grounded_sam2", parts=parts, track=track, device=device)
                track_frames.assert_called_once_with(paths, boxes, segmenter="large", device=backend)
                args, kwargs = ground.call_args
                self.assertEqual(args[0], self.first)
                self.assertEqual(kwargs, dict(parts={"grounded": {"phrases": ["rim", "grounded"], "points": [[2., 2.]],
                                                                   "expand_phrases": False},
                                                     "absent": {"phrases": ["absent"],
                                                                "expand_phrases": False}},
                                              engine="grounded_sam2", threshold=.45, min_threshold=.15,
                                              sam2_variant="large", dino_variant="mm_large", device=device))
                expected_parts = [
                    dict(name="fixed", found=True, mask="masks/fixed.png", box=[1, 2, 4, 4],
                         area_px=6, area_share=.171429, layer=0, confidence=.9, method="track_sam2_large"),
                    dict(name="grounded", found=True, mask="masks/grounded.png", box=[2, 3, 5, 5],
                         area_px=6, area_share=.171429, layer=1, confidence=.9, method="track_sam2_large"),
                ]
                self.assertEqual(path, self.dest / "parts.json")
                self.assert_document(path, dict(schema="artpipe.segment/1", image=str(self.root / source),
                                                size=[7, 5], frames=len(paths), engine="grounded_sam2",
                                                sam2_variant="large", parts_requested=3, parts_found=2,
                                                layer_order=names, overlaps=[], parts=expected_parts, unnamed=[]))
                tracked = [
                    {"fixed": {"mask": "masks/fixed-0000.png", "bounds": [1, 2, 4, 4]},
                     "grounded": {"mask": "masks/grounded-0000.png", "bounds": [2, 3, 5, 5]}},
                    {"fixed": {"mask": "masks/fixed-0001.png", "bounds": None},
                     "grounded": {"mask": "masks/grounded-0001.png", "bounds": [1, 2, 4, 4]}},
                ]
                self.assert_document(self.dest / "tracks.json", dict(size=[7, 5], frames=tracked[:len(paths)]))
                support = segment.check_engine_support("grounded_sam2", segment.normalize_parts(parts), tracking=True)
                self.assert_document(self.dest / "inputs.json", dict(block="segment", engine="grounded_sam2",
                                                                     sam2_variant="large", track=True, support=support))
                labels = np.zeros((5, 7), np.uint8)
                labels[2:4, 1:4] = 1
                labels[3:5, 2:5] = 2
                with Image.open(self.dest / "labels.png") as image:
                    np.testing.assert_array_equal(image, labels)
                with Image.open(self.dest / "preview.png") as preview:
                    self.assertEqual(preview.mode, "RGB")
                    arr = np.asarray(preview)
                    self.assertEqual(arr.shape[:2], labels.shape)
                    c0 = tuple(arr[0, 0].tolist())
                    c1 = tuple(arr[2, 1].tolist())
                    c2 = tuple(arr[3, 2].tolist())
                    self.assertEqual(len({c0, c1, c2}), 3)

    def test_single_pixel_track_reports_full_area_share(self):
        frame = self.frame("tiny.png", (1, 1))

        def worker(argv, **_):
            (self.dest / "masks").mkdir()
            Image.new("L", (1, 1), 255).save(self.dest / "masks/pixel.png")
            Path(argv[-1]).write_text('[{"pixel": {"bounds": [0, 0, 1, 1]}}]')

        with (
            mock.patch.object(segment, "ml_python", return_value="fixture-python"),
            mock.patch.object(segment, "_worker_env", return_value={}),
            mock.patch.object(seg_run.subprocess, "run", side_effect=worker),
        ):
            result = self.execute(input=str(frame.relative_to(self.root)), engine="sam2", track=True,
                                  parts={"pixel": {"box": [0, 0, 1, 1]}})
        part, = json.loads(result.read_text())["parts"]
        self.assertEqual((part["area_px"], part["area_share"], part["box"]), (1, 1.0, [0, 0, 1, 1]))


class SegmentCapabilityAndPlanningTests(unittest.TestCase):
    def test_plan_names_the_parts_without_stratum(self):
        import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (32, 24)).save(root / "source.png")
            step = {"id": "pieces", "kind": "segment", "engine": "sam3", "input": "source.png",
                    "parts": {"known": {"stratum": "none"}, "outer-panel": "panel"}}
            with mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"):
                info = main.plan({"steps": [step]})
        note = info["selection_notes"]["pieces"]
        self.assertIn("outer-panel", note)
        self.assertIn("front, back or none", note)
        self.assertNotIn(" on known", note)

    def test_engine_descriptions_match_the_worker_reservations(self):
        engines = registry.PLUGINS["segment"]["engines"]
        self.assertEqual(
            {name: row["vram_mib"] for name, row in engines.items()},
            {name: row["vram_mib"] for name, row in segment.ENGINE_CAPABILITIES.items()},
        )

    def test_budgets_cover_measured_peak_and_context(self):
        engines = registry.PLUGINS["segment"]["engines"]
        for name, peak, margin in (
            ("grounded_sam2", 7502.5, 747.5),
            ("sam2", 1194.7, 705.3),
            ("florence2", 1808.4, 791.6),
            ("florence2_sam2", 2717.3, 1182.7),
            ("vlmsam", 9744.3, 1255.7),
            ("clipseg", 1199.1, 800.9),
        ):
            with self.subTest(engine=name):
                self.assertEqual(engines[name]["vram_mib"], peak + margin)
                self.assertEqual(segment.ENGINE_CAPABILITIES[name]["vram_mib"], peak + margin)
        self.assertGreaterEqual(registry.PLUGINS["segment"]["resources"]["ram_mib"], 7695.6 + 450)

    def test_plan_reports_engine_specific_mask_and_geometry_support(self):
        parts = segment.normalize_parts({"orb": {"points": [[2, 3]], "negative_points": [[9, 8]]}})
        sam = segment.check_engine_support("sam3", parts, mask_mode="soft", tracking=True)
        self.assertEqual(sam["applied"], {
            "points": {"support": "native"},
            "tracking": {"support": "emulated", "method": "sam3 frame-0 grounding into sam2.1 video memory"},
            "soft_mask": {"support": "native"},
        })
        unsupported = segment.check_engine_support("florence2", parts)
        self.assertEqual(unsupported["facts"], "engine 'florence2' does not support point prompts")
        self.assertEqual(unsupported["unsupported"], {"engine": "florence2", "field": "points"})
        vision = segment.check_engine_support("florence2", segment.normalize_parts(["red orb"]), mask_mode="soft")
        self.assertEqual(vision["applied"]["soft_mask"], {
            "support": "emulated", "method": "8x supersampled anti-aliased polygon rasterisation",
        })
        tracking = segment.check_engine_support("clipseg", parts, tracking=True)
        self.assertEqual(tracking["facts"], "engine 'clipseg' does not support multi-frame tracking")
        box = segment.check_engine_support("florence2", segment.normalize_parts({"orb": {"box": [1, 1, 5, 5]}}))
        self.assertEqual(box["unsupported"], {"engine": "florence2", "field": "box"})
        self.assertEqual(segment.ENGINE_CAPABILITIES["grounded_sam2"]["text_and_geometry"], "native")

    def test_normalize_assigns_default_ids_splits_points_and_preserves_explicit_parts(self):
        parts = segment.normalize_parts(
            [{"points": [[2, 3], [4, 5]], "point_labels": [1, 0], "negative_points": [[7, 8]]},
             {"id": "river_stone", "layer": 3}],
            vocabulary=["river_stone", "reeds", {"name": "bank", "prompt": "gravel"}],
        )
        self.assertEqual([p["id"] for p in parts], ["part_1", "river_stone", "reeds", "bank"])
        self.assertEqual(parts[0]["points"], [[2.0, 3.0]])
        self.assertEqual(parts[0]["negative_points"], [[4.0, 5.0], [7.0, 8.0]])
        self.assertEqual(parts[1]["phrases"], ["river stone"])
        self.assertEqual(parts[1]["layer"], 3)
        self.assertEqual([p["from_vocabulary"] for p in parts], [False, False, True, True])
        self.assertEqual(parts[3]["phrases"], ["gravel"])
        # Singular defaults to False regardless of language; explicit singular=True controls it.
        for desc in ("a red lantern", "eine rote Laterne", "赤いランタン"):
            self.assertFalse(segment.is_singular_phrase(desc, "p01", "left"))
            self.assertTrue(segment.is_singular_phrase(desc, "p01", "left", singular=True))

    def test_model_lookup_uses_runtime_models_and_checks_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            sam = runtime / "models" / "sam3"
            sam.mkdir(parents=True)
            weights = sam / "sam3.safetensors"
            weights.touch()
            code = runtime / "packages" / "sam3"
            (code / "sam3").mkdir(parents=True)
            (code / "sam3" / "model_builder.py").touch()
            with (patch.dict("os.environ", {"ARTPIPE_HOME": tmp, "ARTPIPE_EXTRA_MODELS": ""}),
                  patch.object(segment, "_runtime_home", return_value=runtime / "fallback")):
                self.assertEqual(segment.find_sam3_weights(), weights)
                self.assertEqual(segment.find_sam3_code(), code)
            pickle = runtime / "weights.pt"
            pickle.touch()
            with self.assertRaisesRegex(ValueError, "refusing pickle checkpoint weights.pt"):
                segment.find_sam3_weights(pickle)
            model = runtime / "unpacked"
            model.mkdir()
            index = model / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"layer": "shard.safetensors"}}), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                segment.find_model_dir("example", explicit=model)
            (model / "shard.safetensors").touch()
            self.assertEqual(segment.find_model_dir("example", explicit=model), model)
            index.unlink()
            (model / "model.safetensors").touch()
            self.assertEqual(segment.find_model_dir("example", explicit=model), model)
        self.assertEqual(segment.sam2_folder_name("tiny"), "sam2.1-hiera-tiny")

    def test_plugin_registered_and_domain_neutral(self):
        self.assertIn("segment", registry.PLUGINS)
        self.assertEqual(registry.ERRORS, {})
        code_low = (ROOT / "tools/artpipe/segment.py").read_text(encoding="utf-8").lower()
        for forbidden in ("bodice", "choker", "cel_anime", "photoreal", "toon_3d"):
            self.assertNotIn(forbidden, code_low)

    def test_unsupported_engine_requests_fail_at_plan_time_with_facts_and_alternatives(self):
        # Text-only part on sam2 (geometric-only engine) fails at planning with alternatives.
        with self.assertRaises(ValueError) as ctx1:
            seg_plan.validate({"input": "in.png", "engine": "sam2", "parts": {"sky": {"prompt": "blue sky"}}})
        err1 = json.loads(str(ctx1.exception))
        self.assertFalse(err1["ok"])
        self.assertEqual(err1["unsupported"], {"engine": "sam2", "field": "text"})
        alt_engines = {a["engine"] for a in err1["alternatives"]}
        self.assertTrue({"sam3", "grounded_sam2", "florence2_sam2"} <= alt_engines)

        # Point prompt on florence2 standalone fails at planning with alternatives.
        with self.assertRaises(ValueError) as ctx2:
            seg_plan.validate({"input": "in.png", "engine": "florence2", "parts": {"orb": {"points": [[32, 32]]}}})
        err2 = json.loads(str(ctx2.exception))
        self.assertEqual(err2["unsupported"], {"engine": "florence2", "field": "points"})
        self.assertIn("sam3", {a["engine"] for a in err2["alternatives"]})
        self.assertIn("sam2", {a["engine"] for a in err2["alternatives"]})

        # Multi-frame tracking on clipseg fails at planning.
        with self.assertRaises(ValueError) as ctx3:
            seg_plan.validate({"input": "frames_dir", "engine": "clipseg", "track": True, "parts": {"a": {"box": [0, 0, 10, 10]}}})
        err3 = json.loads(str(ctx3.exception))
        self.assertEqual(err3["unsupported"], {"engine": "clipseg", "field": "tracking"})

    def test_refuses_pickle_checkpoints(self):
        for bad in ("sam3.pt", "sam3.pth", "weights.bin", "model.ckpt", "model.pkl"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "safetensors") as rejected:
                    segment.find_sam3_weights(bad)
                self.assertEqual(str(rejected.exception),
                                 f"refusing pickle checkpoint {bad}; segment loads .safetensors only")
            with self.subTest(bad_dir=bad), self.assertRaisesRegex(ValueError, "safetensors"):
                segment.find_model_dir("any", explicit=bad)

    def test_worker_validates_tracking_digest_before_loading_model(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.safetensors"
            path.write_bytes(b"synthetic checkpoint")
            transformers = Mock()
            with (patch.dict(sys.modules, {"torch": Mock(), "transformers": transformers}),
                  patch("paths.runtime_path", return_value=path)):
                with self.assertRaisesRegex(ValueError, "SAM model digest mismatch: weights.safetensors"):
                    segment.track_frames_in_process([], [], verify_locks=[
                        {"path": "weights.safetensors", "sha256": "wrong"},
                    ])
            transformers.Sam2VideoModel.from_pretrained.assert_not_called()

    def test_worker_reports_exact_memory_units(self):
        with patch("builtins.open", mock_open(read_data="VmRSS: 6144 kB\nVmHWM: 10240 kB\n")):
            self.assertEqual(segment._rss_mib(), 10.0)
        torch = Mock()
        torch.cuda.mem_get_info.return_value = (3 * 1024**2, 8 * 1024**2)
        config = Mock()
        config.comfy.return_value = {"local": False}
        with (patch.dict(sys.modules, {"torch": torch, "art_config": config}),
              patch.object(segment.time, "monotonic", side_effect=[0, 1])):
            with self.assertRaisesRegex(TimeoutError, "only 3 MiB free, need 4"):
                segment.make_gpu_room(4, timeout=0)
        config.free_local_comfy.assert_not_called()

    def test_a_worker_touches_the_card_only_inside_its_lease(self):
        import types

        order, jobs = [], []

        @contextlib.contextmanager
        def lease(job, *_, **__):
            jobs.append(job)
            order.append("lease")
            yield {"usage": {}}, None, None, None
            order.append("lease ends")

        def entry(*_, **__):
            order.append("looked")
            yield
            order.append("masks written")
            return {}

        torch, runner = Mock(), Mock(on_gpu=True, device="cuda", load_seconds=0, _sam3_checkpoint_seconds=0)
        torch.cuda.max_memory_allocated.return_value = 0
        torch.cuda.mem_get_info.side_effect = lambda *_: order.append("card opened") or (2**40, 2**40)
        runner.vram_need_mib.return_value = 6000
        runner.close.side_effect = lambda: order.append("model gone")
        isolated = types.SimpleNamespace(flags=types.SimpleNamespace(isolated=1), path=sys.path, modules=sys.modules, platform=sys.platform, stderr=sys.stderr)
        for own, closed in ((True, ["card closed"]), (False, [])):
            order.clear()
            with (patch.dict(sys.modules, {"torch": torch, "broker_runner": Mock(gpu=lease)}),
                  patch("gpu_admission.physical_sample", return_value={"total_vram_mib": 16000}),
                  patch("host_info._physical_ram_mib", return_value=65536), patch.object(segment, "RAM_TURN", f"\0test-{os.getpid()}"),
                  patch("step_measure.peak"), patch.object(segment, "sys", isolated),
                  patch.object(segment, "_own_process", own),
                  patch.object(segment, "close_card", lambda: order.append("card closed") or True),
                  patch.object(segment, "_InsideWorkerEngine", return_value=runner),
                  patch.object(segment, "find_sam3_weights", return_value="w"),
                  patch.object(segment, "find_sam3_code", return_value="c"),
                  patch.object(segment, "_prepare_entry"), patch.object(segment, "_entry_steps", entry),
                  patch.object(segment, "make_gpu_room", lambda _: order.append("room"))):
                segment.segment_batch([{"image": "a.png", "out": "o"}] * 3)
                # The CPU thread may finish queued masks before the last GPU dispatch returns.
                self.assertEqual([event for event in order if event != "masks written"],
                                 ["lease", "room", *["looked"] * 3, "model gone", *closed, "lease ends"])
                self.assertEqual(order.count("masks written"), 3)
                order.clear()
                with patch.object(segment, "OPEN_ENTRIES", 2):       # a long batch finishes the first ones on the way
                    segment.segment_batch([{"image": "a.png", "out": "o"}] * 3)
            self.assertEqual(order, ["lease", "room", "looked", "looked", "masks written", "looked", "model gone", *closed, "lease ends", *["masks written"] * 2])
        self.assertEqual(jobs[0]["device_capacity"], {"total_vram_mib": 16000})

    def test_sam3_loads_before_the_grant_only_when_nobody_wants_the_card_and_memory_is_plentiful(self):
        import types
        import broker  # noqa: F401 - both loaded before `sys.flags` is replaced
        import broker_runner  # noqa: F401

        isolated = types.SimpleNamespace(flags=types.SimpleNamespace(isolated=1), path=sys.path, modules=sys.modules, platform=sys.platform, stderr=sys.stderr)
        for case, wanted, free, first in (
                ("free card", [False, False], 64000, "loaded"), ("card in use", [True], 64000, "lease"),
                ("memory short", [False], 12287, "lease"), ("memory unknown", [False, False], None, "loaded"),
                ("taken while this one waited for its turn", [False, True], 64000, "lease")):
            order = []

            @contextlib.contextmanager
            def lease(*_, **__):
                order.append("lease")
                yield {"usage": {}}, None, None, None

            torch, runner = Mock(), Mock(on_gpu=True, device="cuda", load_seconds=0, _sam3_checkpoint_seconds=0, _parked=None)
            torch.cuda.max_memory_allocated.return_value = 0
            runner.vram_need_mib.return_value = 6000
            runner.prepare_sam3.side_effect = lambda weights=True: order.append("copied" if weights else "imported")
            runner.load.side_effect = lambda: order.append("built")
            with (self.subTest(case), patch.dict(sys.modules, {"torch": torch, "broker_runner": Mock(gpu=lease)}),
                  patch("gpu_admission.physical_sample", return_value=None), patch("step_measure.peak"),
                  patch("host_info._physical_ram_mib", lambda available=False: free if available else 94000),
                  patch("broker.wanted", side_effect=wanted), patch.object(segment, "RAM_TURN", f"\0test-{os.getpid()}"),
                  patch.object(segment, "sys", isolated), patch.object(segment, "_InsideWorkerEngine", return_value=runner),
                  patch.object(segment, "find_sam3_weights", return_value="w"), patch.object(segment, "find_sam3_code", return_value="c"),
                  patch.object(segment, "_prepare_entry"), patch.object(segment, "_entry_steps", lambda *_, **__: iter([None])),
                  patch.object(segment, "_finished", lambda _: {}), patch.object(segment, "make_gpu_room")):
                _, metrics = segment.segment_batch([{"image": "a.png", "out": "o"}], return_metrics=True)
                self.assertEqual(order, ["copied", "lease", "built"] if first == "loaded" else ["imported", "lease", "built"])
                self.assertEqual(metrics.get("loaded_after_grant", False), first == "lease")

    def test_a_worker_waits_for_its_own_need_and_six_gigabytes_and_goes_on_after_the_limit(self):
        import host_info
        for total, free, limit, slept, note in (
                (94000, [9000, 9900, 9983, 9984], 300, 3, None),      # 3840 of its own + 6144
                (94000, [9000] * 9, 4, 4, "Went on after 4 s .* 9000 MiB available, 9984 MiB wanted"),
                (8000, [5000, 5900], 300, 1, None),                   # a quarter of a small machine
                (16000, [6000] * 31, 300, 30, "Went on after 30 s"),  # nobody gives any back, and the worker fits
                (16000, [5000] * 20 + [5300] * 31, 300, 50, "Went on after 50 s"),      # it was growing
                (16000, [4000] * 301, 300, 300, "Went on after 300 s"),                 # the worker itself does not fit
                (94000, [6000] * 301, 300, 300, "Went on after 300 s"),                 # a large machine keeps its 6 GB
                (94000, [None], 300, 0, None)):
            now, left = [0.0], list(free)
            with (self.subTest(total=total, limit=limit),
                  patch.object(host_info, "_physical_ram_mib", lambda available=False: left.pop(0) if available else total),
                  patch.object(segment.time, "monotonic", lambda: now[0]),
                  patch.object(segment.time, "sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)) as sleep,
                  patch("socket.socket"), patch("sys.stderr")):
                with segment.ram_turn(3840, limit) as facts:
                    self.assertEqual(sleep.call_count, slept)
            self.assertEqual(facts.get("memory_wait_seconds"), slept or None)
            self.assertRegex(facts["memory_note"], note) if note else self.assertNotIn("memory_note", facts)

    @unittest.skipUnless(sys.platform.startswith("linux"), "the turn is a Linux socket name")
    def test_two_workers_do_not_count_the_same_free_memory(self):
        with (patch("host_info._physical_ram_mib", return_value=2**20), patch("sys.stderr"),
              patch.object(segment, "RAM_TURN", f"\0test-{os.getpid()}")):      # a real worker may hold the real one
            with segment.ram_turn(100, 0) as first:
                with segment.ram_turn(100, 0) as second:
                    pass
            with segment.ram_turn(100, 0) as third:
                pass
        self.assertEqual((first, "memory_note" in second, third), ({}, True, {}))

    def test_sam3_uses_driver_capacity_before_entering_the_lease(self):
        import broker_runner  # noqa: F401 - loaded before `sys.flags` is replaced, which the import system reads
        import gpu_admission  # noqa: F401
        import lease_ram  # noqa: F401

        torch = Mock()
        runner = Mock(on_gpu=True, device="cuda", _sam3_weights=None)
        sample = {"total_vram_mib": 16303, "free_vram_mib": 14000}

        def admission(**callbacks):
            with callbacks["lease"]():
                self.fail("the refused fixture lease must never be entered")

        with (patch.dict(sys.modules, {"torch": torch}),
              patch.object(sys, "flags", Mock(isolated=True)),
              patch.object(segment, "_ensure_ml_sys_path"),
              patch.object(segment, "_InsideWorkerEngine", return_value=runner),
              patch.object(segment, "_prepare_entry"),
              patch.object(segment, "find_sam3_weights", return_value=Path("fixture.safetensors")),
              patch.object(segment, "find_sam3_code", return_value=Path("fixture")),
              patch.object(segment, "leased_segment", side_effect=admission),
              patch("gpu_admission.physical_sample", return_value=sample),
              patch("broker_runner.gpu", side_effect=BlockingIOError) as gpu,
              self.assertRaises(BlockingIOError)):
            segment.segment_batch([{"image": "fixture.png"}], engine="sam3")
        self.assertEqual(gpu.call_args.args[0]["device_capacity"], sample)
        self.assertEqual(torch.mock_calls, [])

    def test_grounded_loader_keeps_detector_and_segmenter_separate(self):
        transformers = Mock()
        detector = Path("fixtures/detector")
        segmenter = Path("fixtures/segmenter")
        with (patch.dict(sys.modules, {"torch": Mock(), "transformers": transformers}),
              patch.object(segment, "find_model_dir", side_effect=[detector, segmenter])):
            runner = segment._InsideWorkerEngine("grounded_sam2", device="cpu")
            runner.load()
        transformers.AutoModelForZeroShotObjectDetection.from_pretrained.assert_called_once_with(
            detector, local_files_only=True,
        )
        transformers.Sam2Model.from_pretrained.assert_called_once_with(segmenter, local_files_only=True)
        self.assertEqual(set(runner.models), {"dino_model", "dino_proc", "sam2_model", "sam2_proc"})

    def test_sam3_loader_installs_shims_and_maps_detector_and_tracker_weights(self):
        builder, processor, load_file = Mock(), Mock(), Mock()
        builder.return_value.load_state_dict.return_value = ([], [])
        weights, code = Path("fixtures/weights.safetensors"), Path("fixtures/source")
        detector, tracker = Mock(), Mock()
        load_file.return_value = {"detector.layer": detector, "tracker.layer": tracker, "unused": None}
        modules = {
            "torch": Mock(), "torch.overrides": Mock(TorchFunctionMode=self.Mode),
            "torchvision": Mock(), "sam3.model_builder": Mock(build_sam3_image_model=builder),
            "sam3.model.sam3_image_processor": Mock(Sam3Processor=processor),
            "safetensors.torch": Mock(load_file=load_file),
        }
        with (patch.dict(sys.modules, modules), patch.object(segment, "find_sam3_weights", return_value=weights),
              patch.object(segment, "find_sam3_code", return_value=code),
              patch.object(Path, "stat", return_value=Mock(st_size=1024)),
              patch("host_info._physical_ram_mib", return_value=8192),
              patch.object(segment, "install_sam3_shims") as shims):
            runner = segment._InsideWorkerEngine("sam3", device="cpu")
            runner.prepare_sam3()
            builder.assert_not_called()
            processor.assert_not_called()
            shims.assert_called_once_with(code)         # slow and without the card, so before the lease
            runner.load()
        load_file.assert_called_once_with(str(weights), device="cpu")
        builder.return_value.load_state_dict.assert_called_once_with({
            "layer": detector.clone.return_value, "inst_interactive_predictor.model.layer": tracker.clone.return_value,
        }, strict=False)
        self.assertIs(runner.models["sam3_proc"], processor.return_value)


    class Mode:
        """Stands in for torch.overrides.TorchFunctionMode."""

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def test_random_start_values_are_left_out_and_come_back_when_the_file_lacks_a_weight(self):
        asked = []

        def func(name, module="torch.nn.init"):
            def call(*args, **kwargs):
                asked.append(name)
                return name
            call.__name__ = name
            call.__module__ = module
            return call

        with patch.dict(sys.modules, {"torch": Mock(), "torch.overrides": Mock(TorchFunctionMode=self.Mode)}):
            call = segment.without_random_start().__torch_function__
        self.assertEqual(call(func("kaiming_uniform_"), (), (), {"tensor": "as it was"}), "as it was")
        self.assertEqual(call(func("normal_"), (), ("as it was", 0, 1)), "as it was")
        # The rejection sampler needs fresh draws even with the fast loader on.
        self.assertEqual(call(func("normal_", None), (), ("sample", 0, 1)), "normal_")
        self.assertEqual(call(func("zeros_"), (), ("tensor",)), "zeros_")          # fixed values are part of the model
        self.assertEqual(asked, ["normal_", "zeros_"])

        for missing, starts in (([], ["left out"]), (["inst_interactive_predictor.layer"], ["left out", "filled"])):
            state, seen = {"now": "filled"}, []

            @contextlib.contextmanager
            def unfilled():
                state["now"] = "left out"
                yield
                state["now"] = "filled"

            builder = Mock(side_effect=lambda **_: seen.append(state["now"]) or model)
            model = Mock()
            model.load_state_dict.return_value = (missing, [])
            modules = {"torch": Mock(), "torch.overrides": Mock(TorchFunctionMode=self.Mode), "torchvision": Mock(),
                       "sam3.model_builder": Mock(build_sam3_image_model=builder), "sam3.model.sam3_image_processor": Mock()}
            with (patch.dict(sys.modules, modules), patch.object(segment, "find_sam3_code", return_value=Path("fixtures/source")),
                  patch.object(segment, "find_sam3_weights", return_value=Path("w")), patch.object(segment, "install_sam3_shims"),
                  patch.object(segment, "without_random_start", unfilled), patch.object(segment._InsideWorkerEngine, "_sam3_state", return_value={})):
                segment._InsideWorkerEngine("sam3", device="cpu").load()
            self.assertEqual(seen, starts)

    def test_trunc_normal_on_stale_large_memory_finishes_within_time_limit_under_without_random_start(self):
        """Regression for the warm sam3 hang: trunc_normal_ rejection-sampling must not spin on stale large memory."""
        import subprocess

        py = segment.ml_python()
        if not py or not Path(py).is_file():
            self.skipTest("no ML python with torch installed")
        code = f"""
import sys
sys.path.insert(0, {str(Path(segment.__file__).resolve().parent)!r})
import torch
import segment
t = torch.full((64, 64), 100.0)
with segment.without_random_start():
    torch.nn.init.trunc_normal_(t, mean=0.0, std=0.02, a=-0.04, b=0.04)
assert torch.isfinite(t).all() and float(t.abs().max()) <= 0.041, float(t.abs().max())
print("ok")
"""
        env = segment._worker_env()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        done = subprocess.run([str(py), "-I", "-c", code], env=env, capture_output=True, text=True, timeout=15)
        if "No module named 'torch'" in done.stderr:
            self.skipTest("no ML python with torch installed")
        self.assertEqual(done.returncode, 0, done.stderr[-500:])
        self.assertEqual(done.stdout.strip(), "ok")

    def test_without_a_card_sam3_makes_its_tables_and_pinned_scales_in_main_memory(self):
        torch = Mock()
        with patch.dict(sys.modules, {"torch": torch, "torch.overrides": Mock(TorchFunctionMode=self.Mode)}):
            call = segment.without_card().__torch_function__
            zeros = Mock()
            for asked, given in (("cuda", "cpu"), ("cuda:0", "cpu"), ("cpu", "cpu")):
                call(zeros, (), ((1, 1),), {"device": asked})
                zeros.assert_called_with((1, 1), device=given)
            self.assertEqual(call(torch.Tensor.pin_memory, (), ("scale",)), "scale")
            torch.Tensor.pin_memory.assert_not_called()


class SegmentLayerOrderAndOverlapTests(unittest.TestCase):
    def test_identical_untyped_masks_are_kept_and_ask_once_at_the_overlap(self):
        arr = np.zeros((80, 90), bool)
        arr[11:60, 16:75] = True
        rgb = np.zeros((*arr.shape, 3), np.uint8)
        masks, questions = segment.measure_strata([({"name": n}, arr) for n in ("p1", "衣")], rgb)
        for mask in masks:
            np.testing.assert_array_equal(mask, arr)
        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0]["about"], ["p1", "衣"])
        self.assertEqual(questions[0]["at"], [16, 11, 75, 60])

    def test_where_depth_and_visible_edges_agree_the_near_mask_owns_overlap(self):
        a, b = np.zeros((100, 110), bool), np.zeros((100, 110), bool)
        a[14:75, 10:75] = True
        b[31:88, 45:96] = True
        rgb = np.zeros((*a.shape, 3), np.uint8)
        rgb[a], rgb[b] = (140, 22, 12), (30, 124, 155)
        depth = np.where(b, .8, np.where(a, .3, .1))
        masks, questions = segment.measure_strata([({"name": "a"}, a), ({"name": "b"}, b)], rgb, depth)
        self.assertEqual(questions, [])
        np.testing.assert_array_equal(masks[0], a & ~b)
        np.testing.assert_array_equal(masks[1], b)

    def test_select_instances_excludes_supersets_and_clips_partial_overlap(self):
        precise = np.zeros((12, 12), bool)
        precise[3:7, 3:7] = True
        broad = np.zeros_like(precise)
        broad[1:10, 1:10] = True
        foreground = np.zeros_like(precise)
        foreground[:, 4:] = True
        mask, probs, phrase, scores = segment.select_instances(
            [("orb", [.91, .75], [precise, broad], [precise * .875, broad * .75])],
            fg=foreground, return_soft=True,
        )
        self.assertEqual((phrase, scores), ("orb", [.91]))
        np.testing.assert_array_equal(mask, precise & foreground)
        np.testing.assert_array_equal(probs, mask.astype(np.float32) * .875)

    def test_same_sized_candidates_can_coexist_and_side_follows_yaw(self):
        left = np.zeros((10, 12), bool)
        left[2:6, 1:4] = True
        right = np.zeros_like(left)
        right[2:6, 8:11] = True
        larger = left.copy()
        larger[2:6, 1:6] = True
        mask, _, scores = segment.select_instances([("tiles", [.9, .8], [left, larger])])
        np.testing.assert_array_equal(mask, larger)
        self.assertEqual(scores, [.9, .8])
        candidates = [("knobs", [.9, .8], [left, right])]
        for yaw, expected, score in ((0, right, .8), (180, left, .9)):
            with self.subTest(yaw=yaw):
                mask, _, scores = segment.select_instances(candidates, side="left", yaw=yaw)
                np.testing.assert_array_equal(mask, expected)
                self.assertEqual(scores, [score])

    def _boxes(self, *spans, shape=(20, 60)):
        out = []
        for y0, y1, x0, x1 in spans:
            out.append(np.zeros(shape, bool))
            out[-1][y0:y1, x0:x1] = True
        return out

    def test_separate_instances_states_who_owns_a_pixel(self):
        a, b, group, repeat = self._boxes((5, 15, 5, 17), (5, 15, 15, 27), (5, 15, 5, 27), (6, 14, 6, 16))
        soft = lambda m, v: m.astype(np.float32) * v  # noqa: E731
        rows, facts = segment.separate_instances(a | b, [
            (.9, a, soft(a, .7)), (.8, b, soft(b, .95)), (.7, group, soft(group, .99)), (.6, repeat, soft(repeat, .99))])
        self.assertEqual([r["score"] for r in rows], [.9, .8])
        self.assertEqual(int((rows[0]["mask"] & rows[1]["mask"]).sum()), 0)
        self.assertTrue(rows[1]["mask"][5:15, 15:17].all())            # the higher probability owns the shared pixels
        self.assertEqual((facts["overlap_px"], facts["unassigned_px"]), (20, 0))
        self.assertEqual(sorted(d["reason"] for d in facts["dropped"]), ["group", "repeat"])

    def test_a_large_instance_holding_small_ones_of_the_same_name_stays(self):
        big, s1, s2 = self._boxes((0, 20, 0, 40), (2, 6, 2, 6), (2, 6, 30, 34))
        rows, _ = segment.separate_instances(big, [(.9, big, None), (.8, s1, None), (.7, s2, None)])
        self.assertEqual([int(r["mask"].sum()) for r in rows], [800])

    def test_instances_option_adds_files_and_changes_nothing_else(self):
        a, b = self._boxes((5, 15, 5, 17), (5, 15, 17, 27))
        found = [([.9, .8], [a, b], [a * np.float32(.9), b * np.float32(.9)])]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.new("RGB", (60, 20), (90, 120, 150)).save(tmp / "in.png")
            for legacy in (False, True):
                docs, files = [], []
                for on in (False, True):
                    out = tmp / f"{legacy}{on}"
                    parts = {"elements" if legacy else "parts": [{"id": "tile", "desc": "tile", "singular": False}]
                             if legacy else {"tile": {"phrases": ["tile"], "singular": False}}}
                    doc = segment.segment_batch([{"image": str(tmp / "in.png"), "out": str(out), **parts}], instances=on,
                                                clip_foreground="none", legacy_format=legacy, predictor=lambda im, ph: found)[0]
                    docs.append(doc)
                    files.append({str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*.png")})
                rows = [d["elements" if legacy else "parts"][0] for d in docs]
                self.assertEqual(len(rows[1].pop("instances")), 2)
                rows[1].pop("instance_facts")
                self.assertEqual(rows[0], rows[1])
                self.assertEqual(len(files[1]) - len(files[0]), 2)
                self.assertEqual(files[0], {k: files[1][k] for k in files[0]})

    def test_confidence_combines_detector_and_interior_sharpness(self):
        hard = np.array([[True, False]])
        soft = np.array([[.75, 1.0]])
        self.assertEqual(segment.calibrate_confidence([.4], soft, hard, engine="florence2_sam2"), .4919)
        self.assertEqual(segment.calibrate_confidence([.4], soft, np.zeros_like(hard)), 0.0)

    def test_mask_metrics_include_exact_threshold_and_disjoint_boundaries(self):
        mask = np.zeros((9, 9), np.uint8)
        mask[1, 1] = 128
        truth = mask.astype(bool)
        self.assertEqual(segment.boundary_f_score(mask, truth), 1.0)
        distant = np.zeros_like(truth)
        distant[-2, -2] = True
        self.assertEqual(segment.boundary_f_score(truth, distant), 0.0)
        self.assertEqual(segment.boundary_f_score(truth, np.zeros_like(truth)), 0.0)
        translucent = np.zeros_like(mask)
        translucent[1, 1], translucent[-2, -2] = 128, 127
        self.assertEqual(segment.boundary_f_score(truth, translucent), 1.0)
        self.assertEqual(segment.mask_iou(np.array([255, 0], np.uint8), np.array([.5, .5])), 1/3)

    def test_image_facts_include_neutral_boundary_and_exclude_transparent_pixels(self):
        pixels = np.array([[
            [224, 200, 200, 255], [70, 60, 50, 255], [255, 0, 0, 255], [255, 0, 0, 0],
        ]], dtype=np.uint8)
        self.assertEqual(segment.image_facts(pixels, grid_step=2), {"ink_paper_share": .6667, "pixel_grid": 2})

    def test_figure_mask_holes_are_optional(self):
        rgb = np.full((32, 32, 3), 230, np.uint8)
        rgb[4:28, 4:28] = (45, 90, 120)
        rgb[12:20, 12:20] = 230
        unfilled = segment.figure_mask(rgb)
        filled = segment.figure_mask(rgb, fill_holes=True)
        self.assertEqual((int(unfilled.sum()), int(filled.sum())), (512, 576))
        self.assertFalse(unfilled[16, 16])
        self.assertTrue(filled[16, 16])

    def test_empty_batch_needs_no_engine_and_can_return_zero_metrics(self):
        self.assertEqual(segment.segment_batch([]), [])
        self.assertEqual(segment.segment_batch([], return_metrics=True), (
            [], {"load_seconds": 0.0, "vram_peak_mib": 0.0, "rss_peak_mib": 0.0},
        ))

    def test_report_records_supplied_pixels_and_missing_parts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rgb = np.zeros((20, 16, 3), np.uint8)
            rgb[2:18, 2:14] = (50, 70, 55)
            image = root / "scene.png"
            Image.fromarray(rgb).save(image)
            mask = np.zeros((20, 16), np.uint8)
            mask[3:7, 5:11] = 255
            supplied = root / "supplied.png"
            Image.fromarray(mask).save(supplied)
            predictor = Mock(return_value=[([], [])])
            report = segment._process_entry({
                "image": image, "out": root / "result",
                "parts": {
                    "given": {"mask": str(supplied)},
                    "missing": {"phrases": ["stone"], "expand_phrases": False},
                },
            }, predictor=predictor, mask_mode="soft", find_unnamed=True)
            self.assertEqual(report["clip_foreground"], "auto")
            self.assertEqual((report["parts_requested"], report["parts_found"]), (2, 1))
            given, missing = report["parts"]
            self.assertEqual((given["method"], given["scores"], given["box"], given["area_px"], given["area_share"]),
                             ("supplied", [1.0], [5, 3, 11, 7], 24, .075))
            self.assertEqual((missing["found"], missing["mask"], missing["area_px"], missing["fg_share"]),
                             (False, None, 0, 0.0))
            self.assertEqual(predictor.call_args.args[1], ["stone"])
            self.assertTrue(report["unnamed"])

    def test_over_and_under_masks_keep_only_visible_overlay(self):
        over = np.zeros((20, 20), bool)
        over[3:13, 3:13] = True
        under = np.zeros_like(over)
        under[3:13, 8:18] = True
        items = [({"id": "p01", "stratum": "front"}, over), ({"id": "p02", "stratum": "back"}, under)]
        ordered = segment.separate_over_under(items)
        np.testing.assert_array_equal(ordered[0][1], over & ~under)
        np.testing.assert_array_equal(ordered[1][1], under)
        # Same English words without stratum do not silently carve.
        plain = [({"desc": "outer shell"}, over.copy()), ({"desc": "inner lining"}, under.copy())]
        untouched = segment.separate_over_under(plain)
        np.testing.assert_array_equal(untouched[0][1], over)
        np.testing.assert_array_equal(untouched[1][1], under)

    def test_report_distinguishes_rejected_vocabulary_and_preserved_enclosed_masks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "scene.png"
            Image.new("RGB", (12, 12), (128, 128, 128)).save(path)
            same = np.zeros((12, 12), bool)
            same[3:9, 3:9] = True
            other = np.zeros_like(same)
            other[:3, :3] = True
            subtle = np.zeros_like(same)
            subtle[-3:, -3:] = True
            result = segment.segment_image(
                path, root / "result", overlap="disjoint", clip_foreground="none", mask_mode="soft",
                parts={
                    "front": {"phrases": ["front"], "layer": 3, "expand_phrases": False},
                    "back": {"phrases": ["back"], "layer": 1, "expand_phrases": False},
                    "weak": {"phrases": ["weak"], "expand_phrases": False},
                }, vocabulary=["excluded", "subtle"],
                predictor=lambda image, phrases: [
                    ([.91], [same]), ([.8], [same]), ([.25], [same]), ([.17], [other]), ([.25], [subtle]),
                ],
            )
            front, back, weak, excluded, faint = result["parts"]
            self.assertEqual((front["area_px"], back["area_px"], back["overlapped"]), (36, 36, True))
            self.assertEqual((weak["found"], weak["dropped"], weak["area_share"]),
                             (False, "subthreshold duplicate of front", 0.0))
            self.assertEqual((excluded["found"], excluded["dropped"], excluded["area_share"]),
                             (False, "score 0.17", 0.0))
            self.assertEqual((faint["found"], faint["box"], faint["area_px"]), (True, [9, 9, 12, 12], 9))

    def test_close_but_disjoint_masks_and_same_colour_containment(self):
        whole = np.zeros((24, 24), bool)
        whole[3:13, 3:13] = True
        detail = np.zeros_like(whole)
        detail[3:8, 3:8] = True
        near = np.zeros_like(whole)
        near[4:10, 14:20] = True
        rgb = np.full((*whole.shape, 3), (80, 120, 160), np.uint8)
        retained = segment.sweep_vocabulary(
            {"panel": whole, "rivet": detail, "extension": near},
            {"panel": .9, "rivet": .8, "extension": .7}, whole.size,
            vocabulary=["panel", "rivet", "extension", "assembly"],
            rgb=rgb, height=24, families={"plates": ("panel", "extension")},
            part_inside=1.0, merged_renames=[("plates", .25, "assembly", "joined panels")],
        )
        self.assertEqual(retained["kept"], ["assembly"])
        self.assertEqual(retained["scores"], {"assembly": .9})
        self.assertEqual(retained["merged"], {"assembly": ["panel", "extension"]})
        self.assertEqual(retained["dropped"], {
            "rivet": "part of panel (same colour)",
            "extension": "merged into panel (touching, same colour)",
            "panel": "joined panels",
        })
        np.testing.assert_array_equal(retained["masks"]["assembly"], whole | near)
        unmerged = segment.sweep_vocabulary(
            {"panel": whole, "rivet": detail}, {"panel": .9, "rivet": .8}, whole.size,
            vocabulary=["panel", "rivet"], rgb=rgb, same_colour_de=0,
        )
        self.assertEqual(unmerged["kept"], ["panel", "rivet"])

    def test_infer_pairwise_recovers_a_part_inside_a_frame(self):
        frame = np.zeros((30, 30), bool)
        frame[4:26, 4:26] = True
        frame[8:22, 8:22] = False
        piece = np.zeros_like(frame)
        piece[8:22, 8:22] = True
        score, cue = segment.infer_pairwise_occlusion(frame, piece)
        reverse, reverse_cue = segment.infer_pairwise_occlusion(piece, frame)
        self.assertEqual((cue, reverse_cue), ("containment", "containment"))
        self.assertEqual((round(score, 4), round(reverse, 4)), (3.6, -3.6))

    def test_unnamed_regions_report_bottom_zone_and_matching_background(self):
        foreground = np.ones((20, 20), bool)
        claimed = foreground.copy()
        claimed[15:, 4:10] = False
        rgb = np.full((20, 20, 3), 128, np.uint8)
        region, = segment.unnamed_regions(
            foreground, [claimed], rgb, background=[128, 128, 128], anchor_points=[(5, 18)],
        )
        self.assertEqual(region, {
            "box": [4, 15, 10, 20], "share": .075, "where": "bottom", "at_hand": True,
            "colour": "#808080", "maybe": ["enclosed background"],
        })
        self.assertEqual(segment.unnamed_regions(foreground, [foreground]), [])

    def test_layer_order_uses_backdrop_contact_and_explicit_modifiers(self):
        self.assertFalse(hasattr(segment, "_has_over_modifier"))
        backdrop = np.zeros((40, 40), bool)
        backdrop[:24, :20] = True
        post = np.zeros_like(backdrop)
        post[15:30, 10:20] = True
        for base_spec, post_spec, visible, overlap_px, contact_px, score in (
            ({"id": "background", "desc": "backdrop"}, {"id": "post", "desc": "post"}, backdrop, 90, 173, 4.56),
            ({"id": "p01", "desc": "overdrive_gear"}, {"id": "p02", "desc": "underbarrel"}, backdrop, 90, 173, 4.56),
            ({"id": "p01", "stratum": "front"}, {"id": "p02", "stratum": "back"}, backdrop, 90, 173, 1.56),
            ({"id": "background", "stratum": "front"}, {"id": "post"}, backdrop & ~post, 0, 80, 3.7986),
            ({"id": "p01", "desc": "Rahmen", "stratum": "front"}, {"id": "p02", "desc": "柱"}, backdrop & ~post, 0, 80, 3.7986),
        ):
            with self.subTest(base=base_spec, post=post_spec, overlap=overlap_px):
                layers, relations = segment.infer_layer_order([(base_spec, visible), (post_spec, post)])
                self.assertEqual(layers, {base_spec["id"]: 0, post_spec["id"]: 1})
                self.assertEqual(relations, [{
                    "over": post_spec["id"], "under": base_spec["id"], "overlap_px": overlap_px,
                    "contact_px": contact_px, "score": score, "cue": "top_backdrop",
                }])

    def test_pair_order_touch_gap_scales_at_double_size(self):
        # 5-px gap at 1024 px is 10-px gap at 2048 px; both still detect containment (not disjoint)
        for side, gap in ((1024, 5), (2048, 10)):
            outer = np.zeros((side, side), bool)
            c = side // 2
            r_o, r_i = side // 10, side // 25
            outer[c - r_o:c + r_o, c - r_o:c + r_o] = True
            outer[c - r_i - gap:c + r_i + gap, c - r_i - gap:c + r_i + gap] = False
            inner = np.zeros((side, side), bool)
            inner[c - r_i:c + r_i, c - r_i:c + r_i] = True
            layers, _ = segment.infer_layer_order([({"id": "p01"}, outer), ({"id": "p02"}, inner)])
            self.assertEqual(layers, {"p01": 0, "p02": 1}, (side, gap))

    def test_layer_order_uses_explicit_layers_only_when_both_are_set(self):
        a = np.zeros((20, 20), bool)
        a[2:9, 2:9] = True
        b = np.zeros_like(a)
        b[5:12, 5:12] = True
        _, inferred = segment.infer_layer_order([({"id": "a", "layer": 4}, a), ({"id": "b"}, b)])
        self.assertTrue(all(relation["cue"] != "explicit_layer" for relation in inferred))
        layers, relations = segment.infer_layer_order([
            ({"id": "a", "layer": 4}, a), ({"id": "b", "layer": 1}, b),
        ])
        self.assertEqual(layers, {"a": 4, "b": 1})
        self.assertEqual((relations[0]["over"], relations[0]["under"], relations[0]["cue"], relations[0]["score"]),
                         ("a", "b", "explicit_layer", 10.0))

    def test_sam2_prediction_keeps_positive_and_negative_geometry(self):
        embedding, sizes = object(), object()
        mask = np.ones((4, 4), bool)
        fg = np.zeros_like(mask)
        fg[:, :2] = True
        image = Image.new("RGB", (4, 4))
        parts = segment.normalize_parts({
            "orb": {"box": [0, 0, 4, 4], "points": [[1, 1]], "negative_points": [[3, 3]]},
            "precut": {"mask": "precut.png"},
        })
        with patch.dict(sys.modules, {"torch": Mock()}):
            runner = segment._InsideWorkerEngine("sam2", device="cpu")
            with (patch.object(runner, "_sam2_embed", return_value=(embedding, sizes)),
                  patch.object(runner, "_sam2_predict_one", return_value=(mask, mask * .75, .84329)) as predict):
                detected, supplied = runner.predict_image(
                    image, parts, threshold=.45, min_threshold=.15, mask_threshold=.5, fg=fg,
                )
                minimal_fg = np.zeros_like(fg)
                minimal_fg[0, 0] = True
                mostly_outside, = runner.predict_image(image, parts[:1], fg=minimal_fg)
        self.assertEqual(len(predict.call_args_list), 2)
        self.assertEqual(predict.call_args.kwargs, {
            "box": [0., 0., 4., 4.], "pos_pts": [[1., 1.]], "neg_pts": [[3., 3.]],
        })
        self.assertEqual((detected["method"], detected["scores"]), ("sam2_box_points", [.8433]))
        np.testing.assert_array_equal(detected["hard"], fg)
        np.testing.assert_array_equal(detected["soft"], fg * .75)
        np.testing.assert_array_equal(mostly_outside["hard"], mask)
        self.assertEqual(supplied, {"part": parts[1], "supplied": True})

    def test_sam2_embedding_cache_and_label_forwarding(self):
        image = Image.new("RGB", (4, 4))
        processor, model = Mock(), Mock()
        pixels, sizes, box, points, labels = (Mock() for _ in range(5))
        processor.return_value = MagicMock()
        processor.return_value.to.return_value = {"pixel_values": pixels, "original_sizes": sizes}
        processor.return_value.__contains__.side_effect = {"input_boxes", "input_points", "input_labels"}.__contains__
        processor.return_value.__getitem__.side_effect = {
            "input_boxes": box, "input_points": points, "input_labels": labels,
        }.__getitem__
        logits = np.full((1, 4, 4), -4., dtype=np.float32)
        logits[0, :2, :2] = 4
        model.return_value.iou_scores.detach.return_value.cpu.return_value.float.return_value.numpy.return_value = (
            np.array([.75])
        )
        raw_logits = MagicMock()
        raw_logits.__getitem__.return_value.float.return_value.numpy.return_value = logits
        processor.post_process_masks.return_value = [raw_logits]
        with patch.dict(sys.modules, {"torch": MagicMock()}):
            runner = segment._InsideWorkerEngine("sam2", device="cpu")
            runner.models.update({"sam2_proc": processor, "sam2_model": model})
            embedding, original_sizes = runner._sam2_embed(image, image_key="one")
            self.assertEqual(runner._sam2_embed(image, image_key="one"), (embedding, original_sizes))
            model.get_image_embeddings.assert_called_once_with(pixels)
            hard, _, confidence = runner._sam2_predict_one(
                image, embedding, original_sizes, box=[0, 0, 2, 2], pos_pts=[[1, 1]], neg_pts=[[3, 3]],
            )
        self.assertEqual(confidence, .75)
        np.testing.assert_array_equal(hard, logits[0] > 0)
        self.assertEqual(processor.call_args.kwargs["input_labels"], [[[1, 0]]])
        model.assert_called_once_with(
            image_embeddings=embedding, multimask_output=True,
            input_boxes=box.to.return_value, input_points=points.to.return_value, input_labels=labels.to.return_value,
        )

    def test_worker_cli_forwards_job_options_and_writes_output(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder) / "job.json"
            result = Path(folder) / "result.json"
            job.write_text(json.dumps({
                "batch": [], "engine": "grounded_sam2", "threshold": .6, "min_threshold": .25,
                "device": "cpu", "priority": 1, "mask_mode": "soft", "dino_variant": "mm_tiny",
            }), encoding="utf-8")
            with (patch.object(sys, "argv", ["segment", "--worker-job", str(job), "--worker-out", str(result)]),
                  patch.object(segment, "segment_batch", return_value=([], {"load_seconds": 0.0})) as run):
                self.assertEqual(segment._worker_cli(), 0)
            self.assertEqual(run.call_args.args, ([],))
            self.assertEqual(run.call_args.kwargs["mask_mode"], "soft")
            self.assertEqual(run.call_args.kwargs["dino_variant"], "mm_tiny")
            self.assertEqual(json.loads(result.read_text(encoding="utf-8")),
                             {"results": [], "metrics": {"load_seconds": 0.0}})

    def test_sam3_uses_cached_text_and_falls_back_to_geometry(self):
        def tensor(values):
            result = MagicMock()
            result.detach.return_value.float.return_value.cpu.return_value.numpy.return_value = np.asarray(values)
            return result

        image = Image.new("RGB", (6, 6))
        left = np.zeros((6, 6), bool)
        left[1:3, 1:3] = True
        right = np.zeros_like(left)
        right[3:5, 3:5] = True
        processor = Mock()
        processor.set_image.return_value = {}
        good_probs = MagicMock()
        good_probs.__getitem__.return_value = tensor([left * .9, right * .8])
        missing_probs = MagicMock()
        missing_probs.__getitem__.return_value = tensor(np.empty((0, 6, 6)))
        tile_resp = {"scores": tensor([.91, .86]), "masks_logits": good_probs,
                     "boxes": tensor([[1, 1, 3, 3], [3, 3, 5, 5]])}
        processor.set_text_prompt.side_effect = [
            tile_resp,
            {"scores": tensor([]), "masks_logits": missing_probs, "boxes": tensor([])},
            tile_resp,
        ]
        model = Mock()
        model.predict_inst.return_value = (np.array([right * 8. - 4.]), np.array([.82347]), None)
        parts = segment.normalize_parts({
            "text": {"phrases": ["tile"], "expand_phrases": False},
            "negative_box": {"phrases": ["tile"], "negative_boxes": [[1, 1, 3, 3]], "expand_phrases": False},
            "missing": {"phrases": ["missing"], "points": [[3, 3]], "expand_phrases": False},
            "geometry": {"box": [3, 3, 5, 5], "points": [[3, 3]], "negative_points": [[1, 1]]},
            "precut": {"phrases": ["do not query"], "mask": "precut.png", "expand_phrases": False},
        })
        with patch.dict(sys.modules, {"torch": MagicMock()}):
            runner = segment._InsideWorkerEngine("sam3", device="cpu")
            runner.models.update({"sam3_model": model, "sam3_proc": processor})
            text, negative, fallback, geometry, supplied = runner.predict_image(image, parts, image_key="frame")
            again, = runner.predict_image(image, parts[:1], image_key="frame")

        processor.set_image.assert_called_once_with(image)
        # Within one call "tile" is queried once for both parts; between calls only image features stay cached.
        self.assertEqual([call.args[0] for call in processor.set_text_prompt.call_args_list], ["tile", "missing", "tile"])
        for row in (text, again):
            self.assertEqual((row["method"], row["scores"]), ("sam3_text", [.91, .86]))
            np.testing.assert_array_equal(row["hard"], left | right)
        self.assertEqual((negative["method"], negative["scores"]), ("sam3_text_box", [.86]))
        np.testing.assert_array_equal(negative["hard"], right)
        self.assertEqual((fallback["method"], fallback["scores"]), ("sam3_points", [.8235]))
        np.testing.assert_array_equal(fallback["hard"], right)
        self.assertEqual((geometry["method"], geometry["scores"]), ("sam3_box_points", [.8235]))
        np.testing.assert_array_equal(geometry["hard"], right)
        np.testing.assert_array_equal(model.predict_inst.call_args.kwargs["box"], [3, 3, 5, 5])
        np.testing.assert_array_equal(model.predict_inst.call_args.kwargs["point_coords"], [[3, 3], [1, 1]])
        np.testing.assert_array_equal(model.predict_inst.call_args.kwargs["point_labels"], [1, 0])
        self.assertEqual(supplied, {"part": parts[-1], "supplied": True})

    def test_grounded_sam2_chunks_text_and_weights_detector_box_overlap(self):
        class Batch(dict):
            input_ids = object()

            def to(self, device):
                return self

        image = Image.new("RGB", (10, 10))
        mask = np.zeros((10, 10), bool)
        mask[2:6, 2:5] = True
        boxes, scores = Mock(), Mock()
        boxes.cpu.return_value.tolist.return_value = [[2, 2, 5, 6]]
        scores.cpu.return_value.tolist.return_value = [.64]
        processor = Mock(return_value=Batch())
        processor.post_process_grounded_object_detection.return_value = [
            {"boxes": boxes, "scores": scores, "text_labels": ["tile"]},
        ]
        parts = segment.normalize_parts({
            "tile": {"phrases": ["tile"], "box": [2, 2, 6, 6], "expand_phrases": False},
            **{f"fixture{i}": {"phrases": [f"fixture{i}"], "expand_phrases": False} for i in range(16)},
            "geometry": {"box": [2, 2, 5, 6]},
            "precut": {"phrases": ["ignored"], "mask": "precut.png", "expand_phrases": False},
        })
        with patch.dict(sys.modules, {"torch": MagicMock()}):
            runner = segment._InsideWorkerEngine("grounded_sam2", device="cpu")
            runner.models.update({"dino_proc": processor, "dino_model": Mock()})
            with (patch.object(runner, "_sam2_embed", return_value=(object(), object())),
                  patch.object(runner, "_sam2_predict_one", return_value=(mask, mask * .9, .81)) as predict):
                detected, *misses, geometric, supplied = runner.predict_image(image, parts, image_key="still")
        self.assertEqual([len(call.kwargs["text"][0]) for call in processor.call_args_list], [16, 1])
        self.assertEqual(processor.call_args_list[-1].kwargs["text"], [["fixture15"]])
        self.assertEqual([call.kwargs["box"] for call in predict.call_args_list], [[2, 2, 5, 6]] * 2)
        self.assertTrue(all(row["hard"] is None for row in misses))
        self.assertEqual((detected["phrase"], detected["scores"]), ("tile", [.6638]))
        np.testing.assert_array_equal(detected["hard"], mask)
        self.assertEqual((geometric["method"], geometric["scores"]), ("sam2_geometry", [.81]))
        np.testing.assert_array_equal(geometric["soft"], mask * .9)
        self.assertEqual(supplied, {"part": parts[-1], "supplied": True})

    def test_vlmsam_uses_valid_boxes_and_points_in_image_coordinates(self):
        class Batch(dict):
            def to(self, device):
                return self

        image = Image.new("RGB", (20, 10))
        processor = Mock()
        processor.apply_chat_template.return_value = Batch(input_ids=np.array([[0, 1]]))
        processor.decode.return_value = json.dumps([
            {"name": "panel", "bbox_2d": [200, 100, 800, 900], "point_2d": [300, 200]},
            {"name": "thin", "bbox_2d": [500, 100, 520, 900]},
            {"bbox_2d": [0, 0, 1000, 1000]},
        ])
        model = Mock()
        model.generate.return_value = np.array([[0, 1, 2]])
        parts = segment.normalize_parts({
            "panel": {"phrases": ["main panel"], "expand_phrases": False},
            "thin": {"phrases": ["thin panel"], "expand_phrases": False},
        })
        mask = np.zeros((10, 20), bool)
        mask[1:9, 4:16] = True
        with patch.dict(sys.modules, {"torch": MagicMock()}):
            runner = segment._InsideWorkerEngine("vlmsam", device="cpu")
            runner.models.update({"vlm_proc": processor, "vlm_model": model})
            with (patch.object(runner, "_sam2_embed", return_value=(None, None)),
                  patch.object(runner, "_sam2_predict_one", return_value=(mask, mask * .875, .8)) as predict):
                panel, thin = runner.predict_image(image, parts)
        predict.assert_called_once_with(image, None, None, box=[4., 1., 16., 9.], pos_pts=[[6., 2.]], neg_pts=[])
        self.assertEqual((panel["phrase"], panel["method"], panel["scores"]), ("main panel", "vlmsam_text", [.72]))
        np.testing.assert_array_equal(panel["hard"], mask)
        self.assertEqual((thin["hard"], thin["soft"], thin["scores"]), (None, None, []))

    def test_a_part_not_found_is_named_with_what_to_try(self):
        parts = {"kettle": {"prompt": "copper kettle"}, "knife": {"phrases": ["bread knife"]}, "cup": "tea cup"}
        rows = [{"name": "kettle", "found": True, "mask": "masks/kettle.png"}, {"name": "knife", "found": False, "mask": None},
                {"name": "cup", "found": False, "mask": None}]
        report = {"parts": rows, "parts_requested": 3, "parts_found": 1}
        said = seg_run.not_found(parts, report, "clipseg")
        for words in ("clipseg did not find knife ('bread knife'), cup ('tea cup')", "1 of 3", "box", "engine=sam3"):
            self.assertIn(words, said)
        self.assertIn("engine=vlmsam", seg_run.not_found(parts, report, "sam3"))
        self.assertIsNone(seg_run.not_found(list(parts), report, "sam3"))
        self.assertIsNone(seg_run.not_found(parts, {**report, "parts": rows[:1]}, "sam3"))
        covered = {"name": "knife", "found": False, "mask": "masks/knife.png"}
        self.assertIsNone(seg_run.not_found(parts, {**report, "parts": [covered]}, "sam3"))

    def test_vlmsam_reads_each_row_alone(self):
        rows = segment.read_boxes(
            '[{"name": "coat", "bbox_2d": [1, 2, 3, 4], "point_2d": [2, 3]}, '
            '{"name": "boots", "bbox_2d": [5, 6, 7, 8], "point_2d": [6, 7)}, {"name": "hat", "bbox_2d": [1, 2')
        self.assertEqual(rows, [
            {"name": "coat", "bbox_2d": [1, 2, 3, 4], "point_2d": [2, 3]},
            {"name": "boots", "bbox_2d": [5., 6., 7., 8.], "point_2d": [6., 7.]}, {"name": "hat"}])
        self.assertEqual(segment.read_boxes("No such part."), [])

    def test_vlmsam_joins_all_pieces_of_a_part(self):
        class Batch(dict):
            def to(self, device):
                return self

        processor, model = Mock(), Mock()
        processor.apply_chat_template.return_value = Batch(input_ids=np.array([[0, 1]]))
        processor.decode.return_value = json.dumps([
            {"name": n, "bbox_2d": b} for n in ("boots", "nose")
            for b in ([100, 100, 300, 900], [600, 100, 800, 900])])
        model.generate.return_value = np.array([[0, 1, 2]])
        parts = segment.normalize_parts({"boots": {"prompt": "boots", "singular": False},
                                         "nose": {"prompt": "nose", "singular": True}})

        def predict(image, emb, sizes, box, pos_pts, neg_pts):
            mask = np.zeros((10, 20), bool)
            mask[int(box[1]):int(box[3]), int(box[0]):int(box[2])] = True
            return mask, mask * (.9 if box[0] < 10 else .7), .8 if box[0] < 10 else .6

        with patch.dict(sys.modules, {"torch": MagicMock()}):
            runner = segment._InsideWorkerEngine("vlmsam", device="cpu")
            runner.models.update({"vlm_proc": processor, "vlm_model": model})
            with (patch.object(runner, "_sam2_embed", return_value=(None, None)),
                  patch.object(runner, "_sam2_predict_one", side_effect=predict)):
                boots, nose = runner.predict_image(Image.new("RGB", (20, 10)), parts)
        self.assertEqual([int(r["hard"][5].sum()) for r in (boots, nose)], [8, 4])
        self.assertEqual((boots["scores"], nose["scores"]), ([.54], [.72]))

    def test_t_junction_and_containment_recover_true_layer_order(self):
        # Construct 3 overlapping geometric layers with NO containment between bar_v and bar_h:
        # Layer 0 (back): vertical pillar [20..108, 44..84]
        # Layer 1 (mid): horizontal beam [48..80, 16..112] crossing IN FRONT OF pillar (T-junction!)
        # Layer 2 (front): small circular rivet [58..70, 58..70] enclosed INSIDE beam (containment!)
        h, w = 128, 128
        pillar = np.zeros((h, w), dtype=bool)
        pillar[20:108, 44:84] = True
        beam = np.zeros((h, w), dtype=bool)
        beam[48:80, 16:112] = True
        rivet = np.zeros((h, w), dtype=bool)
        yy, xx = np.ogrid[:h, :w]
        rivet[(yy - 64) ** 2 + (xx - 64) ** 2 <= 36] = True

        # Visible masks after compositing pillar -> beam -> rivet:
        vis_pillar = pillar & ~beam
        vis_beam = beam & ~rivet
        vis_rivet = rivet.copy()

        items = [
            ({"id": "pillar", "desc": "vertical pillar"}, vis_pillar),
            ({"id": "beam", "desc": "horizontal beam"}, vis_beam),
            ({"id": "rivet", "desc": "small round rivet"}, vis_rivet),
        ]
        layers, rels = segment.infer_layer_order(items)
        self.assertLess(layers["pillar"], layers["beam"], f"expected pillar < beam, got {layers} ({rels})")
        self.assertLess(layers["beam"], layers["rivet"], f"expected beam < rivet, got {layers} ({rels})")
        acc = segment.layer_order_accuracy(layers, [("pillar", "beam"), ("beam", "rivet"), ("pillar", "rivet")])
        self.assertEqual(acc["accuracy"], 1.0)

    def test_scene_foreground_auto_preserves_top_border_sky(self):
        # Full-frame scene (blue sky at top, green grass at bottom) must NOT have sky clipped out by studio flood-fill.
        scene = np.zeros((96, 128, 4), dtype=np.uint8)
        scene[:48, :] = (130, 185, 240, 255)
        scene[48:, :] = (85, 150, 75, 255)
        fg, alpha_f = segment.resolve_foreground_mask(scene, mode="auto")
        self.assertIsNone(fg)
        self.assertIsNone(alpha_f)

        # Studio backdrop (all 4 borders uniform light grey, subject in center) DOES clip backdrop in auto mode.
        studio = np.full((96, 128, 4), (230, 230, 230, 255), dtype=np.uint8)
        studio[24:72, 36:92] = (190, 50, 55, 255)
        fg_s, _ = segment.resolve_foreground_mask(studio, mode="auto")
        self.assertIsNotNone(fg_s)
        self.assertTrue(bool(fg_s[48, 64]))
        self.assertFalse(bool(fg_s[2, 2]))

    def test_soft_vs_hard_masks_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            im = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.ellipse((16, 16, 80, 80), fill=(70, 150, 220, 255))
            d.ellipse((36, 36, 60, 60), fill=(245, 205, 65, 255))
            img_path = tmp_p / "orb.png"
            im.save(img_path)

            yy, xx = np.ogrid[:96, :96]
            d_outer = np.sqrt((yy - 48) ** 2 + (xx - 48) ** 2)
            p_outer = np.clip(1.0 / (1.0 + np.exp((d_outer - 32.0) * 1.2)), 0.0, 1.0).astype(np.float32)
            p_inner = np.clip(1.0 / (1.0 + np.exp((d_outer - 12.0) * 1.5)), 0.0, 1.0).astype(np.float32)

            def fake_pred(_pil, phrases):
                out = []
                for ph in phrases:
                    if "inner" in ph:
                        out.append(([0.91], [p_inner > 0.5], [p_inner]))
                    else:
                        out.append(([0.88], [p_outer > 0.5], [p_outer]))
                return out

            rep_soft = segment.segment_image(
                img_path,
                tmp_p / "soft_out",
                parts={"outer": "outer ring", "inner": "inner core"},
                mask_mode="soft",
                overlap="disjoint",
                predictor=fake_pred,
            )
            self.assertEqual(rep_soft["parts_found"], 2)
            self.assertEqual(rep_soft["layer_order"], ["outer", "inner"])
            m_soft = np.asarray(Image.open(tmp_p / "soft_out" / rep_soft["parts"][0]["mask"]), dtype=np.uint8)
            # Soft mask contains intermediate fractional edge bytes strictly between 0 and 255.
            self.assertTrue(bool(((m_soft > 0) & (m_soft < 255)).any()))

            rep_hard = segment.segment_image(
                img_path,
                tmp_p / "hard_out",
                parts={"outer": "outer ring", "inner": "inner core"},
                mask_mode="hard",
                overlap="disjoint",
                predictor=fake_pred,
            )
            m_hard = np.asarray(Image.open(tmp_p / "hard_out" / rep_hard["parts"][0]["mask"]), dtype=np.uint8)
            self.assertTrue(set(np.unique(m_hard).tolist()) <= {0, 255})
            raw_labels = np.asarray(Image.open(tmp_p / "hard_out" / "labels.png"), dtype=np.uint8)
            self.assertEqual(set(np.unique(raw_labels).tolist()), {0, 1, 2})
            with Image.open(tmp_p / "hard_out" / "preview.png") as preview:
                self.assertEqual(preview.mode, "RGB")
                rgb = np.asarray(preview, dtype=np.int16)
                c0 = rgb[raw_labels == 0].mean(axis=0)
                c1 = rgb[raw_labels == 1].mean(axis=0)
                c2 = rgb[raw_labels == 2].mean(axis=0)
                self.assertGreater(float(np.abs(c1 - c0).sum()), 80.0)
                self.assertGreater(float(np.abs(c2 - c0).sum()), 80.0)
                self.assertGreater(float(np.abs(c1 - c2).sum()), 80.0)

    def test_route_and_guide_name_segment_preview(self):
        import main
        import steer

        route = steer.route("segment", main.KINDS, main.ROUTE)
        self.assertIn("@asset/preview.png", route["outputs"])
        self.assertIn("preview.png", route["bundle"]["asset"])
        guide = (ROOT / "docs/artpipe/kinds/segment.md").read_text(encoding="utf-8")
        self.assertIn("preview.png", guide)

    def test_vocabulary_sweep_and_element_crop_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            im = Image.new("RGB", (128, 128), (235, 235, 235))
            ImageDraw.Draw(im).rectangle((32, 32, 96, 96), fill=(200, 60, 55))
            img_path = tmp_p / "box.png"
            im.save(img_path)

            sq = np.zeros((128, 128), dtype=bool)
            sq[32:97, 32:97] = True
            fake_pred = lambda _pil, phs: [([0.89] if "panel" in p else [0.05], [sq] if "panel" in p else [np.zeros_like(sq)]) for p in phs]

            rep = segment.segment_image(
                img_path,
                tmp_p / "vocab_out",
                vocabulary=["red panel", "absent wheel"],
                unnamed=True,
                predictor=fake_pred,
            )
            found_names = [p["name"] for p in rep["parts"] if p["found"]]
            self.assertEqual(found_names, ["red panel"])

            # Verify `element_crop` accepts `element` directly and crops/pastes with 0 outside-mask change.
            job = {
                "kind": "edit",
                "input": str(img_path),
                "element": "red panel",
                "crop_context": 0.25,
                "feather": 0,
                "_predictor": fake_pred,
            }
            element_crop.validate({k: v for k, v in job.items() if not k.startswith("_")})

            def fake_inner(sub_job, folder, res_fn, _render):
                with Image.open(res_fn(sub_job["input"])) as cropped:
                    arr = np.asarray(cropped.convert("RGB")).copy()
                arr[:, :] = (60, 140, 210)
                out_p = Path(folder) / "edited.png"
                Image.fromarray(arr, "RGB").save(out_p)
                return out_p

            out_img = element_crop.run(job, tmp_p / "crop_run", lambda p: Path(p), None, fake_inner, "out.png")
            after = np.asarray(Image.open(out_img).convert("RGB"))
            before = np.asarray(im)
            self.assertEqual(int(np.abs(after[~sq].astype(int) - before[~sq].astype(int)).max()), 0)
            self.assertGreater(float(np.abs(after[sq].astype(int) - before[sq].astype(int)).mean()), 80.0)

    def test_border_complexity_ownership_and_closed_wire_fill_and_pixel_grid(self):
        # 1. Spiky foreground silhouette occluding smooth background shape -> border_ownership places spiky over smooth.
        h, w = 160, 160
        smooth_bg = np.zeros((h, w), dtype=bool)
        smooth_bg[24:136, 20:96] = True
        spiky_fg = np.zeros((h, w), dtype=bool)
        spiky_fg[36:124, 84:140] = True
        for row in range(38, 122, 8):
            spiky_fg[row:row + 3, 66:86] = True
            spiky_fg[row:row + 3, 138:152] = True
        vis_smooth = smooth_bg & ~spiky_fg
        layers, rels = segment.infer_layer_order([({"id": "smooth"}, vis_smooth), ({"id": "spiky"}, spiky_fg)])
        self.assertLess(layers["smooth"], layers["spiky"], f"expected smooth < spiky, got {layers} ({rels})")

        # 2. Hollow 2-px closed perimeter wire in _pick_sam_candidate fills interior unless negative point is inside hole.
        logits = np.full((3, 64, 64), -6.0, dtype=np.float32)
        logits[0, 16:48, 16:48] = 6.0
        logits[0, 18:46, 18:46] = -6.0  # hollow 2-px wire!
        hard_filled, _, _ = segment._pick_sam_candidate(logits, np.array([0.85, 0.2, 0.1]), box=[15, 15, 49, 49])
        self.assertTrue(bool(hard_filled[32, 32]))
        hard_ring, _, _ = segment._pick_sam_candidate(
            logits, np.array([0.85, 0.2, 0.1]), box=[15, 15, 49, 49], neg_pts=[[32, 32]]
        )
        self.assertFalse(bool(hard_ring[32, 32]))

        # 3. Nearest-neighbour 4x4 pixel-art grid auto-detection & snapping.
        import pixel_layers

        small = np.random.default_rng(3).integers(0, 4, (32, 32))
        upscaled = np.repeat(np.repeat(np.array([[40, 50, 60], [220, 90, 60], [250, 210, 70], [90, 160, 80]], np.uint8)[small], 4, axis=0), 4, axis=1)
        style = pixel_layers.measured(upscaled)
        self.assertEqual(style["grid_size"], 4)
        jagged = np.zeros((128, 128), dtype=bool)
        jagged[16:32, 16:32] = True
        jagged[16, 32] = True  # single stray sub-block pixel
        snapped = segment._snap_mask_to_grid(jagged, style)
        self.assertFalse(bool(snapped[16, 32]))
        self.assertTrue(bool(snapped[16, 16]))

    def test_input_modes_load_as_8bit_rgba(self):
        # 16-bit greyscale must scale (Pillow's convert("RGBA") saturates it to white) and palettes keep alpha.
        with tempfile.TemporaryDirectory() as tmp:
            g16 = Path(tmp) / "g16.png"
            Image.fromarray(np.linspace(0, 65535, 32 * 32).reshape(32, 32).astype(np.uint16)).save(g16)
            a = segment.load_rgba8(g16)
            self.assertEqual(a.shape, (32, 32, 4))
            self.assertLess(float((a[..., 0] == 255).mean()), 0.01)
            self.assertEqual(int(a[0, 0, 0]), 0)
            pal = Path(tmp) / "p.png"
            im = Image.fromarray((np.arange(32 * 32).reshape(32, 32) % 3).astype(np.uint8), "P")
            im.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0] + [0] * 759)
            im.info["transparency"] = 0
            im.save(pal)
            b = segment.load_rgba8(pal)
            self.assertEqual((int(b[..., 3].min()), int(b[..., 3].max())), (0, 255))
            rgb = Path(tmp) / "rgb.png"
            Image.fromarray(np.full((8, 8, 3), 77, np.uint8)).save(rgb)
            self.assertTrue(np.array_equal(segment.load_rgba8(rgb), np.asarray(Image.open(rgb).convert("RGBA"))))

    def test_image_facts_flag_ink_on_paper(self):
        paper = np.full((40, 40, 4), (248, 246, 240, 255), np.uint8)
        paper[10:30, 10] = (20, 20, 24, 255)
        paper[10, 10:30] = (20, 20, 24, 255)
        self.assertGreater(segment.image_facts(paper)["ink_paper_share"], 0.95)
        colour = np.zeros((40, 40, 4), np.uint8)
        colour[..., :3] = (60, 140, 200)
        colour[..., 3] = 255
        self.assertEqual(segment.image_facts(colour, grid_step=4), {"ink_paper_share": 0.0, "pixel_grid": 4})
        edges = np.array([[(70, 70, 70, 255), (71, 71, 71, 255), (220, 220, 220, 0)]], dtype=np.uint8)
        self.assertEqual(segment.image_facts(edges), {"ink_paper_share": 0.5, "pixel_grid": 1})

    def test_bench_suite_planted_defects_smoke(self):
        sys.path.insert(0, str(ROOT / "eval/artpipe"))
        from blocks.segment import build_cases, suite  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cdir = tmp_p / "cases" / "smoke_case"
            canvas = np.full((128, 128, 4), (240, 240, 240, 255), dtype=np.uint8)
            p1 = np.zeros((128, 128, 4), dtype=np.uint8)
            p1[20:108, 20:92] = (70, 120, 190, 255)
            p2 = np.zeros((128, 128, 4), dtype=np.uint8)
            p2[44:88, 60:112] = (210, 85, 65, 255)
            p3 = np.zeros((128, 128, 4), dtype=np.uint8)
            p3[54:62, 74:82] = (245, 210, 60, 255)  # 64 px / 16384 = 0.39% (< 0.5% small part)
            case = build_cases._assemble_layered_case(
                cdir,
                "smoke_case",
                "flat_vector",
                "object",
                canvas,
                [
                    {"id": "panel", "prompt": "blue panel", "phrases": ["blue panel"], "rgba": p1, "tags": ["occluded_part"]},
                    {"id": "flap", "prompt": "red flap", "phrases": ["red flap"], "rgba": p2, "tags": ["occluded_part"]},
                    {"id": "stud", "prompt": "yellow stud", "phrases": ["stud"], "rgba": p3, "tags": ["small_part"]},
                ],
                absent_prompts=["wheel"],
                extra_tags=["small_part", "occluded_part"],
            )
            case["image"] = str(tmp_p / case["image"])
            case["masks"] = {k: str(tmp_p / v) for k, v in case["masks"].items()}
            case["files"] = {k: str(tmp_p / v) for k, v in case["files"].items()}
            for target in ("part_iou_ge_1pct", "small_part_iou", "boundary_f_score", "layer_order_acc", "false_parts"):
                res = suite._run_planted_defect(
                    {"case": case["id"], "variant": f"planted_{target}", "params": {"target_check": target, "severity": "subtle"}},
                    case,
                )
                by_name = {c["name"]: c for c in res["checks"]}
                self.assertIn(target, by_name)
                if by_name[target]["op"] == ">=":
                    self.assertLess(by_name[target]["value"], suite.LIMITS[target])
                else:
                    self.assertGreater(by_name[target]["value"], suite.LIMITS[target])


if __name__ == "__main__":
    unittest.main()
