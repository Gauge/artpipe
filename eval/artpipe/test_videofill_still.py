import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.videofill import fixed_background, run, still_background


class StillFloorTests(unittest.TestCase):
    def take(self):
        y, x = np.indices((192, 384), dtype=np.float32)
        floor = np.stack((143 + 24 * np.sin(y / 21), 115 + x / 4, 80 + y / 3), axis=-1)
        film, edit = [], []
        for i in range(12):
            mask = np.zeros(x.shape, np.uint8)
            start = 22 + (i % 4) * 41
            mask[55:92, start:start + 32] = 255
            mask[68:117, 220:252] = 255
            truth = np.rint(floor * (1, 1.035, .98)[i % 3] + (0, 2, -2)[i % 3]).astype(np.uint8)
            film.append(np.where(mask[..., None] > 0, (196, 34, 28), truth).astype(np.uint8))
            edit.append(mask)
        film, edit = np.stack(film), np.stack(edit)
        recovered, reason = fixed_background.recover(film, edit, keep_floor=True)
        self.assertIsNone(reason)
        return film, recovered

    def test_one_still_fills_all_missing_visits_under_the_frames_exposures(self):
        film, recovered = self.take()
        prepared, reason = still_background.prepare(film, recovered)
        self.assertIsNone(reason)
        np.testing.assert_array_equal(prepared.hole, (recovered.donor[1] > 0).any(axis=0))
        self.assertGreater(int(prepared.hole.sum()), 100)
        source = np.full_like(prepared.image, (151, 96, 115))
        finished = still_background.assemble(film, recovered, prepared, source)
        for i, (gain, offset) in enumerate(recovered.recorded.exposure):
            expected = np.rint(source * gain + offset).astype(np.uint8)
            needs = recovered.donor[1][i] == 255
            np.testing.assert_array_equal(finished[i, needs], expected[needs])
        np.testing.assert_array_equal(finished[recovered.masks == 0], film[recovered.masks == 0])
        np.testing.assert_array_equal(still_background.stand_in(prepared)[~prepared.hole],
                                      prepared.image[~prepared.hole])

    def test_still_fill_rejects_a_changing_local_reflection_and_transparency(self):
        film, recovered = self.take()
        film[5, 70:105, 274:303] = np.minimum(film[5, 70:105, 274:303].astype(np.uint16) + 29, 255)
        one, reason = still_background.prepare(film, recovered)
        self.assertIsNone(one)
        self.assertIn("reflection", reason)
        rgba = np.concatenate((film, np.full(film.shape[:3] + (1,), 127, np.uint8)), axis=-1)
        self.assertEqual(still_background.prepare(rgba, recovered), (None, "still fill requires an opaque source"))

    def test_overlap_supplies_a_soft_join_without_replacing_recorded_pixels(self):
        film, recovered = self.take()
        prepared, _ = still_background.prepare(film, recovered)
        # Use a fully witnessed rim for this join check. The reuse test above
        # deliberately includes a wide region with no confirmed clear views.
        known = ~prepared.hole
        model_mask = still_background.model_mask(prepared)
        self.assertTrue(np.any(model_mask & known))
        painted = prepared.image.copy()
        painted[model_mask] = np.clip(painted[model_mask].astype(np.int16) + 14, 0, 255)
        joined = still_background.join(prepared, painted, known)
        np.testing.assert_array_equal(joined[~prepared.hole], prepared.image[~prepared.hole])
        self.assertTrue(np.any(joined[prepared.hole] != painted[prepared.hole]))
        crisp = still_background.assemble(film, recovered, prepared, painted)
        soft = still_background.assemble(film, recovered, prepared, painted, feather=True)
        clean = recovered.donor[1] == 0
        np.testing.assert_array_equal(soft[clean], crisp[clean])

    def test_visible_grain_only_changes_missing_visits(self):
        film, recovered = self.take()
        prepared, _ = still_background.prepare(film, recovered)
        rng = np.random.default_rng(51)
        flicker = rng.normal(0, 4, film.shape[:3] + (1,))
        noisy = np.clip(np.rint(film + flicker), 0, 255).astype(np.uint8)
        noise = still_background.grain_level(noisy, recovered, prepared)
        self.assertGreater(noise, still_background.VISIBLE_GRAIN)
        self.assertLess(noise, 4.5)
        paused = still_background.stand_in(prepared)
        dry = still_background.assemble(noisy, recovered, prepared, paused)
        quiet = still_background.assemble(noisy, recovered, prepared, paused, grain=0.5)
        wet = still_background.assemble(noisy, recovered, prepared, paused, grain=noise, seed=17)
        np.testing.assert_array_equal(quiet, dry)
        clean = recovered.donor[1] == 0
        np.testing.assert_array_equal(wet[clean], dry[clean])
        self.assertTrue(np.any(wet[~clean] != dry[~clean]))

    def test_a_good_still_is_rendered_once_and_a_bad_still_leaves_vace_the_old_recovery(self):
        film, recovered = self.take()
        step = {"seed": 17, "prompt": "Continue the same floor in even light."}

        def draw(options, folder, resolve, _render):
            self.assertEqual((options["engine"], options["method"], options["seed"]), ("klein", "fill", 17))
            source = resolve(options["input"])
            target = folder / "retouched.png"
            with Image.open(source) as opened:
                opened.save(target)
            return target

        with TemporaryDirectory() as folder, patch("repaint.run_repaint", side_effect=draw) as paint:
            with patch.object(still_background, "quality", side_effect=[{"ok": True, "reasons": []},
                                                                       {"ok": False, "reasons": ["visible rim"]}]):
                good, reused, report = still_background.complete(film, recovered, step, Path(folder)/"good", None, None)
                self.assertEqual(paint.call_count, 1)
                self.assertIs(reused, recovered)
                self.assertTrue(report["quality"]["ok"])
                np.testing.assert_array_equal(good[recovered.donor[1] == 0], recovered.donor[0][recovered.donor[1] == 0])
                rejected, reused, report = still_background.complete(film, recovered, step, Path(folder)/"bad", None, None)
                self.assertIsNone(rejected)
                self.assertIs(reused, recovered)
                self.assertEqual(report["reason"], "visible rim")

    def test_still_declines_local_light_before_drawing(self):
        film, recovered = self.take()
        film[5, 70:105, 274:303] = np.minimum(film[5, 70:105, 274:303].astype(np.uint16) + 29, 255)
        with patch("repaint.run_repaint") as paint:
            result, _, report = still_background.complete(film, recovered, {}, Path("unused"), None, None)
        paint.assert_not_called()
        self.assertIsNone(result)
        self.assertIn("reflection", report["reason"])

    def test_visible_border_on_an_assembled_frame_refuses_the_still(self):
        film, recovered = self.take()

        def draw(options, folder, resolve, _render):
            target = folder / "retouched.png"
            with Image.open(resolve(options["input"])) as opened:
                opened.save(target)
            return target

        border = {"visible_frames": [3], "ok": False}
        with TemporaryDirectory() as folder, patch("repaint.run_repaint", side_effect=draw), \
                patch.object(still_background, "quality", return_value={"ok": True, "reasons": []}), \
                patch.object(still_background.match, "tracked_border", return_value=border) as check:
            step = {"seed": 17, "prompt": "The floor continues."}
            result, reused, facts = still_background.complete(film, recovered, step, Path(folder) / "still", None, None)
        self.assertIsNone(result)
        self.assertIs(reused, recovered)
        self.assertEqual(facts["tracked_border"], border)
        self.assertIn("frame 3", facts["reason"])
        self.assertEqual(check.call_args.args[0].shape, film.shape)

    def test_rejected_border_uses_vace_and_explains_if_it_cannot_start(self):
        import registry

        film, recovered = self.take()
        facts = {"tracked_border": {"visible_frames": [3], "ok": False},
                 "reason": "the painted border still shows in frame 3"}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, masks = root / "source", root / "masks"
            source.mkdir()
            masks.mkdir()
            for i, (frame, mask) in enumerate(zip(film, recovered.masks, strict=True)):
                Image.fromarray(frame).save(source / f"{i:04d}.png")
                Image.fromarray(mask).save(masks / f"{i:04d}.png")
            step = registry.normalize({"kind": "videofill", "input": str(source), "mask_input": str(masks),
                                       "engine": "still", "reuse_background": True, "grow": 0,
                                       "prompt": "The floor continues."})
            with patch.object(still_background, "complete", return_value=(None, recovered, facts)), \
                    patch.object(run.video_clip, "write"):
                for unavailable in (False, True):
                    with self.subTest(unavailable=unavailable):
                        dest = root / str(unavailable)
                        dest.mkdir()
                        drawn = ({"method": "vace", "model_limit": []}, film)
                        error = FileNotFoundError("VACE weights") if unavailable else None
                        with patch.object(run, "paint", return_value=drawn, side_effect=error) as paint:
                            if unavailable:
                                with self.assertRaisesRegex(ValueError, r"frame 3.*install videofill"):
                                    run.run(step, dest, Path, None)
                            else:
                                run.run(step, dest, Path, None)
                        paint.assert_called_once()
                        report = json.loads((dest / "fill.json").read_text())
                        self.assertEqual(report["still"], {**facts, "used": False})
                        self.assertEqual(report["method"], "vace_failed" if unavailable else "vace")

    def test_still_join_flags_a_straight_boundary_shift_of_two_pixels(self):
        from capabilities.videofill import match

        source = np.full((96, 256, 3), 40, np.uint8)
        source[48:] = 120
        mask = np.zeros(source.shape[:2], np.uint8)
        mask[25:73, 65:190] = 255
        shifted = source.copy()
        shifted[48:50, 65:190] = 40
        self.assertTrue(match.line_breaks(source[None], source[None], mask[None], max_shift=1)["ok"])
        self.assertFalse(match.line_breaks(source[None], shifted[None], mask[None], max_shift=1)["ok"])

    def test_plan_lists_both_needed_engines_only_for_the_explicit_still_path(self):
        import steer

        job = {"kind": "videofill", "engine": "still", "reuse_background": True, "mask_input": "mask.png"}
        self.assertEqual(steer.resources([job]), ["comfy/wan", "comfy/klein"])
        self.assertEqual(steer.resources([{**job, "engine": "auto"}]), ["comfy/wan"])

    def test_actual_klein_nodes_are_preflighted_and_vace_evidence_cannot_warm_klein(self):
        import broker_runner
        import comfy_sandbox
        import model_profiles
        import repaint
        import steer
        from broker import Broker
        from capabilities.videofill import plan

        step = {"kind": "videofill", "id": "fill", "engine": "still", "seed": 17, "prompt": "The pale floor continues."}
        vace = {"1": {"class_type": "WanVaceToVideo", "inputs": {}}}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image, mask = root / "plate.png", root / "missing.png"
            Image.new("RGB", (128, 128), (123, 122, 118)).save(image)
            patch_area = Image.new("L", (128, 128))
            patch_area.paste(255, (33, 33, 76, 83))
            patch_area.save(mask)
            graphs = []

            def take(graph):
                graphs.append(graph)
                return image

            result = repaint.run_repaint(plan.repaint_step(step, image=image, mask=mask), root, Path, take)
            self.assertTrue(result.is_file())
            paste = json.loads((root / "paste.json").read_text())
            self.assertNotIn("fill", paste)
            actual = {node["class_type"] for node in graphs[0].values()}
            self.assertTrue({"DifferentialDiffusion", "SetLatentNoiseMask", "SplitSigmasDenoise"} <= actual)
            self.assertLessEqual(actual, set(steer.dependencies([step], model_profiles.locks())["nodes"]))

            still_job = broker_runner.estimate(step, graphs[0], root, None, model_profiles.locks)
            film_job = broker_runner.estimate(step, vace, root, None, model_profiles.locks)
            self.assertEqual(still_job["model"], "klein")
            self.assertTrue(still_job["weights"])
            device = {"name": "Test GPU", "vram_total": 8192 * 1024**2}
            photo_keys = comfy_sandbox.graph_keys(still_job, step, graphs[0], device, {})
            movie_keys = comfy_sandbox.graph_keys(film_job, step, vace, device, {})
            self.assertNotEqual(photo_keys[0], movie_keys[0])
            broker = Broker(root)
            with broker._db(True) as db:
                db.execute("INSERT INTO gpu_facts VALUES (?, ?, 7500, NULL)", movie_keys)
            with patch.dict(os.environ, {comfy_sandbox.FIRST_RUN_ENV: "1"}):
                self.assertTrue(comfy_sandbox.requires_probe(broker.graph_evidence(*photo_keys)))
                self.assertFalse(comfy_sandbox.requires_probe(broker.graph_evidence(*movie_keys)))

    def test_plan_timing_can_include_both_draws_and_video_retries(self):
        import job_timing
        import steer

        step = {"kind": "videofill", "id": "fill", "engine": "still", "reuse_background": True,
                "mask_input": "mask.png", "input": "clip.mp4", "retries": 0}
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            first = job_timing.estimate([step], steer.backend, home=home)["steps"][0]
            with_retry = job_timing.estimate([{**step, "retries": 1}], steer.backend, home=home)["steps"][0]
        parts = first["components"]
        self.assertEqual(first["seconds"], [parts["klein"][0], round(parts["klein"][1] + parts["vace_if_needed"][1], 3)])
        self.assertEqual(first["seconds"][0], with_retry["seconds"][0])
        self.assertGreater(with_retry["seconds"][1], first["seconds"][1])


if __name__ == "__main__":
    unittest.main()
