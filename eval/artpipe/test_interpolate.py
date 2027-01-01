"""Timing and registration. Set ARTPIPE_TEST_RIFE=1 for real CPU network accuracy."""

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import interpolate
import main
import rife_worker
import runs
import steer
import vid2sheet


class InterpolateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.src = self.root / "frames"
        self.src.mkdir()

    def square(self, x, i):
        im = Image.new("RGBA", (125, 93), (0, 255, 0, 0))
        im.paste((255, 64, 32, 192), (x, 28, x + 32, 60))
        path = self.src / f"{i:04d}.png"
        im.save(path)
        return path

    def test_frame_folder_playback_sets_the_interpolation_clock_and_anchor(self):
        self.square(20, 0)
        self.square(36, 1)
        (self.src / "playback.json").write_text(json.dumps({"fps": 12, "loop": True, "pivot": [0.25, 0.75],
                                                          "blend": "additive-src-alpha"}), encoding="utf-8")
        dest = self.root / "result"
        dest.mkdir()
        with (mock.patch.object(interpolate, "rife_status", return_value={"rife_installed": True}),
              mock.patch.object(interpolate, "subprocess") as worker):
            worker.run.return_value.returncode = 0
            result = interpolate.interpolate({"input": str(self.src), "multiplier": 2}, dest, Path, None)
        config = json.loads(worker.run.call_args.kwargs["input"])
        doc = json.loads(result.read_text(encoding="utf-8"))
        self.assertEqual(doc["fps"], 24)
        self.assertEqual(doc["anchor"], [31, 70])
        self.assertEqual(doc["blend"], "additive-src-alpha")
        self.assertTrue(doc["loop"])
        self.assertEqual(config["count"], 4)

    def test_endpoint_timing_and_loop_direction(self):
        paths = [self.square(x, i) for i, x in enumerate((20, 28, 36))]
        for loop, count in ((False, 7), (True, 9)):
            out = self.root / str(loop)
            out.mkdir()
            calls = []

            def predict(a, b, t):
                calls.append((a.getbbox()[0], b.getbbox()[0], t))
                return a

            _, ratio = interpolate.rates({"multiplier": 3}, 12)
            self.assertEqual(interpolate.frame_count(len(paths), ratio, loop), count)
            rife_worker.generate(paths, out, count, loop, predict)
            pairs = [(20, 28), (28, 36)] + ([(36, 20)] if loop else [])
            self.assertEqual(calls, [(i, j, t) for i, j in pairs for t in (1/3, 2/3)])
            self.assertEqual(len(list(out.glob("*.png"))), count)
            for i, path in enumerate(paths):
                self.assertEqual(path.read_bytes(), (out / f"{i * 3:04d}.png").read_bytes())

    def test_registered_directory_and_metadata_use_the_same_playback(self):
        self.square(30, 0)
        self.square(42, 1)
        metadata = vid2sheet.write_sequence(self.root, 2, 12, [125, 93], [37, 70], "fixed", True,
                                            "additive-src-alpha")

        def worker(command, *, input, **kwargs):
            spec = json.loads(input)
            rife_worker.generate([Path(path) for path in spec["paths"]], Path(spec["folder"]),
                                 spec["count"], spec["loop"], lambda a, b, t: a)
            return interpolate.subprocess.CompletedProcess(command, 0)

        with mock.patch.object(interpolate, "rife_status", return_value={"rife_installed": True}), \
                mock.patch.object(interpolate.subprocess, "run", side_effect=worker):
            for source in (self.src, metadata):
                with self.subTest(source=source.name):
                    out = self.root / ("out-" + source.name)
                    out.mkdir()
                    result = interpolate.interpolate({"input": str(source)}, out, Path, self.fail)
                    defaults, frames = vid2sheet.read_sequence(result)
                    self.assertEqual(defaults, {"fps": 24, "loop": True, "pivot": [37/125, 70/93],
                                                "blend": "additive-src-alpha"})
                    self.assertEqual(len(frames), 4)

    def test_a_frames_json_of_another_program_leaves_the_folder_usable(self):
        self.square(30, 0)
        self.square(42, 1)
        for text in ('{"frames": {}, "meta": {"app": "another"}}', "not JSON"):
            self.src.with_name("frames.json").write_text(text)
            with (self.subTest(text=text), mock.patch.object(interpolate, "rife_status", return_value={"rife_installed": True}),
                  mock.patch.object(interpolate.subprocess, "run", side_effect=InterruptedError("reached the worker")),
                  tempfile.TemporaryDirectory() as out, self.assertRaisesRegex(InterruptedError, "reached the worker")):
                interpolate.interpolate({"input": str(self.src)}, Path(out), Path, self.fail)

    def test_a_hard_cut_gets_no_ghost_of_both_shots(self):
        def shot(folder, scenes):
            folder.mkdir()
            paths = []
            for i, (ground, figure, x) in enumerate(scenes):
                image = Image.new("RGB", (128, 72), ground)
                image.paste(figure, (x, 20, x + 30, 60))
                image.save(folder / f"{i:04d}.png")
                paths.append(folder / f"{i:04d}.png")
            return paths

        pond = [("#3060c0", "#d02020", x) for x in (10, 13, 16, 19)]
        roof = [("#f0e8d8", "#303030", x) for x in (60, 63, 66, 69)]
        blend = lambda a, b, t: Image.blend(a, b, t)
        film = shot(self.root / "film", pond + roof)
        self.assertEqual(rife_worker.cuts(film), {3})
        for count, held in ((15, {7: 4}), (29, {13: 3, 14: 4, 15: 4})):
            out = self.root / f"out{count}"
            out.mkdir()
            rife_worker.generate(film, out, count, False, blend)
            for i, source in held.items():
                self.assertIsNone(ImageChops.difference(Image.open(out / f"{i:04d}.png").convert("RGB"),
                                                        Image.open(film[source])).getbbox(), i)
        # One shot, a jerky sprite and a pair of pictures have no cut.
        self.assertFalse(rife_worker.cuts(shot(self.root / "pond", pond)))
        jerky = [("#3060c0", "#d02020", 10), ("#f0e8d8", "#303030", 60)] * 3
        self.assertFalse(rife_worker.cuts(shot(self.root / "jerky", jerky)))
        self.assertFalse(rife_worker.cuts(shot(self.root / "pair", [pond[0], roof[0]])))

    def test_midpoint_schedule_with_known_translation(self):
        paths = [self.square(30, 0), self.square(42, 1)]

        def known_flow(a, b, t):
            return ImageChops.offset(a, round((b.getbbox()[0] - a.getbbox()[0]) * t), 0)

        for loop, centers in ((False, [46, 52, 58]), (True, [46, 52, 58, 52])):
            out = self.root / str(loop)
            out.mkdir()
            count = interpolate.frame_count(2, 2, loop)
            rife_worker.generate(paths, out, count, loop, known_flow)
            self.assertEqual(count, len(centers))
            for i, x in enumerate(centers):
                with Image.open(out / f"{i:04d}.png") as frame:
                    self.assertEqual(frame.getbbox(), (x - 16, 28, x + 16, 60))
                    self.assertEqual(frame.getpixel((x, 44)), (255, 64, 32, 192))

    def test_target_fps(self):
        fps, ratio = interpolate.rates({"target_fps": 30}, 24)
        self.assertEqual(fps, 30)
        self.assertEqual(interpolate.frame_count(25, ratio, False), 31)
        self.assertEqual(interpolate.frame_count(24, ratio, True), 30)
        self.assertEqual(interpolate.frame_count(4, ratio, False), 5)
        fps, ratio = interpolate.rates({"target_fps": 59.94}, 29.97)
        self.assertEqual((fps, ratio), (59.94, 2))

    def test_reject_invalid_settings_and_sources(self):
        path = self.square(28, 0)
        for opts in ({"multiplier": 0}, {"multiplier": True}, {"multiplier": 1.5},
                     {"target_fps": 12, "fps": 24}, {"fps": 0}, {"target_fps": 1001},
                     {"target_fps": 48, "multiplier": 2}, {"loop": 1}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                main.validate({"goal": "interpolate", "input": "$frames", **opts}, slots={})
        with self.assertRaisesRegex(ValueError, "at least two"):
            interpolate.interpolate({"input": str(self.src)}, self.root, Path, self.fail)
        Image.new("RGBA", (100, 100)).save(self.src / "0001.png")
        with self.assertRaisesRegex(ValueError, "equal-size"):
            interpolate.interpolate({"input": str(self.src)}, self.root, Path, self.fail)
        with mock.patch.object(main, "ROOT", self.root), self.assertRaisesRegex(ValueError, "frames.json"):
            main.plan({"goal": "interpolate", "input": str(path)})

    def test_offline_dependencies_and_plan(self):
        job = main.plan({"steps": [{"kind": "video", "id": "v", "prompt": "A falling leaf."},
                                   {"kind": "interpolate", "id": "between", "input": "@v/frames.json"},
                                   {"kind": "atlas", "id": "a", "input": "@between"}]})
        step = job["steps"][1]
        deps = steer.dependencies([step], main.locks())
        self.assertFalse(deps["nodes"])
        self.assertIn(str(interpolate.python_path()), deps["commands"])
        self.assertEqual([Path(f["path"]).name for f in deps["files"]], ["rife_v4.26.safetensors"])
        self.assertNotIn("torch", deps["packages"])

    def test_a_slow_disk_is_not_a_missing_program(self):
        site = self.root / "rife/.venv/lib/python3.12/site-packages"
        python = self.root / "rife/.venv/bin/python"
        for file in (python, *(site / name / "__init__.py" for name in ("PIL", "numpy"))):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        slow = interpolate.subprocess.TimeoutExpired("python", 2)
        with mock.patch.object(interpolate, "python_path", return_value=python), \
                mock.patch.object(interpolate.subprocess, "run", side_effect=slow):
            self.assertEqual(interpolate.environment_problems(None), ["RIFE torch"])
            (site / "torch").mkdir()
            (site / "torch/__init__.py").touch()
            self.assertEqual(interpolate.environment_problems(None), [])

    def test_missing_worker_before_expensive_first_step(self):
        job = {"steps": [{"kind": "video", "id": "clip", "prompt": "Wave."},
                         {"kind": "interpolate", "id": "tween", "input": "@clip/frames.json"}]}
        with mock.patch.object(interpolate, "python_path", return_value=self.root / "missing"), \
             mock.patch.object(main, "execute", side_effect=AssertionError("unexpected render")):
            with self.assertRaisesRegex(RuntimeError, r"\./art setup --tools --stage rife"):
                main.run(job)
        interp_doc = (Path(__file__).resolve().parents[2] / "docs/artpipe/kinds/interpolate.md").read_text(encoding="utf-8")
        self.assertIn("./art setup --tools --stage rife", interp_doc)
        self.assertNotIn("python3 tools/artpipe/install_rife.py", interp_doc)

    def test_rife_status_and_no_silent_fallback(self):
        self.square(20, 0)
        self.square(28, 1)
        empty_home = self.root / "empty_home"
        empty_home.mkdir()
        status = interpolate.rife_status(empty_home)
        self.assertFalse(status["rife_installed"])
        self.assertEqual(status["fallback"], "none")
        self.assertEqual(status["install"], "./art setup --tools --stage rife")
        self.assertIn("rife_v4.26.safetensors", str(status["missing"]))

        job = {"steps": [{"kind": "video", "id": "v", "prompt": "A boat."},
                         {"kind": "interpolate", "id": "smooth", "input": "@v/frames.json"}]}
        with mock.patch.object(main, "runtime_home", empty_home), \
             mock.patch.object(interpolate, "runtime_home", empty_home):
            desc = main.compact_description("interpolate", main.contract.describe(deprecations={"interpolate"})["interpolate"])
            self.assertFalse(desc["rife"]["rife_installed"])
            self.assertEqual(desc["rife"]["fallback"], "none")

            route = main.routes_for_host(["interpolate"])
            self.assertFalse(route["rife"]["rife_installed"])
            self.assertEqual(route["rife"]["fallback"], "none")
            self.assertFalse(route["ways"][0]["rife_installed"])
            self.assertEqual(route["ways"][0]["fallback"], "none")

            planned = main.plan(job)
            self.assertFalse(planned["rife"]["rife_installed"])
            self.assertEqual(planned["rife"]["fallback"], "none")
            smooth_row = next(r for r in planned["runnability"] if r["id"] == "smooth")
            self.assertEqual(smooth_row["verdict"], "here")
            self.assertIn("./art setup --tools --stage rife", smooth_row["reason"])
            self.assertTrue(any("smooth:" in w and "./art setup --tools --stage rife" in w
                                for w in planned.get("warnings", ())))

            out_missing = self.root / "out_missing"
            out_missing.mkdir()
            with self.assertRaisesRegex(RuntimeError, r"\./art setup --tools --stage rife"):
                interpolate.interpolate({"input": str(self.src)}, out_missing, Path, self.fail)
            self.assertFalse((out_missing / "frames").exists())

        ready_home = self.root / "ready_home"
        for rel in interpolate.required_files():
            target = ready_home / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"ok")
        py = interpolate.python_path(ready_home)
        py.parent.mkdir(parents=True, exist_ok=True)
        py.touch()
        ok_probe = interpolate.subprocess.CompletedProcess([str(py)], 0, stdout="", stderr="")
        with mock.patch.object(main, "runtime_home", ready_home), \
             mock.patch.object(interpolate, "runtime_home", ready_home), \
             mock.patch.object(interpolate.subprocess, "run", return_value=ok_probe):
            ready = interpolate.rife_status(ready_home)
            self.assertTrue(ready["rife_installed"])
            self.assertEqual(ready["fallback"], "none")
            self.assertNotIn("install", ready)

            route_ready = main.routes_for_host(["interpolate"])
            self.assertTrue(route_ready["rife"]["rife_installed"])
            self.assertTrue(route_ready["ways"][0]["rife_installed"])

            with mock.patch("installation.Plan.step_problems", return_value=[]):     # the weights here are stand-ins
                planned_ready = main.plan(job)
            self.assertTrue(planned_ready["rife"]["rife_installed"])
            smooth_ready = next(r for r in planned_ready["runnability"] if r["id"] == "smooth")
            self.assertEqual(smooth_ready["verdict"], "now")
            self.assertFalse(any(w.startswith("smooth:") for w in planned_ready.get("warnings", ())))

        interp_doc = (ROOT / "docs/artpipe/kinds/interpolate.md").read_text(encoding="utf-8")
        self.assertIn("rife_installed", interp_doc)
        self.assertIn("never falls back", interp_doc)

    def test_the_worker_reads_a_safetensors_file_without_the_package(self):
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        want = {"a": torch.arange(6, dtype=torch.float32).reshape(2, 3), "b": torch.tensor([.5, -2], dtype=torch.float16)}
        header, body = {"__metadata__": {"format": "pt"}}, b""
        for name, value in want.items():
            raw = value.numpy().tobytes()
            header[name] = {"dtype": {4: "F32", 2: "F16"}[value.element_size()], "shape": list(value.shape), "data_offsets": [len(body), len(body) + len(raw)]}
            body += raw
        text = json.dumps(header).encode()
        path = self.root / "tiny.safetensors"
        path.write_bytes(len(text).to_bytes(8, "little") + text + body)
        read = rife_worker.read_weights(path)
        self.assertEqual(sorted(read), sorted(want))
        for name, value in want.items():
            self.assertTrue(torch.equal(read[name], value.float()), name)

    @unittest.skipUnless(os.environ.get("ARTPIPE_TEST_RIFE") == "1", "set ARTPIPE_TEST_RIFE=1 for CPU inference")
    def test_rife_translating_square_and_atlas(self):
        self.square(30, 0)
        self.square(42, 1)
        vid2sheet.write_sequence(self.root, 2, 12, [125, 93], [37, 70], "fixed", True, "additive-src-alpha")
        for name in interpolate.required_files():     # this home is empty, the network lies in the real one
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(interpolate.runtime_home / name, self.root / name)
        with mock.patch.object(main, "ROOT", self.root), mock.patch.object(main, "OUT", self.root / "output/artpipe"):
            result = main.run({"steps": [
                {"kind": "interpolate", "id": "smooth", "input": "frames.json", "target_fps": 24},
                {"kind": "atlas", "id": "pack", "input": "@smooth", "preview": False},
            ]})
        run = runs.Run(self.root, result["manifest"], home=self.root)
        staged = run.bundle(["smooth"])
        defaults, paths = vid2sheet.read_sequence((self.root / staged["review"]).parent / "smooth/frames.json")
        self.assertEqual(len(paths), 4)
        self.assertEqual(defaults, {"fps": 24, "loop": True, "pivot": [37/125, 70/93], "blend": "additive-src-alpha"})
        atlas = json.loads(run.verified("pack", "atlas.json").read_text())
        self.assertEqual(atlas["meta"]["fps"], 24)
        self.assertEqual(atlas["frames"][0]["pivot"], {"x": 37/125, "y": 70/93})
        for i in (1, 3):
            with Image.open(paths[i]) as image:
                rgba = np.array(image)
            alpha = rgba[:, :, 3]
            y, x = np.indices(alpha.shape)
            # Analytic pixel-center midpoint for a 32px square moving by 12px.
            self.assertAlmostEqual(np.average(x + 0.5, weights=alpha), 52, delta=0.75)
            self.assertAlmostEqual(np.average(y + 0.5, weights=alpha), 44, delta=0.75)
            self.assertAlmostEqual(alpha.sum() / 192, 32**2, delta=55)
            self.assertTrue(np.all(rgba[alpha == 0, :3] == 0))
            np.testing.assert_allclose(rgba[44, 52], [255, 64, 32, 192], atol=1)
