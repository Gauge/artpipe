"""Core Wan graph, typed plans and a lossless-batch-to-sprites smoke test."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import contract
import film_subject
import main
import model_profiles
import runs
import steer
import vid2sheet
import video


class VideoTests(unittest.TestCase):
    def test_optional_wan_graphs_match_locked_components(self):
        for engine in ("vace", "vace14", "a14b"):
            for first in ({}, {"input": "key.png"}):
                with self.subTest(engine=engine, first=first):
                    job = dict(kind="video", id="shot", engine=engine, prompt="Rain", seed=17, **first)
                    video.validate(job)
                    self.assertEqual(model_profiles.selected([job]), {})
                    self.assertEqual(set(model_profiles.selected([job, {"kind": "video"}])), {"wan"})
                    graph = video.graph(job, Path)
                    req = steer.dependencies([job], main.locks())
                    nodes = {n["class_type"] for n in graph.values()}
                    self.assertLessEqual(nodes, req["nodes"])
                    names = {v for n in graph.values() for v in n["inputs"].values()
                             if isinstance(v, str) and v.endswith(".safetensors")}
                    self.assertEqual(names, {Path(r["path"]).name for r in req["files"]})
                    self.assertIn("wan_2.1_vae.safetensors", names)
                    self.assertNotIn("Wan22ImageToVideoLatent", nodes)
                    if engine == "a14b":
                        self.assertIn("WanFirstLastFrameToVideo" if first else "EmptyHunyuanLatentVideo", nodes)
                        high, low = [n["inputs"] for n in graph.values() if n["class_type"] == "KSamplerAdvanced"]
                        self.assertEqual(high["end_at_step"], low["start_at_step"])
                        self.assertEqual(low["add_noise"], "disable")
                        self.assertEqual(high["return_with_leftover_noise"], "enable")
                        self.assertEqual(high["end_at_step"], 10 if first else 11)
                    else:
                        self.assertIn("WanVaceToVideo", nodes)
                        self.assertEqual("ImageToMask" in nodes, bool(first))
                        unet, = [n["inputs"] for n in graph.values() if n["class_type"] == "UNETLoader"]
                        expected = "fp8_e4m3fn" if engine == "vace14" else "default"
                        self.assertEqual(unet["weight_dtype"], expected)

    def test_optional_wan_configuration_conflicts(self):
        for opts in (dict(engine="other"), dict(engine="a14b", steps=1),
                     dict(engine="a14b", weight_dtype="fp8_e4m3fn"),
                     dict(engine="vace", variant="wan")):
            with self.assertRaises(ValueError):
                video.validate(opts)

    def test_exact_runtime_mirror_link_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            rel = Path("vae/wan2.2_vae.safetensors")
            loader, model = home / "comfyui/models" / rel, home / "models" / rel
            loader.parent.mkdir(parents=True)
            model.parent.mkdir(parents=True)
            model.touch()
            try:
                loader.symlink_to(model)
            except OSError as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            with mock.patch.object(model_profiles, "runtime_home", home):
                profile = model_profiles.catalog("wan", discover=True)
                self.assertEqual(profile["unclassified"]["vae"], [model.name])
                loader.unlink()
                loader.symlink_to(home / "models/diffusion_models" / model.name)
                with self.assertRaisesRegex(ValueError, "outside project model folder"):
                    model_profiles.load("wan")

    def test_first_frame_and_unmodified_brief(self):
        job = {"kind": "video", "prompt": "Turn to the left.", "negative": "camera shake",
               "input": "first.png", "steps": 7, "width": 192, "height": 320, "frames": 9,
               "cfg": 3.25, "shift": 6, "weight_dtype": "fp8_e4m3fn", "seed": 105}
        resolve = mock.Mock(return_value=Path("approved.png"))
        graph = video.graph(job, resolve)
        resolve.assert_called_once_with("first.png")
        self.assertEqual(main.comfy_graphs.build(job), video.graph(job, Path))
        nodes = {n["class_type"]: n["inputs"] for n in graph.values()}
        self.assertEqual(nodes["UNETLoader"]["weight_dtype"], "fp8_e4m3fn")
        self.assertEqual(nodes["CLIPLoader"]["type"], "wan")
        self.assertEqual(nodes["ModelSamplingSD3"]["shift"], 6)
        self.assertEqual(nodes["LoadImage"]["image"], "approved.png")
        self.assertEqual(nodes["ImageFromBatch"]["length"], 1)
        latent = nodes["Wan22ImageToVideoLatent"]
        self.assertEqual([latent[k] for k in ("width", "height", "length", "batch_size")], [192, 320, 9, 1])
        self.assertEqual(graph[latent["start_image"][0]]["class_type"], "ImageFromBatch")
        sampler = nodes["KSampler"]
        self.assertEqual([sampler[k] for k in ("seed", "steps", "cfg")], [105, 7, 3.25])
        for k in ("positive", "negative"):
            self.assertEqual(graph[sampler[k][0]]["inputs"]["text"], job["prompt" if k == "positive" else k])
        self.assertEqual(graph[nodes["SaveAnimatedPNG"]["images"][0]]["class_type"], "VAEDecode")

    def test_text_only_and_dependencies(self):
        plan = main.plan({"goal": "video", "start": "words", "prompt": "A pennant flutters.", "steps": 8})
        self.assertEqual(plan["needs"], ["comfy/wan"])
        step, = plan["steps"]
        graph = video.graph(step, self.fail)
        self.assertNotIn("LoadImage", [n["class_type"] for n in graph.values()])
        self.assertEqual([n["inputs"]["text"] for n in graph.values()
                          if n["class_type"] == "CLIPTextEncode"], [step["prompt"], ""])
        latent, = [n["inputs"] for n in graph.values() if n["class_type"] == "Wan22ImageToVideoLatent"]
        self.assertNotIn("start_image", latent)
        deps = steer.dependencies([step], main.locks())
        self.assertFalse(deps["blender"])
        self.assertEqual(deps["commands"], ["ffmpeg", "ffprobe"])
        self.assertTrue({n["class_type"] for n in graph.values()} <= deps["nodes"])
        self.assertEqual(sum(row["bytes"] for row in deps["files"]), 18144966705)
        spec = contract.describe()["video"]
        self.assertEqual(spec["required"], ["prompt"])
        self.assertEqual(set(spec["fields"]), set(spec["defaults"]) | {"input", "prompt", "variant", "offload"})
        self.assertEqual(spec["fields"].count("weight_dtype"), 1)
        self.assertEqual(spec["defaults"]["negative"], "")  # the published text is in the guide

    def test_goal_and_companion_references(self):
        brief = {"goal": "videosprite", "input": "$source", "prompt": "Waves", "seed": 777, "fps": 12, "frames": 9}
        shot, = steer.expand(brief)["steps"]        # the sheet is asked for after a look at the clip
        with self.assertRaisesRegex(ValueError, "stops after its video step.*remove vid2sheet, atlas"):
            steer.expand({**brief, "vid2sheet": {"alpha": "key"}, "atlas": {"columns": 3}})
        job = main.validate({"seed": 777, "steps": [
            shot, {"id": "asset_vid2sheet", "kind": "vid2sheet", "input": "@asset/frames", "fps": 12, "alpha": "key"},
            {"id": "asset_atlas", "kind": "atlas", "input": "@asset_vid2sheet/frames.json", "columns": 3},
            {"id": "asset_flipbook", "kind": "flipbook", "input": "@asset_atlas/atlas.json"}]}, slots={})
        shot, cut, atlas, uv = job["steps"]
        self.assertEqual((cut["input"], cut["fps"], cut["alpha"]), ("@asset/frames", 12, "key"))
        self.assertEqual((atlas["input"], atlas["columns"]), ("@asset_vid2sheet/frames.json", 3))
        self.assertEqual(uv["input"], "@asset_atlas/atlas.json")
        self.assertEqual({j["seed"] for j in job["steps"]}, {777})
        route = steer.route("videosprite", main.KINDS, main.ROUTE)
        self.assertNotIn("nested", route)
        self.assertEqual([row["goal"] for row in route["next_steps"]], ["vid2sheet", "animqa", "atlas", "flipbook"])
        shot.pop("input")
        for kind, path in [("vid2sheet", "@asset"), ("vid2sheet", "@asset/video.mp4"),
                           ("interpolate", "@asset/frames.json"), ("cutout", "@asset/frames/0008.png")]:
            main.plan({"steps": [shot, {"id": "out", "kind": kind, "input": path}]})
        for kind, path in [("cutout", "@asset"), ("cutout", "@asset/frames/0009.png"),
                           ("atlas", "@asset/video.mp4")]:
            with self.assertRaises(ValueError):
                main.plan({"steps": [shot, {"id": "out", "kind": kind, "input": path}]})

    def test_reject_invalid_plans(self):
        for error in ({"width": 48}, {"height": False}, {"fps": 0}, {"frames": 16},
                      {"steps": 0}, {"frames": 1}, {"negative": 42}, {"loop": True},
                      {"last_frame": "end.png"}, {"weight_dtype": "gguf"}, {"cfg": -0.1},
                      {"model": "anime"}, {"prompt": "  "}, {"seed": -1}):
            with self.subTest(error=error), self.assertRaises(ValueError):
                main.plan({"goal": "video", "prompt": "Turn", **error})

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_real_mp4_and_bundle_with_mock_animated_png(self):
        self.enterContext(mock.patch.object(main.probe, "nvidia", return_value=[{"name": "GPU", "type": "cuda", "vram_mib": 16384}]))
        def render(graph, dest, *args, **kwargs):
            frames = []
            for x in (4, 8, 8, 12, 16):
                frame = Image.new("RGB", (64, 64), "green")
                frame.paste("red", (x, 8, x + 16, 24))
                frames.append(frame)
            path = dest / "pass-01.png"
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=83)
            return path

        # Exercise the selected Wan chain without opening multi-gigabyte models.
        with (tempfile.TemporaryDirectory() as tmp, mock.patch.object(main, "execute", render),
              mock.patch("installation.Plan.require", autospec=True) as preflight,
              mock.patch.object(main.comfy_graphs, "preflight", return_value={"ok": True}),
              mock.patch.object(film_subject, "look", return_value=film_subject.verdict([0, 2, 4], [1, .5, .4])),
              mock.patch.object(main.model_registry.Verifier, "verify", autospec=True,
                                side_effect=lambda verifier, rows: verifier.models.chain(rows))):
            root = Path(tmp).resolve()
            with mock.patch.object(main, "ROOT", root), mock.patch.object(main, "OUT", root / "output/artpipe"):
                result = main.run({"steps": [
                    {"id": "asset", "kind": "video", "prompt": "Move", "fps": 12, "frames": 5, "width": 64, "height": 64,
                     "work_pixels": 0},
                    {"id": "asset_vid2sheet", "kind": "vid2sheet", "input": "@asset/frames", "fps": 12, "max_frames": 5,
                     "alpha": "key", "key": "#008000"},
                    {"id": "asset_atlaspack", "kind": "atlaspack", "input": "@asset_vid2sheet/frames.json", "max_size": 64,
                     "trim": False, "preview": False},
                    {"id": "asset_flipbook", "kind": "flipbook", "input": "@asset_atlaspack/atlas.json"}]})
            run = runs.Run(root, result["manifest"], home=root)
            preflight.assert_called_once()
            self.assertIn("in each of 2 takes", run.done["asset"]["result"]["warnings"][0])
            self.assertEqual({item.info["id"] for item in preflight.call_args.args[0].required},
                             {"wan.ti2v-5b", "wan.umt5", "wan.vae"})
            self.assertEqual(set(run.done["asset"]["selections"]), {"wan.ti2v-5b", "wan.umt5", "wan.vae"})
            self.assertEqual({r["id"] for r in run.done["asset_flipbook"]["provenance"]["models"]},
                             set(run.done["asset"]["selections"]))
            file = run.verified("asset")
            probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                             "stream=nb_frames,r_frame_rate", "-of", "json", str(file)])
            stream, = json.loads(probe)["streams"]
            self.assertEqual((stream["nb_frames"], stream["r_frame_rate"]), ("5", "12/1"))
            staged = run.bundle(["asset", "asset_atlaspack", "asset_flipbook"])
            folder = (root / staged["review"]).parent
            defaults, paths = vid2sheet.read_sequence(folder / "asset/frames.json")
            self.assertEqual((defaults["fps"], len(paths)), (12, 5))
            self.assertEqual(paths[1].read_bytes(), paths[2].read_bytes())
            atlas = json.loads((folder / "asset_atlaspack/atlas.json").read_text())
            self.assertEqual(len(atlas["frames"]), 5)
            self.assertGreater(len(atlas["meta"]["pages"]), 1)
            for page in atlas["meta"]["pages"]:
                for step in ("asset_atlaspack", "asset_flipbook"):
                    self.assertTrue((folder / step / page["image"]).is_file())


class VideoStartTests(unittest.TestCase):
    """A brief from words draws the opening picture first and films it."""

    def steps(self, **brief):
        if brief.get("start") != "words" and "input" not in brief:      # a first frame names its model
            brief["picture"] = {"engine": "klein", "steps": 12, "sampler": "euler", "scheduler": "simple", **brief.get("picture", {})}
        return main.plan({"goal": "video", "prompt": "A stork takes off", "seed": 5, **brief})["steps"]

    def test_picture_first_is_the_default(self):
        still, film = self.steps(frames=33)
        self.assertEqual((still["kind"], still["id"], still["engine"] if "engine" in still else "klein"),
                         ("image", "asset_picture", "klein"))
        self.assertIn("A stork takes off. ", still["prompt"])
        self.assertIn("begin the movement", still["prompt"])
        self.assertEqual((film["kind"], film["id"], film["input"]), ("video", "asset", "@asset_picture"))
        self.assertEqual((film["prompt"], film["frames"]), ("A stork takes off", 33))
        for step in (still, film):
            self.assertEqual((step["width"], step["height"], step["seed"]), (1280, 704, 5))

    def test_words_and_a_given_picture_are_one_step(self):
        film, = self.steps(start="words")
        self.assertNotIn("input", film)
        # Delivered at the size it is sampled at.
        self.assertEqual((film["width"], film["height"]), video.work_size({**video.DEFAULTS, **film}))
        film, = self.steps(start="words", engine="a14b")
        self.assertEqual((film["width"], film["height"]), (832, 480))
        film, = steer.expand({"goal": "video", "prompt": "Turn", "input": "input/a.png"})["steps"]
        self.assertEqual(film, {"id": "asset", "kind": "video", "seed": 42, "prompt": "Turn", "input": "input/a.png"})

    def test_a_small_film_is_still_sampled_at_the_trained_size(self):
        still, film = self.steps(width=640, height=352)
        self.assertEqual((still["width"], still["height"]), (1280, 704))
        self.assertEqual((film["width"], film["height"]), (640, 352))
        self.assertEqual(video.work_size({**video.DEFAULTS, **film}), (1280, 704))
        for engine in ("ti2v", "vace", "a14b"):
            job = {**film, "engine": engine, "work_pixels": 832 * 480}
            nodes = video.graph(job, lambda name: name)
            sizes = {(n["inputs"]["width"], n["inputs"]["height"]) for n in nodes.values()
                     if isinstance(n["inputs"].get("width"), int)}
            self.assertEqual(sizes, {video.work_size({**video.DEFAULTS, **job})})

    def test_picture_takes_its_own_fields(self):
        still, film = self.steps(picture={"prompt": "A stork crouches", "style": "watercolour"}, negative="blur")
        self.assertIn("A stork crouches", still["prompt"])
        self.assertNotIn("begin the movement", still["prompt"])
        self.assertNotIn("negative", still)
        self.assertEqual(film["negative"], "blur")
        for wrong in ({"start": []}, {"start": "sketch"}, {"start": "words", "picture": {}}, {"picture": {"seed": 1}}, {"picture": "a.png"},
                      {"input": "input/a.png", "start": "picture"}, {"input": "@other"}, {"picture": {"reference": "@other"}}):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                steer.expand({"goal": "video", "prompt": "Turn", **wrong})

    def test_route_and_describe_say_when_to_use_words(self):
        info = steer.route("video", main.KINDS, main.ROUTE)
        self.assertEqual(info["steps"], ["image", "video"])
        self.assertIn("movement matters more than the look", info["start"]["words"])
        self.assertEqual(info["outputs"]["@asset_picture"], "image")
        self.assertEqual(set(info["bundle"]), {"asset", "asset_picture"})
        shown = main.compact_description("video", main.contract.describe()["video"])
        self.assertEqual(shown["brief_defaults"]["start"], info["start"])
        self.assertEqual(shown["brief_defaults"]["size_by_engine"]["ti2v"], [1280, 704])
        self.assertEqual(shown["brief_defaults"]["size_by_engine"]["vace"], [832, 480])
        self.assertIn("640", shown["brief_defaults"]["step_vs_brief"])
        self.assertIn("16381", shown["help"]["frames"])
        self.assertIn("videocut", shown["help"]["ten_seconds"])
        self.assertIn("videoexport", shown["help"]["ten_seconds"])
        self.assertIn("end=5", shown["help"]["ten_seconds"])
        self.assertIn("align=trim", shown["help"]["ten_seconds"])
        video_doc = (Path(__file__).resolve().parents[2] / "docs/artpipe/kinds/video.md").read_text(encoding="utf-8")
        self.assertIn("16381", video_doc)
        self.assertIn("10 s", video_doc)
        self.assertIn("640", video_doc)
        self.assertIn("half speed", video_doc)
        self.assertIn("half speed", shown["help"]["ten_seconds"])

    def test_short_slow_clip_advises_single_native_rate_4n_plus_1_clip(self):
        short_job = {
            "steps": [
                {"id": "short1", "kind": "video", "engine": "ti2v", "width": 1280, "height": 704,
                 "frames": 17, "fps": 12, "prompt": "A paper boat bobbing in a puddle."},
                {"id": "edge5s", "kind": "video", "engine": "ti2v", "width": 1280, "height": 704,
                 "frames": 61, "fps": 12, "prompt": "A paper boat bobbing in a puddle."},
            ]
        }
        planned = main.plan(short_job)
        notes = {w.split(":", 1)[0]: w for w in planned.get("warnings", ()) if "slow motion" in w or "half speed" in w}
        self.assertIn("short1", notes, planned.get("warnings"))
        self.assertIn("For information:", notes["short1"])
        self.assertIn("slow motion", notes["short1"])
        self.assertIn("fps: 24", notes["short1"])
        self.assertIn("frames: 33", notes["short1"])
        self.assertNotIn("videocut", notes["short1"])
        self.assertNotIn("two 24 fps clips", notes["short1"])

        self.assertIn("edge5s", notes, planned.get("warnings"))
        self.assertIn("fps: 24", notes["edge5s"])
        self.assertIn("frames: 121", notes["edge5s"])
        self.assertNotIn("videocut", notes["edge5s"])

        with mock.patch.object(main, "api", side_effect=ConnectionRefusedError("offline")):
            checked = main.doctor(False, main.validate(short_job)["steps"])
        self.assertIn(notes["short1"], checked.get("warnings", ()))

    def test_long_slow_clip_advises_two_native_clips_with_videocut(self):
        slow_job = {
            "steps": [
                {"id": "clip1", "kind": "video", "engine": "ti2v", "width": 1280, "height": 704,
                 "frames": 121, "fps": 12, "prompt": "A paper boat in the rain."},
                {"id": "smooth", "kind": "interpolate", "input": "@clip1/frames.json", "multiplier": 2},
            ]
        }
        planned = main.plan(slow_job)
        slow_notes = [w for w in planned.get("warnings", ()) if w.startswith("clip1:") and "half speed" in w]
        self.assertEqual(len(slow_notes), 1, planned.get("warnings"))
        self.assertIn("For information:", slow_notes[0])
        self.assertIn("slow motion", slow_notes[0])
        self.assertIn("smooth", slow_notes[0])
        self.assertIn("@clip1/frames/0120.png", slow_notes[0])
        self.assertIn("videocut", slow_notes[0])

        with mock.patch.object(main, "api", side_effect=ConnectionRefusedError("offline")):
            checked = main.doctor(False, main.validate(slow_job)["steps"])
            self.assertIn(slow_notes[0], checked.get("warnings", ()))
            route = main.routes_for_host(["video"])
        self.assertIn("longer_films", route)
        self.assertIn("24 fps", route["longer_films"])
        self.assertIn("@shot1/frames/0120.png", route["longer_films"])
        self.assertIn("videocut", route["longer_films"])
        self.assertIn("half speed", route["longer_films"])
        self.assertIn("videocut", route.get("for_other_wishes", {}))

        natural_job = {
            "steps": [
                {"id": "shot1", "kind": "video", "engine": "ti2v", "width": 1280, "height": 704,
                 "frames": 121, "fps": 24, "prompt": "A paper boat in the rain."},
                {"id": "shot2", "kind": "video", "engine": "ti2v", "input": "@shot1/frames/0120.png",
                 "width": 1280, "height": 704, "frames": 121, "fps": 24, "prompt": "A paper boat in the rain."},
                {"id": "joined", "kind": "videocut", "clips": ["@shot1/frames.json", "@shot2/frames.json"], "end": 5},
            ]
        }
        natural = main.plan(natural_job)
        self.assertFalse([w for w in natural.get("warnings", ()) if "half speed" in w])

    def test_sixteen_fps_engine_slow_clip_uses_16_fps_and_81_frame_ceiling(self):
        vace_job = {
            "steps": [
                {"id": "vshort", "kind": "video", "engine": "vace", "width": 832, "height": 480,
                 "frames": 17, "fps": 8, "prompt": "A lantern swaying in the wind."},
                {"id": "vedge", "kind": "video", "engine": "a14b", "width": 832, "height": 480,
                 "frames": 41, "fps": 8, "prompt": "A lantern swaying in the wind."},
                {"id": "vlong", "kind": "video", "engine": "vace", "width": 832, "height": 480,
                 "frames": 81, "fps": 8, "prompt": "A lantern swaying in the wind."},
                {"id": "vnative", "kind": "video", "engine": "vace", "width": 832, "height": 480,
                 "frames": 81, "fps": 16, "prompt": "A lantern swaying in the wind."},
            ]
        }
        planned = main.plan(vace_job)
        notes = {w.split(":", 1)[0]: w for w in planned.get("warnings", ()) if "trained at 16 fps" in w}
        self.assertEqual(set(notes), {"vshort", "vedge", "vlong"}, planned.get("warnings"))

        self.assertIn("For information:", notes["vshort"])
        self.assertIn("slow motion", notes["vshort"])
        self.assertIn("fps: 16", notes["vshort"])
        self.assertIn("frames: 33", notes["vshort"])
        self.assertNotIn("videocut", notes["vshort"])

        self.assertIn("fps: 16", notes["vedge"])
        self.assertIn("frames: 81", notes["vedge"])
        self.assertNotIn("videocut", notes["vedge"])

        self.assertIn("two 16 fps clips", notes["vlong"])
        self.assertIn("@vlong/frames/0080.png", notes["vlong"])
        self.assertIn("videocut", notes["vlong"])

    def test_plan_and_doctor_report_measured_vram_and_source_up_to_121_frames(self):
        job_121 = {
            "steps": [
                {"id": "clip121", "kind": "video", "engine": "ti2v", "width": 1280, "height": 704,
                 "frames": 121, "fps": 24, "prompt": "A paper boat in the rain."},
                {"id": "clip49", "kind": "video", "engine": "ti2v", "width": 1280, "height": 704,
                 "frames": 49, "fps": 24, "prompt": "A paper boat in the rain."},
                {"id": "unmeasured", "kind": "video", "engine": "ti2v", "width": 1280, "height": 704,
                 "frames": 125, "fps": 24, "prompt": "A paper boat in the rain."},
            ]
        }
        planned = main.plan(job_121)
        by_id = {r["id"]: r for r in planned["runnability"]}
        self.assertEqual(by_id["clip121"]["vram_mib"], 15303)
        self.assertIn("121-frame", by_id["clip121"]["memory_source"])
        self.assertIn("1.0 report", by_id["clip121"]["memory_source"])
        self.assertEqual(by_id["clip49"]["vram_mib"], 14165)
        self.assertIn("1.0 report", by_id["clip49"]["memory_source"])
        self.assertIsNone(by_id["unmeasured"]["vram_mib"])

        with mock.patch.object(main, "api", side_effect=ConnectionRefusedError("offline")):
            doc = main.doctor(False, main.validate(job_121)["steps"])
        doc_by_id = {r["id"]: r for r in doc["runnability"]}
        self.assertEqual(doc_by_id["clip121"]["vram_mib"], 15303)
        self.assertIn("121-frame", doc_by_id["clip121"]["memory_source"])
        self.assertEqual(doc_by_id["clip49"]["vram_mib"], 14165)
        self.assertIsNone(doc_by_id["unmeasured"]["vram_mib"])


class FilmSubjectTests(unittest.TestCase):
    """A subject that falls apart is seen, drawn again with another seed, and told."""

    def film(self, likeness, **job):
        """Film with a stub renderer. `likeness` has one row of cosines to the first frame per take."""
        drawn, rows = [], iter(likeness)

        def render(graph):
            seed = next(node["inputs"]["seed"] for node in graph.values() if "seed" in node["inputs"])
            drawn.append(seed)
            path = self.dest / f"pass-{len(drawn)}.png"
            frames = [Image.new("RGB", (64, 64), (seed % 256, i, 0)) for i in range(5)]
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=41)
            return path

        def look(folder):
            return film_subject.verdict(list(range(5)), next(rows))

        with mock.patch.object(film_subject, "look", look):
            video.video({"kind": "video", "prompt": "A frog jumps", "width": 64, "height": 64, "work_pixels": 0, "frames": 5, "seed": 7, **job},
                        self.dest, None, render)
        with Image.open(self.dest / "frames/0000.png") as image:
            kept = image.getpixel((0, 0))[0]
        return drawn, kept, film_subject.warnings(self.dest)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dest = Path(folder.name)

    GOOD, BROKEN, WORSE = [1, .9, .8, .8, .7], [1, .9, .5, .48, .45], [1, .5, .4, .3, .2]

    def test_a_whole_subject_is_filmed_once(self):
        self.assertEqual(self.film([self.GOOD]), ([7], 7, []))

    def test_another_seed_replaces_a_broken_take(self):
        drawn, kept, said = self.film([self.BROKEN, self.GOOD])
        self.assertEqual((drawn, kept, len(said)), ([7, 8], 8, 1))
        self.assertIn("frame 2 with seed 7", said[0])
        self.assertFalse((self.dest / "take").exists())

    def test_broken_twice_keeps_the_better_take_and_warns(self):
        drawn, kept, said = self.film([self.BROKEN, self.WORSE])
        self.assertEqual((drawn, kept), ([7, 8], 7))
        self.assertIn("falls apart from about frame 2 in each of 2 takes", said[0])

    def test_no_retry_still_warns(self):
        drawn, _, said = self.film([self.BROKEN], retries=0)
        self.assertEqual((drawn, len(said)), ([7], 1))

    def test_one_odd_frame_is_no_break(self):
        self.assertTrue(film_subject.verdict([0, 2, 4, 6], [1, .9, .8, .4])["ok"])

    def test_a_somersault_recovers(self):
        self.assertTrue(film_subject.verdict([0, 2, 4, 6, 8], [1, .5, .4, .5, .8])["ok"])

    def test_a_subject_that_leaves_is_no_break(self):
        whole, half, away = (np.zeros((40, 80), np.uint8) for _ in range(3))
        whole[10:30, 30:50], half[10:30, 70:] = 255, 255
        self.assertFalse(film_subject.out_of_picture(whole, whole))
        for later in (half, away):
            gone = film_subject.out_of_picture(whole, later)
            self.assertTrue(gone)
            self.assertTrue(film_subject.verdict([0, 2, 4, 6], [1, .8, .5, .4], gone)["ok"])

    def test_a_picture_that_falls_apart_up_to_its_sides_has_not_left(self):
        whole, bars = np.zeros((40, 80), np.uint8), np.zeros((40, 80), np.uint8)
        whole[10:30, 30:50], bars[10:, 20:] = 255, 255
        self.assertFalse(film_subject.out_of_picture(whole, bars))

    def test_the_background_is_compared_without_the_subject(self):
        views = [np.full((224, 224, 4), 255, np.uint8) for _ in range(2)]
        views[0][50:100, 50:100, 0] = views[1][50:100, 150:200, 1] = 0
        masks = [(view[..., :3].min(-1) == 0).astype(np.uint8) * 255 for view in views]
        self.assertFalse(np.array_equal(*views))
        self.assertTrue(np.array_equal(*film_subject.without_subject(views, masks)))

    def test_missing_weights_are_said(self):
        with mock.patch("dircheck.find_dinov3_weights", return_value=None):
            report = film_subject.look(self.dest)
        self.assertEqual((report["checked"], report["ok"]), (False, True))

    def test_compared_frames_reach_from_the_first_to_the_last(self):
        for count in (5, 33, 81, 200):
            frames = film_subject.picks(count)
            self.assertEqual((frames[0], frames[-1]), (0, count - 1))
            self.assertLessEqual(len(frames), film_subject.LOOKS + 2)


class VideoWorkAreaTests(unittest.TestCase):
    def test_small_text_to_video_samples_near_the_work_area(self):
        import video

        job = {"kind": "video", "prompt": "a runner", "width": 320, "height": 256, "frames": 9, "seed": 1}
        self.assertEqual(video.work_size({**video.DEFAULTS, **job}), (1056, 864))
        self.assertEqual(video.work_size({**video.DEFAULTS, **job, "engine": "vace"}), (704, 576))
        self.assertEqual(video.work_size({**video.DEFAULTS, **job, "work_pixels": 0}), (320, 256))
        self.assertEqual(video.work_size({**video.DEFAULTS, **job, "input": "x.png"}), (320, 256))
        self.assertEqual(video.work_size(dict(video.DEFAULTS)), (1280, 704))
        nodes = video.graph(job, None)
        latent = next(n["inputs"] for n in nodes.values() if n["class_type"] == "Wan22ImageToVideoLatent")
        self.assertEqual((latent["width"], latent["height"]), (1056, 864))
        with self.assertRaises(ValueError):
            video.validate({**job, "work_pixels": -1})
        with tempfile.TemporaryDirectory() as tmp:
            frames = [Image.new("RGB", (1056, 864), (40 * i, 0, 0)) for i in range(9)]
            path = Path(tmp) / "v.png"
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=83, loop=0)
            video._frames(path, Path(tmp) / "frames", {**video.DEFAULTS, **job, "fps": 12}, (1056, 864))
            with Image.open(Path(tmp) / "frames/0008.png") as last:
                self.assertEqual(last.size, (320, 256))
