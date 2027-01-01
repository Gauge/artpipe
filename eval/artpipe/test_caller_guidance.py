"""Caller-facing decisions and the offline provisioning contract."""
import contextlib
import io
import os
import json
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import drawing_defaults
import main
import comfy_memory
import job_fit
import job_timing
import installation
import steer
from picture_choice import KLEIN, SDXL, WIDE


class CallerGuidanceTests(unittest.TestCase):
    def test_help_distinguishes_paths_in_a_linked_checkout(self):
        out = io.StringIO()
        with patch.object(sys, "argv", ["art", "--help"]), contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as stop:
                main.main()
        self.assertEqual(stop.exception.code, 0)
        help_text = " ".join(out.getvalue().split())
        self.assertIn("Input paths are relative to the checkout.", help_text)
        self.assertIn("run outputs under output/artpipe use the runtime home.", help_text)

    def test_describe_accepts_all_names_advertised_by_route(self):
        index = main.routes_for_host([])
        names = [name for section in index["blocks"].values() for name in section]
        names += [name for section in index["tools"].values() for name in section.split()]
        names += index["workflows"].split()
        with patch.object(sys, "argv", ["art", "describe", *names]):
            answer = main.main()
        self.assertEqual(set(names), answer["goals"].keys() | answer["step_fields"].keys())
        with patch.object(sys, "argv", ["art", "describe", "score", "--full"]):
            score = main.main()["goals"]["score"]
        self.assertEqual(score["steps"], ["music", "wavcheck"])
        self.assertTrue({"bpm", "bars"} <= set(score["required"]))
        self.assertNotIn("seconds", score["optional"])

    def test_drawing_defaults_use_held_out_style_gains(self):
        brief = {"goal": "image", "prompt": "An amber lamp", "subject_group": "vehicle", **KLEIN,
                 "seed": 17, "finish": False}
        promoted = {
            "photoreal": "natural lighting",
            "dark moody": "a rim light",
            "oil painting": "impasto",
            "retro vaporwave": "neon colours",
            "comic/manga": "comic/manga",
            "pencil sketch": "pencil sketch",
        }
        for style, phrase in promoted.items():
            with self.subTest(style=style):
                step, = main.plan({**brief, "style": style})["steps"]
                self.assertEqual((step["engine"], step["seed"]), ("klein", 17))
                self.assertIn(phrase, step["style"])
                self.assertIn("Whole vehicle inside the frame", step["prompt"])
                self.assertNotIn("backdrop", step["style"])
        for style in ("cel_anime", "watercolor", "semi_real", "chibi_cute", "painterly", "ink_wash",
                      "line_art", "flat_vector", "toon_3d", "iso_lowpoly", "stained_glass", "craft_clay",
                      "surreal_abstract", "typography_poster", "pop_graphic", "ink sketch, amber highlights"):
            with self.subTest(style=style):
                step, = steer.expand({**brief, "style": style})["steps"]
                self.assertEqual((step["prompt"], step["style"]), (brief["prompt"], style))

    def test_plan_names_a_better_wording_for_weak_klein_styles(self):
        # Structured `style` field triggers identically regardless of prompt language (English, German, Japanese).
        for key, label, styles in (
            ("stained_glass", "stained glass", ("stained_glass", "stained glass")),
            ("low_poly", "low-poly", ("low_poly", "low poly", "low-poly")),
            ("paper_collage", "paper collage", ("paper_collage", "paper cut-out collage", "papercut")),
        ):
            for style in styles:
                for prompt in ("An owl", "Eine Eule", "フクロウ"):
                    with self.subTest(style=style, prompt=prompt):
                        brief = {"goal": "image", "prompt": prompt, "style": style, "finish": False, **KLEIN}
                        plan = main.plan(brief)
                        note, = [w for w in plan["warnings"] if "only weakly" in w]
                        self.assertIn(f'"{label}"', note)
                        self.assertIn(drawing_defaults.WEAK_STYLES[key][1], note)
        # Prompt text alone never triggers weak_style, and plain_background controls studio backdrop wording.
        self.assertEqual(drawing_defaults.plan_notes([{"id": "a", "kind": "image", "prompt": "A stained glass owl"}]), [])
        for prompt in ("An owl centered on a plain light background", "Eine Eule", "フクロウ"):
            s_on = {"kind": "image", "engine": "klein", "style": "photoreal", "prompt": prompt, "plain_background": True}
            s_off = {"kind": "image", "engine": "klein", "style": "photoreal", "prompt": prompt}
            drawing_defaults.apply(s_on, "vehicle")
            drawing_defaults.apply(s_off, "vehicle")
            self.assertIn("seamless plain studio backdrop", s_on["style"])
            self.assertNotIn("backdrop", s_off["style"])

    def test_plan_keeps_quiet_about_other_styles_things_and_engines(self):
        step = {"id": "a", "kind": "image", "prompt": "A cat"}
        for other in ({}, {"style": "watercolour on rough paper"}, {"style": "oil painting"}, {"style": "origami"},
                      {"style": "low-poly", "engine": "sdxl"}, {"style": "low-poly", "engine": "zimage"},
                      {"style": "low-poly", "cfg": 5}, {"style": "low-poly", "look": "@l"},
                      {"style": "low-poly", "kind": "edit", "input": "a.png"}, {"style": "low-poly", "kind": "mesh"}):
            with self.subTest(other=other):
                self.assertEqual(drawing_defaults.plan_notes([{**step, **other}]), [])
        both = drawing_defaults.plan_notes([{**step, "style": "low-poly"}, {**step, "id": "b", "style": "low poly"}])
        self.assertEqual(len(both), 1)
        self.assertTrue(both[0].startswith("a, b: "))

    def test_tuned_wording_respects_engine_and_steps(self):
        prompt = "An observatory in a snowstorm"
        brief = {"goal": "background", "style": "photoreal", "prompt": prompt, "finish": False}
        step, = main.plan({**brief, **WIDE, "subject_group": "environment"})["steps"]
        self.assertIn("Clean smooth rendering", step["prompt"])
        self.assertEqual(step["style"], "Photograph, natural lighting, realistic detail.")
        for controls, engine in (({**WIDE, "engine": "zimage", "cfg": 1}, "zimage"), (WIDE, "klein"), (SDXL, "sdxl")):
            step, = main.plan({**brief, **controls})["steps"]
            self.assertEqual((step["engine"], step["style"]), (engine, "photoreal"))
        step, = main.plan({"steps": [{"id": "scene", "kind": "background", "prompt": prompt,
                                      "style": "photoreal", **WIDE}]})["steps"]
        self.assertEqual(step["style"], "photoreal")

    def test_a_pixel_style_adds_no_grid_the_caller_did_not_ask_for(self):
        brief = {"goal": "image", "prompt": "An amber lamp", "style": "pixel art", **KLEIN}
        self.assertNotIn("pixelize", [step["kind"] for step in main.plan(brief)["steps"]])

    def test_wallpaper_finishes_at_delivery_size_and_obeys_ceiling(self):
        brief = {"goal": "background", "prompt": "A misty valley", "seed": 17, **WIDE, "deliverable_size": [1920, 1080]}
        # A drawn picture is a draft: without finish:true only the asked size follows.
        self.assertEqual([s["kind"] for s in main.plan(brief)["steps"]], ["background", "upscale"])
        brief["finish"] = True
        plan = main.plan(brief)
        # An opaque picture gets no speck removal: its detached specks may be stars or sparks.
        self.assertEqual([s["kind"] for s in plan["steps"]], ["background", "qacheck", "edit", "upscale"])
        self.assertEqual(plan["steps"][-1]["target"], [1920, 1080])
        self.assertEqual(plan["steps"][-1]["input"], "@asset_touchup")
        self.assertEqual(plan["finishing"]["asset"]["delivery"], "@asset_deliverable")
        self.assertIn("excluding queue or lock wait", plan["runtime_ceiling_meaning"])
        self.assertEqual(len(plan["finishing"]["asset"]["added_seconds"]), 3)
        def left_out(plan):     # a machine without the model adds a warning of its own
            return [note for note in plan.get("warnings", ()) if "left out" in note]
        self.assertEqual(left_out(plan), [])
        self.assertEqual(len(steer.expand({**brief, "finish": False})["steps"]), 1)
        tight = main.plan({**brief, "runtime_ceiling_seconds": 1})
        self.assertEqual([s["kind"] for s in tight["steps"]], ["background", "upscale"])
        self.assertEqual(tight["steps"][-1]["target"], [1920, 1080])
        note, = left_out(tight)
        self.assertIn("left out the check for specks", note)
        self.assertIn("runtime_ceiling_seconds", note)
        self.assertEqual(len(steer.expand({**brief, "variants": 2})["steps"]), 8)

    def test_budget_keeps_resize_and_review_when_cleanup_is_too_expensive(self):
        brief = {"goal": "background", "prompt": "A misty valley", "seed": 17, "finish": True}
        for ceiling, kinds in (
            (3, ["background", "qacheck", "upscale"]),
            (2, ["background", "upscale"]),
            (1, ["background", "upscale"]),     # the asked size is never left out
        ):
            def estimate(steps, *args, **kwargs):
                units = {"background": 1, "qacheck": 1, "edit": 3, "upscale": 1}
                return {"seconds": [0, sum(units[step["kind"]] for step in steps)]}

            with self.subTest(ceiling=ceiling), patch.object(job_timing, "estimate", side_effect=estimate):
                steps = steer.expand({**brief, "runtime_ceiling_seconds": ceiling})["steps"]
                self.assertEqual([step["kind"] for step in steps], kinds)
                if steps[-1]["kind"] == "upscale":
                    self.assertEqual(steps[-1]["input"], "@asset")

    def test_ceiling_uses_pinned_model_load_estimate(self):
        brief = {"goal": "background", "prompt": "A misty valley", "seed": 17}
        steps = steer.expand({**brief, "finish": False})["steps"]
        costs = main.capacity.selections(steps, main.locks())
        small = job_timing.estimate(steps, steer.backend, costs=costs, device={"vram_mib": 8192})
        # The base render alone takes the ceiling when its real model load is counted, so only the size is added.
        stressed = steer.expand({**brief, "runtime_ceiling_seconds": small["seconds"][1]})["steps"]
        self.assertEqual(stressed[:1], steps)
        self.assertEqual([step["kind"] for step in stressed[1:]], ["upscale"])

    def test_cutout_sprite_finishing_removes_alpha_specks_only(self):
        brief = {"goal": "sprite", "prompt": "An orange ceramic mug", "seed": 17}
        self.assertEqual([s["kind"] for s in steer.expand(brief)["steps"]], ["prop"])
        # The sprite goal stops at its picture. The specks belong to a picture that is cut out.
        brief.update(goal="prop", cutout=True)
        self.assertEqual([s["kind"] for s in steer.expand(brief)["steps"]], ["prop"])
        steps = steer.expand({**brief, "finish": True})["steps"]
        self.assertEqual([s["kind"] for s in steps], ["prop", "qacheck", "edit"])
        self.assertEqual(steps[1]["finishing_check"], "alpha_specks")
        self.assertEqual(steps[-1]["cleanup"], {"islands": 2, "alpha_islands": True, "review": "@asset_review"})
        sized = steer.expand({**brief, "deliverable_size": [512, 512], "finish": True})["steps"]
        self.assertEqual(sized[-1]["input"], "@asset_touchup")

    def test_cutout_route_says_review_and_repair_need_opt_in(self):
        route = steer.route("cutout", main.KINDS, main.ROUTE)
        self.assertFalse(any("specks" in line for line in route["finishing"]["default"]))
        self.assertIn("finish:true", route["finishing"]["finish"])
        self.assertIn("specks", route["finishing"]["finish"])
        self.assertEqual([step["kind"] for step in steer.expand(route["brief"])["steps"]], ["cutout"])

    def test_all_step_times_have_hardware_independent_fallbacks(self):
        steps = [{"id": "edit", "kind": "edit", "engine": "klein"},
                 {"id": "layer", "kind": "layers"}]
        desktop = job_timing.estimate(steps, steer.backend, device={"vram_mib": 16384})
        laptop = job_timing.estimate(steps, steer.backend, device={"vram_mib": 8192})
        self.assertEqual(laptop["steps"][0]["samples"], 0)
        self.assertEqual(laptop["steps"][1]["evidence"], "unmeasured")
        self.assertEqual(laptop["seconds"], desktop["seconds"])
        self.assertGreater(laptop["cold_start_seconds"][1], 0)

    def test_gpu_step_declarations_and_verdicts(self):
        steps = [{"id": "seg", "kind": "segment"},
                 {"id": "repaint", "kind": "repaint"},
                 {"id": "mask", "kind": "maskparts", "parts": {"head": {"joint": 1}}},
                 {"id": "review", "kind": "lookreview", "device": "cuda",
                  "reference": "ref.png", "takes": ["take.png"], "max_edge": 512},
                 {"id": "scale", "kind": "upscale", "method": "esrgan"}]
        scale = ({"id": "scale", "model": "upscale", "method": "default", "vram_mib": 2400,
                  "ram_mib": 2200, "weights_mib": 300, "installed": True}, {})
        host = {"device_resolution": {"device": {"vram_mib": 8192, "free_mib": 7000}},
                "ram_mib": 22528, "ram_available_mib": 22300}
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):   # a hidden card sends segment to the processor
            rows = job_fit.rows(steps, host, [scale], steer.backend)
        self.assertEqual([r["vram_mib"] for r in rows], [6000, 8192, 7506, 10400, 2400])  # maskparts ran on 8 GB
        self.assertEqual([r["verdict"] for r in rows], ["now", "here", "here", "here", "now"])
        klein = ({"id": "klein", "model": "klein", "method": "default", "weights_mib": 9574,
                  "vram_mib": 11622, "ram_mib": 11622}, {})
        row, = job_fit.rows([{"id": "klein", "kind": "image"}], host, [klein], steer.backend)
        self.assertEqual(row["verdict"], "here")
        impossible = ({**klein[0], "model": "big", "vram_mib": 31000}, {})
        row, = job_fit.rows([{"id": "klein", "kind": "image"}], host, [impossible], steer.backend)
        self.assertEqual(row["verdict"], "never")

    def test_a_run_on_a_small_card_outranks_the_need_declared_on_a_larger_one(self):
        import capacity

        card = {"id": "cuda:0", "name": "GPU", "type": "cuda", "vram_mib": 7862, "free_mib": 7500}
        host = {"device_resolution": {"ok": True, "mode": "auto", "configured": None, "device": card},
                "ram_mib": 23412, "ram_available_mib": 18000}
        cost = {"id": "a", "model": "zimage", "method": "default", "vram_mib": 13653, "ram_mib": 13653, "installed": True}
        steps, budget = [{"id": "a", "kind": "image", "engine": "zimage", "prompt": "x"}], {"min_vram_mib": 13653}
        ran = {"zimage": {"requires": {"ran_on": [{"vram_gib": 8, "peak_mib": 6000}]}}}

        def verdict(records, *, method="default", host=host, issues=()):
            with patch.object(job_fit.model_records, "shipped", return_value=records):
                picked = [({**cost, "method": method}, budget)]
                row, = job_fit.rows(steps, host, picked, steer.backend, issues=issues)
                return row["verdict"], row["vram_mib"], bool([w for w in capacity.assess(host, picked) if "spill" in w])

        self.assertEqual(verdict(ran), ("now", 6000, False))
        self.assertEqual(verdict({}), ("here", 13653, True))
        self.assertEqual(verdict(ran, method="lowvram")[0], "here")   # only the default settings were shown to run
        failed = {"id": "a", "fit_source": "measured_oom", "message": "ran out of memory here",
                  "options": {"smaller_variants": [], "offload": []}}
        self.assertEqual(verdict(ran, issues=[failed])[0], "never")   # a failure on this machine wins
        small = {**host, "device_resolution": {**host["device_resolution"],
                                               "device": {**card, "vram_mib": 6000, "free_mib": 5800}}}
        self.assertEqual(verdict(ran, host=small)[0], "here")         # the run was on a larger card than this

        def measured(free):
            """A ComfyUI step whose own run on this card reached 7600 MiB."""
            now = {**host, "device_resolution": {**host["device_resolution"], "device": {**card, "free_mib": free}}}
            row, = job_fit.rows(steps, now, [], steer.backend, measurements=[{"id": "a", "peak_mib": 7600}])
            return row["verdict"]

        self.assertEqual(measured(7500), "now")       # ComfyUI filled the empty card; that is no need for more
        self.assertEqual(measured(6500), "here")      # another program holds a gigabyte

        def plain(step):
            """Steps that name no model profile count by the model they draw with."""
            seen = {name: ran["zimage"] for name in ("klein", "ti2v", "acestep_base")} | {"qwenedit": {}, "a14b": {}}
            with patch.object(job_fit.model_records, "shipped", return_value=seen):
                row, = job_fit.rows([{"id": "a", "prompt": "x", **step}], host, [], steer.backend)
                return row["verdict"]

        repaint = {"kind": "region_variant", "input": "x.png"}
        for step, expected in (({"kind": "retexture", "input": "x.glb"}, "now"), (repaint, "now"),
                               ({**repaint, "engine": "qwenedit"}, "here"), ({**repaint, "offload": "lowvram"}, "here"),
                               ({"kind": "video"}, "now"), ({"kind": "video", "engine": "a14b"}, "here"),
                               ({"kind": "music"}, "now"),
                               # Only the default size was shown to run: more than that needs what the larger card needed.
                               ({"kind": "music", "seconds": 180}, "here"), ({"kind": "video", "frames": 121}, "here"),
                               ({"kind": "video", "width": 1920, "height": 1088}, "here"), ({"kind": "guidedvideo"}, "now"),
                               ({"kind": "guidedvideo", "frames": 121}, "here"),
                               ({**repaint, "work_pixels": 4194304}, "here"), ({"kind": "retexture", "input": "x.glb", "size": 4096}, "here")):
            with self.subTest(step=step):
                self.assertEqual(plain(step), expected)

        cutout = ({**cost, "model": "cutout", "vram_mib": 2472}, {"min_vram_mib": 2472})     # fits, and has no such record
        with patch.object(job_fit.model_records, "shipped", return_value=ran):
            self.assertEqual(job_fit.rows(steps, host, [(cost, budget), cutout], steer.backend)[0]["verdict"], "now")

        for more, expected in (({"width": 2048, "height": 2048}, "here"), ({"batch_size": 4}, "here"), ({"width": 832, "height": 1216}, "now")):
            with self.subTest(more), patch.object(job_fit.model_records, "shipped", return_value=ran):
                larger = [{**steps[0], **more}]
                row, = job_fit.rows(larger, host, [(cost, budget)], steer.backend)
                self.assertEqual(row["verdict"], expected)
                picked = [({**cost, "above_default_size": True} if expected == "here" else cost, budget)]
                self.assertEqual(any("spill" in w for w in capacity.assess(host, picked)), expected == "here")

    def test_the_larger_music_model_is_sized_by_its_measured_peaks(self):
        import acestep
        step = {"id": "a", "kind": "music", "prompt": "x", "seconds": 30, "engine": "acestep_xl"}

        def row(card, ram):
            device = {"vram_mib": card, "free_mib": card - 400}
            host = {"device_resolution": {"device": device}, "ram_mib": ram, "ram_available_mib": ram - 6000}
            return job_fit.rows([step], host, [], steer.backend)[0]

        fits = row(15879, 64000)
        self.assertEqual((fits["vram_mib"], fits["ram_mib"], fits["verdict"]), (13800, 22000, "now"))
        for card, ram in ((8192, 64000), (12288, 64000), (15879, 16000)):
            with self.subTest(card=card, ram=ram):
                self.assertEqual(row(card, ram)["verdict"], "never")
        self.assertIn("acestep_base", row(8192, 64000)["reason"])

        # A step on the default engine is told about the larger one and keeps its engine.
        step.pop("engine")
        for card, fit in ((15879, True), (8192, False)):
            other = row(card, 64000)["alternative"]
            self.assertEqual((other["engine"], other["fits_this_machine"], "engine" in step), ("acestep_xl", fit, False))
        for change in ({"engine": "acestep_xl"}, {"mode": "repaint"}, {"kind": "sfx"}):
            self.assertIsNone(acestep.alternative({**step, **change}, 15879, 64000))

    def test_video_ram_reservations(self):
        def ram(engine, frames, card=24047, **extra):
            host = {"device_resolution": {"device": {"vram_mib": card, "free_mib": card}},
                    "ram_mib": 94000, "ram_available_mib": 60000}
            step = dict(id="drift", kind="guidedvideo", engine=engine, frames=frames, **extra)
            return job_fit.rows([step], host, [], lambda _: "comfy/wan")[0].get("ram_reservation_mib")
        self.assertEqual(ram("vace", 49), 16 * 1024)
        self.assertEqual(ram("a14b", 49, 15879), 43 * 1024)
        self.assertEqual(ram("ti2v", 49), 22 * 1024)
        self.assertEqual(ram("ti2v", 121), 23 * 1024)
        self.assertIsNone(ram("vace", 49, 8192))
        self.assertIsNone(ram("vace", 53))
        self.assertIsNone(ram("vace", 49, width=1280, height=704))
        self.assertIsNone(ram("ti2v", 49, variant="custom"))
        self.assertIsNone(ram("ti2v", 49, model="other"))

    def test_guided_video_fit_accounts_for_its_measured_ram_reservation(self):
        step = dict(id="drift", kind="guidedvideo", engine="a14b", frames=49, width=832, height=480)
        device = {"vram_mib": 24576, "free_mib": 20999}
        host = {"device_resolution": {"device": device}, "ram_mib": 96 * 1024, "ram_available_mib": 24 * 1024}

        tight, = job_fit.rows([step], host, [], steer.backend, cache_checked=False)
        self.assertEqual((tight["ram_reservation_mib"], tight["verdict"]), (44032, "here"))
        self.assertIn("24576 MiB is available", tight["reason"])

        reclaimed, = job_fit.rows([step], host, [], steer.backend, comfy_cache_mib={"ram": 20 * 1024})
        self.assertEqual(reclaimed["verdict"], "now")

    def test_shared_ram_only_for_measured_jobs(self):
        def ram(kind, card=16384, **extra):
            step = dict(steer.example(kind), **extra)
            host = {"device_resolution": {"device": {"vram_mib": card, "free_mib": card}}}
            row, = job_fit.rows([step], host, [], steer.backend)
            return row.get("ram_reservation_mib")
        self.assertEqual(ram("music"), 12 * 1024)
        self.assertEqual(ram("music", 8192, engine="acestep"), 11 * 1024)
        self.assertIsNone(ram("music", 8192, seconds=40))
        self.assertIsNone(ram("music", seconds=32, loop=True))
        self.assertIsNone(ram("music", batch_size=2))
        self.assertIsNone(ram("music", variant="custom"))
        self.assertEqual(ram("refset", images=["group:body"]), 33 * 1024)
        self.assertIsNone(ram("refset", images=["head_front"]))
        self.assertIsNone(ram("refset", images=["group:body"], engine="klein"))
        self.assertEqual(ram("refset", 24047, images=["body_back"], engine="klein"), 13 * 1024)
        self.assertEqual(ram("mesh"), 21 * 1024)
        self.assertEqual(ram("layerise"), 21 * 1024)
        self.assertEqual(ram("retexture"), 13 * 1024)
        self.assertEqual(ram("videofill"), 19 * 1024)
        self.assertEqual(ram("videoupscale"), 6 * 1024)

    def test_video_ram_minimum(self):
        import host_info
        import ways

        devices = [dict(id="cuda:0", type="cuda", vendor="nvidia", name="card", vram_mib=16303, free_mib=15800)]
        host = dict(os="linux", arch="x86_64", devices=devices, device_resolution=host_info.resolve_device(devices))
        steps = [dict(kind="video", id=engine, engine=engine, prompt="A boat.", seed=1) for engine in ("ti2v", "a14b")]
        for gib in (16, 32, 48, 96):
            host.update(ram_mib=gib * 1024 - 900, ram_available_mib=gib * 1024 - 5000)
            rows = job_fit.rows(steps, host, [], steer.backend)
            self.assertEqual([r["verdict"] for r in rows], ["now", "now"], gib)
            self.assertEqual([r["ram_mib"] for r in rows], [None, None])
            self.assertEqual([r["ram_reservation_mib"] for r in rows], [22528, 44032])

        host.update(ram_mib=16000, ram_available_mib=8000)
        cost = dict(id="ti2v", model="ti2v", vram_mib=14165, ram_mib=9000)
        for budget, verdict in (({}, "here"), ({"min_ram_mib": 17000}, "never")):
            row = job_fit.rows(steps, host, [(cost, budget)], steer.backend)[0]
            self.assertEqual(row["verdict"], verdict)
        with patch.object(main, "diagnostic_hardware", return_value=host), patch.object(job_fit, "reachable", return_value=None), \
                patch.object(installation.Plan, "step_problems", return_value=[]):      # as with the weights installed
            plan = main.plan({"steps": steps})
            self.assertEqual([r["verdict"] for r in plan["runnability"]], ["now", "now"])
        with patch("broker.Broker.ram_peers", return_value=[]):  # the fixture has no other active card
            judge = ways.Judge(main.runtime_home, host, main.locks(), None, None)
        with patch.object(installation, "Plan", return_value=SimpleNamespace(problems=[])):
            self.assertEqual([judge(step)[0]["verdict"] for step in steps], ["now", "now"])

    def test_idle_cache_after_video(self):
        self.assertTrue(job_fit.reclaims([dict(kind="cutout", engine="feynobg")], steer.backend))
        host = {"device_resolution": {"device": {"vram_mib": 7862, "free_mib": 1806}},
                "ram_mib": 23412, "ram_available_mib": 2552}
        def verdict(kind, vram, ram, cache):
            step = dict(id="asset", kind=kind)
            if kind == "cutout":
                step["engine"] = "feynobg"
            cost = dict(id="asset", model="fixture", method="default", vram_mib=vram, ram_mib=ram)
            return job_fit.rows([step], host, [(cost, {})], steer.backend,
                                comfy_cache_mib=cache)[0]["verdict"]
        self.assertEqual(verdict("image", 7856, 11622, {"vram": 6056, "ram": 10000}), "now")
        self.assertEqual(verdict("sfx", 1000, 5346, {"vram": 993, "ram": 10000}), "now")
        self.assertEqual(verdict("sfx", 1000, 5346, {"vram": 993, "ram": 1000}), "here")
        self.assertEqual(verdict("sfx", 1000, 5346, None), "here")
        self.assertEqual(verdict("cutout", 4000, 4096, {"vram": 6000, "worker": 4976, "ram": 10000}), "here")
        host.update(ram_available_mib=8649)
        host["device_resolution"]["device"].update(vram_mib=8192, free_mib=2760)
        self.assertEqual(verdict("cutout", 4000, 4096, {"worker": 4079}), "now")
        self.assertEqual(verdict("cutout", 4000, 4096, {"worker": 1024}), "here")
        self.assertFalse(job_fit.reclaims([dict(kind="cutout", device="cpu")], steer.backend))
        for kind, free, ram, need, need_ram, used in (
                ("edit", 2366, 9251, 7600, 11622, 5488), ("video", 1806, 12333, 7470, None, 6046),
                ("music", 5798, 15922, 7256, None, 2050), ("sfx", 6889, 2552, 5346, 5346, 993)):
            host.update(ram_available_mib=ram)
            host["device_resolution"]["device"].update(vram_mib=7862, free_mib=free)
            self.assertEqual(verdict(kind, need, need_ram, None), "here", kind)
            self.assertEqual(verdict(kind, need, need_ram, {"vram": used, "ram": 3000}), "now", kind)

    def test_idle_process_ram_excludes_file_pages_and_baseline(self):
        with patch.object(Path, "read_text", return_value="RssAnon: 7340032 kB\nRssFile: 10485760 kB"):
            self.assertEqual(comfy_memory.offloaded_mib(123), 3072)
        with patch.object(Path, "read_text", side_effect=FileNotFoundError):
            self.assertEqual(comfy_memory.offloaded_mib(123), 0)

    def test_measured_model_need_and_reclaimable_comfy_cache(self):
        host = {"device_resolution": {"device": {"vram_mib": 16384, "free_mib": 2000}},
                "ram_mib": 65536, "ram_available_mib": 60000}
        # No profile figure: the model record's measured requirement is used, not a weights estimate.
        klein = ({"id": "asset", "model": "klein", "method": "default", "weights_mib": 9000,
                  "vram_mib": None, "ram_mib": None, "installed": True}, {})
        steps = [{"id": "asset", "kind": "image", "prompt": "x"}]
        row, = job_fit.rows(steps, host, [klein], steer.backend)
        self.assertEqual(row["vram_mib"], 11622)
        self.assertTrue(row["memory_source"].startswith("VRAM measured on a 16 GiB nvidia"))
        self.assertEqual(row["verdict"], "here")
        self.assertNotIn("automatically", row["reason"])
        row, = job_fit.rows(steps, host, [klein], steer.backend, cache_checked=False)
        self.assertIn("if idle ComfyUI holds it, the run reclaims it automatically", row["reason"])
        self.assertIn("./art doctor --job", row["reason"])
        host_with_little_ram = dict(host, ram_available_mib=1000)
        ample_gpu = {"device": {"vram_mib": 16384, "free_mib": 16384}}
        row, = job_fit.rows(steps, dict(host_with_little_ram, device_resolution=ample_gpu), [klein],
                            steer.backend, cache_checked=False)
        self.assertIn("free RAM", row["reason"])
        self.assertIn("if idle ComfyUI holds it, the run reclaims it automatically", row["reason"])
        # The CUDA review can also reclaim an idle ComfyUI's model cache.
        row, = job_fit.rows(steps, host, [klein], steer.backend, comfy_cache_mib=10000)
        self.assertEqual((row["verdict"], row["reason"][:28]), ("now", "fits once ComfyUI releases i"))
        review = [{"id": "review", "kind": "lookreview", "device": "cuda",
                  "reference": "ref.png", "takes": ["take.png"], "max_edge": 512}]
        row, = job_fit.rows(review, host, [], steer.backend, comfy_cache_mib=10000)
        self.assertEqual(row["verdict"], "now")
        self.assertTrue(job_fit.reclaims(steps, steer.backend))
        self.assertFalse(job_fit.reclaims([{"id": "r", "kind": "recolour"}], steer.backend))
        self.assertEqual(job_fit.availability(host, 10000)["comfyui_cache_mib"], 10000)

    def test_plan_asks_who_holds_a_card_that_is_too_full_as_doctor_does(self):
        brief = {"goal": "image", "prompt": "x", "engine": "klein", "steps": 12, "sampler": "euler", "scheduler": "normal",
                 "size": [1024, 1024], "seed": 1}
        host = {"device_resolution": {"ok": True, "device": {"name": "card", "device": "cuda:0", "vram_mib": 16384, "free_mib": 2000}},
                "ram_mib": 65536, "ram_available_mib": 60000}

        real = installation.Plan

        def all_there(*args, **kwargs):
            inventory = real(*args, **kwargs)
            inventory.problems, inventory.model_needs, inventory.unregistered = [], [], []
            return inventory

        weights = main.capacity.selections

        def on_disk(*args, **kwargs):
            return [(dict(row, installed=True), info) for row, info in weights(*args, **kwargs)]

        def said(cache, queue):
            def probe(*_, report=None):
                if queue is not None:
                    report["queue"] = queue
                return cache
            with patch.object(main, "diagnostic_hardware", return_value=host), patch.object(main, "comfy_cache", probe), \
                    patch.object(main, "holder", return_value=None), \
                    patch.object(installation, "Plan", all_there), \
                    patch.object(main.capacity, "selections", on_disk):
                return main.plan(dict(brief), brief=True)["runnability"][0]

        self.assertIn("fits once ComfyUI", said({"vram": 13000, "worker": 12000, "ram": 0}, None)["reason"])     # no word on the queue
        idle = {"running": 0, "pending": 0}
        self.assertIn("fits once ComfyUI releases its cached models", said({"vram": 13000, "worker": 12000, "ram": 0}, idle)["reason"])
        self.assertIn("waits in the queue", said(None, {"running": 1, "pending": 0})["reason"])
        short = said({"vram": 100, "worker": 0, "ram": 0}, idle)["reason"]      # another program holds it
        self.assertIn("more GPU memory before running", short)
        self.assertNotIn("reclaims it automatically", short)
        self.assertIn("check with ./art doctor --job", said(None, None)["reason"])      # no server to ask

    def test_a_wait_is_promised_only_for_memory_that_the_jobs_at_work_give_back(self):
        import broker
        import gpu_admission
        import gpu_wait
        import render_lock

        host = {"device_resolution": {"ok": True, "device": {"device": "cuda:0", "vram_mib": 16384, "free_mib": 1500}},
                "ram_mib": 65536, "ram_available_mib": 60000}
        graph = [{"id": "a", "kind": "image", "prompt": "x", "engine": "klein"}]
        worker = [{"id": "r", "kind": "lookreview", "device": "cuda", "reference": "ref.png", "takes": ["take.png"], "max_edge": 512}]
        parents = {70: [70, 7, 1], 80: [80, 8, 1]}      # 7 has the lease, 70 is its worker, 80 a program of somebody else

        def said(*programs, steps=graph, free=1500, jobs=(7,)):
            with patch.object(gpu_admission, "processes", return_value=list(programs)), \
                    patch.object(gpu_admission, "physical_sample", return_value={"free_vram_mib": free}), \
                    patch.object(broker, "at_work", return_value=set(jobs)), patch.object(render_lock, "holder", return_value=None), \
                    patch.object(job_fit, "_parents", lambda pid: parents.get(pid, [pid])), \
                    patch.object(job_fit, "_of_the_tool", lambda pid: pid == 90), \
                    patch.object(gpu_wait, "program_name", lambda pid, name: ("model" if pid == 80 else "", False)):
                after = job_fit.after_jobs("home")
                row, = job_fit.rows(steps, host, [], steer.backend, measurements=[{"id": steps[0]["id"], "peak_mib": 9000}],
                                    busy=True, after=after)
            return row["verdict"], row["reason"]

        waits = ("now", "waits in the queue")
        self.assertEqual(said((70, 13000, False)), waits)       # the job at work holds it
        self.assertEqual(said((5, 13000, True)), waits)         # ComfyUI holds it
        verdict, reason = said((80, 11000, False), (70, 2000, False))
        self.assertEqual(verdict, "here")
        self.assertIn("free 5756 MiB more", reason)
        self.assertIn("model PID 80 uses 11000 MiB", reason)
        self.assertEqual(said((90, 11000, False)), waits)       # a warm worker of the tool
        self.assertEqual(said((80, 4000, False), (70, 9000, False)), waits)     # a stranger that leaves room enough
        self.assertEqual(said((80, 11000, False), free=12000), waits)           # it came free since the first look
        self.assertEqual(said((5, 13000, True), steps=worker), waits)
        self.assertEqual(said((80, 13000, False), steps=worker)[0], "here")
        self.assertEqual(said()[0], "here")           # only the desktop is on the card
        with patch.object(gpu_admission, "processes", return_value=None):       # Windows does not say who holds what
            self.assertIsNone(job_fit.after_jobs("home"))

    def test_the_parents_of_a_process_are_found(self):
        if sys.platform == "linux":
            self.assertEqual(list(job_fit._parents(os.getpid()))[:2], [os.getpid(), os.getppid()])
            for name, mine in (("/x/tools/artpipe/warm_worker.py", True), ("/x/sandbox/comfyui/main.py", True), ("/x/model.py", False)):
                child = subprocess.Popen([sys.executable, "-c", "print(1, flush=True); input()", name],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                try:
                    child.stdout.readline()     # before that its command line may still be empty
                    self.assertEqual(job_fit._of_the_tool(child.pid), mine)
                finally:
                    child.communicate(b"\n")

    def test_comfy_cache_only_credits_the_runtime_server(self):
        stats = {"system": {"argv": ["/other/comfyui/main.py"]}, "devices": [{"type": "cuda"}]}
        idle = {"running": 0, "pending": 0}
        with (patch.object(main.comfy_server, "LOCAL", True),
              patch.object(main.comfy_server, "_record", return_value={}),
              patch.object(main.comfy_server, "_process", return_value=None) as owned,
              patch.object(main.gpu_cards, "check_server"),
              patch.object(comfy_memory, "_server_usage", return_value=(12, 8000)) as usage,
              patch.object(comfy_memory, "offloaded_mib", return_value=5000)):
            self.assertIsNone(main.comfy_cache(stats, idle))
            usage.assert_not_called()
            owned.return_value = SimpleNamespace(pid=13)
            self.assertIsNone(main.comfy_cache(stats, idle))
            stats["system"]["argv"] = [str(main.runtime_home / "comfyui/main.py")]
            usage.return_value = (13, 8000)
            self.assertEqual(main.comfy_cache(stats, idle), {"vram": 8000, "worker": 6976, "ram": 5000})

    def test_comfy_cache_reads_the_server_process_only_when_idle(self):
        argv = ["/srv/comfyui/main.py", "--port", "8188"]
        stats = {"system": {"argv": argv}, "devices": [{"type": "cuda"}]}
        cmdlines = {11: b"python\0gap.py\0", 12: b"python\0-u\0/srv/comfyui/main.py\0--port\08188\0"}
        run = lambda cmd: "11, 3600\n12, 9600\n"
        read = cmdlines.__getitem__
        idle = {"running": 0, "pending": 0}
        with patch.object(comfy_memory, "offloaded_mib", return_value=5000) as ram:
            cache = comfy_memory.cached_mib(stats, idle, run=run, read=read)
        ram.assert_called_once_with(12)
        self.assertEqual(cache, {"vram": 9600, "worker": 9600 - 1024, "ram": 5000})
        stats["devices"][0]["torch_vram_free"] = 512 * 2**20
        with patch.object(comfy_memory, "offloaded_mib", return_value=0):
            cache = comfy_memory.cached_mib(stats, idle, run=run, read=read)
            driver = comfy_memory.cached_mib(stats, idle, run=run, read=read, includes_pool=False)
        self.assertEqual((cache["vram"], cache["worker"]), (9088, 8064))
        self.assertEqual((driver["vram"], driver["worker"]), (9600, 8576))
        self.assertIsNone(comfy_memory.cached_mib(stats, {"running": 0, "pending": 1}, run=run, read=read))
        self.assertIsNone(comfy_memory.cached_mib(stats, {"running": 1, "pending": 0}, run=run, read=read))
        other = {**stats, "system": {"argv": ["/srv/comfyui/main.py", "--port", "8189"]}}
        self.assertIsNone(comfy_memory.cached_mib(other, idle, run=run, read=read))

    def test_unmeasured_step_times_are_named(self):
        masked = job_timing.estimate([{"id": "e", "kind": "edit", "engine": "klein", "mask": "m.png"}],
                                     steer.backend)
        self.assertEqual(masked["steps"][0]["samples"], 0)
        self.assertEqual(masked["unmeasured"], ["e"])
        plain = job_timing.estimate([{"id": "e", "kind": "edit", "engine": "klein"}], steer.backend)
        self.assertEqual(plain["steps"][0]["evidence"], "unmeasured")
        self.assertEqual(plain["unmeasured"], ["e"])

    def test_automatic_inspect_skips_pose_checks_without_dwpose_weights(self):
        from PIL import Image
        import inspect_checks as ic
        with TemporaryDirectory() as td:
            path = Path(td) / "take.png"
            image = Image.new("RGBA", (64, 64))
            image.paste((120, 80, 40, 255), (16, 8, 48, 60))
            image.save(path)
            with patch.object(ic, "_DWPOSE_SINGLETON", None), \
                    patch("refpose.DWPose", side_effect=FileNotFoundError("models/detail/yolox_l.onnx not found")):
                result = ic.inspect_images([str(path)])
                self.assertTrue(result["ok"])
                self.assertEqual(sorted(result["skipped"]), ["figures", "pose"])
                self.assertIn("basics", result["checks"])
                with self.assertRaises(FileNotFoundError):
                    ic.inspect_images([str(path)], checks=["pose"])

    def test_known_unsupported(self):
        for words, closest in (("Live2D model", "cutoutrig"), ("Spine", "cutoutrig"),
                               ("vector animation", "animexport")):
            route = steer.route(words, main.KINDS, main.ROUTE)
            self.assertEqual(route["error"], f"not supported; closest: {closest}")
            with self.assertRaisesRegex(ValueError, "not supported"):
                steer.expand({"goal": words})

    def test_alpha_touchup_only_removes_detached_speck(self):
        from PIL import Image
        import pose_edits
        with TemporaryDirectory() as td:
            folder = Path(td)
            image = Image.new("RGBA", (32, 32))
            image.paste((10, 20, 30, 200), (10, 10, 20, 20))
            image.putpixel((0, 0), (144, 20, 200, 255))
            image.putpixel((8, 8), (144, 20, 200, 210))
            image.save(folder / "src.png")
            output = pose_edits.cleanup({"input": "src.png", "cleanup": {"islands": 2, "alpha_islands": True}},
                                        folder, lambda name: folder / name)
            with Image.open(output) as result:
                self.assertEqual(result.getpixel((0, 0)), (144, 20, 200, 0))
                self.assertEqual(result.getpixel((8, 8)), image.getpixel((8, 8)))
                self.assertEqual(result.getpixel((15, 15)), image.getpixel((15, 15)))
            self.assertEqual(json.loads((folder / "cleanup.json").read_text())["island_px"], 1)

    def test_review_drives_cleanup_and_preserves_clean_images(self):
        from PIL import Image
        import pose_edits
        from qacheck import qacheck

        with TemporaryDirectory() as td:
            folder = Path(td)
            resolve = lambda name: folder / {"@base": "base.png", "@review": "qacheck.json"}.get(name, name)
            for mode, spec, background, subject, defect in (
                ("alpha_specks", {"alpha_islands": True, "islands": 2},
                 (0, 0, 0, 0), (110, 80, 160, 255), (0, 0, 0, 255)),
                ("skin_rim", {"halo": 1}, (24, 24, 24, 255), (180, 138, 117, 255), (100, 100, 100, 255)),
            ):
                image = Image.new("RGBA", (32, 32), background)
                image.paste(subject, (10, 10, 20, 20))
                point = (1, 1) if mode == "alpha_specks" else (9, 15)
                for damaged in (False, True):
                    with self.subTest(mode=mode, damaged=damaged):
                        if damaged:
                            image.putpixel(point, defect)
                        image.save(resolve("@base"))
                        review = qacheck({"media": "image", "takes": {"source": "@base"}, "finishing_check": mode},
                                         folder, resolve, None)
                        row = json.loads(review.read_text())["takes"]["source"]
                        self.assertEqual(row["fixable_pixels"], int(damaged))
                        job = {"input": "@base", "cleanup": {**spec, "review": "@review"}}
                        with Image.open(pose_edits.cleanup(job, folder, resolve)) as result:
                            self.assertEqual(result.getpixel((15, 15)), subject)
                            if damaged:
                                self.assertNotEqual(result.getpixel(point), defect)
                            else:
                                self.assertEqual(result.tobytes(), image.tobytes())
                            cleaned = result.tobytes()
                        # `./art recover` puts the files of finished steps in place of their @ names.
                        recovered = {"input": "base.png", "cleanup": {**spec, "review": "qacheck.json"}}
                        pose_edits.validate(recovered)
                        with Image.open(pose_edits.cleanup(recovered, folder, resolve)) as result:
                            self.assertEqual(result.tobytes(), cleaned)
                        # A review of another picture, or one from before digests, says nothing about this one.
                        for change in ({"sha256": "0" * 64}, {"sha256": None}, {"input": "base.png", "sha256": None}):
                            report = json.loads(review.read_text())
                            report["takes"]["source"].update(change)
                            (folder / "other.json").write_text(json.dumps(report))
                            foreign = {**recovered, "cleanup": {**spec, "review": "other.json"}}
                            with self.assertRaisesRegex(ValueError, "Run the finishing check again on it"):
                                pose_edits.cleanup(foreign, folder, resolve)
                        report["takes"]["source"].pop("sha256")
                        (folder / "other.json").write_text(json.dumps(report))
                        with self.assertRaisesRegex(ValueError, "Run the finishing check again on it"):
                            pose_edits.cleanup(foreign, folder, resolve)

    def test_dwpose_install_selects_both_pins(self):
        with TemporaryDirectory() as td:
            models = main.model_registry.Registry()
            plan = installation.Plan(Path(td), models, [], main.missing_packages, components=["dwpose"])
            result = installation.dry_run(plan)
        self.assertTrue(result["ok"])
        self.assertEqual({row["id"] for row in result["checks"]}, {"dwpose.detector", "dwpose.wholebody"})
        self.assertEqual(result["download_bytes"], 351145849)
        self.assertTrue(all(row["license"] == "Apache-2.0" for row in result["checks"]))

    def test_dry_run_cache_invalidates_a_same_size_edit(self):
        import hashlib
        import weight_pins

        with TemporaryDirectory() as td:
            folder = Path(td)
            model = folder / "weights"
            model.write_bytes(b"before")
            expected = hashlib.sha256(b"before").hexdigest()
            row = {"path": "models/weights", "sha256": expected, "bytes": 6}
            models = SimpleNamespace(rows=[], component=lambda row: {})

            def artifact(*, force=False):
                return installation.Artifact(folder, models, row, deep=True, force=force)

            with patch.object(installation, "target", return_value=(model, False)):
                self.assertEqual(artifact().state, "present")
                with patch.object(weight_pins.hashlib, "file_digest", wraps=hashlib.file_digest) as read:
                    self.assertEqual(artifact().state, "present")
                    read.assert_not_called()
                    self.assertEqual(artifact(force=True).state, "present")
                    read.assert_called_once()
                model.write_bytes(b"edited")
                self.assertEqual(artifact().state, "changed")

    def test_install_dry_run_records_fetch_without_transfer(self):
        item = SimpleNamespace(row={"bytes": 10, "sha256": "a" * 64}, info={"id": "fixture", "license": "MIT"},
                               state="missing", url="https://huggingface.co/example/fixture", download=10,
                               unavailable=False)
        plan = SimpleNamespace(steps=[], required=[item], model_needs=[], mapping=False, download=10, free=15,
                               report=lambda: {"ready": False}, storage_error=lambda: None)
        with patch.object(installation, "urlopen", side_effect=AssertionError("network")):
            result = installation.dry_run(plan)
            self.assertTrue(result["ok"])
            self.assertEqual(result["checks"][0]["would_fetch_bytes"], 10)
            item.state = "changed"
            self.assertFalse(installation.dry_run(plan)["ok"])
