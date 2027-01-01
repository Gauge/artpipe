"""The hint of a vision model on a picture: its answers, a named model that is missing or down, and that nobody asks for it unasked."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import art_config
import contract
import picture_gate as G
from picture_choice import KLEIN, SAMPLING

FLAW = {"type": "hands", "box": [100, 200, 300, 400], "note": "six fingers"}


def said(*looks):
    """Fake model: one parsed answer per look."""
    return lambda path, ep, n, priority: ((G.parse_flaws(text), False, "fake") for text in looks[:n])


def verdict(*looks, n=1, rule="strict"):
    return G.check("x.png", looks=n, ep={"type": "local"}, answers=said(*looks), rule=rule)


def remarks(*rows):
    return json.dumps({"flaws": [{"type": kind, "note": note} for kind, note in rows]})


CLEAN, BAD = '{"flaws": []}', json.dumps({"flaws": [FLAW]})


class Verdicts(unittest.TestCase):
    def test_accept_reject_and_unreadable(self):
        self.assertEqual([verdict(CLEAN)[k] for k in ("ok", "accept")], [True, True])
        got = verdict("```json\n" + BAD + "\n```")
        self.assertEqual((got["accept"], got["reason"], got["flaws"][0]["box"]),
                         (False, "hands: six fingers", [0.1, 0.2, 0.3, 0.4]))
        for text in ("", "looks fine to me", '{"flaws": "none"}', BAD[:30], '{"answer": 1}'):
            with self.subTest(text=text):
                self.assertEqual([verdict(text)[k] for k in ("ok", "accept")], [False, False])

    def test_any_look_rejects_and_stops(self):
        self.assertTrue(verdict(CLEAN, CLEAN, CLEAN, n=3)["accept"])
        got = verdict(CLEAN, BAD, CLEAN, n=3)
        self.assertEqual((got["accept"], got["looks"]), (False, 2))

    def test_text_hands_counts_only_lettering_and_hands(self):
        for kind, note, accept in (("artifact", "fabric looks uneven", True), ("anatomy", "a third leg", True), ("text", "", False),
                                   ("hands", "malformed", False), ("anatomy", "Fingers merge", False), ("parts", "handle bent", True)):
            with self.subTest(note=note):
                got = verdict(remarks((kind, note)), rule="text_hands")
                self.assertEqual((got["accept"], len(got["flaws"]), got["rule"]), (accept, 1, "text_hands"))
                self.assertFalse(verdict(remarks((kind, note)))["accept"])
        got = verdict(remarks(("artifact", "grain")), remarks(("text", "garbled")), CLEAN, n=3, rule="text_hands")
        self.assertEqual((got["accept"], got["looks"], got["reason"], len(got["flaws"])), (False, 2, "text: garbled", 2))
        self.assertFalse(verdict("no idea", rule="text_hands")["accept"])

    def test_the_rule_is_strict_until_it_is_set(self):
        self.assertEqual([G.rule_for(cfg) for cfg in ({}, {"gate_rule": None}, {"gate_rule": "text_hands"})],
                         ["strict", "strict", "text_hands"])

    def test_question_is_the_measured_one(self):
        import vision_r15
        self.assertEqual(G.PROMPT, vision_r15.prompt(first=vision_r15.ANY))

    def test_prompted_subject_is_checked_under_either_rule(self):
        subject = "A brass diving helmet with three separate portholes."
        for rule in G.RULES:
            for text, expected in (
                ('{"flaws":[],"subject_matches":true}', (True, True)),
                ('{"flaws":[],"subject_matches":false,"subject_note":"Only one porthole"}', (True, False)),
                (CLEAN, (False, False)),
            ):
                with self.subTest(rule=rule, reply=text):
                    with patch("vlm_client.ask_result") as ask:
                        ask.side_effect = lambda question, *_args, parse, **_kwargs: {
                            "ok": True, "parsed": parse(text),
                        }
                        got = G.check("x.png", looks=1, ep={"type": "openai", "model": "fake"}, rule=rule, subject=subject)
                    self.assertIn(subject, ask.call_args.args[0])
                    self.assertEqual((got["subject_checked"], got["accept"]), expected)
                    if got["subject_checked"] and not got["accept"]:
                        self.assertEqual(got["flaws"], [{"type": "subject", "note": "Only one porthole"}])

    def test_missing_model_names_both_fixes(self):
        with patch("art_config.resolve", return_value={"type": "local", "name": "local"}), \
                patch("gpu_admission.physical_sample", return_value={"total_vram_mib": 16384}), \
                patch("segment.find_model_dir", side_effect=FileNotFoundError), \
                self.assertRaises(art_config.ConfigProblem) as failure:
            G.endpoint()
        self.assertEqual(failure.exception.code, "vision_model_missing")
        self.assertIn("./art install --component", failure.exception.fix)
        self.assertIn("roles.gate", failure.exception.fix)


class ManyPictures(unittest.TestCase):
    def test_one_load_reads_all_new_pictures_and_pixels_decide_what_is_new(self):
        from PIL import Image
        import reviewlog
        base = Path(__file__).resolve().parents[2] / "data/artpipe/tmp"  # a review log lies under the project
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            paths, log, loads = [Path(folder) / f"{i}.png" for i in range(3)], reviewlog.ReviewLog(Path(folder) / "log.jsonl"), []
            for i, path in enumerate(paths):
                Image.new("RGB", (32, 32), (i * 60, 0, 0)).save(path)

            def read(requests, priority=1):
                loads.append(len(requests))
                return [BAD if images[0].getpixel((0, 0))[0] == 60 else CLEAN for images, _ in requests]
            with patch.object(G, "ready", return_value={"type": "local"}), patch.object(G, "_read", read), \
                    patch.object(art_config, "load", return_value={"gate_looks": 1}), \
                    patch.object(reviewlog, "ReviewLog", lambda: log):
                self.assertEqual([r["accept"] for r in G.inspect(paths)["results"]], [True, False, True])
                self.assertEqual(loads, [3])
                Image.new("RGB", (32, 32), (60, 0, 0)).save(paths[0])  # the same name with other pixels
                self.assertEqual([r["accept"] for r in G.inspect(paths)["results"]], [False, False, True])
                self.assertEqual(loads, [3])  # these pixels were judged before


class Model(unittest.TestCase):
    """No model is used by itself. Only roles.gate names one; an endpoint for role vision does not."""
    def config(self, model="qwen4-swift", *pairs, url="http://127.0.0.1:9/v1", location="local"):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        settings = {"endpoints.v.type": "openai", "endpoints.v.url": url, "endpoints.v.model": model,
                    "endpoints.v.location": location, "roles.vision": "v", **dict(pairs)}
        return art_config.load(folder.name, env={}, job=settings)

    def test_choice(self):
        chosen = lambda *a: art_config.resolve("gate", self.config(*a))["name"]  # noqa: E731
        with patch("art_config.terms_ok", return_value=True):
            self.assertEqual([chosen("m", ("roles.gate", "local")), chosen("m", ("roles.gate", "v"))], ["local", "v"])
            for model in ("qwen4-swift", "org/Qwen4-Swift", "qwen3-vl-4b"):
                self.assertFalse(G.asked(self.config(model)))
            self.assertIsNone(art_config.summary(self.config("qwen4-swift"))["roles"].get("gate"))
        empty = tempfile.TemporaryDirectory()
        self.addCleanup(empty.cleanup)
        cfg = art_config.load(empty.name, env={})
        self.assertFalse(G.asked(cfg))
        with self.assertRaises(art_config.ConfigProblem) as failure:
            G.endpoint(cfg)
        self.assertIn("roles.gate=NAME", failure.exception.fix)

    def test_switched_off_endpoint(self):
        import visual_review

        cfg = self.config("m", ("roles.gate", "v"))
        for up in (False, True):
            with patch("art_config.terms_ok", return_value=True), patch("art_config.probe", return_value={"reachable": up}), \
                    patch.object(G, "_installed", side_effect=AssertionError("the local model never takes over by itself")):
                self.assertEqual(visual_review.lacking("gate", cfg), None if up else "v does not answer")

    def test_readiness_uses_driver_total_without_touching_cuda(self):
        torch = MagicMock()
        with (patch.object(G, "endpoint", return_value={"type": "local", "role_origin": "fixture"}),
              patch.object(G, "_need", return_value=8000),
              patch("gpu_admission.physical_sample", return_value={"total_vram_mib": 6000}),
              patch.dict(sys.modules, torch=torch),
              self.assertRaisesRegex(art_config.ConfigProblem, "this machine has 6000")):
            G.ready()
        self.assertEqual(torch.mock_calls, [])

    def test_vision_worker_owns_the_lease_and_infers_only_after_admission(self):
        from PIL import Image

        calls = []
        pixel = (10, 20, 30)

        @contextmanager
        def lease(*args, **kwargs):
            self.assertEqual(calls, ["worker start"])
            calls.append("lease")
            yield
            self.assertEqual(calls, ["worker start", "lease", "inference"])
            calls.append("release")

        def worker(cmd, env, name):
            self.assertEqual(calls, [])
            calls.append("worker start")
            self.assertEqual(cmd[1:4], ["-I", "-B", "-c"])
            G._read_worker(*cmd[-2:])
            calls.append("worker exit")

        def inference(requests, device, *, max_tokens, sampling):
            self.assertEqual(device, "cuda")
            self.assertEqual(sampling["seeds"], [3])
            self.assertEqual(max_tokens, G.LOCAL_TOKENS)
            self.assertEqual([(q, ims[0].getpixel((0, 0))) for q, ims in requests], [("prompt", pixel)])
            calls.append("inference")
            yield CLEAN

        with (tempfile.TemporaryDirectory() as tmp,
              patch.dict("os.environ"),      # the worker chooses its card there, and here runs in the tests' process
              patch("paths.runtime_path", side_effect=lambda path: Path(tmp) / path),
              patch("broker_runner.gpu", side_effect=lease),
              patch("worker_run.run", side_effect=worker),
              patch("capabilities.lookreview.run.make_room"),
              patch("capabilities.lookreview.run.local_answers", side_effect=inference)):
            self.assertEqual(G._read([([Image.new("RGB", (2, 2), pixel)], 3)], question="prompt"), [CLEAN])
        self.assertEqual(calls[-2:], ["release", "worker exit"])


class Tries(unittest.TestCase):
    def test_tries_on_a_generated_picture_say_what_to_do_instead(self):
        import main

        step = {"id": "a", "kind": "image", "prompt": "a kettle", "seed": 1}
        brief = {"goal": "illustration", "prompt": "a kettle", "engine": "klein", "steps": 12, "sampler": "euler", "scheduler": "normal", "seed": 1}
        chain = lambda n: {"goal": "chain_picture", "overrides": {"picture": {"tries": n}}}      # noqa: E731
        for bad in (0, True, 4, "2"):
            for job in ({"steps": [{**step, "tries": bad}]}, {**brief, "tries": bad}, chain(bad)):
                with self.subTest(job=job), self.assertRaisesRegex(ValueError, "variants.*batch_size.*choose yourself"):
                    main.validate(job)
        for job in ({"steps": [{**step, "tries": 1}]}, {**brief, "tries": 1}, chain(1)):      # one picture, as it always meant
            self.assertTrue(main.validate(job)["steps"])
        contract.settings({"id": "v", "kind": "multiview", "input": "a.png", "seed": 1, "tries": 2})      # its tries are measured


class Unasked(unittest.TestCase):
    def host(self, vram_mib):
        import host_info
        devices = [{"id": "cuda:0", "type": "cuda", "vendor": "nvidia", "name": "card",
                    "vram_mib": vram_mib, "free_mib": vram_mib}]
        return {"os": "linux", "arch": "x86_64", "devices": devices, "ram_mib": 24000, "ram_available_mib": 20000,
                "disk_free_mib": 100000, "device_resolution": host_info.resolve_device(devices)}

    def cfg(self, *pairs):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return art_config.load(folder.name, env={}, job=dict(pairs))

    @contextmanager
    def env(self, vram_mib, *, installed, cfg=None):
        import comfy_env
        import installation
        import job_fit
        import main
        import model_profiles
        import step_measure

        cfg = self.cfg() if cfg is None else cfg
        host = self.host(vram_mib)
        real_facts = model_profiles.facts
        real_plan = installation.Plan

        def fake_facts(name, profile, locks, invalid=()):
            info = dict(real_facts(name, profile, locks, invalid))
            info["installed"] = True
            info.pop("missing_mib", None)
            return info

        def fake_plan(*args, **kwargs):
            inv = real_plan(*args, **kwargs)
            inv.problems = []
            inv.download = 0
            inv.model_needs = []
            inv.step_problems = lambda step: []
            inv.storage_error = lambda storage=None: None
            inv.restart_notice = lambda: None
            return inv

        def fake_api(path, timeout=None):
            if path == "/system_stats":
                return {"system": {"comfyui_version": "0.3.0", "argv": []},
                        "devices": [{"name": "cuda:0", "type": "cuda",
                                     "vram_total": vram_mib * 2**20, "vram_free": vram_mib * 2**20}]}
            if path == "/queue":
                return {"queue_running": [], "queue_pending": []}
            return {node: {"input": {"required": {}}} for node in main.steer.NODES["klein"].split()}

        find_patch = (patch("segment.find_model_dir", return_value=Path("/tmp/fake-gate"))
                      if installed else patch("segment.find_model_dir", side_effect=FileNotFoundError))
        with (find_patch,
              patch("art_config.load", return_value=cfg),
              patch("gpu_admission.physical_sample", return_value={"total_vram_mib": vram_mib, "free_vram_mib": vram_mib, "processes": ()}),
              patch.object(main, "diagnostic_hardware", return_value=host),
              patch.object(main, "card_load", return_value=None),
              patch.object(main, "comfy_cache", return_value=None),
              patch.object(main, "holder", return_value=None),
              patch.object(main, "api", side_effect=fake_api),
              patch("placement.input_errors", return_value=[]),
              patch.object(main.gpu_cards, "check_server"),
              patch.object(comfy_env, "verify", return_value={"ok": True}),
              patch.object(job_fit, "reachable", return_value=vram_mib),
              patch.object(model_profiles, "facts", side_effect=fake_facts),
              patch.object(installation, "Plan", side_effect=fake_plan),
              patch.object(step_measure, "history", return_value={})):
            yield main

    def brief(self, main):
        valid = main.validate({"goal": "chain_picture", "overrides": {"picture": SAMPLING}})
        return main.plan(valid), main.doctor(False, valid["steps"])

    def test_nobody_is_asked_waited_for_or_counted_out_of_the_box(self):
        for vram in (8192, 16384):
            with (self.subTest(vram=vram), self.env(vram, installed=False) as main,
                  patch.object(G, "endpoint", side_effect=AssertionError("asked for a vision model")),
                  patch.object(art_config, "probe", side_effect=AssertionError("asked an endpoint"))):
                self.assertEqual(main.routes_for_host(["chain_picture"])["verdict"], "now")
                planned, doc = self.brief(main)
                for answer in (planned, doc):
                    self.assertNotIn("needs_config", answer)
                    self.assertEqual({row["verdict"] for row in answer["runnability"]}, {"now"})
                    self.assertNotIn("vision", json.dumps(answer.get("warnings", ())))
                self.assertTrue(planned["ok"])
                self.assertNotIn(G.MODEL, json.dumps([planned, doc], default=str))
                steps = main.validate({"goal": "illustration", "prompt": "a kettle", "engine": "klein", "steps": 12, "sampler": "euler",
                                       "scheduler": "normal", "seed": 1})["steps"]
                self.assertFalse([step for step in steps if "vision_mode" in step])

    def test_a_named_model_that_is_missing_or_down_is_a_warning_only(self):
        import steer

        down = {"endpoints.v.type": "openai", "endpoints.v.url": "http://127.0.0.1:9/v1", "endpoints.v.model": "m", "endpoints.v.location": "local"}
        for said_, settings in (("not installed", {"roles.gate": "local"}), ("does not answer", {**down, "roles.gate": "v"}),
                                ("does not answer", {**down, "roles.vision": "v", "asks": "accurate"})):
            asks = {"vision_mode": mode} if (mode := settings.pop("asks", None)) else {}
            with (self.subTest(settings=settings), patch("art_config.terms_ok", return_value=True), patch("art_config.probe", return_value={"reachable": False}),
                  self.env(16384, installed=False, cfg=self.cfg(*settings.items())) as main):
                steps = steer.expand({"goal": "background", "prompt": "A valley", **KLEIN, "seed": 17, **asks})["steps"]
                self.assertEqual(steps[-1]["vision_mode"], "gate" if "roles.gate" in settings else "accurate")
                steps = [steps[0], steps[-1]]
                steps[-1]["takes"] = {"source": "@" + steps[0]["id"]}
                valid = main.validate({"steps": steps})
                planned, doc = main.plan(valid), main.doctor(False, valid["steps"])
                self.assertTrue(planned["ok"])
                for answer in (planned, doc):
                    self.assertNotIn("needs_config", answer)
                    self.assertEqual({row["verdict"] for row in answer["runnability"]}, {"now"})
                    self.assertTrue(any("will not be done" in w and said_ in w for w in answer["warnings"]), answer["warnings"])

    def test_an_old_setup_that_names_the_local_model_still_uses_it(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data/artpipe/setup.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"settings": {"roles": {"gate": "local"}}}))
            cfg = art_config.load(folder, env={})
            self.assertEqual((G.asked(cfg), art_config.resolve("gate", cfg)["type"]), (True, "local"))


class Review(unittest.TestCase):
    def test_the_answer_is_a_hint_with_its_numbers(self):
        import visual_review
        for text, ok, passed in ((CLEAN, True, True), (BAD, True, False), ("rubbish", False, False)):
            with self.subTest(text=text), patch.object(G, "check", return_value=verdict(text)):
                got = visual_review.review_image("x.png", "gate")
                self.assertEqual((got["ok"], got["pass"], got["mode"], "why" in got), (ok, passed, "gate", not passed))
        with patch.object(G, "ready", return_value={"type": "openai"}), patch.object(G, "check", return_value=verdict(BAD)):
            self.assertIn("20 of 66", G.inspect(["x.png"])["hint"])


if __name__ == "__main__":
    unittest.main()
