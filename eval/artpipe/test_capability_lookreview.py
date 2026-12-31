from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.lookreview import run, plan
import registry

SCRATCH = Path(__file__).resolve().parents[2] / "data/artpipe/tmp"   # the review log stays under the project
SCRATCH.mkdir(parents=True, exist_ok=True)


class LookReviewTests(unittest.TestCase):
    def test_review_parses_model_answers_and_gates_at_exact_boundaries(self):
        good = {"drift": 0, "adherence": 1, "confidence": .7, "text": "Map   label", "uncertain": False}
        step = {"expected_text": "Map label", "min_confidence": .7}
        qa = {"hard_failures": ["seam"]}
        checked = run.assess(f"```json\n{json.dumps(good)}\n```", step, qa)
        self.assertEqual(checked, {"drift": 0, "adherence": 1, "confidence": .7, "text": "Map   label",
                                   "ocr": 1.0, "qa": qa, "review": ["qacheck"]})
        self.assertEqual(run.assess(json.dumps(good), {})["review"], [])
        self.assertEqual(run.assess(json.dumps(good), {"min_confidence": .8})["review"], ["uncertain"])
        for changes in ({"uncertain": 0}, {"text": 4}):
            answer = json.dumps({**good, **changes})
            with self.subTest(changes=changes):
                self.assertEqual(run.assess(answer, {}), {"raw": answer, "review": ["invalid model answer"]})
        answer = json.dumps({**good, "text": "Y" + "a" * 299})
        self.assertAlmostEqual(run.assess(answer, {"expected_text": "X" + "a" * 299})["ocr"], 299 / 300)
        context = {"brief": "Café"}
        self.assertEqual(run.build_prompt({"prompt": "{brief} is the request"}, context),
                         '{"brief": "Café"} is the request')
        self.assertTrue(run.build_prompt({}, context).startswith("Compare image 2 (candidate) to image 1 (reference)."))

    def test_review_context_checks_pins_for_each_selected_reference(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            root = Path(folder)
            (root / "ref1").write_bytes(b"first")
            (root / "ref2").write_bytes(b"second")
            look = root / "look.json"
            step = {"brief": "Map", "look": "look.json", "references": ["ref1", "ref2"]}
            lock = {"schema": "artpipe.look.v1", "style": "plain", "palette": ["#11aa00"], "references": ["a", "b"],
                    "sha256": {"a": run.sha(root / "ref1"), "b": run.sha(root / "ref2")}}
            look.write_text(json.dumps(lock), encoding="utf-8")
            self.assertEqual(run.context(step, root.joinpath), ({"brief": "Map", "style": "plain", "palette": ["#11aa00"]}, {}))
            (root / "ref2").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "^Reference does not match looklock pins$"):
                run.context(step, root.joinpath)
            look.write_text(json.dumps({**lock, "schema": "other"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "^Expected a looklock record$"):
                run.context(step, root.joinpath)

    def test_review_adapts_images_and_constructs_local_inference_inputs(self):
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            path = Path(folder) / "transparent.png"
            Image.new("LA", (8, 4), (220, 0)).save(path)
            image = run.read_image(path, 4)
            self.assertEqual((image.mode, image.size, image.getpixel((0, 0))), ("RGB", (4, 2), (128, 128, 128)))

        batch = SimpleNamespace(input_ids=np.zeros((1, 3)))
        encoded = Mock()
        encoded.to.return_value = batch
        processor = Mock(return_value=encoded)
        processor.apply_chat_template.return_value = "chat"
        processor.decode.return_value = "response"
        model = Mock()
        model.to.return_value = model.eval.return_value = model
        # One dedicated fake batch exercises the decoder slice without importing or running a model.
        class Batch(dict):
            input_ids = batch.input_ids

        encoded.to.return_value = Batch()
        model.generate.return_value = np.array([[1, 2, 3, 41, 42]])
        load_processor = Mock(return_value=processor)
        load_model = Mock(return_value=model)
        float32, bfloat16 = object(), object()
        fake_modules = {
            "torch": SimpleNamespace(float32=float32, bfloat16=bfloat16, inference_mode=nullcontext),
            "transformers": SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=load_processor),
                                            Qwen3VLForConditionalGeneration=SimpleNamespace(from_pretrained=load_model)),
        }
        from PIL import Image

        ref = Image.new("RGB", (1300, 800))
        take = Image.new("RGB", (800, 1300))
        opts = {"device": "cpu", "prompt": "{brief}", "_pairs": [("take", "ref", None)]}
        with (patch.dict(sys.modules, fake_modules), patch.object(run, "runtime_path", side_effect=Path),
              patch.object(run, "cpu_bfloat16", return_value=False),
              patch.object(run, "read_image", side_effect=[ref, take])):
            self.assertEqual(list(run.judge(opts, Path, {"brief": "test"})), ["response"])
        model_dir = Path("models/qwen3-vl-4b-instruct")
        load_processor.assert_called_once_with(model_dir, local_files_only=True)
        load_model.assert_called_once_with(model_dir, local_files_only=True, dtype=float32, use_kernels=False)
        processor.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                          {"type": "text", "text": '{"brief": "test"}'}]}],
            tokenize=False, add_generation_prompt=True,
        )
        processor.assert_called_once_with(text=["chat"], images=[ref, take], return_tensors="pt")
        model.generate.assert_called_once_with(max_new_tokens=384, do_sample=False)
        np.testing.assert_array_equal(processor.decode.call_args.args[0], [41, 42])

        observation = run.step_measure.Observation("fake-prefill", None)
        token = run.step_measure.current.set(observation)
        hook = Mock()

        def generate(**kwargs):
            model.register_forward_hook.call_args.args[0](model, (), None)
            return np.array([[1, 2, 3, 41, 42]])

        try:
            with (patch.dict(sys.modules, fake_modules), patch.object(run, "read_image", side_effect=[ref, take]),
                  patch.object(run, "cpu_bfloat16", return_value=True),
                  patch.object(run.time, "monotonic", side_effect=[10, 11]),
                  patch.object(model, "generate", side_effect=generate),
                  patch.object(model, "register_forward_hook", return_value=hook)):
                self.assertEqual(list(run.judge(opts, Path, {"brief": "test"})), ["response"])
            self.assertIs(load_model.call_args.kwargs["dtype"], bfloat16)
            self.assertEqual(list(observation.prefill.values()), [1 / 3])
            hook.remove.assert_called()
        finally:
            run.step_measure.current.reset(token)

    def test_review_logs_exact_gpu_reservation_cache_version_and_verdict(self):
        answer = json.dumps({"drift": .5, "adherence": 1, "confidence": 1, "text": "wrong", "uncertain": False})
        options = {"device": "cuda", "max_edge": 16, "expected_text": "right", "prompt": "{brief}"}
        log = Mock()
        log.lookup.return_value = None
        pairs = [("take", "ref", .2)]
        with (patch.object(run.reviewlog, "ReviewLog", return_value=log) as log_type,
              patch.object(run.reviewlog, "pixel_hash", side_effect=lambda path: path.name),
              patch.object(run, "gpu", return_value=nullcontext()) as lease,
              patch.object(run, "make_room") as preflight,
              patch.object(run, "judge", return_value=[answer])):
            self.assertEqual(run.logged(options, pairs, Path, {}), [answer])
            lease.assert_called_once_with({"model": "qwen3-vl-4b-instruct", "transient": True, "any_server": True,
                                           "resources": {"vram_mib": 10400, "estimated": True}}, 0, None,
                                          warm_weights=(run.runtime_path("models/qwen3-vl-4b-instruct"),))
            preflight.assert_called_once_with(10400)
            record = log.record.call_args.kwargs
            self.assertEqual(record["verdict"], "reject")
            version = run.reviewlog.text_hash(json.dumps(["{}", 16, run.vision_detail.LOCAL_PROFILE,
                                                          run.vision_detail.DETAIL_MIN_WHOLE_SCALE]))
            self.assertEqual(record["prompt_version"], "lookreview:" + version)
            log_type.reset_mock()
            run.logged({**options, "log": False}, pairs, Path, {})
            log_type.assert_not_called()

    def test_cuda_room_checks_device_and_waits_for_idle_unload(self):
        import comfy_server

        mib = 2**20
        memory = Mock(side_effect=[(6000*mib, 16000*mib), (6000*mib, 16000*mib), (11000*mib, 16000*mib)])
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=memory))
        with (patch.dict(sys.modules, {"torch": torch}),
              patch.object(comfy_server, "LOCAL", True),
              patch.object(comfy_server, "render_lock", return_value=nullcontext()),
              patch.object(comfy_server, "queue", side_effect=[{"running": 1}, {"running": 0}]) as queue,
              patch.object(comfy_server, "api") as api, patch.object(run.time, "sleep")):
            run.make_room(10400)
            self.assertEqual(queue.call_count, 2)
            api.assert_called_once_with("/free", {"unload_models": True, "free_memory": True})
            memory.side_effect = None
            memory.return_value = (7500*mib, 8192*mib)
            with self.assertRaisesRegex(RuntimeError, r"10400 MiB VRAM, device has 8192 MiB.*device=cpu"):
                run.make_room(10400)
            self.assertEqual(api.call_count, 1)

    def test_cuda_reservation_and_preflight_scale_with_native_send_size(self):
        from PIL import Image
        import job_fit

        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            root = Path(folder)
            Image.new("RGB", (2048, 1024)).save(root / "take.png")
            Image.new("RGB", (1024, 1024)).save(root / "ref.png")
            step = {"kind": "lookreview", "device": "cuda", "log": False,
                    "reference": str(root / "ref.png"), "takes": [str(root / "take.png")]}
            with (patch.object(run, "gpu", return_value=nullcontext()) as lease,
                  patch.object(run, "make_room") as room,
                  patch.object(run, "judge", return_value=["answer"])):
                pairs = [(step["takes"][0], step["reference"], None)]
                for edge, expected in ((None, 15600), (1024, 10400)):
                    opts = dict(step, max_edge=edge)
                    self.assertEqual(job_fit.declarations(opts, "cuda")[1], expected)
                    self.assertEqual(run.logged(opts, pairs, Path, {}), ["answer"])
                    self.assertEqual(lease.call_args.args[0]["resources"]["vram_mib"], expected)
                    self.assertEqual(room.call_args.args, (expected,))

    def test_cuda_oom_reports_fit_failure(self):
        with (patch.object(run, "gpu", return_value=nullcontext()), patch.object(run, "make_room"),
              patch.object(run, "judge", side_effect=RuntimeError("CUDA out of memory allocating tensor"))):
            with self.assertRaisesRegex(RuntimeError, r"lookreview ran out of memory on CUDA.*device=cpu"):
                run.logged({"device": "cuda", "log": False}, [("take", "ref", None)], Path, {})

    def test_cuda_allocator_releases_unused_memory_before_releasing_its_lease(self):
        events = []

        @contextmanager
        def lease():
            events.append("lease")
            yield
            events.append("release")

        cuda = SimpleNamespace(is_initialized=lambda: True, empty_cache=lambda: events.append("empty_cache"))
        with (patch.object(run, "gpu", return_value=lease()), patch.object(run, "make_room"),
              patch.object(run, "judge", return_value=["answer"]),
              patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)})):
            self.assertEqual(run.logged({"device": "cuda", "log": False}, [("take", "ref", None)], Path, {}),
                             ["answer"])
        self.assertEqual(events, ["lease", "empty_cache", "release"])

    def test_review_artifact_scores_single_take_or_reports_missing_data(self):
        step = {"takes": ["take"], "reference": "ref", "brief": "Café", "device": "cpu", "log": False}
        answer = json.dumps({"drift": .1, "adherence": .9, "confidence": 1, "text": "", "uncertain": False})
        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            root = Path(folder)
            with patch.object(run, "judge", return_value=[answer]):
                path = run.run(step, root, root.joinpath, None)
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.startswith('{\n  "reference": "ref",'))
            self.assertTrue(text.endswith("\n"))
            self.assertIn("Café", text)
            assessment = json.loads(text)["assessment"]
            self.assertEqual(assessment["benchmark"]["disagreement"], .22)
            self.assertEqual(assessment["benchmark"]["n"], 91)
            self.assertIn("self-reported", assessment["limits"])
            self.assertEqual(run.measure(step, path), {"scored": True, "drift": .1, "adherence": .9, "ocr": 1})
            with (patch.object(run, "logged", return_value=[]),
                  self.assertRaisesRegex(ValueError, "zip[(][)] argument")):
                run.run(step, root, root.joinpath, None)
            for rows in ([], [{"raw": "unparseable"}]):
                path.write_text(json.dumps({"takes": rows}), encoding="utf-8")
                self.assertEqual(run.measure(step, path), {"scored": False})

    def test_distinct_candidates_are_sent_after_the_reference_and_keep_their_answers(self):
        from PIL import Image

        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            root = Path(folder)
            colors = {"reference.png": (100, 0, 0), "a.png": (0, 100, 0), "b.png": (0, 0, 100)}
            for name, color in colors.items():
                Image.new("RGB", (32, 32), color).save(root / name)
            step = {"takes": ["a.png", "b.png"], "reference": "reference.png",
                    "brief": "A figure", "device": "cpu", "max_edge": 32, "log": False}

            def answers(requests, device):
                self.assertEqual(device, "cpu")
                for i, (prompt, images) in enumerate(requests):
                    self.assertIn(step["brief"], prompt)
                    self.assertEqual([im.getpixel((0, 0)) for im in images],
                                     [colors[step["reference"]], colors[step["takes"][i]]])
                    yield json.dumps({"drift": i / 2, "adherence": 1 - i / 2,
                                      "confidence": 1, "uncertain": False, "text": ""})

            with patch.object(run, "local_answers", side_effect=answers):
                report = json.loads(run.run(step, root, root.joinpath, None).read_text())
            self.assertEqual([(r["input"], r["drift"], r["adherence"]) for r in report["takes"]],
                             [("a.png", 0, 1), ("b.png", .5, .5)])

    def test_a_small_edit_called_unrelated_is_doubted(self):
        row = {"drift": 1, "adherence": .8, "confidence": .9, "text": "", "review": []}
        self.assertIn("adherence", run.doubt(row, 7.5)["review"][0])
        for other, difference in (({}, 25), ({"adherence": 0}, 7.5), ({"drift": .5}, 7.5)):
            self.assertEqual(run.doubt({**row, **other}, difference)["review"], [])

    def test_a_perfect_score_for_two_unlike_pictures_is_doubted(self):
        from PIL import Image, ImageDraw

        with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
            root = Path(folder)
            for name, ground, coat in (("ref.png", "navy", "olive"), ("other.png", "white", "pink")):
                image = Image.new("RGB", (300, 500), ground)
                ImageDraw.Draw(image).ellipse((60, 40, 240, 460), fill=coat)
                image.save(root / name)
            Image.open(root / "ref.png").resize((150, 250)).save(root / "copy.png")
            step = {"takes": ["copy.png", "other.png"], "reference": "ref.png", "brief": "A figure", "device": "cpu", "log": False}
            answer = json.dumps({"drift": 0, "adherence": 1, "confidence": 1, "text": "", "uncertain": False})
            with patch.object(run, "judge", return_value=[answer, answer]):
                report = json.loads(run.run(step, root, root.joinpath, None).read_text())
        copy, other = report["takes"]
        self.assertLess(copy["pixel_difference"], 3)
        self.assertEqual((copy["review"], report["review"]), ([], ["other.png"]))
        self.assertIn("contradicts", other["review"][0])

    def test_plan_prepares_shortlist_and_ocr_requirements(self):
        from capabilities.lookreview import plan

        visual = {"group": "qwen3-vl-4b-instruct", "path": "visual.safetensors"}
        embed = {"group": "qwenembed", "path": "embed.safetensors"}
        locks = [embed, {"group": "unused", "path": "other.safetensors"}, visual]
        shortlist = {"references": ["$first", "$second"], "shortlist": 1, "device": "cpu"}
        self.assertEqual(plan.needs(shortlist), {"group": "cpu"})
        self.assertEqual(plan.install_options(), [{"shortlist": 1}])
        self.assertEqual(plan.weights(shortlist, locks), [visual, embed])
        self.assertEqual(plan.weights({"reference": "$first"}, locks), [visual])
        plan.validate({**shortlist, "min_ocr": .8, "expected_text": "Test label"})
        with self.assertRaisesRegex(ValueError, "^min_ocr requires expected_text$"):
            plan.validate({**shortlist, "min_ocr": .8})

    def test_shortlist_memory_follows_the_shared_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for kind in ("copyreview", "lookreview"):
                target = base / kind / "manifest.json"
                target.parent.mkdir()
                spec = json.loads((registry.BASE / kind / "manifest.json").read_text())
                if kind == "copyreview":
                    spec["engines"]["shortlist"]["cuda_mib_est"] = 5500
                target.write_text(json.dumps(spec))
            plugins, errors = registry.discover(base)
        self.assertEqual(errors, {})
        self.assertEqual(plugins["lookreview"]["engines"]["shortlist"]["cuda_mib_est"], 5500)

    def test_shortlisted_pairs_are_all_gated(self):
        step = {"takes": ["a", "b"], "references": ["r1", "r2"], "brief": "Map", "device": "cpu"}
        with self.assertRaisesRegex(ValueError, "shortlist"):
            plan.validate(step)
        step.update(shortlist=2)
        plan.validate(step)
        with self.assertRaisesRegex(ValueError, "reference"):
            plan.validate(dict(step, reference="r3"))
        selected = {"a": [("r1", 1.), ("r2", .3)], "b": [("r2", .9), ("r1", .6)]}
        answer = dict(adherence=1, drift=0, confidence=1, text="", uncertain=False)
        answers = [json.dumps(answer)] * 3 + [json.dumps(dict(answer, drift=.8))]
        with tempfile.TemporaryDirectory() as tmp, patch("capabilities.copyreview.search.shortlist", return_value=selected), \
                patch.object(run, "judge", return_value=answers):
            path = run.run(step, Path(tmp), Path(tmp).joinpath, None)
            self.assertEqual(run.measure(step, path)["drift"], .8)
            rows = json.loads(path.read_text())["takes"]
            self.assertEqual([row["reference"] for row in rows], ["r1", "r2", "r2", "r1"])
            self.assertEqual([row["cosine"] for row in rows], [1., .3, .9, .6])

    def test_uncertainty_text_and_worst_take(self):
        step = {"brief": "A label", "expected_text": "A", "reference": "ref", "device": "cpu",
                "takes": ["a", "b"], "qa": "qa.json", "look": "look.json"}
        good = dict(adherence=1, drift=0, confidence=1, text="A", uncertain=False)
        bad = dict(good, drift=.8, adherence=.2, text="B", uncertain=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ref").write_bytes(b"reference")
            lock = {"schema": "artpipe.look.v1", "style": "flat", "palette": [], "references": ["ref"],
                    "sha256": {"ref": run.sha(root / "ref")}}
            (root / "look.json").write_text(json.dumps(lock))
            qa = {"takes": {"a": {"input": "a"}, "b": {"input": "b", "issues": ["seam"]}}}
            (root / "qa.json").write_text(json.dumps(qa))
            with patch.object(run, "judge", return_value=map(json.dumps, [good, bad])):
                path = run.run(step, root, root.joinpath, None)
            self.assertEqual(json.loads(path.read_text())["takes"][1]["review"],
                             ["uncertain", "text differs", "qacheck"])
            self.assertEqual(run.measure(step, path),
                             {"scored": True, "drift": .8, "adherence": .2, "ocr": 0})
            (root / "ref").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                run.context(step, root.joinpath)
        self.assertIn("raw", run.assess(json.dumps(dict(good, drift=True)), step))
        with self.assertRaises(ValueError):
            plan.validate({"min_ocr": 0})

    def test_repeated_pairs_are_answered_from_the_review_log(self):
        from PIL import Image
        step = {"brief": "A label", "reference": "ref.png", "device": "cpu", "takes": ["a.png"], "max_edge": 64}
        answer = json.dumps(dict(adherence=1, drift=0, confidence=1, text="", uncertain=False))
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            root = Path(tmp)
            for name, colour in (("ref.png", "red"), ("a.png", "blue")):
                Image.new("RGB", (8, 8), colour).save(root / name)
            with patch.dict("os.environ", {"ARTPIPE_REVIEW_LOG": str(root / "log.jsonl")}):
                with patch.object(run, "judge", return_value=[answer]) as first:
                    run.run(step, root, root.joinpath, None)
                with patch.object(run, "judge", return_value=[]) as second:
                    path = run.run(step, root, root.joinpath, None)
                rows = [json.loads(line) for line in (root / "log.jsonl").read_text().splitlines()]
            takes = json.loads(path.read_text())["takes"]
        self.assertEqual(first.call_count, 1)
        self.assertEqual(second.call_count, 0)
        self.assertEqual([r["event"] for r in rows], ["review", "cached"])
        self.assertEqual(takes[0]["adherence"], 1)

    def test_manifest_declares_numpy_used_by_pixel_difference(self):
        import registry

        self.assertIn("numpy", registry.PLUGINS["lookreview"]["needs"]["packages"])
        self.assertIn("numpy", registry.needs({"kind": "lookreview"})["packages"])
