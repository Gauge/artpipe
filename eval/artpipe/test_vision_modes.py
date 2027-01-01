"""Exercise caller review modes against faked chat completions."""
import base64
from contextlib import ExitStack, nullcontext
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))

import art_config
from broker import Broker
import inspect_checks
import job_timing
import qacheck
from standard_reviewer import ReviewerClient
import steer
import visual_review
import vlm_client


class VisionModesTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.home = Path(stack.enter_context(TemporaryDirectory()))
        self.path = self.home / "sample.png"
        Image.new("RGB", (640, 320), "white").save(self.path)
        self.ep = {"type": "openai", "model": "fixture", "url": "", **art_config.VLM_DEFAULTS}
        stack.enter_context(patch.object(vlm_client, "_endpoint_for", return_value=self.ep))
        stack.enter_context(patch.object(art_config, "read_key", return_value=""))
        stack.enter_context(patch("paths.resolve_runtime_home", return_value=self.home))
        stack.enter_context(patch.object(vlm_client, "slot", side_effect=lambda *a, **k: nullcontext()))
        stack.enter_context(patch.object(vlm_client.urllib.request, "Request", side_effect=lambda url, data, headers: data))
        stack.enter_context(patch("reviewlog.ReviewLog", return_value=None))
        stack.enter_context(patch.object(vlm_client, "_read_until", side_effect=self.endpoint))
        self.requests = []
        self.responses = []

    def endpoint(self, request, deadline):
        body = json.loads(request)
        self.requests.append(body)
        findings, finish = self.responses.pop(0)
        content = json.dumps({"findings": findings}) if findings is not None else ""
        return {"choices": [{"finish_reason": finish, "message": {"content": content}}]}, None

    @staticmethod
    def finding(box, severity=2):
        return {"kind": "artifact", "image": 1, "box": box, "severity": severity,
                "confidence": .8, "evidence": "The edge smears into the corner."}

    def test_mode_views_and_findings(self):
        a = self.finding([10, 10, 150, 150], 1)
        b = self.finding([90, 90, 190, 190])
        c = self.finding([650, 700, 780, 880])
        for mode, rows, expected, toggles, widths in (
            ("accurate", [[a]], [a], [True], [640]),
            ("fast", [[a, b], [c]], [b, c], [False, False], [640, 640]),
            ("strict", [[a], [b], [c], []], [a, b, c], [True, False, False, False], [640, 640, 640, 640]),
            ("lenient", [[a, c], [b], []], [a, b], [True, False, False], [640, 640, 640]),
        ):
            with self.subTest(mode=mode):
                self.requests.clear()
                self.responses = [(row, "stop") for row in rows]
                result = visual_review.review_image(self.path, mode)
                self.assertTrue(result["ok"])
                self.assertFalse(result["pass"])
                self.assertEqual([f["box"] for f in result["findings"]],
                                 [[v / 1000 for v in f["box"]] for f in expected])
                if mode == "lenient":
                    self.assertEqual([f["support"] for f in result["findings"]], [2, 2])
                self.assertEqual([r["chat_template_kwargs"]["enable_thinking"] for r in self.requests], toggles)
                for body, width in zip(self.requests, widths):
                    image, prompt = body["messages"][0]["content"]
                    self.assertTrue(prompt["text"].startswith(visual_review.typed()))
                    with Image.open(io.BytesIO(base64.b64decode(image["image_url"]["url"].split(",")[1]))) as sent:
                        self.assertEqual(sent.size, (width, width // 2))

    def test_native_overview_above_old_edge_limit(self):
        Image.new("RGB", (1800, 900)).save(self.path)
        self.ep.update(model="qwen4-swift")
        self.responses = [([], "stop")]
        row = visual_review.review_image(self.path)
        self.assertEqual(row["looks"][0]["sent_size"], (1800, 900))
        image = self.requests[0]["messages"][0]["content"][0]
        with Image.open(io.BytesIO(base64.b64decode(image["image_url"]["url"].split(",")[1]))) as sent:
            self.assertEqual(sent.size, (1800, 900))

    def test_oversized_look_uses_native_crop_and_maps_boxes(self):
        Image.new("RGB", (1600, 800)).save(self.path)
        self.ep.update(image_max_pixels=320000, image_cap_source="fake endpoint profile")
        self.responses = [([self.finding([100, 200, 500, 800])], "stop"), ([], "stop")]
        row = visual_review.review_image(self.path)
        detail, overview = row["looks"]
        self.assertEqual(detail["source_box"], (400, 200, 1200, 600))
        self.assertEqual(detail["sent_size"], (800, 400))
        self.assertEqual(overview["source_box"], (0, 0, 1600, 800))
        self.assertEqual(row["findings"][0]["box"], [.3, .35, .5, .65])

    def test_near_cap_sends_one_fitted_whole_view(self):
        from vision_detail import DETAIL_MIN_WHOLE_SCALE, needs_detail

        Image.new("RGB", (1000, 1000)).save(self.path)
        self.ep.update(image_max_pixels=810000, image_cap_source="fake endpoint profile")
        self.assertEqual(DETAIL_MIN_WHOLE_SCALE, .9)
        self.assertTrue(needs_detail((1000, 1000), 809999))
        self.responses = [([], "stop")]
        row = visual_review.review_image(self.path)
        self.assertEqual([(look["region"], look["sent_size"]) for look in row["looks"]],
                         [("overview", (900, 900))])
        self.responses = [([], "stop")]
        self.assertTrue(vlm_client.ask_result("Inspect image 1.", [self.path], cache=False)["ok"])
        self.assertEqual(len(self.requests[-1]["messages"][0]["content"]), 2)

    def test_unknown_cap_uses_one_model_metadata_probe(self):
        self.ep.update(url="http://fixture.invalid/v1")
        raw = {"data": [{"id": "fixture", "image_max_tokens": 512, "image_token_edge": 32}]}
        with (patch.dict(vlm_client._PROBED_CAPS, clear=True),
              patch.object(vlm_client, "_probe_models", return_value=raw) as probe):
            for _ in range(2):
                self.assertEqual(vlm_client.image_profile(self.ep),
                                 (524288, "http://fixture.invalid/v1/models"))
            probe.assert_called_once()

    def test_raw_review_payload_includes_native_detail_for_large_input(self):
        with Image.new("RGB", (1600, 800), "white") as image:
            image.putpixel((600, 400), (10, 20, 30))
            image.save(self.path)
        self.ep.update(image_max_pixels=320000, image_cap_source="fake endpoint profile")
        self.responses = [([], "stop")]
        result = vlm_client.ask_result("Inspect image 1.", [self.path], cache=False)
        self.assertTrue(result["ok"])
        overview, crop, prompt = self.requests[0]["messages"][0]["content"]
        self.assertIn("Image 2 is a detail crop of image 1", prompt["text"])
        with Image.open(io.BytesIO(base64.b64decode(crop["image_url"]["url"].split(",")[1]))) as sent:
            self.assertEqual(sent.size, (800, 400))
            self.assertEqual(sent.getpixel((200, 200)), (10, 20, 30))
        self.assertNotEqual(overview, crop)

    def test_length_with_valid_json_and_empty_are_inspection_errors(self):
        for payload, finish, outcome in (([], "length", "length"), (None, "stop", "empty")):
            with self.subTest(outcome=outcome):
                self.responses = [(payload, finish)] * 2
                row = inspect_checks.inspect_images([self.path], checks=["vision"])
                self.assertFalse(row["ok"])
                self.assertFalse(row["pass"])
                self.assertIn(outcome, row["reasons"]["vision"])
                self.assertGreaterEqual(self.requests[-1]["max_tokens"], 32768)

    def test_reviewer_class_uses_same_mode_and_reports_rejected_toggle(self):
        client = ReviewerClient("fixture", "fixture", api_key="", log=None)
        self.responses = [([], "stop"), ([], "stop")]
        result = client.review_image(self.path, mode="fast")
        self.assertTrue(result["pass"])
        self.assertEqual([r["chat_template_kwargs"]["enable_thinking"] for r in self.requests], [False, False])
        with patch.object(vlm_client, "_read_until", return_value=(None, (422, "unknown enable_thinking", {}))):
            result = client.review_image(self.path)
        self.assertFalse(result["ok"])
        self.assertEqual(result["looks"][0]["thinking_status"], "rejected")

    def test_endpoint_without_thinking_control_and_single_local_sample(self):
        self.ep["thinking_control"] = "none"
        self.responses = [([], "stop")]
        result = visual_review.review_image(self.path)
        self.assertTrue(result["pass"])
        self.assertEqual(result["looks"][0]["thinking_status"], "unsupported")
        self.assertNotIn("chat_template_kwargs", self.requests[0])
        key = visual_review.timing_key("accurate", self.ep)
        with patch.object(art_config, "resolve", return_value=self.ep):
            measured = visual_review.estimate("accurate", self.home)
            self.assertEqual((measured["samples"], measured["evidence"]), (1, "local runs"))
            Broker(self.home).record_step("extra", key, False, 6, None, None)
            steps = [{"id": "review", "kind": "qacheck", "media": "image",
                      "takes": {"sample": "sample.png"}, "vision_mode": "accurate"}]
            row, = job_timing.estimate(steps, steer.backend, home=self.home)["steps"]
            self.assertEqual((row["mode"], row["samples"], row["seconds"][1]), ("accurate", 2, 6))
            fallback = visual_review.estimate("fast", self.home)
            self.assertEqual(fallback["samples"], 0)
            self.assertGreater(fallback["seconds"][1], fallback["seconds"][0])

    def test_still_brief_review_reports_findings_on_delivery(self):
        brief = {"goal": "background", "prompt": "A valley", "seed": 17}
        with patch.object(vlm_client, "configured", return_value=True), patch("picture_gate.asked", return_value=False):
            self.assertFalse([step for step in steer.expand(dict(brief))["steps"] if "vision_mode" in step])   # an endpoint for other questions
        steps = steer.expand({**brief, "vision_mode": "accurate"})["steps"]
        step = steps[-1]
        self.assertEqual((step["vision_mode"], step["takes"]), ("accurate", {"source": "@asset_deliverable"}))
        self.responses = [([self.finding([100, 100, 200, 200])], "stop")]
        report = json.loads(qacheck.qacheck(step, self.home, lambda _: self.path, None).read_text())
        take = report["takes"]["source"]
        self.assertFalse(take["vision"]["pass"])
        self.assertEqual((take["issues"], take["hard_failures"], take["score"], report["ranking"]), ([], [], 1.0, ["source"]))
        self.assertTrue(report["vision_review"]["done"])
        self.assertIn("31 of 57", report["vision_review"]["hint"])
        self.assertIn("remarks on source", qacheck.hints(self.home)[0])

    def test_a_review_that_fails_keeps_the_measures_and_says_so(self):
        step = {"kind": "qacheck", "media": "image", "takes": {"a": "a.png"}, "checks": {"alpha_coverage": {"min": 0}}}
        plain = json.loads(qacheck.qacheck(step, self.home, lambda _: self.path, None).read_text())["takes"]["a"]
        self.assertEqual(qacheck.hints(self.home), [])
        problem = art_config.ConfigProblem("role_unset", "roles.vision", "no endpoint", "name one")
        for mode in ("accurate", "gate"):
            for bad in ({"side_effect": problem}, {"side_effect": OSError("connection refused.")}, {"side_effect": KeyError("choices")},
                        {"return_value": {"ok": False, "pass": False, "why": "no readable answer"}}):
                with self.subTest(mode=mode, bad=bad), patch.object(visual_review, "review_image", **bad):
                    report = json.loads(qacheck.qacheck({**step, "vision_mode": mode}, self.home, lambda _: self.path, None).read_text())
                    take = report["takes"]["a"]
                    self.assertEqual({k: take[k] for k in plain}, plain)
                    self.assertIsNone(take["vision"]["pass"])
                    self.assertEqual((report["vision_review"]["done"], report["ranking"]), (False, ["a"]))
                    warning = qacheck.hints(self.home)[0]
                    self.assertIn("the vision review of a was not done", warning)
                    self.assertNotIn(".. The measured checks stand", warning)

    def test_a_resized_sprite_keeps_vision_review_of_what_is_delivered(self):
        brief = {"goal": "sprite", "prompt": "A red fox", "seed": 17, "deliverable_size": [256, 256]}
        for finish, kinds in (({}, ["upscale", "qacheck"]), ({"finish": True}, ["qacheck", "edit", "upscale", "qacheck"])):
            with self.subTest(finish=finish):
                steps = steer.expand({**brief, **finish, "vision_mode": "accurate"})["steps"]
                self.assertEqual([step["kind"] for step in steps[1:]], kinds)
                self.assertEqual(steps[-1]["takes"], {"source": "@asset_deliverable"})

    def test_fenced_bare_list_reply_is_parsed_like_r13(self):
        reply = "```json\n[\n  " + json.dumps(self.finding([355, 165, 575, 280])) + "\n]\n```"
        parsed = visual_review.parse_findings(reply)
        self.assertEqual([f["box"] for f in parsed], [[0.355, 0.165, 0.575, 0.28]])
        self.assertIsNone(visual_review.parse_findings('[{"kind": "artifact"}]'))
        self.assertIsNone(visual_review.parse_findings("no findings"))
