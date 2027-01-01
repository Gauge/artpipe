"""Offline tests for the standard vision reviewer tool (eval/artpipe/refset/reviewer.py)."""
from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe/refset"))
import reviewer as RV  # noqa: E402


def _synthetic_figure(wide: bool = False) -> Image.Image:
    w, h = (500, 520) if wide else (320, 520)
    arr = np.full((h, w, 3), 200, dtype=np.uint8)
    cx = w // 2
    arr[40:130, cx - 35:cx + 35] = (40, 175, 175)     # head/hair
    arr[130:270, cx - 40:cx + 40] = (240, 242, 250)   # torso
    arr[270:460, cx - 85:cx + 85] = (175, 205, 240)   # skirt
    arr[460:500, cx - 30:cx + 30] = (65, 130, 225)    # shoes
    if wide:
        arr[145:175, 30:w - 30] = (236, 196, 176)     # outstretched arms
    return Image.fromarray(arr)


class _MockVisionServer:
    def __init__(self, handler_fn):
        self.handler_fn = handler_fn
        self.active = 0
        self.peak_active = 0
        self.requests: list[dict] = []
        self.lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                auth = self.headers.get("Authorization", "")
                with outer.lock:
                    outer.active += 1
                    outer.peak_active = max(outer.peak_active, outer.active)
                    outer.requests.append({"path": self.path, "auth": auth, "body": body})
                try:
                    status, payload = outer.handler_fn(self.path, auth, body)
                finally:
                    with outer.lock:
                        outer.active -= 1
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, fmt, *args):
                return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": .01}, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"


class ReviewerClientTest(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=scratch)
        self.tmp = Path(self._tmp.name)
        env = {k: v for k, v in os.environ.items() if not k.startswith("ARTPIPE_VLM_")}
        self.settings = settings = self.tmp / "setup.json"   # the loopback test endpoint, declared self-hosted and accepted
        settings.write_text(json.dumps({"schema": "artpipe.setup/2", "settings": {"endpoints": {"env": {"location": "self-hosted", "terms": {"accepted_by": "user", "host": "127.0.0.1"}}}}}))
        env.update(ARTPIPE_VLM_URL="http://127.0.0.1:9/v1", ARTPIPE_VLM_MODEL="test-model",
                   ARTPIPE_REVIEW_LOG=str(self.tmp / "reviews.jsonl"), ARTPIPE_SETUP_FILE=str(settings))
        self._env = mock.patch.dict(os.environ, env, clear=True)
        self._env.start()
        self.addCleanup(self._env.stop)
        self.img_ref = self.tmp / "ref.png"
        self.img_turn = self.tmp / "turn.png"
        self.img_wide = self.tmp / "tpose.png"
        _synthetic_figure(False).save(self.img_ref)
        _synthetic_figure(False).save(self.img_turn)
        _synthetic_figure(True).save(self.img_wide)

    def tearDown(self):
        self._tmp.cleanup()

    def test_parse_json_object_handles_thinking_and_fences(self):
        raw = "<think>Check yaw and dress details {not json}</think>\n```json\n{\"est_yaw\": 135, \"raw_score\": 8}\n```"
        self.assertEqual(RV.parse_json_object(raw), {"est_yaw": 135, "raw_score": 8})
        prose_nested = (
            "## Notes\nFeet OK.\n```json\n"
            "{\"est_yaw\": 135, \"checklist\": {\"feet\": {\"severity\": \"none\", \"note\": \"ok\"}}, \"raw_score\": 9}\n```"
        )
        parsed = RV.parse_json_object(prose_nested)
        self.assertEqual(parsed["raw_score"], 9)
        self.assertIn("checklist", parsed)
        self.assertIsNone(RV.parse_json_object("plain prose with no braces"))

    def test_build_review_panels_creates_full_pair_and_zoomed_crops(self):
        big = _synthetic_figure(False).resize((960, 1400))
        panels = RV.build_review_panels(big, self.img_ref, max_size=1024, include_crops=True)
        self.assertEqual(len(panels), 3)
        # Full panel places front beside candidate, with candidate scaled down to <= 1024 tall (+ header/pad).
        self.assertLessEqual(panels[0].height, 1024 + RV.HEADER_H + 2 * RV.PAD)
        with Image.open(self.img_ref) as ref:
            ref_width = ref.width
        self.assertEqual(panels[0].width, ref_width + int(960 * 1024 / 1400) + 3 * 16)
        native = RV.build_review_panels(big, self.img_ref, include_crops=False)[0]
        self.assertEqual(native.height, 1400 + RV.HEADER_H + 2 * RV.PAD)
        self.assertEqual(native.width, ref_width + big.width + 3 * 16)

        wide_panels = RV.build_review_panels(self.img_wide, self.img_ref, max_size=1024, include_crops=True)
        self.assertEqual(len(wide_panels), 3)
        single_panels = RV.build_review_panels(self.img_wide, self.img_ref, max_size=1024, panel_mode="single")
        self.assertEqual(len(single_panels), 1)
        self.assertLessEqual(single_panels[0].height, 1024)
        solo = RV.build_review_panels(self.img_turn, None, max_size=512, include_crops=False)
        self.assertEqual(len(solo), 1)

    def test_single_compact_and_reasoning_effort_options(self):
        default_client = RV.ReviewerClient(lock_dir=self.tmp / "locks")
        self.assertEqual(RV.DEFAULT_MAX_SLOTS, 6)
        self.assertEqual(default_client.concurrency, 6)
        self.assertEqual(default_client.max_slots, 6)
        self.assertEqual(default_client.panel_mode, "three")
        self.assertEqual(default_client.checklist_mode, "full")
        self.assertIsNone(default_client.reasoning_effort)
        self.assertIsNone(RV.ReviewerClient(reasoning_effort="default", lock_dir=self.tmp / "locks").reasoning_effort)

        def reply(path, auth, body):
            self.assertEqual(body.get("reasoning_effort"), "low")
            parts = body["messages"][0]["content"]
            self.assertEqual(len(parts), 2)  # prompt + 1 combined sheet
            return 200, {
                "model": body["model"],
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps({
                            "est_yaw": 135,
                            "checklist": {k: "none" for k in RV.CHECKLIST_KEYS},
                            "raw_score": 9,
                            "summary": "none",
                        }),
                    },
                }],
            }

        with _MockVisionServer(reply) as srv:
            client = RV.ReviewerClient(
                srv.base_url, "test-model",
                panel_mode="single", checklist_mode="compact", reasoning_effort="low",
                lock_dir=self.tmp / "locks",
            )
            res = client.review_view(self.img_turn, front=self.img_ref, yaw=135)
            self.assertTrue(res["ok"])
            self.assertTrue(res["accept"])
            self.assertGreaterEqual(res["score"], 9.0)

    def test_score_checklist_enforces_severity_caps_and_yaw_upgrade(self):
        clean = {
            "est_yaw": 138,
            "checklist": {k: {"severity": "none", "note": ""} for k in RV.CHECKLIST_KEYS},
            "raw_score": 9,
        }
        clean["checklist"]["ornaments"] = {"severity": "minor", "note": "flower slightly occluded"}
        good_res = RV.score_checklist(clean, yaw=135)
        self.assertTrue(good_res["accept"])
        self.assertGreaterEqual(good_res["score"], 8.5)
        self.assertFalse(good_res["angle_error"])
        self.assertFalse(good_res["dress_front_on_back"])

        # Straight-back yaw=175 on target 135 deterministically upgrades angle to major and fails accept.
        bad_angle = {
            "est_yaw": 175,
            "checklist": {k: {"severity": "none", "note": ""} for k in RV.CHECKLIST_KEYS},
            "raw_score": 9,
        }
        ang_res = RV.score_checklist(bad_angle, yaw=135)
        self.assertFalse(ang_res["accept"])
        self.assertTrue(ang_res["angle_error"])
        self.assertEqual(ang_res["severities"]["angle"], "major")

        # Dress front on back flags on back views (135) and is suppressed on front/side views (90).
        fob_parsed = {
            "est_yaw": 135,
            "checklist": {
                **{k: {"severity": "none", "note": ""} for k in RV.CHECKLIST_KEYS},
                "dress_front_on_back": {"severity": "major", "note": "pleated split on back"},
            },
            "raw_score": 4,
        }
        self.assertTrue(RV.score_checklist(fob_parsed, yaw=135)["dress_front_on_back"])
        self.assertFalse(RV.score_checklist(fob_parsed, yaw=90)["dress_front_on_back"])

    def test_review_view_sends_three_panels_and_scores_checklist(self):
        def reply(path, auth, body):
            self.assertEqual(path, "/v1/chat/completions")
            return 200, {
                "model": body["model"],
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "inspecting panels 1..3",
                        "content": json.dumps({
                            "est_yaw": 135,
                            "checklist": {
                                **{k: {"severity": "none", "note": ""} for k in RV.CHECKLIST_KEYS},
                                "feet": {"severity": "major", "note": "bare ankles instead of tights"},
                            },
                            "raw_score": 5,
                            "summary": "bare ankles instead of tights",
                        }),
                    },
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40},
            }

        with _MockVisionServer(reply) as srv:
            client = RV.ReviewerClient(
                srv.base_url, "test-model", api_key="top-secret-token",
                max_tokens=8000, lock_dir=self.tmp / "locks",
            )
            self.assertNotIn("top-secret-token", repr(client))
            res = client.review_view(self.img_turn, front=self.img_ref, yaw=135)
            self.assertTrue(res["ok"])
            self.assertFalse(res["accept"])
            self.assertLessEqual(res["score"], 6.0)
            self.assertNotIn("top-secret-token", json.dumps(res))

            sent = srv.requests[0]
            self.assertEqual(sent["auth"], "Bearer top-secret-token")
            self.assertEqual(sent["body"]["model"], "test-model")
            self.assertEqual(sent["body"]["max_tokens"], 8000)
            parts = sent["body"]["messages"][0]["content"]
            self.assertEqual(len(parts), 4)  # text prompt + 3 PNG panels

    def test_identical_view_review_is_served_from_the_review_log(self):
        def reply(path, auth, body):
            return 200, {"model": body["model"], "choices": [{"finish_reason": "stop", "message": {
                "content": json.dumps({"est_yaw": 135, "checklist": {k: {"severity": "none", "note": ""}
                                                                      for k in RV.CHECKLIST_KEYS},
                                       "raw_score": 9, "summary": "none"})}}]}

        with _MockVisionServer(reply) as srv:
            client = RV.ReviewerClient(srv.base_url, "test-model", lock_dir=self.tmp / "locks")
            checks = {"identity_body": {"ok": True, "value": 0.9, "limit": 0.7}}
            first = client.review_view(self.img_turn, front=self.img_ref, yaw=135, checks=checks)
            again = client.review_view(self.img_turn, front=self.img_ref, yaw=135)
            other = client.review_view(self.img_turn, front=self.img_ref, yaw=225)
            control = client.review_view(self.img_turn, front=self.img_ref, yaw=135, fresh=True)
            unlogged = RV.ReviewerClient(srv.base_url, "test-model", lock_dir=self.tmp / "locks", log=None)
            unlogged.review_view(self.img_turn, front=self.img_ref, yaw=135)
        self.assertEqual(len(srv.requests), 4)
        self.assertTrue(first["accept"] and not first.get("cached"))
        self.assertTrue(again["cached"])
        self.assertEqual((again["score"], again["image_hash"]), (first["score"], first["image_hash"]))
        self.assertFalse(other.get("cached") or control.get("cached"))
        rows = [json.loads(x) for x in (self.tmp / "reviews.jsonl").read_text().splitlines()]
        reviews = [r for r in rows if r["event"] == "review"]
        self.assertEqual(len(reviews), 3)
        self.assertEqual(reviews[0]["checks"], checks)
        self.assertEqual(reviews[0]["verdict"], "accept")
        self.assertEqual(len(reviews[0]["refs"]), 1)

    def test_batch_respects_concurrency_cap_and_preserves_order(self):
        together = threading.Barrier(2)

        def reply(path, auth, body):
            prompt = body["messages"][0]["content"][0]["text"]
            idx = int(prompt.split("#")[-1])
            if idx < 2:
                together.wait(5)
            return 200, {
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"idx": idx})}}],
            }

        items = [{"id": f"item_{i}", "prompt": f"check #{i}", "images": [self.img_ref]} for i in range(7)]
        with _MockVisionServer(reply) as srv:
            client = RV.ReviewerClient(
                srv.base_url, "test-model", concurrency=3, max_slots=3, lock_dir=self.tmp / "locks"
            )
            out = client.review_batch(items)
            self.assertLessEqual(srv.peak_active, 3)
            self.assertGreaterEqual(srv.peak_active, 2)
            self.assertEqual([r["id"] for r in out], [f"item_{i}" for i in range(7)])
            self.assertEqual([r["parsed"]["idx"] for r in out], list(range(7)))

    def test_machine_wide_file_lock_semaphore_caps_across_processes(self):
        from render_lock import file_lock

        entered, release, received = threading.Event(), threading.Event(), threading.Lock()
        arrivals = 0

        def reply(path, auth, body):
            nonlocal arrivals
            with received:
                arrivals += 1
                place = arrivals
                if place == 2:
                    entered.set()
            if place <= 2:
                release.wait()
            return 200, {"choices": [{"finish_reason": "stop", "message": {"content": "{\"ok\": 1}"}}]}

        locks = self.tmp / "shared_locks"
        batch_file = self.tmp / "jobs.json"
        batch_file.write_text(
            json.dumps([{"id": f"j{i}", "prompt": "p", "images": [str(self.img_ref)]} for i in range(4)]),
            encoding="utf-8",
        )
        cmd = [
            sys.executable,
            str(ROOT / "eval/artpipe/refset/reviewer.py"),
            "--batch", str(batch_file),
            "--model", "test-model",
            "--concurrency", "3",
            "--max-slots", "2",
            "--lock-dir", str(locks),
        ]
        with _MockVisionServer(reply) as srv:
            with subprocess.Popen([*cmd, "--base-url", srv.base_url, "--out", str(self.tmp / "o1.json")],
                                  stdout=subprocess.PIPE) as p1, \
                 subprocess.Popen([*cmd, "--base-url", srv.base_url, "--out", str(self.tmp / "o2.json")],
                                  stdout=subprocess.PIPE) as p2:
                try:
                    self.assertTrue(entered.wait(15))
                    for slot in range(2):
                        with self.assertRaises(BlockingIOError), file_lock(locks / f"vlm.{slot}.lock", blocking=False):
                            pass
                finally:
                    release.set()
                for process in (p1, p2):
                    try:
                        stdout, _ = process.communicate(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        raise
                    self.assertEqual(process.returncode, 0)
                    self.assertTrue(json.loads(stdout)["ok"])
            self.assertEqual(len(srv.requests), 8)
            self.assertLessEqual(srv.peak_active, 2)
            self.assertEqual(srv.peak_active, 2)
            self.assertTrue((locks / "vlm.0.lock").is_file())
            self.assertTrue((locks / "vlm.1.lock").is_file())

    def test_length_truncation_retries_with_changed_seed(self):
        calls = []

        def reply(path, auth, body):
            calls.append(body)
            if len(calls) == 1:
                return 200, {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}
            return 200, {"choices": [{"finish_reason": "stop", "message": {"content": "{\"score\": 6}"}}]}

        with _MockVisionServer(reply) as srv:
            client = RV.ReviewerClient(
                srv.base_url, "test-model", max_tokens=6000, retries=1, retry_delay=0.01, lock_dir=self.tmp / "locks"
            )
            res = client.review("Judge.", [self.img_ref])
            self.assertTrue(res["ok"])
            self.assertEqual(res["parsed"], {"score": 6})
            self.assertEqual(len(calls), 2)
            self.assertEqual([c["max_tokens"] for c in calls], [6000, 6000])
            self.assertEqual([c["temperature"] for c in calls], [0, 0])
            self.assertNotEqual(calls[0]["seed"], calls[1]["seed"])
            self.assertEqual([a["outcome"] for a in res["attempts"]], ["length", "answered"])

    def test_endpoint_budget_and_retry_temperature_apply_to_both_clients(self):
        def reply(path, auth, body):
            first = not body["seed"]
            completion_tokens = body["max_tokens"] if first else 25
            return 200, {
                "choices": [{"finish_reason": "stop", "message": {"content": "  " if first else '{"score": 8}'}}],
                "usage": {"completion_tokens": completion_tokens},
            }

        doc = json.loads(self.settings.read_text())
        doc["settings"]["endpoints"]["env"].update(max_tokens=40000, temperature=0.2, retry_temperature=0.6, timeout=20)
        self.settings.write_text(json.dumps(doc))
        with _MockVisionServer(reply) as srv, mock.patch.dict(os.environ, ARTPIPE_VLM_URL=srv.base_url):
            basic = RV.vlm_client.ask_result("Judge.", cache=False)
            reviewer = RV.ReviewerClient(log=None, lock_dir=self.tmp / "locks")
            self.assertEqual(reviewer.timeout, 20)
            full = reviewer.review("Judge.", max_tokens=45000, temperature=0)
            self.assertEqual([r["body"]["temperature"] for r in srv.requests], [0.2, 0.6, 0, 0.6])
            self.assertEqual([r["body"]["max_tokens"] for r in srv.requests], [40000, 40000, 45000, 45000])
            self.assertTrue(all("reasoning_effort" not in r["body"] for r in srv.requests))
            for result, tokens in ((basic, 40000), (full, 45000)):
                self.assertTrue(result["ok"])
                self.assertEqual([a["outcome"] for a in result["attempts"]], ["empty", "answered"])
                self.assertEqual([a["usage"]["completion_tokens"] for a in result["attempts"]], [tokens, 25])
                self.assertTrue(all(a["seconds"] >= 0 for a in result["attempts"]))

    def test_default_limit_covers_the_full_budget_at_the_slowest_measured_rate(self):
        self.assertEqual(RV.vlm_client.default_timeout(32768), 1311)
        self.assertEqual(RV.vlm_client.default_timeout(6000), 1200)
        self.assertIsNone(RV.ReviewerClient(lock_dir=self.tmp / "locks").timeout)

    def test_slot_wait_does_not_count_against_the_attempt_limit(self):
        locks = self.tmp / "locks"
        held, release = threading.Event(), threading.Event()
        clock = mock.Mock(wraps=time)
        now = [100.0]
        clock.monotonic.side_effect = lambda: now[0]
        slot = RV.vlm_client.slot

        def hold():
            with slot(locks, 1):
                held.set()
                release.wait()

        @contextmanager
        def waited(*args, **kwargs):
            now[0] += .6
            release.set()
            with slot(*args, **kwargs):
                yield

        def reply(request, deadline):
            self.assertAlmostEqual(deadline - now[0], .3)
            return {"choices": [{"finish_reason": "stop", "message": {"content": '{"score": 7}'}}]}, None

        holder = threading.Thread(target=hold)
        holder.start()
        try:
            self.assertTrue(held.wait(5))
            client = RV.ReviewerClient("http://127.0.0.1:1/v1", "test-model", max_slots=1, lock_dir=locks, log=None)
            with (mock.patch.object(RV.vlm_client, "slot", waited),
                  mock.patch.object(RV.vlm_client, "time", clock),
                  mock.patch.object(RV.vlm_client, "_read_until", side_effect=reply)):
                result = client.review("Judge.", timeout=0.3)
        finally:
            release.set()
            holder.join()
        self.assertTrue(result["ok"])
        self.assertEqual(result["slot_seconds"], 0.6)
        self.assertEqual(result["timeout"], 0.3)
        self.assertEqual([a["outcome"] for a in result["attempts"]], ["answered"])

    def test_wall_clock_limit_cancels_slow_body_and_skips_verdict(self):
        partial, disconnected = threading.Event(), threading.Event()
        now = [0.0]
        clock = mock.Mock(wraps=time)
        clock.monotonic.side_effect = lambda: now[0]
        hooks = mock.Mock(wraps=threading)
        owner = self

        class ExchangeDone(threading.Event):
            def wait(self, delay=None):
                owner.assertTrue(partial.wait(5))
                owner.assertAlmostEqual(delay, .2)
                now[0] += delay
                return self.is_set()

        hooks.Event.side_effect = ExchangeDone

        class TrickleHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b" ")
                self.wfile.flush()
                partial.set()
                try:
                    if self.connection.recv(1) == b"":
                        disconnected.set()
                except ConnectionResetError:
                    disconnected.set()

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), TrickleHandler) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
            thread.start()
            try:
                client = RV.ReviewerClient(f"http://127.0.0.1:{server.server_port}/v1", "test-model",
                                           lock_dir=self.tmp / "locks", log=None)
                with (mock.patch.object(RV.vlm_client, "time", clock),
                      mock.patch.object(RV.vlm_client, "threading", hooks)):
                    result = client.review("Judge.", timeout=0.2)
                self.assertFalse(result["ok"])
                self.assertEqual(result["outcome"], "stalled")
                self.assertEqual(result["error"], "no complete reply within 0.2 s")
                self.assertEqual([a["outcome"] for a in result["attempts"]], ["stalled"])
                self.assertIsNone(result["parsed"])
                self.assertNotIn("accept", result)
                self.assertEqual(result["seconds"], .2)
                self.assertTrue(disconnected.wait(1))
            finally:
                server.shutdown()
                thread.join()

    def test_two_empty_answers_end_without_a_verdict(self):
        def reply(path, auth, body):
            return 200, {"choices": []}

        with _MockVisionServer(reply) as srv, mock.patch.dict(os.environ, ARTPIPE_VLM_URL=srv.base_url):
            with self.assertRaises(RV.vlm_client.RequestFailed) as failure:
                RV.vlm_client.ask_json("Judge.", cache=False)
            result = failure.exception.result
            self.assertEqual(result["outcome"], "empty")
            self.assertEqual([a["outcome"] for a in result["attempts"]], ["empty", "empty"])
            self.assertEqual([r["body"]["max_tokens"] for r in srv.requests], [32768, 32768])
            self.assertEqual([r["body"]["temperature"] for r in srv.requests], [0, 0])
            self.assertIsNone(result["parsed"])

    def test_retries_on_503_reload_and_connection_errors(self):
        attempts = []

        def reply(path, auth, body):
            attempts.append(1)
            if len(attempts) <= 2:
                return 503, {"error": {"message": "Connection refused", "type": "profile_unavailable"}}
            return 200, {"choices": [{"finish_reason": "stop", "message": {"content": "{\"score\": 8}"}}]}

        with _MockVisionServer(reply) as srv:
            client = RV.ReviewerClient(
                srv.base_url, "test-model", retries=3, retry_delay=0.01, lock_dir=self.tmp / "locks"
            )
            res = client.review("Judge.", [self.img_ref])
            self.assertTrue(res["ok"])
            self.assertEqual(res["parsed"], {"score": 8})
            self.assertEqual(len(attempts), 3)

    def test_key_comes_only_from_settings_and_is_scrubbed(self):
        secret = "secret_key_value_987654"
        settings = self.tmp / "settings.json"
        settings.write_text(json.dumps({"vision": {"key": secret}}), encoding="utf-8")
        os.environ.update(ARTPIPE_VLM_KEY="raw-env-key", OPENAI_API_KEY="raw-env-key")  # never read
        self.assertIsNone(RV.ReviewerClient(lock_dir=self.tmp / "locks")._api_key)
        os.environ.update(ARTPIPE_VLM_KEY_FILE=str(settings), ARTPIPE_VLM_KEY_PATH="vision.key")

        def fail_echo(path, auth, body):
            return 401, {"error": f"bad key {auth}"}

        with _MockVisionServer(fail_echo) as srv:
            client = RV.ReviewerClient(srv.base_url, retries=0, lock_dir=self.tmp / "locks")
            self.assertNotIn(secret, repr(client))
            res = client.review("Judge.", [self.img_ref])
            self.assertEqual(srv.requests[0]["auth"], f"Bearer {secret}")
            self.assertEqual(srv.requests[0]["body"]["model"], "test-model")
            self.assertFalse(res["ok"])
            self.assertNotIn(secret, json.dumps(res))
            self.assertIn("[REDACTED]", res["error"])

    def test_endpoint_and_lock_folder_must_be_configured_inside_the_project(self):
        with self.assertRaises(ValueError):
            RV.ReviewerClient(lock_dir=Path(ROOT.anchor) / "artpipe-outside-locks")
        self.assertEqual(RV.default_lock_dir().parts[-3:], ("data", "artpipe", "locks"))
        os.environ.pop("ARTPIPE_VLM_URL")
        with self.assertRaises(RuntimeError):
            RV.ReviewerClient(lock_dir=self.tmp / "locks")

if __name__ == "__main__":
    unittest.main()
