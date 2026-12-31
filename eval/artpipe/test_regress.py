"""Offline comparisons only. Tiny, disposable manifests replace every renderer."""
import argparse
import copy
from importlib.util import find_spec
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import main
import regress
import regress_metrics as metrics
import render_lock

LIMITS = {"image_rmse": .02, "rms_db": .5, "spectral_tv": .05}


def options(*args):
    parser = argparse.ArgumentParser()
    regress.add_parser(parser.add_subparsers())
    return parser.parse_args(["regress", *args])


def signals(media):
    return {"media": {"sample": media}, "fixed": {}}


class CatalogTests(unittest.TestCase):
    def test_catalog_and_selection(self):
        cases, _ = regress.catalog(main.ROUTE)
        self.assertEqual(len([name for name in cases if not name.startswith(("recipe-", "example-"))]), 31)
        self.assertEqual(set(main.ROUTE) - regress.ENGINE_ONLY, {k for case in cases.values() for k in case["kinds"]})
        for kind in main.registry.PLUGINS.keys() - regress.ENGINE_ONLY:
            self.assertIn("example-" + kind, cases)
        self.assertTrue(all(type(c["seed"]) is int and c["seconds"] > 0 and c["backend"] for c in cases.values()))
        for args, expected in [
            (["--kind", "dialogue"], {"dialogue", "qwen"}),
            (["--kind", "lathe", "--case", "turntable", "icon"], {"turntable"}),
            (["--changed", "tools/artpipe/capabilities/cutout/run.py"], {"pixel", "example-cutout"}),
        ]:
            names = {c["id"] for c in regress.select(options(*args), cases, main.ROUTE)}
            self.assertTrue(expected.issubset(names))
            self.assertNotIn("icon", names)
        changed = list(regress.select(options("--changed", "tools/artpipe/sound.py"), cases, main.ROUTE))
        self.assertIn("example-voice", {c["id"] for c in changed})
        self.assertNotIn("turntable", {c["id"] for c in changed})
        for args in [("--case", "../foo"), ("--changed", "../foo"), ("--kind", "unknown"), ("--budget", "nan")]:
            with self.assertRaises(ValueError):
                list(regress.select(options(*args), cases, main.ROUTE))

    def test_no_engine_checks_or_templates(self):
        for count in (1, 8, 20, 37):
            brief = {"goal": "video", "steps": count}
            self.assertTrue(regress.format_only(brief))
            self.assertEqual(brief["steps"], count)
        for kind in regress.ENGINE_ONLY:
            self.assertFalse(regress.format_only({"goal": kind}))
            self.assertFalse(regress.format_only({"steps": [{"kind": kind}]}))
        job = {"steps": [{"kind": "litsprite"}, {"kind": "shadowproxy"}, {"kind": "animexport"}]}
        self.assertTrue(regress.format_only(job))

    def test_fresh_graph_preserves_text_and_blocks_server_cache_hits(self):
        graph = {"a": {"class_type": "CLIPTextEncode", "inputs": {"text": "台  "}},
                 "b": {"class_type": "KSampler", "inputs": {"seed": 123}}}
        regress.fresh_text(graph, "nonce")
        key = graph["a"]["inputs"]["text"][0]
        text = graph[key]["inputs"]
        self.assertEqual(text["string"][text["start"]:text["end"]], "台  ")
        self.assertEqual(graph["b"]["inputs"]["seed"], 123)
        run = mock.Mock(done={"x": {"id": "x", "graphs": [{"prompt_id": "p", "graph": "a.json"}]}})
        run.verified.return_value.read_text.return_value = json.dumps(graph)
        history = {"p": {"status": {"messages": [["execution_cached", {"nodes": ["b"]}]]}}}
        with self.assertRaisesRegex(ValueError, "reused render"):
            regress.evidence(run, lambda url: history)

    def test_idle_window_and_yield(self):
        tick = [0]
        busy = {45}
        gate = regress.IdleGate(lambda: tick[0] not in busy, clock=lambda: tick[0],
                                sleep=lambda sec: tick.__setitem__(0, tick[0] + sec))
        gate.wait()
        self.assertEqual(tick[0], 240)
        gate.wait()
        self.assertEqual(tick[0], 240)
        busy.add(240)
        gate.wait()
        self.assertEqual(tick[0], 435)


class ComparisonTests(unittest.TestCase):
    def test_companion_layout_is_stable_across_runs_but_registration_matters(self):
        for name, field in (("25d.json", "pages"), ("atlas.json", "frames"), ("stack.json", "slices"),
                            ("dirsprite.json", "directions"), ("scene.json", "layers"), ("tile3d.json", "items")):
            with self.subTest(name=name):
                path = mock.Mock()
                path.name = name

                def companion(run, offset):
                    path.read_text.return_value = json.dumps({
                        field: [{"x": offset, "y": 0}], "source": run, "preview_threads": len(run),
                        "provenance": {"path": run}, "shaders": [run]})
                    return metrics.sidecar(path, False)

                original = companion("a", 0)
                self.assertEqual(original, companion("second", 0))
                self.assertNotEqual(original, companion("a", 1))

    @unittest.skipUnless(find_spec("PIL"), "needs Pillow")
    def test_decoded_pixels_and_calibration(self):
        from PIL import Image, PngImagePlugin
        image = Image.new("RGBA", (4, 3), (220, 30, 60, 255))
        value = signals(metrics.image_signal(image))
        buf = io.BytesIO()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("renderer", "different")
        image.save(buf, format="PNG", pnginfo=metadata)
        with Image.open(buf) as decoded:
            same = signals(metrics.image_signal(decoded))
        self.assertTrue(metrics.compare(value, same, LIMITS)["bit_exact"])
        minor = signals(metrics.image_signal(Image.new("RGB", (4, 3), (219, 30, 60))))
        pair = metrics.compare(value, minor, LIMITS)
        self.assertFalse(pair["bit_exact"])
        self.assertFalse(pair["failures"])
        self.assertTrue(metrics.compare(value, minor, LIMITS, [])["failures"])
        self.assertFalse(metrics.compare(value, minor, LIMITS, pair["varying"])["failures"])
        blank = signals(metrics.image_signal(Image.new("RGBA", (4, 3))))
        self.assertIn("image_rmse", metrics.compare(value, blank, LIMITS)["failures"][0])
        self.assertTrue(metrics.compare(value, signals(metrics.image_signal(image.resize((5, 3)))), LIMITS)["failures"])

    @unittest.skipUnless(find_spec("PIL"), "needs Pillow")
    def test_sizes_and_alpha_no_automatic_tolerance(self):
        from PIL import Image
        for width, height, alpha in ((1, 17, 255), (17, 1, 1), (9, 9, 120), (65, 41, 0)):
            with self.subTest(size=(width, height), alpha=alpha):
                image = Image.new("RGBA", (width, height), (190, 80, 33, alpha))
                a = signals(metrics.image_signal(image))
                image.putalpha(255 - alpha)
                b = signals(metrics.image_signal(image))
                pair = metrics.compare(a, b, {})
                self.assertFalse(pair["bit_exact"])
                self.assertTrue(metrics.compare(a, b, {}, pair["varying"])["failures"])
                with self.assertRaisesRegex(ValueError, "explicit"):
                    regress.review_limits(pair, None)
                self.assertIn("image_rmse", regress.review_limits(pair, '{"image_rmse":1}'))
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    regress.review_limits(pair, '{"image_rmse":0}')
        for invalid in ('{"rms_db": -1}', '{"unknown": 1}', '{"image_rmse": 1e999}', '[]'):
            with self.assertRaises(ValueError):
                regress.review_limits(pair, invalid)

    @unittest.skipUnless(find_spec("numpy"), "needs NumPy")
    def test_pcm_gain_spectrum_and_sample_count(self):
        import numpy as np

        def tone(freq=440, gain=1, count=4096, channels=1):
            pcm = (np.sin(np.arange(count) * freq * np.pi / 4000) * 9000 * gain).astype("<i2")[:, None]
            with mock.patch("wavcheck.read_wav16", return_value=(pcm.repeat(channels, axis=1), 8000)):
                return signals(metrics.audio_signal("fake.wav"))

        original = tone()
        self.assertTrue(metrics.compare(original, tone(), LIMITS)["bit_exact"])
        self.assertFalse(metrics.compare(original, tone(gain=.99), LIMITS)["failures"])
        self.assertIn("rms_db", metrics.compare(original, tone(gain=.5), LIMITS)["failures"][0])
        self.assertIn("spectral_tv", metrics.compare(original, tone(freq=1700), LIMITS)["failures"][0])
        self.assertTrue(metrics.compare(original, tone(count=4095), LIMITS)["failures"])
        for freq, samples, channels in ((110, 257, 1), (372, 2048, 2), (1760, 4097, 2)):
            a = tone(freq, 1, samples, channels)
            b = tone(freq, .5, samples, channels)
            pair = metrics.compare(a, b, {})
            self.assertAlmostEqual(pair["distances"]["sample"]["rms_db"], 6.02, places=2)
            self.assertFalse(metrics.compare(a, b, {"rms_db": 7, "spectral_tv": .05}, ["sample"])["failures"])

    def test_non_media_results_always_block_drift(self):
        report = {"geometry": {"topology": {"open_edges": 0}}, "warnings": [], "path": "a.glb"}
        self.assertEqual(metrics.glb_result(report), metrics.glb_result({**report, "path": "b.glb"}))
        old = {"fixed": {"glbcheck": metrics.glb_result(report), "checks": [{"ok": True}],
                         "timing": [40, 42, 40]}, "media": {}}
        new = copy.deepcopy(old)
        new["fixed"]["timing"][1] = 41
        new["fixed"]["glbcheck"]["geometry"]["topology"]["open_edges"] = 1
        new["fixed"]["checks"].clear()
        self.assertEqual(metrics.compare(old, new, LIMITS)["failures"], ["checks", "glbcheck", "timing"])

    @unittest.skipUnless(find_spec("PIL"), "needs Pillow")
    def test_video_checks_varying_presentation_timestamps_and_pixels(self):
        metadata = {"streams": [{"width": 2, "height": 1, "time_base": "1/1000", "avg_frame_rate": "25/1"}],
                    "frames": [{"best_effort_timestamp": 0, "pkt_duration": 30},
                               {"best_effort_timestamp": 30, "duration": 50}]}
        fixed, media = {}, {}
        with mock.patch("subprocess.check_output", return_value=json.dumps(metadata)), \
                mock.patch("subprocess.Popen") as process:
            decoder = process.return_value.__enter__.return_value
            decoder.stdout = io.BytesIO(bytes(8) + b"\xff" * 8)
            decoder.wait.return_value = 0
            metrics.video_signals(Path("sample.mp4"), "video", fixed, media)
        self.assertEqual(fixed["video/timing"][-1], [[0, 30], [30, 50]])
        self.assertNotEqual(media["video#0"]["sha256"], media["video#1"]["sha256"])


class RunnerTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.output = self.home / regress.HISTORY
        self.calls = 0
        self.duration = 40
        self.runs = {}
        self.enterContext(mock.patch("runs.Run", side_effect=lambda root, path, home: self.runs[path]))
        self.enterContext(mock.patch.object(regress, "sha", return_value="manifest digest"))
        case = {"id": "tiny", "seed": 7, "seconds": 3, "kinds": ["particles"],
                "backend": "python", "job": {"goal": "particles", "seed": 7}}
        self.cases = {"tiny": case}
        self.enterContext(mock.patch.object(regress, "runtime_home", self.home))
        self.enterContext(mock.patch.object(regress, "catalog", return_value=(self.cases, {})))

    def fake(self, job, *, fresh):
        self.assertTrue(fresh)
        self.assertEqual(job["steps"][0]["seed"], 7)
        self.calls += 1
        key = "test" + str(self.calls)
        folder = Path("output/artpipe") / key
        path = folder / "asset/atlas.json"
        manifest = (folder / "manifest.json").as_posix()
        row = {"id": "asset", "result": {"path": path.as_posix()},
               "checks": [{"name": "decode", "ok": True}], "files": {"atlas.json": "digest"}}
        run = self.runs[manifest] = mock.Mock(folder=folder, manifest=manifest, state={"state": "ok"},
                                            done={"asset": row})
        fixture = run.verified.return_value
        fixture.name, fixture.suffix = path.name, path.suffix
        fixture.read_text.return_value = json.dumps({"frames": [{"duration": self.duration}]})
        return {"ok": True, "manifest": manifest, "results": {"asset": path.as_posix()}}

    def run_cli(self, *args):
        return regress.command(options(*args), self.fake, None, main.ROUTE)

    def test_idle_checks_broker_queue_utilization_and_lock(self):
        lock = self.home / "render.lock"
        queue = {"queue_running": [], "queue_pending": []}
        with mock.patch.object(render_lock, "LOCK_PATH", lock), \
                mock.patch("subprocess.check_output", return_value="2\n3\n") as probe:
            def sample():
                return regress.idle(lambda url: queue)
            self.assertTrue(sample())
            queue["queue_pending"].append(1)
            self.assertFalse(sample())
            queue["queue_pending"].clear()
            with render_lock.render_lock(lock):
                self.assertFalse(sample())
            for output in ("10\n", "1\n14\n", "", "N/A"):
                probe.return_value = output
                with mock.patch("sys.stderr", io.StringIO()):
                    self.assertFalse(sample())
            probe.return_value = "0"
            (self.home / "broker.sqlite3").touch()
            for state in ("queued", "leased", "running", "waiting", "done"):
                db = sqlite3.connect(":memory:")
                db.execute("CREATE TABLE jobs(state TEXT)")
                db.execute("INSERT INTO jobs VALUES (?)", (state,))
                with mock.patch("sqlite3.connect", return_value=db):
                    self.assertEqual(sample(), state == "done")

    def test_budget_and_failed_case_cannot_promote(self):
        self.assertEqual(self.run_cli("--list", "--budget", "5")["skipped"], ["tiny"])
        self.assertEqual(self.run_cli("--list", "--budget", "6")["estimated_seconds"], 6)
        self.assertFalse(self.calls)
        with mock.patch.object(self, "fake", return_value={"ok": False, "error": "renderer died"}), \
                mock.patch("sys.stderr", io.StringIO()):
            result = self.run_cli()
        self.assertFalse(result["ok"])
        self.assertTrue(result["cases"][0]["new_failure"])
        with self.assertRaisesRegex(ValueError, "failed render"):
            self.run_cli("--accept", "tiny", "--reviewer", "test")

    def test_review_history_repeats_regression_and_tampering(self):
        first = self.run_cli()
        self.assertTrue(first["ok"])
        self.assertEqual(self.calls, 2)
        self.assertEqual(first["cases"][0]["status"], "unreviewed")
        self.assertTrue(first["cases"][0]["bit_exact"])
        self.assertFalse((self.output / "baselines").exists())
        with self.assertRaisesRegex(ValueError, "reviewer"):
            self.run_cli("--accept", "tiny")
        approved = self.run_cli("--accept", "tiny", "--run", first["run"], "--reviewer", "agent")
        path = self.home / approved["baseline"]
        self.assertEqual(regress.read(path)["reviewer"], "agent")
        def check(repeat=False):
            return regress.execute_case(self.cases["tiny"], {}, self.fake, None, path, repeat, None)

        self.assertEqual(check()["status"], "pass")
        self.assertEqual(self.calls, 3)
        self.duration += 1
        self.assertEqual(check()["status"], "regression")
        repeated = check(True)
        self.assertTrue(repeated["pair"]["bit_exact"])
        self.assertEqual(repeated["status"], "regression")
        self.assertEqual(self.calls, 6)
        self.runs["output/artpipe/test2/manifest.json"].verified.side_effect = ValueError("changed output")
        with self.assertRaisesRegex(ValueError, "changed output"):
            self.run_cli("--accept", "tiny", "--reviewer", "agent")
        self.assertEqual(regress.read(path)["run"], first["run"])

    def test_report_order(self):
        rows = [{"id": state, "status": state, "bit_exact": True, "seconds": 1, "new_failure": True}
                for state in ("pass", "unreviewed", "regression")]
        report = regress.publish(self.home, rows, [])
        self.assertFalse(report["ok"])
        self.assertEqual([row["id"] for row in report["cases"]], ["regression", "unreviewed", "pass"])
        self.assertEqual(report["summary"]["pass_rate"], .5)
