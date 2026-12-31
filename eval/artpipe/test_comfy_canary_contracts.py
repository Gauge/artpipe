"""Canary fingerprint contracts with synthetic offline media and host records."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import comfy_canary as canary
import host_info
import probe
import setup_settings
from test_glbcheck import _pack_glb


class ComfyCanaryContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.current_host = canary._current_host
        self.enterContext(patch.object(canary, "_current_host",
                                      side_effect=AssertionError("host inventory must be stubbed")))

    def test_graph_digest_ignores_only_volatile_saver_and_loader_fields(self):
        names = ("SaveGLB", "SaveAudioMP3", "SaveAudioOpus", "SaveWEBM", "LoadImage", "SaveImage")
        graph = {str(i): {"class_type": kind, "inputs": {"filename_prefix": "alpha", "image": "staged-a", "value": i}}
                 for i, kind in reversed(list(enumerate(names)))}
        normalized = {key: {"class_type": node["class_type"], "inputs": {"value": node["inputs"]["value"]}}
                      for key, node in graph.items()}
        expected = hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()
        self.assertEqual(canary.graph_sha(graph), expected)
        changed = {key: {**node, "inputs": {**node["inputs"], "image": "staged-b", "filename_prefix": "beta"}}
                   for key, node in graph.items()}
        self.assertEqual(canary.graph_sha(changed), expected)

    def test_image_fingerprint_reads_three_exact_frames_and_accepts_jpeg_webp(self):
        colors = [(255, 0, 0), (0, 200, 0), (0, 0, 140)]
        frames = [Image.new("RGB", (4, 2), color) for color in colors]
        path = self.root / "fixture.gif"
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0)
        result = canary.fingerprint(path)
        thumbs = result.pop("thumbs")
        self.assertEqual(result, {"type": "image", "size": [4, 2], "frames": 3, "mean": [255., 0., 0.]})
        self.assertEqual([(tuple(thumb[:3]), len(thumb)) for thumb in thumbs], [(color, 3072) for color in colors])
        self.assertTrue(all(bytes(thumb) == bytes(color) * 1024 for thumb, color in zip(thumbs, colors)))
        for suffix, method in ((".jpeg", "JPEG"), (".webp", "WEBP")):
            path = self.root / ("fixture" + suffix)
            Image.new("RGB", (4, 2), (71, 71, 71)).save(path, format=method, lossless=True)
            info = canary.fingerprint(path)
            self.assertEqual((info["type"], info["size"], info["frames"], info["mean"]),
                             ("image", [4, 2], 1, [71., 71., 71.]))

    def test_audio_fingerprint_uses_equal_time_edges_and_signed_samples(self):
        path = self.root / "fixture.wav"
        samples = [(i * 501) % 12000 - 6000 for i in range(1030)]
        payloads = [struct.pack("<1030h", *samples) + b"z", struct.pack("<h", 128)]
        with patch.object(canary.shutil, "which", return_value="fixture-ffmpeg") as which, \
                patch.object(canary.subprocess, "run", side_effect=[subprocess.CompletedProcess([], 0, stdout=payload)
                                                                  for payload in payloads]) as execute:
            result = canary.fingerprint(path)
            quiet = canary.fingerprint(path)
        self.assertEqual(which.call_args_list[0].args, ("ffmpeg",))
        self.assertEqual(execute.call_args_list[0].args, ([
            "fixture-ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-",
        ],))
        self.assertEqual(execute.call_args_list[0].kwargs,
                         {"capture_output": True, "timeout": 120, "check": True, "stdin": subprocess.DEVNULL})
        self.assertEqual((result["type"], result["seconds"], len(result["envelope"])), ("audio", .064, 64))
        self.assertEqual([result["envelope"][i] for i in (0, 1, 2, 20, 21, 63)],
                         [-20.15, -17.92, -21., -19.71, -21.64, -21.1])
        self.assertEqual(quiet, {"type": "audio", "seconds": 0., "envelope": [-100.] * 63 + [-48.16]})

    def test_glb_fingerprint_counts_indexed_triangles_and_merges_extents(self):
        path = self.root / "fixture.glb"
        document = {"accessors": [
            {"count": 5, "min": [-1., -2., 0.], "max": [2., 1., 3.123456789]},
            {"count": 9}, {"count": 4, "min": [-2., -1., -.25], "max": [1., 3., 2.]},
        ], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1},
                                     {"attributes": {"POSITION": 2}}]}], "extra": ""}
        while len(json.dumps(document, separators=(",", ":"))) % 4:
            document["extra"] += "a"
        path.write_bytes(_pack_glb(document, b"fixture blob"))
        self.assertEqual(canary.fingerprint(path),
                         {"type": "mesh", "vertices": 9, "triangles": 3, "extent": [4., 5., 3.37346]})
        path.write_bytes(b"fixture")
        self.assertEqual(canary.fingerprint(path),
                         {"type": "file", "bytes": 7, "sha256": hashlib.sha256(b"fixture").hexdigest()})

    def test_compare_rounding_and_type_specific_tolerances(self):
        self.assertEqual(canary.compare({"type": "audio"}, {"type": "mesh"}),
                         (False, {"type": ["audio", "mesh"]}))
        image = {"type": "image", "size": [1, 1], "frames": 1, "thumbs": [[0, 0, 0]], "mean": [0., 0., 0.]}
        actual = dict(image, thumbs=[[1, 0, 0]], mean=[.12345, 0., 0.])
        self.assertEqual(canary.compare(image, actual), (True, {"thumb_mad": .333, "mean_delta": .123}))
        audio = {"type": "audio", "seconds": 1., "envelope": [-6.5, -3.5]}
        actual = dict(audio, seconds=1.01, envelope=[-8., -5.])
        self.assertEqual(canary.compare(audio, actual), (False, {"envelope_db": 1.5, "duration_rel": .0099}))
        mesh = {"type": "mesh", "vertices": 20, "triangles": 10, "extent": [1., 0., 2.]}
        self.assertEqual(canary.compare(mesh, dict(mesh, extent=[1., 0., 2.2])),
                         (False, {"count_rel": 0., "extent_rel": .0909}))
        self.assertAlmostEqual(canary._rel(0., 1e-10), .1)

    def test_only_a_required_family_must_have_a_golden(self):
        fixture = {"graph_sha256": "graph-a", "fingerprint": {"type": "file", "bytes": 50}}
        canary.record(self.root, dict.fromkeys(canary.FAMILIES, fixture), "fixture", host_fingerprint="host-a")
        probes = dict.fromkeys((*canary.FAMILIES, "ming-layer"), fixture)
        report = canary.evaluate(self.root, probes, host_fingerprint="host-a")
        self.assertTrue(report["ok"])
        self.assertEqual((report["families"]["ming-layer"], report["missing_golden"]), ({"state": "no_golden"}, []))
        canary.record(self.root, {"flux1": fixture}, "fixture", host_fingerprint="host-a")
        for family, expected in (("flux1", True), ("klein", False)):      # its probe graph changed here, not ComfyUI
            report = canary.evaluate(self.root, {**probes, family: dict(fixture, graph_sha256="graph-b")}, host_fingerprint="host-a")
            self.assertEqual((report["families"][family]["state"], report["ok"]), ("stale_golden", expected))
        self.assertFalse(canary.evaluate(self.root, {**probes, "flux1": dict(fixture, fingerprint={"type": "file", "bytes": 90})}, host_fingerprint="host-a")["ok"])
        self.assertFalse(canary.evaluate(self.root, {**probes, "ming-layer": {"error": "failed"}}, host_fingerprint="host-a")["ok"])
        log = canary.load(self.root)
        del log["families"]["klein"]
        canary.save(self.root, log)
        self.assertEqual(canary.evaluate(self.root, probes, host_fingerprint="host-a")["missing_golden"], ["klein"])

    def test_current_host_uses_offline_devices_and_resolved_config(self):
        devices = [{"type": "cuda", "name": "fixture", "id": "cuda:0", "compute_capability": "8.6", "driver": "1"}]
        for inventory, offline_expected, labels in (
            ({"ram_mib": 4096, "devices": []}, True, {"os_name": "linux", "arch": "x86_64"}),
            ({"ram_mib": 2048, "devices": devices, "os": "fixture-os", "arch": "fixture-arch"}, False,
             {"os_name": "fixture-os", "arch": "fixture-arch"}),
        ):
            with self.subTest(inventory=inventory), patch.object(host_info, "inventory", return_value=dict(inventory)), \
                    patch.object(probe, "offline_devices", return_value=devices) as offline, \
                    patch.object(host_info, "annotate_devices", return_value=devices) as annotate, \
                    patch.object(setup_settings, "configured_gpu_device", return_value="cuda:0"), \
                    patch.object(host_info, "resolve_device", return_value={"device": devices[0]}) as resolve, \
                    patch.object(host_info, "host_fingerprint", return_value="fixture-hash") as fingerprint:
                self.assertEqual(self.current_host(self.root)["host_fingerprint"], "fixture-hash")
                annotate.assert_called_once_with(devices, **labels)
                resolve.assert_called_once_with(devices, "cuda:0", **labels)
                self.assertEqual(fingerprint.call_args.kwargs, {"device": devices[0]})
                if offline_expected:
                    offline.assert_called_once_with(ram_mib=4096)
                else:
                    offline.assert_not_called()

    def test_records_host_safe_baselines_and_reports_each_verdict(self):
        self.assertEqual(canary.load(self.root), {"version": 1, "families": {}})
        fixture = {"graph_sha256": "graph-a", "fingerprint": {"type": "file", "bytes": 50}}
        self.assertEqual(canary.record(self.root, {"klein": fixture, "acestep": fixture, "wan": {"error": "failed"}},
                                        "fixture", host_fingerprint="host-a"), ["acestep", "klein"])
        log = canary.load(self.root)
        self.assertEqual(log["host_fingerprint"], "host-a")
        self.assertEqual(set(log["families"]), {"klein", "acestep"})
        self.assertEqual(log["families"]["klein"]["host_fingerprint"], "host-a")
        log["families"]["acestep"]["host_fingerprint"] = "host-b"
        canary.save(self.root, log)
        probes = {"klein": fixture, "acestep": fixture, "wan": {"error": "failed"}, "depth": fixture}
        report = canary.evaluate(self.root, probes, host_fingerprint="host-a")
        self.assertEqual(report["families"], {
            "klein": {"state": "within", "size_rel": 0.},
            "acestep": {"state": "stale_host", "recorded_host": "host-b", "current_host": "host-a"},
            "wan": {"state": "failed", "error": "failed"}, "depth": {"state": "no_golden"},
        })
        self.assertEqual((report["stale_host"], report["recorded_host_fingerprint"], report["current_host_fingerprint"]),
                         (["acestep"], "host-a", "host-a"))
        self.assertEqual(report["not_run"], ["sdxl", "sdxl-control", "zimage", "animagine", "anime", "mesh",
                                             "sfx", "music", "acestep-codes", "cutout", "upscale"])
        self.assertEqual(canary.evaluate(self.root, {"klein": dict(fixture, graph_sha256="graph-b")},
                                         host_fingerprint="host-a")["families"],
                         {"klein": {"state": "stale_golden"}})
        del log["families"]["klein"]["host_fingerprint"]
        canary.save(self.root, log)
        self.assertEqual(canary.evaluate(self.root, {"klein": fixture},
                                         host_fingerprint="host-b")["families"]["klein"]["recorded_host"], "host-a")

    def test_unidentified_host_is_neither_within_nor_another_host(self):
        fixture = {"graph_sha256": "graph-a", "fingerprint": {"type": "file", "bytes": 50}}
        canary.record(self.root, {"klein": fixture}, "fixture", host_fingerprint="host-a")
        nobody = {"host_fingerprint": None, "host_unidentified": "nvidia-smi failed", "host_facts": {"gpu_type": "cpu"}}
        with patch.object(canary, "_current_host", return_value=nobody):
            report = canary.evaluate(self.root, {"klein": fixture})
            self.assertEqual(report["families"]["klein"], {"state": "host_unidentified", "why": "nvidia-smi failed"})
            self.assertEqual((report["ok"], report["missing_golden"], report["changed"]), (False, ["klein"], []))
            self.assertNotIn("stale_host", report)
            # A golden recorded now names no host, so only the pictures are compared.
            canary.record(self.root, {"klein": fixture}, "fixture")
            self.assertIsNone(canary.load(self.root)["families"]["klein"]["host_fingerprint"])
            self.assertEqual(canary.evaluate(self.root, {"klein": fixture})["families"]["klein"]["state"], "within")

    def test_staleness_falls_back_to_consensus_and_ignores_missing_host(self):
        self.assertEqual(canary.check_host_staleness(self.root, None), [])
        canary.save(self.root, {"families": {"klein": {"host_fingerprint": "old"}}})
        tasks = self.root / "data/artpipe/models/tasks_2d.json"
        tasks.parent.mkdir(parents=True)
        tasks.write_text("{}")
        expected = {"artifact": str(canary.GOLDEN), "recorded_host_fingerprint": "old",
                    "current_host_fingerprint": "new", "fix_cmd": "./art comfy sandbox canary --record"}
        self.assertEqual(canary.check_host_staleness(self.root, "new"), [expected])
        tasks.write_text('{"host_fingerprint": "old-overlay"}')
        self.assertEqual(canary.check_host_staleness(self.root, "new"), [expected, {
            "artifact": "data/artpipe/models/tasks_2d.json", "recorded_host_fingerprint": "old-overlay",
            "current_host_fingerprint": "new",
            "fix_cmd": "Remove stale data/artpipe/models/tasks_2d.json, or re-measure on this host with tools/dev/art-dev sweep from a dev checkout",
        }])

    def test_song_with_drawn_codes_may_differ_but_not_fall_silent(self):
        def result(level):
            return {"graph_sha256": "g", "fingerprint": {"type": "audio", "seconds": 30.0, "envelope": [level] * 64}}
        families = ("acestep", "acestep-codes")
        canary.record(self.root, {f: result(-12.0) for f in families}, "test", host_fingerprint="here")

        def states(level):
            rows = canary.evaluate(self.root, {f: result(level) for f in families}, host_fingerprint="here")["families"]
            return [rows[f]["state"] for f in families]
        self.assertEqual(states(-12.5), ["within", "within"])
        self.assertEqual(states(-16.4), ["changed", "within"])
        self.assertEqual(states(-62.0), ["changed", "changed"])
        song = result(-12.0)
        song["fingerprint"]["envelope"] = [-9.0, -60.0] * 32  # as loud, with its pauses elsewhere
        self.assertTrue(canary.evaluate(self.root, {"acestep-codes": song}, host_fingerprint="here")
                        ["families"]["acestep-codes"]["state"] == "within")
