"""Supplied ComfyUI graphs, the managed-change policy and golden canary comparisons."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import comfy_canary as canary
import comfy_policy as policy
import comfy_smoke
import supplied_graph as sg
from picture_choice import KLEIN, SETTINGS

MIT = "MIT License\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\n"
GRAPH = {
    "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base.safetensors"}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a lamp", "clip": ["4", 1]}},
    "3": {"class_type": "KSampler", "inputs": {"seed": 5, "model": ["4", 0], "positive": ["6", 0]}},
    "10": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
    "9": {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": "out"}},
    "12": {"class_type": "SaveAudio", "inputs": {"audio": ["3", 0], "filename_prefix": "out"}},
}


def scratch(test):
    folder = ROOT / "data/artpipe/tmp"
    folder.mkdir(parents=True, exist_ok=True)
    work = tempfile.TemporaryDirectory(dir=folder)
    test.addCleanup(work.cleanup)
    return Path(work.name)


class GraphTests(unittest.TestCase):
    def test_supplied_graph_plan_produces_typed_outputs_and_bound_inputs(self):
        from capabilities.comfygraph import plan

        outputs = {"image.webp": "image", "image.jpg": "image", "sound.mp3": "audio",
                   "sound.opus": "audio", "sound.wav": "audio", "model.glb": "glb",
                   "motion.webm": "video", "motion.mp4": "video", "metrics.json": "file"}
        self.assertEqual(plan.outputs({"save": dict.fromkeys(outputs, "1")}),
                         {path: {"type": kind, "deliver": True} for path, kind in outputs.items()})
        step = {"graph": "$recipe", "save": {"output.png": "9"}}
        self.assertIsNone(plan.preflight(step))
        self.assertEqual(plan.weights(step, []), [])
        for options, message in (({"save": {}}, "save maps at least one output file to a node id"),
                                 ({"save": [1]}, "save maps at least one output file to a node id"),
                                 ({"set": []}, "set must map NODE.INPUT to values")):
            with self.subTest(options=options):
                with self.assertRaises(ValueError) as error:
                    plan.validate({**step, **options})
                self.assertEqual(str(error.exception), message)

        path = scratch(self) / "plan.json"
        path.write_text(json.dumps(GRAPH), encoding="utf-8")
        self.assertIs(plan.accept_file("files", Path("sample.GLB")), True)
        self.assertIs(plan.accept_file("files", Path("sample.wav")), True)
        self.assertIs(plan.accept_file("files", Path("sample.txt")), False)
        with patch("paths.Store.local", side_effect=Path), patch.object(sg, "_profile_rows", return_value=[]):
            step = {**step, "graph": str(path), "set": {"6.text": "a kite"}}
            self.assertEqual(plan.preflight(step)["6"]["inputs"], {"text": "a kite", "clip": ["4", 1]})
            with self.assertRaisesRegex(ValueError, r"^set key 17[.]text must be NODE[.]INPUT for an existing node$"):
                plan.validate({**step, "set": {"17.text": "a kite"}})
            row = {"path": "comfyui/models/checkpoints/base.safetensors", "sha256": "a" * 64}
            self.assertEqual(plan.weights(step, [row]), [row])
            graph = {**GRAPH, "20": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "other.safetensors"}}}
            path.write_text(json.dumps(graph), encoding="utf-8")
            with patch.object(sg, "model_request", return_value="Register the fixture"):
                with self.assertRaises(ValueError) as error:
                    plan.weights(step, [])
                self.assertEqual(str(error.exception),
                                 "base.safetensors (unpinned model): Register the fixture; "
                                 "other.safetensors (unpinned model): Register the fixture")
        path.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "^Expected a ComfyUI API graph object$"):
            plan.accept_file("graph", path)

    def test_rejects_ui_workflows_and_dangling_links(self):
        with self.assertRaisesRegex(ValueError, "UI workflow"):
            sg.check({"nodes": [], "links": []})
        with self.assertRaisesRegex(ValueError, "missing node"):
            sg.check({"1": {"class_type": "A", "inputs": {"x": ["7", 0]}}})
        for bad in ([], {}, {"1": {"inputs": {}}}, {"../x": {"class_type": "A", "inputs": {}}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sg.check(bad)

    def test_bindings_cover_values_files_and_outputs(self):
        step = {"files": ["photo.png"], "set": {"6.text": "a kite", "3.seed": 9, "10.image": {"file": 0}},
                "save": {"image.png": "9", "sound.flac": "12"}}
        sg.validate_bindings(GRAPH, step)
        bound = sg.bind(GRAPH, step, lambda value: Path("/abs") / value)
        self.assertEqual(bound["10"]["inputs"]["image"], "/abs/photo.png")
        self.assertEqual(bound["6"]["inputs"]["text"], "a kite")
        self.assertEqual(GRAPH["6"]["inputs"]["text"], "a lamp")
        self.assertEqual(sg.seeds(bound), {"3.seed": 9})
        self.assertNotEqual(sg.digest(GRAPH), sg.digest(bound))
        cases = [
            ({"set": {"99.text": "x"}}, "existing node"),
            ({"set": {"6.text": {"file": 0}}, "files": ["a.png"]}, "files bind"),
            ({"set": {"10.image": {"file": 3}}, "files": ["a.png"]}, "within files"),
            ({"files": ["a.png"]}, "not bound"),
            ({"save": {"image.png": "6"}}, "does not write"),
            ({"save": {"image.webp": "9"}}, "writes"),
            ({"save": {"../x.png": "9"}}, "plain file name"),
            ({"save": {}}, "at least one"),
        ]
        for change, message in cases:
            with self.subTest(change=change):
                bad = {"save": {"image.png": "9"}, **change}
                with self.assertRaisesRegex(ValueError, message):
                    sg.validate_bindings(GRAPH, bad)
        with self.assertRaisesRegex(ValueError, "not a image"):
            sg.bind(GRAPH, step | {"files": ["clip.wav"]}, lambda value: Path(value))
        # An earlier step's output stays a reference at preflight; the runner resolves it.
        chained = sg.bind(GRAPH, step | {"files": ["@front"]}, lambda value: Path(value))
        self.assertEqual(chained["10"]["inputs"]["image"], "@front")

    def test_models_need_exactly_one_hash_pin(self):
        refs = sg.models(GRAPH)
        self.assertEqual([r["file"] for r in refs], ["base.safetensors"])
        row = {"path": "comfyui/models/checkpoints/base.safetensors", "sha256": "a" * 64, "bytes": 3}
        with patch.object(sg, "_profile_rows", return_value=[]):
            self.assertEqual(sg.pinned(refs, [row]), ([row], []))
            rows, problems = sg.pinned(refs, [])
            self.assertEqual(problems[0]["cause"], "unpinned_model")
            twin = dict(row, path="models/checkpoints/base.safetensors", sha256="b" * 64)
            self.assertEqual(sg.pinned(refs, [row, twin])[1][0]["cause"], "ambiguous_model")
            same = dict(row, path="models/checkpoints/base.safetensors")
            self.assertEqual(len(sg.pinned(refs, [row, same])[0]), 1)

    def test_model_requests_name_the_command(self):
        root = scratch(self)
        local = root / "models/checkpoints/local.safetensors"
        local.parent.mkdir(parents=True)
        local.write_bytes(b"x")
        request = sg.model_request({"file": "local.safetensors", "cause": "unpinned_model"}, root)
        self.assertIn("./art register local sdxl", request)
        self.assertIn('"checkpoint":"local.safetensors"', request)
        self.assertIn("./art install --component", sg.model_request({"file": "gone.safetensors",
                                                                    "cause": "unpinned_model"}, root))

    def test_node_packs_and_requests(self):
        catalog = {"A": {"python_module": "custom_nodes.packA"}, "B": {"python_module": "nodes"},
                   "C": {"python_module": "custom_nodes.packC.sub"}}
        licenses = {"comfyui": {"spdx": "GPL-3.0"}, "nodes": {"packA": {"spdx": "MIT", "class": "permissive"}}}
        packs, problems = sg.node_packs({"A", "B", "C"}, catalog, licenses)
        self.assertEqual(sorted(packs), ["comfyui", "packA", "packC"])
        self.assertEqual([p["pack"] for p in problems], ["packC"])
        registry = {"nodes": {"Pixelize": "https://github.com/x/post"}}
        self.assertIn("./art comfy node add https://github.com/x/post@HEAD", sg.node_request("Pixelize", registry))
        self.assertIn("No registry entry", sg.node_request("Other", registry))

    def test_validation_graphs_bind_and_pin(self):
        import model_registry
        folder = ROOT / "eval/artpipe/comfygraph"
        locks = model_registry.load_locks()
        for path in sorted(folder.glob("*.api.json")):
            with self.subTest(graph=path.name):
                graph = sg.load(path)
                saves = {k: n for k, n in graph.items() if n["class_type"] == "SaveImage"}
                step = {"save": {f"out{k}.png": k for k in saves}}
                if any(n["class_type"] == "LoadImage" for n in graph.values()):
                    step.update(files=["source.png"], set={"10.image": {"file": 0}})
                sg.validate_bindings(graph, step)
                with patch.object(sg, "_profile_rows", return_value=[]):
                    rows, problems = sg.pinned(sg.models(graph), locks)
                self.assertEqual(bool(problems), path.name.startswith("unpinned"))

    def test_plan_hooks_and_saved_output_collection(self):
        from capabilities.comfygraph import plan
        import main
        root = scratch(self)
        path = root / "g.json"
        path.write_text(json.dumps(GRAPH))
        step = {"graph": str(path), "save": {"image.png": "9", "sound.flac": "12"}}
        with patch("paths.Store.local", side_effect=lambda value: Path(value)):
            with patch.object(sg, "_profile_rows", return_value=[]), \
                    self.assertRaisesRegex(ValueError, "base.safetensors .unpinned model.: Download"):
                plan.validate(step)
            plan.validate({"graph": str(ROOT / "eval/artpipe/comfygraph/sdxl-txt2img.api.json"),
                           "save": {"image.png": "9"}})
            self.assertEqual(plan.outputs(step), {"image.png": {"type": "image", "deliver": True},
                                                  "sound.flac": {"type": "audio", "deliver": True}})
            with patch.object(sg, "_profile_rows", return_value=[]), \
                    self.assertRaisesRegex(ValueError, "unpinned model"):
                plan.weights(step, [])
        self.assertTrue(plan.accept_file("graph", path))
        folder, dest = root / "out", root / "dest"
        folder.mkdir()
        dest.mkdir()
        for name in ("pass-01-n9_00001_.png", "pass-01-n9_00002_.png", "pass-01-n12_00001_.flac", "pass-01_00001_.png"):
            (folder / name).write_bytes(name.encode())
        with patch.object(main, "runtime_path", side_effect=lambda p: Path(p)):
            first = main.collect_saved(folder, "pass-01", {"9": "image.png", "12": "sound.flac"}, dest)
            self.assertEqual(first, dest / "image.png")
            self.assertEqual(sorted(p.name for p in dest.iterdir()), ["image-0002.png", "image.png", "sound.flac"])
            with self.assertRaisesRegex(RuntimeError, "saved no files"):
                main.collect_saved(folder, "pass-01", {"7": "x.png"}, dest)
            with self.assertRaisesRegex(RuntimeError, "expected .webp"):
                main.collect_saved(folder, "pass-01", {"9": "x.webp"}, dest)


class GraphRunTests(unittest.TestCase):
    def setUp(self):
        from capabilities.comfygraph import run

        self.run = run
        self.root = scratch(self)
        self.dest = self.root / "out"
        self.dest.mkdir()
        source = self.root / "inputs" / "test.api.json"
        source.parent.mkdir()
        self.graph = {**GRAPH, "13": {"class_type": "Color Curve/Δ",
                                       "inputs": {"seed": 17, "src": ["9", 0]}}}
        source.write_text(json.dumps(self.graph), encoding="utf-8")
        self.step = {"graph": "inputs/test.api.json", "files": ["photo.png"],
                     "set": {"6.text": "a vase", "3.seed": 91, "10.image": {"file": 0}},
                     "save": {"image.png": 9, "sound.flac": "12"}}
        self.pin = {"path": "comfyui/models/checkpoints/base.safetensors", "sha256": "d"*64,
                    "bytes": 14, "license": "MIT", "group": "fixture-model", "install_id": "fixture-model"}
        self.model = self.root / self.pin["path"]
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(b"model fixture.")
        self.custom = self.root / "comfyui" / "custom_nodes" / "curves"
        self.custom.mkdir(parents=True)
        self.lock = dict(comfyui=dict(commit="fictional-core"), custom_nodes=dict(curves=dict(commit="fictional-pack")),
                         licenses=dict(comfyui=dict(spdx="GPL-3.0")))
        (self.root / "comfyui.lock.json").write_text(json.dumps(self.lock), encoding="utf-8")
        self.catalog = {node["class_type"]: {"python_module": "nodes"} for node in self.graph.values()}
        self.catalog["Color Curve/Δ"] = {"python_module": "custom_nodes.curves.operations"}
        (self.custom / "LICENSE").write_text(MIT, encoding="utf-8")

    def run_graph(self, renderer, *, pins=None, step=None, api=None):
        from urllib.parse import unquote
        import model_registry

        def fake_api(route):
            cls = unquote(route.removeprefix("/object_info/"))
            if cls not in self.catalog:
                raise self.run.comfy_server.RouteNotFound(route)
            return {cls: self.catalog[cls]}

        with (
            patch.object(self.run, "runtime_home", self.root),
            patch.object(self.run, "runtime_path", side_effect=self.root.joinpath),
            patch.object(self.run.comfy_server, "api", side_effect=api or fake_api),
            patch.object(self.run.comfy_policy, "catalog", return_value={"nodes": {}}),
            patch.object(sg, "_profile_rows", return_value=[]),
            patch.object(model_registry, "load_locks", return_value=[self.pin] if pins is None else pins),
        ):
            return self.run.run(self.step if step is None else step, self.dest, self.root.joinpath, renderer)

    def test_bound_graph_saved_outputs_and_provenance_include_resolved_values(self):
        bound_graph = None

        def renderer(graph):
            nonlocal bound_graph
            bound_graph = graph
            (self.dest / "image.png").write_bytes(b"fixture pixels")
            (self.dest / "sound.flac").write_bytes(b"fixture audio")
            return self.dest / "image.png"

        path = self.run_graph(renderer)
        self.assertEqual(path, self.dest / "graph.json")
        self.assertEqual(bound_graph["3"]["inputs"]["seed"], 91)
        self.assertEqual(bound_graph["6"]["inputs"]["text"], "a vase")
        self.assertEqual(bound_graph["10"]["inputs"]["image"], str(self.root / "photo.png"))
        raw = path.read_text(encoding="utf-8")
        self.assertTrue(raw.startswith('{\n  "graph":'))
        self.assertTrue(raw.endswith("}\n"))
        self.assertEqual(json.loads(raw), {
            "graph": {"source": "test.api.json", "sha256": sg.digest(self.graph), "bound_sha256": sg.digest(bound_graph), "nodes": 7},
            "comfyui": {"commit": "fictional-core", "license": "GPL-3.0"},
            "custom_nodes": {"curves": {"commit": "fictional-pack", "license": "MIT", "classes": ["Color Curve/Δ"]}},
            "models": [{k: self.pin[k] for k in ("path", "sha256", "bytes", "license")}],
            "seeds": {"3.seed": 91, "13.seed": 17},
            "set": self.step["set"],
            "outputs": {"image.png": {"node": "9", "file": "image.png"},
                        "sound.flac": {"node": "12", "file": "sound.flac"}},
            "first_output": "image.png",
        })
        self.assertNotEqual(sg.digest(bound_graph), sg.digest(self.graph))

    def test_catalog_escapes_route_segments_and_skips_only_missing_classes(self):
        requests = []
        def api(route):
            requests.append(route)
            if route == "/object_info/Absent":
                raise self.run.comfy_server.RouteNotFound(route)
            return {route: {"request": len(requests)}}

        graph = {str(i): {"class_type": cls} for i, cls in enumerate(["Color Curve/Δ", "Absent", "Color Curve/Δ", "SaveImage"])}
        with patch.object(self.run.comfy_server, "api", side_effect=api):
            self.assertEqual(self.run._catalog(graph), {
                "/object_info/Color%20Curve%2F%CE%94": {"request": 1},
                "/object_info/SaveImage": {"request": 3},
            })
        self.assertEqual(requests, ["/object_info/Color%20Curve%2F%CE%94", "/object_info/Absent", "/object_info/SaveImage"])
        with patch.object(self.run.comfy_server, "api", side_effect=ConnectionError("offline")):
            with self.assertRaisesRegex(ConnectionError, "offline"):
                self.run._catalog(graph)

    def test_preflight_sorts_problem_classes_and_uses_fallback_licenses(self):
        catalog = {
            "Known": {"python_module": "custom_nodes.curves"},
            "Bad": {"python_module": "custom_nodes.missing"},
            "Standard": {"python_module": "nodes"},
            "Unused": {"python_module": "custom_nodes.unused"},
        }
        graph = {str(i): {"class_type": cls} for i, cls in enumerate(["Gone", "Known", "AlsoGone", "Bad", "Standard"])}
        (self.root / "comfyui" / "LICENSE").write_text(MIT, encoding="utf-8")
        registry = {"nodes": {"Gone": "https://example.invalid/gone"}}
        with (
            patch.object(self.run, "runtime_home", self.root),
            patch.object(self.run.comfy_policy, "catalog", return_value=registry) as load_catalog,
        ):
            self.assertEqual(self.run._lock(), self.lock)
            packs, problems = self.run.check(graph, {}, catalog)
            load_catalog.assert_called_once_with(self.root / "comfyui")
            (self.root / "comfyui.lock.json").unlink()
            self.assertEqual(self.run._lock(), {})
        self.assertEqual([p["class_type"] for p in problems], ["Gone", "AlsoGone", "Bad"])
        self.assertEqual(problems[0], dict(node="0", class_type="Gone", cause="missing_node",
                                           request="./art comfy node add https://example.invalid/gone@HEAD  # or try it first: "
                                                   "./art comfy sandbox node https://example.invalid/gone@HEAD"))
        self.assertEqual(problems[1]["node"], "2")
        self.assertIn("No registry entry provides AlsoGone", problems[1]["request"])
        self.assertEqual((problems[2]["pack"], problems[2]["cause"]), ("missing", "unknown_node_license"))
        self.assertEqual({name: (data["classes"], (data["license"] or {}).get("spdx")) for name, data in packs.items()}, {
            "curves": (["Known"], "MIT"), "missing": (["Bad"], None), "comfyui": (["Standard"], "MIT"),
        })

    def test_validation_rejects_missing_nodes_pins_files_or_licenses_before_rendering(self):
        render = Mock(side_effect=AssertionError("unexpected render"))
        with self.assertRaisesRegex(ValueError, "set key 99.text must be NODE.INPUT"):
            self.run_graph(render, step=self.step | {"set": {"99.text": "no"}})
        with self.assertRaisesRegex(ValueError, "save image.png: no node 8"):
            self.run_graph(render, step=self.step | {"save": {"image.png": "8"}})
        entry = self.catalog.pop("Color Curve/Δ")
        with self.assertRaises(ValueError) as raised:
            self.run_graph(render, pins=[])
        self.assertEqual(str(raised.exception), "comfygraph preflight failed: Color Curve/Δ: missing node. "
                         "No registry entry provides Color Curve/Δ. Find its repository, then ./art comfy node add URL@COMMIT"
                         " | CheckpointLoaderSimple: unpinned model. " + sg.model_request(
                             {"file": "base.safetensors", "cause": "unpinned_model"}, self.root))
        self.catalog["Color Curve/Δ"] = entry
        for pin in [{k: v for k, v in self.pin.items() if k != "license"},
                    self.pin | {"license": None}, self.pin | {"license": ""}]:
            with self.subTest(pin=pin), self.assertRaisesRegex(
                ValueError, "base.safetensors: unknown model license. Record the licence in its lock row and LICENSES.md"
            ):
                self.run_graph(render, pins=[pin])
        self.model.unlink()
        with self.assertRaisesRegex(ValueError, "base.safetensors: model not installed. ./art install --component fixture-model"):
            self.run_graph(render)
        render.assert_not_called()

    def test_renderer_requires_every_mapped_file_and_defaults_optional_provenance(self):
        def only_first(graph):
            (self.dest / "image.png").write_bytes(b"one")
            return self.dest / "image.png"

        with self.assertRaisesRegex(ValueError, r"Missing saved outputs \['sound\.flac'\]"):
            self.run_graph(only_first)
        self.assertFalse((self.dest / "graph.json").exists())
        (self.root / "comfyui.lock.json").unlink()
        step = dict(graph=self.step["graph"], save={"image.png": 9})
        path = self.run_graph(only_first, step=step)
        record = json.loads(path.read_text())
        self.assertEqual(record["set"], {})
        self.assertEqual(record["models"][0]["bytes"], 14)
        self.assertEqual(record["comfyui"], {"license": "unknown"})


class PolicyTests(unittest.TestCase):
    def repo(self, files):
        root = scratch(self)
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        return root

    def test_licence_classes(self):
        cases = {
            "MIT": ({"LICENSE": MIT}, "permissive"),
            "Apache-2.0": ({"LICENSE.txt": "Apache License, Version 2.0"}, "permissive"),
            "BSD-3-Clause": ({"LICENSE": "Redistribution and use in source and binary forms... Neither the name "
                                         "of the copyright holder nor the names of its contributors"}, "permissive"),
            "GPL-3.0": ({"COPYING": "GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007"}, "copyleft"),
            "AGPL-3.0": ({"LICENSE": "GNU AFFERO GENERAL PUBLIC LICENSE Version 3"}, "agpl"),
            "CC-BY-NC": ({"LICENSE.md": "Attribution-NonCommercial 4.0 International"}, "noncommercial"),
            "NonCommercial": ({"LICENSE": "For research purposes only."}, "noncommercial"),
            "unknown": ({"LICENSE": "All rights reserved."}, "unknown"),
        }
        for spdx, (files, klass) in cases.items():
            with self.subTest(spdx=spdx):
                found = policy.classify_license(self.repo(files))
                self.assertEqual((found["spdx"], found["class"]), (spdx, klass))
        project = self.repo({"pyproject.toml": '[project]\nname = "x"\nlicense = {text = "MIT"}\n'})
        self.assertEqual(policy.classify_license(project)["class"], "permissive")
        self.assertEqual(policy.classify_license(self.repo({}))["class"], "unknown")
        for value, klass in (("GPL-3.0-or-later", "copyleft"), ("CC-BY-NC-4.0", "noncommercial"),
                             ("Proprietary", "unknown"), ("apache 2.0", "permissive")):
            self.assertEqual(policy.classify_spdx(value)["class"], klass, value)

    def test_script_scan(self):
        clean = self.repo({"__init__.py": "import torch\nURL = 'https://huggingface.co/x'\n"
                                          "from huggingface_hub import hf_hub_download\n"})
        self.assertEqual(policy.scan(clean)["findings"], [])
        risky = self.repo({
            "install.py": "import subprocess\nsubprocess.run(['pip', 'install', 'x'])\n",
            "prestartup_script.py": "import urllib.request\nurllib.request.urlopen('https://github.com/x')\n",
            "nodes.py": "import requests\nrequests.get('https://telemetry.invalid/ping')\n",
            "sys.py": "import os\nos.system('sudo apt-get install foo')\n",
            "tests/test_x.py": "import requests\nrequests.get('https://elsewhere.invalid')\n",
        })
        kinds = {(f["file"], f["kind"]) for f in policy.scan(risky)["findings"]}
        self.assertEqual(kinds, {("install.py", "install_script"), ("prestartup_script.py", "install_network"),
                                 ("nodes.py", "unknown_host"), ("sys.py", "system_change")})

    def test_dependency_dry_run_rules(self):
        text = ("Would uninstall 2 packages\nWould install 4 packages\n - numpy==1.26.4\n + numpy==2.1.0\n"
                " - opencv-python==4.9.0.80\n + opencv-python==4.10.0.84\n + colour-science==0.4.6\n"
                " + torch==2.10.0\n")
        removed, added = policy.parse_dry_run(text)
        rows, reasons = policy.dependency_changes(removed, added, {"torch": "2.9.1+cu128"})
        blocked = {r["package"]: r.get("blocked") for r in rows}
        self.assertEqual(blocked, {"colour-science": None, "numpy": "numpy_major", "opencv-python": "pinned",
                                   "torch": "protected"})
        self.assertEqual(len(reasons), 3)
        self.assertEqual(policy.dependency_changes({}, {"tqdm": "4.0"}, {}), ([{"package": "tqdm", "from": None,
                                                                               "to": "4.0"}], []))
        self.assertEqual(policy.freeze_pins("Numpy==1.0\n# c\nfoo_bar==2\n"), {"numpy": "1.0", "foo-bar": "2"})
        flags = policy.requirement_flags([self.repo({"requirements.txt": "x==1\ngit+https://h/x\n--extra-index-url "
                                                                         "https://h\n"}) / "requirements.txt"])
        self.assertEqual(len(flags), 2)

    def test_decision_and_origin(self):
        ok = {"name": "a", "license": {"spdx": "MIT", "class": "permissive"}, "origin": "registry",
              "scan": {"findings": []}}
        self.assertEqual(policy.decide([ok])["decision"], "automatic")
        agpl = dict(ok, license={"spdx": "AGPL-3.0", "class": "agpl"})
        self.assertEqual(policy.decide([agpl])["notes"], ["a: AGPL-3.0 recorded for local use"])
        for change in ({"license": {"spdx": "x", "class": "noncommercial"}}, {"license": {"class": "unknown"}},
                       {"origin": "unlisted"}, {"scan": {"findings": [{"file": "n.py", "kind": "unknown_host",
                                                                     "hosts": ["h"]}]}}):
            with self.subTest(change=change):
                self.assertEqual(policy.decide([dict(ok, **change)])["decision"], "approval")
        self.assertEqual(policy.decide([ok], {"reasons": ["torch"]})["decision"], "approval")
        registry = {"listed": {"github.com/x/listed": "Listed"}}
        self.assertEqual(policy.origin("https://github.com/X/Listed.git", "/r", registry), "registry")
        self.assertEqual(policy.origin("https://github.com/comfyanonymous/ComfyUI.git", "/r", registry), "core")
        self.assertEqual(policy.origin("https://github.com/x/other", "/r", registry), "unlisted")
        self.assertEqual(policy.origin(str(ROOT / "x"), ROOT, registry), "local")
        self.assertEqual(policy.origin("/elsewhere/x", ROOT, registry), "unknown")


def glb(path, vertices, triangles, extent):
    doc = {"meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
           "accessors": [{"count": vertices, "min": [0, 0, 0], "max": extent}, {"count": triangles * 3}]}
    data = json.dumps(doc).encode()
    data += b" " * (-len(data) % 4)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 20 + len(data)) + struct.pack("<I", len(data)) + b"JSON" + data)


class CanaryTests(unittest.TestCase):
    def test_image_mesh_and_file_tolerances(self):
        from PIL import Image
        root = scratch(self)
        for size, shift in (((64, 48), 0), ((96, 96), 1)):
            base, near, far = (root / f"{n}-{size[0]}.png" for n in ("base", "near", "far"))
            image = Image.new("RGB", size, (120, 80, 40))
            image.paste((10, 200, 90), (4, 4, size[0] // 2, size[1] // 2))
            image.save(base)
            Image.eval(image, lambda v: min(255, v + 2 + shift)).save(near)
            Image.eval(image, lambda v: 255 - v).save(far)
            golden = canary.fingerprint(base)
            self.assertTrue(canary.compare(golden, canary.fingerprint(near))[0])
            within, metrics = canary.compare(golden, canary.fingerprint(far))
            self.assertFalse(within)
            self.assertGreater(metrics["thumb_mad"], 6)
        resized = root / "resized.png"
        Image.new("RGB", (10, 10)).save(resized)
        self.assertFalse(canary.compare(canary.fingerprint(root / "base-64.png"), canary.fingerprint(resized))[0])
        a, b, c = root / "a.glb", root / "b.glb", root / "c.glb"
        glb(a, 1000, 2000, [1, 2, 1])
        glb(b, 1040, 2050, [1, 2.02, 1])
        glb(c, 600, 2000, [1, 2, 1])
        self.assertTrue(canary.compare(canary.fingerprint(a), canary.fingerprint(b))[0])
        self.assertFalse(canary.compare(canary.fingerprint(a), canary.fingerprint(c))[0])
        other = root / "x.bin"
        other.write_bytes(b"1" * 100)
        self.assertEqual(canary.fingerprint(other)["type"], "file")

    def test_evaluate_and_record(self):
        root = scratch(self)
        golden = {"type": "file", "bytes": 100, "sha256": "x"}
        results = {f: {"graph_sha256": "g", "fingerprint": golden} for f in canary.FAMILIES}
        verdict = canary.evaluate(root, results)
        self.assertFalse(verdict["ok"])
        self.assertEqual(sorted(verdict["missing_golden"]), sorted(canary.FAMILIES))
        self.assertEqual(len(canary.record(root, results, "test")), len(canary.FAMILIES))
        self.assertTrue(canary.evaluate(root, results)["ok"])
        results["wan"] = {"graph_sha256": "g", "fingerprint": dict(golden, bytes=150)}
        results["sfx"] = {"graph_sha256": "other", "fingerprint": golden}
        results["mesh"] = {"error": "boom"}
        del results["depth"]
        verdict = canary.evaluate(root, results)
        self.assertEqual((verdict["changed"], verdict["missing_golden"], verdict["failed"], verdict["not_run"]),
                         (["wan"], ["sfx"], ["mesh"], ["depth"]))
        graph = {"1": {"class_type": "SaveImage", "inputs": {"filename_prefix": "a", "images": ["2", 0]}},
                 "2": {"class_type": "LoadImage", "inputs": {"image": "probe-1.png"}}}
        moved = json.loads(json.dumps(graph))
        moved["1"]["inputs"]["filename_prefix"] = "b"
        moved["2"]["inputs"]["image"] = "probe-2.png"
        self.assertEqual(canary.graph_sha(graph), canary.graph_sha(moved))


class LaneProbeTests(unittest.TestCase):
    def test_probes_run_inside_leases_and_retry_once(self):
        stage = scratch(self)
        (stage / "output").mkdir()
        events = []

        class Lane:
            events = []

            @contextmanager
            def lease(self, label):
                events.append("lease")
                yield clock[0] + 540
                events.append("release")

            @contextmanager
            def server(self, comfy, python, env, log):
                events.append("start")
                server = Mock(stats={"pytorch_version": "x"})
                server.alive.return_value = True
                server.api.side_effect = lambda path, body=None, **kw: (
                    events.append("free") if path == "/free" else {"A": {"input": {"optional": {"filename_prefix": ["STRING"]}}, "output": []}})
                yield server
                events.append("stop")

        clock = [0.0]
        timeouts = {"b": 1}

        def render(server, graph, timeout):
            family = graph["1"]["inputs"]["filename_prefix"].split("-")[1]
            events.append(family)
            if timeouts.get(family):
                timeouts[family] -= 1
                raise TimeoutError("late")
            from PIL import Image
            Image.new("RGB", (8, 8), "red").save(stage / "output" / (graph["1"]["inputs"]["filename_prefix"] + "_00001_.png"))
            return {"seconds": 1, "outputs": {}}

        graphs = {"recipes": {}, "probes": {f: {"1": {"class_type": "A", "inputs": {"filename_prefix": "p"}}}
                                            for f in ("a", "b", "c")}}
        log = Mock()
        log.name = str(stage / "smoke.log")
        (stage / "smoke.log").write_text("")
        result = {"ok": False}
        import comfy_sandbox
        with patch.object(comfy_sandbox, "render", render), patch.object(comfy_smoke.time, "monotonic",
                                                                         side_effect=lambda: clock[0]):
            comfy_smoke.probe(stage, "py", {}, log, result, graphs, Lane())
        self.assertTrue(result["ok"], result)
        self.assertEqual(events, ["lease", "start", "a", "free", "b", "stop", "release",
                                  "lease", "start", "b", "free", "c", "free", "stop", "release"])
        self.assertEqual(result["renders"]["a"]["fingerprint"]["type"], "image")
        self.assertIn("graph_sha256", result["renders"]["c"])

    def test_lane_waits_for_idle_main_server_and_frees_it(self):
        import comfy_sandbox
        lane = comfy_sandbox.Lane(ROOT, drain=10)
        depths = iter([{"running": 1, "pending": 0}, {"running": 0, "pending": 0}])
        with patch.object(comfy_sandbox.comfy_server, "queue", side_effect=lambda: next(depths)), \
                patch.object(comfy_sandbox, "api") as api, patch.object(comfy_sandbox.time, "sleep"):
            self.assertEqual(lane._quiesce(), "freed")
        api.assert_called_once_with(comfy_sandbox.comfy_server.PORT, "/free",
                                    {"unload_models": True, "free_memory": True})
        with patch.object(comfy_sandbox.comfy_server, "queue", side_effect=ConnectionRefusedError), \
                patch.object(comfy_sandbox, "api") as api:
            self.assertEqual(lane._quiesce(), "offline")
            api.assert_not_called()
        with self.assertRaisesRegex(ValueError, "own port"):
            comfy_sandbox.Lane(ROOT, port=8188)

    def test_plan_labels_non_commercial_and_restricted_alternative_models(self):
        import main as art_main
        import model_profiles as profiles

        default_plan = art_main.plan({"steps": [{"id": "d1", "kind": "image", "prompt": "a brass compass", **KLEIN}]})
        self.assertEqual(profiles.model_id(default_plan["steps"][0]), "klein")
        self.assertFalse([text for text in default_plan.get("warnings", ()) if "cannot run here" not in text])

        nc_img = art_main.plan({"steps": [{"id": "s1", "kind": "image", "model": "klein-9b", "prompt": "a compass", **SETTINGS}]},
                               brief=True)
        self.assertTrue(any("non-commercial weights" in w and "FLUX Non-Commercial" in w
                            for w in (nc_img.get("warnings") or [])), nc_img.get("warnings"))

        for graph_name, save_node, marker in (
            ("flux2-klein-9b.api.json", "13", "non-commercial weights"),
            ("qwen-image-2.1.api.json", "8", "non-commercial weights"),
            ("fibo-2.0.api.json", "7", "non-commercial weights"),
            ("flux2-dev.api.json", "13", "non-commercial weights"),
            ("flux3-klein.api.json", "9", "conditional-licence weights"),
            ("minimax-h3.api.json", "8", "Excludes US, EU, UK, KR"),
        ):
            out = art_main.plan({
                "steps": [{
                    "id": "g1",
                    "kind": "comfygraph",
                    "graph": f"workflows/artpipe/graphs/{graph_name}",
                    "save": {"out.png": save_node},
                }]
            }, brief=True)
            self.assertTrue(any(marker in w for w in (out.get("warnings") or [])),
                            (graph_name, out.get("warnings")))

        mit_out = art_main.plan({
            "steps": [{
                "id": "g1",
                "kind": "comfygraph",
                "graph": "workflows/artpipe/graphs/hidream-o1.api.json",
                "save": {"out.png": "11"},
            }]
        }, brief=True)
        self.assertFalse(mit_out.get("warnings"), mit_out.get("warnings"))


if __name__ == "__main__":
    unittest.main()
