"""Offline dispatch tests. Rendering and package validation stay at the injected boundaries."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import execution
import registry
import step_cache


REAL_GATES = execution.acceptance.Gates


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dest = self.root / "job"
        self.dest.mkdir()
        self.main = self.dest / "main.txt"
        self.main.write_text("result", encoding="utf-8")
        self.verifier = Mock()
        self.verifier.verify.return_value = ([], [])
        self.checkpoint = Mock()
        self.gates = self.enterContext(patch.object(execution.acceptance, "Gates")).return_value

    def test_fingerprint_includes_code_config_and_registered_capability_sources(self):
        paths = ["art.py", "comfyui.lock.json", "workflows/artpipe/model-terms.lock.json",
                 "tools/artpipe/main.py", "tools/artpipe/display.ocio",
                 "tools/artpipe/capabilities/fixture/manifest.json", "tools/artpipe/capabilities/fixture/plan.py"]
        for leaf in [*paths, "tools/artpipe/capabilities/fixture/ignored.txt"]:
            path = self.root / leaf
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(leaf, encoding="utf-8")
        self.assertEqual(execution.fingerprint(self.root / "tools/artpipe", self.root),
                         {leaf: sha256(leaf.encode()).hexdigest() for leaf in paths})

    def test_backend_records_dependency_versions_and_missing_tools(self):
        exe = self.root / "tool"
        exe.write_bytes(b"fixture")
        need = {"group": "cpu", "packages": ["PIL"], "commands": ["tool"]}
        with (patch.object(execution, "_package_distributions", return_value={"PIL": ["Pillow"]}),
              patch.object(execution.metadata, "distributions", return_value=[SimpleNamespace(version="100.0")]) as versions,
              patch.object(execution, "find_command", return_value=exe),
              patch.object(execution.capacity, "blender_command", return_value=["blender"]),
              patch.object(execution.subprocess, "check_output", return_value=b"Blender \xff") as command,
              patch.dict(registry.PLUGINS, {"fixture": {"backend": "python+blender"}, "plain": {"backend": "python"}})):
            result = execution._backend({"kind": "fixture"}, need)
            self.assertEqual(result, {"python": sys.version, "group": "cpu", "packages": {"PIL": {"Pillow": ["100.0"]}},
                                      "tool": sha256(b"fixture").hexdigest(), "blender": "Blender �"})
            versions.assert_called_once_with(name="Pillow")
            command.assert_called_once_with(["blender", "--version"], stderr=subprocess.STDOUT, timeout=30)
            self.assertNotIn("blender", execution._backend({"kind": "plain"}, need))
        with (patch.object(execution, "find_command", return_value=None),
              self.assertRaisesRegex(execution.CacheBypass, "command missing: it was not found")):
            execution._backend({"kind": "plain"}, {"group": "cpu", "commands": ["missing"]})

    def test_opencv_version_changes_cache_key(self):
        providers = {"cv2": ["opencv-python", "opencv-contrib-python", "opencv-python"]}
        installed = {"opencv-contrib-python": ["4.11.0"], "opencv-python": ["4.12.0", "4.10.0"]}

        def distributions(*, name):
            return [SimpleNamespace(version=v) for v in installed[name]]

        with (patch.object(execution, "_package_distributions", return_value=providers),
              patch.object(execution.metadata, "distributions", side_effect=distributions) as versions):
            needs = {"group": "cpu", "packages": ["cv2"]}
            first = execution._backend({"kind": "transform"}, needs)
            self.assertEqual(versions.call_args_list, [call(name="opencv-contrib-python"), call(name="opencv-python")])
            self.assertEqual(first["packages"]["cv2"], {"opencv-contrib-python": ["4.11.0"],
                                                       "opencv-python": ["4.10.0", "4.12.0"]})
            installed["opencv-python"][0] = "4.13.0"
            second = execution._backend({"kind": "transform"}, needs)
        self.assertNotEqual(step_cache.key({}, [], [], "code", first), step_cache.key({}, [], [], "code", second))

    def test_unmapped_import_bypasses_with_reason_without_skipping_the_step(self):
        cache = Mock()
        worker = Mock(return_value=self.main)
        step = {"kind": "fixture", "seed": 1, "id": "first"}
        with patch.object(execution, "_package_distributions", return_value={}):
            (_, _), report = self.dispatch(step, worker, spec=self.plugin(), cache=cache,
                                            needs={"group": "cpu", "packages": ["private_module"]})
        self.assertEqual(report["cache"], {"state": "bypass",
                                           "reason": "No installed distribution metadata for import private_module."})
        worker.assert_called_once()
        cache.restore.assert_not_called()

    def test_possible_unkeyed_backends_bypass_the_cache(self):
        for kind, options, reason in (
            ("compose", {}, "step name"),
            ("keypoints", {"subject": "object", "layerset": "layerset.json"}, "rasters"),
            ("keypoints", {"subject": "auto"}, "pose models"),
            ("materialset", {"mode": "pbr", "input": "photo.png", "tileable": True}, "SciPy"),
            ("textblock", {"mode": "find"}, "model files"),
            ("transform", {"ops": [{"op": "wrap"}]}, "SciPy"),
            ("turn3d", {}, "tree files"),
            ("vectorise", {}, "SVG renderer"),
        ):
            with self.subTest(kind=kind, options=options):
                self.assertIn(reason, execution._cache_bypass(kind, options, registry.PLUGINS[kind], {}))
        for kind, options in (
            ("keypoints", {"subject": "object"}),
            ("line_split", {}),
            ("materialset", {"mode": "pbr"}),
            ("textblock", {"mode": "remove", "mask": "letters.png", "fill": "cpu"}),
            ("transform", {"ops": [{"op": "flip", "axis": "x"}]}),
        ):
            with self.subTest(kind=kind, options=options):
                self.assertIsNone(execution._cache_bypass(kind, options, registry.PLUGINS[kind], {}))

    def test_asset_binding_records_parent_provenance_and_ordered_child_hashes(self):
        asset = self.root / "25d.json"
        parent = {"models": [{"id": "basis", "sha256": "abc"}]}
        asset.write_text(json.dumps({"provenance": parent}), encoding="utf-8-sig")
        children = ["a.png", "b.png"]
        for leaf in children:
            (self.root / leaf).write_bytes(leaf.encode())
        step = {"kind": "fixture", "source": "$asset"}
        with (patch.dict(registry.PLUGINS, {"fixture": {"inputs": {"source": {}}}}),
              patch.object(execution.asset25d, "validate", return_value=children[::-1])):
            paths, rows, parents = execution._bindings(
                step, lambda value: asset if value == "$asset" else value, {"inputs": {"$asset": {"sha256": "parent"}}})
        self.assertEqual(parents, [parent])
        self.assertEqual(paths, {"$asset": asset, **{str(self.root / leaf): self.root / leaf for leaf in children}})
        self.assertEqual(rows, [{"role": "source", "sha256": "parent"},
                                *({"role": f"source/{leaf}", "sha256": sha256(leaf.encode()).hexdigest()} for leaf in children)])

    def dispatch(self, step, worker, *, spec=None, declared=None, needs=None, cache=None,
                 inputs=None, state=None, timeout=None, priority=None, asset=None):
        report = {"inputs": inputs or {}}
        default_state = {"id": "run", "code_sha256": "code", "manifest": "output/run/manifest.json",
                         "steps": [{}], "provenance": {"models": []}}
        state = default_state if state is None else {**default_state, **state}
        if spec is not None:
            self.enterContext(patch.dict(registry.PLUGINS, {step["kind"]: spec}))
            self.enterContext(patch.object(registry, "outputs", return_value=declared or {}))
            self.enterContext(patch.object(registry, "needs", return_value=needs or {}))
            self.enterContext(patch.object(registry, "run_module", return_value=SimpleNamespace(run=worker, asset=asset)))
        else:
            plugins = {kind: plugin for kind, plugin in registry.PLUGINS.items() if kind != step["kind"]}
            self.enterContext(patch.dict(registry.PLUGINS, plugins, clear=True))
            self.enterContext(patch.object(execution.importlib, "import_module", return_value=SimpleNamespace(fixture=worker)))
        options = {"timeout": timeout}
        if priority is not None:
            options["priority"] = priority
        result = execution.dispatch(
            step, self.dest, lambda val: self.root / val, None, "fixture", report, state, [], cache,
            lambda path, payload: path.write_text(json.dumps(payload), encoding="utf-8"),
            self.verifier, self.checkpoint, **options,
        )
        return result, report

    @staticmethod
    def plugin():
        return {"primary": "main.txt", "options": {}, "inputs": {}, "version": 1, "cacheable": True}

    def test_legacy_worker_receives_exact_options_and_input_provenance(self):
        step = {"kind": "voice", "id": "take", "seed": 1, "input": "in.wav", "integrity": {"audible": True}}
        dependency = {"id": "voice-model", "sha256": "model"}
        upstream = {"id": "original", "sha256": "prior"}
        self.verifier.verify.return_value = ([dependency], [dependency])
        inputs = {"in.wav": {"path": "output/run/source/audio.wav", "sha256": "audio"}}
        state = {"steps": [{"id": "source", "provenance": {"models": [upstream]}}, {}]}

        def worker(job, dest, resolve, render, **options):
            self.assertNotIn("integrity", job)
            self.assertEqual(options, {"timeout": 10, "priority": 0})
            self.assertEqual(resolve("in.wav"), self.root / "in.wav")
            resolve("other.wav")
            return self.main

        (_, _), report = self.dispatch(step, worker, inputs=inputs, state=state, timeout=10)
        self.assertEqual(report["provenance"]["inputs"], [{"role": "0", "sha256": "audio"}])
        self.assertEqual(report["provenance"]["models"], [upstream, dependency])
        self.assertEqual(report["selections"], ["voice-model"])
        self.checkpoint.assert_called_once_with()
        gate = execution.acceptance.Gates
        self.assertEqual(gate.call_args.kwargs["input_path"], self.root / "in.wav")
        self.gates.inspect.assert_called_once_with(self.main, solid=False, leaf="main.txt")

    def test_cache_miss_hashes_inputs_and_publishes_only_immutable_results(self):
        cache = Mock()
        cache.restore.return_value = None
        source = self.root / "source.png"
        source.write_bytes(b"original")
        step = {"kind": "fixture", "id": "id1", "seed": 4, "input": source.name}
        spec = {**self.plugin(), "inputs": {"input": {}}}
        evidence = {"path": str(source), "sha256": sha256(b"original").hexdigest()}
        options = {"kind": "fixture", "seed": 4, "integrity": {}}
        backend = {"group": "cpu"}
        expected = step_cache.key(options, [{"role": "input", "sha256": evidence["sha256"]},
                                            {"role": "input/name", "name": source.name}], [], "code", backend)
        with patch.object(execution, "_backend", return_value=backend):
            (_, _), report = self.dispatch(step, Mock(return_value=self.main), spec=spec, cache=cache,
                                            inputs={source.name: evidence})
            self.assertEqual(report["cache"], {"key": expected, "state": "miss", "source": None})
            cache.publish.assert_called_once_with(expected, self.dest, "main.txt", "run/id1")

            def change(job, dest, resolve, render):
                resolve("source.png").write_bytes(b"changed")
                return self.main

            cache.publish.reset_mock()
            with self.assertRaisesRegex(ValueError, "^Input changed during render: source[.]png$"):
                self.dispatch(step, change, spec=spec, cache=cache, inputs={source.name: evidence})
            cache.publish.assert_not_called()

    def test_missing_runtime_probe_preserves_only_bounded_diagnostic(self):
        cache = Mock()
        worker = Mock(return_value=self.main)
        step = {"kind": "fixture", "seed": 1, "id": "first"}
        with patch.object(execution, "_backend", side_effect=OSError("b" * 400)):
            (_, _), report = self.dispatch(step, worker, spec=self.plugin(), cache=cache, timeout=2)
        self.assertEqual(report["cache"], {"state": "bypass", "reason": "b" * 320})
        self.assertEqual(report["cache_warning"], "b" * 320)
        self.assertEqual(worker.call_args.kwargs, {})
        cache.restore.assert_not_called()

    def test_plugin_dispatch_checks_primary_and_companions(self):
        step = {"kind": "meshprep", "seed": 1, "id": "fixture"}
        extra = self.dest / "extra.txt"
        extra.touch()
        folder = self.dest / "assets"
        folder.mkdir()
        declared = {"assets": {"type": "directory", "deliver": True},
                    "extra.txt": {"type": "file", "deliver": True}}
        with self.assertRaisesRegex(ValueError, "^Expected main[.]txt for meshprep$"):
            self.dispatch(step, Mock(return_value=extra), spec=self.plugin())
        (_, _), report = self.dispatch(step, Mock(return_value=self.main), spec=self.plugin(), declared=declared)
        self.assertEqual(report["delivery"], ["assets", "extra.txt"])
        self.assertEqual(self.gates.inspect.call_args_list, [
            call(self.main, solid=True, leaf="main.txt"),
            call(folder, solid=False, leaf="assets", primary=False, allow_empty=False),
            call(extra, solid=False, leaf="extra.txt", primary=False),
        ])
        self.gates.reset_mock()
        self.dispatch(step, Mock(return_value=self.main), spec=self.plugin(), declared=declared, needs={"solid": True})
        self.assertEqual(self.gates.inspect.call_args_list[-1], call(extra, solid=True, leaf="extra.txt", primary=False))
        for path, message in ((folder, "^Missing output directory assets$"), (extra, "^Missing output extra[.]txt$")):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                step_type = "directory" if path.is_dir() else "file"
                path.rmdir() if path.is_dir() else path.unlink()
                self.dispatch(step, Mock(return_value=self.main), spec=self.plugin(),
                              declared={path.name: {"type": step_type, "deliver": True}})

    def test_animmeta_delivers_additional_atlas_pages(self):
        declared = {"25d.json": {"type": "asset25d", "deliver": True}}
        package = {"pages": [{"image": "first.png"}, {"image": "next.png"}]}
        for kind, expected in (("fixture", ["25d.json"]), ("animmeta", ["25d.json", "next.png"])):
            with self.subTest(kind=kind), patch.object(execution.asset25d, "validate"):
                step = {"kind": kind, "seed": 1, "id": "pages"}
                (_, _), report = self.dispatch(step, Mock(return_value=self.main), spec=self.plugin(),
                                                declared=declared, asset=Mock(return_value=package))
                self.assertEqual(report["delivery"], expected)

    def test_animmeta_does_not_deliver_a_declared_page_twice(self):
        declared = {
            "25d.json": {"type": "asset25d", "deliver": True},
            "next.png": {"type": "image", "deliver": True},
        }
        package = {"pages": [{"image": "first.png"}, {"image": "next.png"}]}
        (self.dest / "next.png").write_bytes(b"page")
        step = {"kind": "animmeta", "seed": 1, "id": "pages"}
        with patch.object(execution.asset25d, "validate"):
            (_, _), report = self.dispatch(
                step, Mock(return_value=self.main), spec=self.plugin(),
                declared=declared, asset=Mock(return_value=package),
            )
        self.assertEqual(report["delivery"], ["25d.json", "next.png"])

    def test_option_dependent_outputs_and_primaries_match_across_all_capabilities(self):
        """Walk every capability's options and dispatch conditional/looking modes so option-output mismatches fail."""
        import ast
        from PIL import Image
        import contract
        import flow
        import repaint

        repo = registry.code_root / "tools/artpipe"

        # 1. Walk every registered capability across bool and enum option toggles.
        for kind, spec in sorted(registry.PLUGINS.items()):
            base_step = {"kind": kind, "id": "walk", "seed": 17, **spec.get("example", {})}
            candidates = [("example", base_step)]
            for opt, rule in spec["options"].items():
                values = [True, False] if rule["type"] == "bool" else list(rule.get("enum") or ())
                for val in values:
                    candidates.append((f"{opt}={val!r}", {**base_step, opt: val}))
            for label, step in candidates:
                try:
                    registry.validate(step)
                except ValueError:
                    continue
                with self.subTest(kind=kind, case=label):
                    prim = registry.primary(step)
                    outs = registry.outputs(step)
                    self.assertTrue(registry.safe_leaf(prim), (kind, label, prim))
                    self.assertIn(prim, outs, (kind, label, prim, list(outs)))
                    c_outs = contract.outputs(step, {})
                    self.assertEqual(c_outs[""], outs[prim]["type"], (kind, label))
                    self.assertTrue(set(outs) <= set(c_outs), (kind, label, set(outs) - set(c_outs)))
                    decl = contract.declaration(step, {})
                    self.assertEqual(decl["named"]["primary"]["path"], prim, (kind, label))

            # AST guard: catch bool=True options that conditionally skip writing a manifest output
            # and *_only options that fail to adjust declared outputs or primary.
            py_files = [repo / "capabilities" / kind / "run.py"]
            if (mod := repo / f"{kind}.py").is_file():
                py_files.append(mod)
            trees = [(pf, ast.parse(pf.read_text(encoding="utf-8"))) for pf in py_files]
            for opt, rule in spec["options"].items():
                if rule["type"] != "bool":
                    continue
                default = rule.get("default")
                if default is True:
                    off_step = {**base_step, opt: False}
                    off_outs = registry.outputs(off_step)
                    still_req = {k for k, v in off_outs.items() if not v.get("optional") and k in spec["outputs"] and k != "25d.json"}
                    for pf, tree in trees:
                        for node in ast.walk(tree):
                            if isinstance(node, (ast.If, ast.IfExp)):
                                test_s = ast.unparse(node.test)
                                if f'"{opt}"' not in test_s and f"'{opt}'" not in test_s:
                                    continue
                                body_s = ast.unparse(node.body)
                                for leaf in still_req:
                                    guarded = (f'"{leaf}"' in body_s or f"'{leaf}'" in body_s
                                               or (leaf.endswith(".mp4") and "film(" in body_s))
                                    self.assertFalse(
                                        guarded,
                                        f"{kind}: {opt}=False skips {leaf} in {pf.name}:{node.lineno} but outputs still require it",
                                    )
                if opt.endswith("_only"):
                    on_step = {**base_step, opt: True}
                    off_step = {**base_step, opt: False}
                    self.assertTrue(
                        set(registry.outputs(on_step)) != set(registry.outputs(off_step))
                        or registry.primary(on_step) != registry.primary(off_step),
                        f"{kind}: {opt}=True does not change declared outputs or primary",
                    )

        # 2. End-to-end dispatch of real repaint(outline_only=True) (no GPU, real _run_outline + measure).
        src_img = self.root / "two_faces.png"
        Image.new("RGB", (256, 256), (120, 140, 160)).save(src_img)
        fake_mask = Image.new("L", (256, 256), 0)
        for x0 in (32, 160):
            for y in range(60, 130):
                for x in range(x0, x0 + 60):
                    fake_mask.putpixel((x, y), 255)
        outline_dest = self.root / "outline_run"
        outline_dest.mkdir()
        outline_step = {
            "id": "who", "kind": "repaint", "method": "paint",
            "input": src_img.name, "element": "face", "outline_only": True, "seed": 17,
        }
        report = {"inputs": {src_img.name: {"path": str(src_img), "sha256": "src"}}}
        state = {"id": "run", "code_sha256": "code", "manifest": "output/run/manifest.json",
                 "steps": [{}], "provenance": {"models": []}}
        with (patch.object(repaint, "resolve_selection", return_value=fake_mask),
              patch.object(repaint, "_cpu_face_boxes", return_value=[])):
            path, _ = execution.dispatch(
                outline_step, outline_dest, lambda val: self.root / val, None, None, report, state, [], None,
                lambda p, payload: p.write_text(json.dumps(payload), encoding="utf-8"),
                self.verifier, self.checkpoint,
            )
        self.assertEqual(path, outline_dest / "outline-preview.png")
        self.assertFalse((outline_dest / "retouched.png").exists())
        self.assertFalse((outline_dest / "mask.png").exists())
        for expected_leaf in ("outline-preview.png", "target.png", "instances.json", "paste.json", "inputs.json"):
            self.assertTrue((outline_dest / expected_leaf).is_file(), expected_leaf)
        self.assertEqual(report["delivery"], ["paste.json", "outline-preview.png"])
        self.assertIn("target.png", contract.outputs(outline_step, {}))
        self.assertIsNone(flow.stage(outline_step))
        self.assertEqual(registry.run_module("repaint").measure(outline_step, path),
                         {"outside_unchanged": True, "alpha_preserved": True})

        # 3. Dispatch option-varying capabilities through execution.dispatch with exact expected outputs.
        def run_case(step, files_to_create, *, resolve_fn=None, expect_error=None):
            d = self.root / f"case_{step['kind']}_{step['id']}"
            d.mkdir(parents=True, exist_ok=True)
            prim = registry.primary(step)

            def fake_worker(job, dest, resolve, render):
                for leaf in files_to_create:
                    target = dest / leaf
                    if leaf.endswith("/"):
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(b"ok")
                return dest / prim

            rep = {"inputs": {}}
            st = {"id": "run", "code_sha256": "code", "manifest": "output/run/manifest.json",
                  "steps": [{}], "provenance": {"models": []}}
            resolver = resolve_fn or (lambda val: self.root / val)
            for owner, field, _ in registry.inputs(step):
                v = owner[field]
                p = resolver(v)
                rep["inputs"][v] = {"path": str(p), "sha256": "in"}
            with patch.object(registry, "run_module", return_value=SimpleNamespace(run=fake_worker)):
                if expect_error:
                    with self.assertRaisesRegex(ValueError, expect_error):
                        execution.dispatch(step, d, resolver, None, None, rep, st, [], None,
                                           lambda p, payload: p.write_text(json.dumps(payload)),
                                           self.verifier, self.checkpoint)
                else:
                    out_p, _ = execution.dispatch(step, d, resolver, None, None, rep, st, [], None,
                                                  lambda p, payload: p.write_text(json.dumps(payload)),
                                                  self.verifier, self.checkpoint)
                    self.assertEqual(out_p, d / prim)
                    return rep

        # charrig: film=False omits film.mp4; film=True requires it
        rig_files = [k for k in registry.PLUGINS["charrig"]["outputs"] if k != "film.mp4"]
        run_case({"id": "nofilm", "kind": "charrig", "input": "a.glb", "film": False, "seed": 1}, rig_files)
        run_case({"id": "yesfilm", "kind": "charrig", "input": "a.glb", "film": True, "seed": 1}, rig_files,
                 expect_error="^Missing output film[.]mp4$")

        # turn3d: mesh=False omits mesh/; mesh=True requires it
        run_case({"id": "nomesh", "kind": "turn3d", "bundle": "b.json", "angles": [[10, 0]], "mesh": False, "seed": 1},
                 ["preview.png", "frames/", "turn.json"])
        run_case({"id": "yesmesh", "kind": "turn3d", "bundle": "b.json", "angles": [[10, 0]], "mesh": True, "seed": 1},
                 ["preview.png", "frames/", "turn.json"], expect_error="^Missing output directory mesh$")

        # faceanim: front.png only when shapes=make, engine!=wav2arkit, and jaw/blink wanted
        run_case({"id": "wav", "kind": "faceanim", "input": "f.glb", "audio": "a.wav", "engine": "wav2arkit",
                  "shapes": "make", "seed": 1}, ["face.glb", "timing.json"])
        run_case({"id": "nowant", "kind": "faceanim", "input": "f.glb", "cues": "c.json",
                  "mapping": {"A": {"smile": 1.0}}, "shapes": "make", "seed": 1}, ["face.glb", "timing.json"])
        run_case({"id": "want", "kind": "faceanim", "input": "f.glb", "cues": "c.json",
                  "mapping": {"A": {"jawOpen": 1.0}}, "shapes": "make", "seed": 1}, ["face.glb", "timing.json"],
                 expect_error="^Missing output front[.]png$")

        # segment: directory input without track=True switches to tracks.json and drops per-part masks
        frames_dir = self.root / "seg_frames"
        frames_dir.mkdir()
        seg_rep = run_case(
            {"id": "dirtrack", "kind": "segment", "input": frames_dir.name,
             "parts": {"hat": "hat", "missing": "coat"}, "seed": 1},
            ["parts.json", "inputs.json", "labels.png", "preview.png", "masks/", "tracks.json"],
        )
        self.assertIn("tracks.json", seg_rep["delivery"])

        # Other option-varying / looking modes stay green through execution.dispatch
        run_case({"id": "uikit_lo", "kind": "uikit", "input": "p.png", "margins": [4, 4, 4, 4],
                  "layout_only": True, "seed": 1}, ["uikit.json", "panel.png"])
        run_case({"id": "edge_none", "kind": "layeredge", "input": "p.png", "mask": "m.png",
                  "engine": "none", "seed": 1}, ["elements.json", "masks/", "alpha/", "edges.json"])
        run_case({"id": "tb_find", "kind": "textblock", "input": "p.png", "mode": "find", "seed": 1},
                 ["text.json", "mask.png", "masks/", "preview.png"])
        vc_rep = run_case({"id": "vc_noaud", "kind": "videocut", "inputs": ["a.mp4"], "keep_audio": True, "seed": 1},
                          ["video.mp4", "frames.json", "frames/", "videocut.json"])
        self.assertNotIn("audio.wav", vc_rep["delivery"])
        run_case({"id": "retex_prev", "kind": "retexture", "input": "a.glb", "seed": 1},
                 ["retextured.glb", "preview.png", "retexture.json"])
        run_case({"id": "ref_nosheet", "kind": "refset", "input": "a.png", "style": "anime_cel", "sheet": False, "seed": 1},
                 ["refset.json", *[k for k in registry.outputs({"kind": "refset", "input": "a.png", "style": "anime_cel", "sheet": False})
                                   if k != "refset.json"]])

    def test_changed_options_still_require_nonempty_primary(self):
        cases = (
            *({"kind": "charrig", "input": "source.glb", "film": film} for film in (False, True)),
            *({"kind": "turn3d", "bundle": "bundle.json", "angles": [[10, 0]], "mesh": mesh}
              for mesh in (False, True)),
            {"kind": "faceanim", "input": "source.glb", "audio": "a.wav", "engine": "wav2arkit", "shapes": "make"},
            *({"kind": "faceanim", "input": "source.glb", "cues": "c.json", "mapping": {"A": {shape: 1.0}},
               "shapes": "make"} for shape in ("smile", "jawOpen")),
            {"kind": "segment", "input": "frames", "parts": {"coat": "coat"}},
            *({"kind": "segment", "input": "source.png", "parts": {"coat": "coat"}, "track": track}
              for track in (False, True)),
            *({"kind": "repaint", "input": "source.png", "element": "face", "outline_only": outline}
              for outline in (False, True)),
        )
        (self.root / "frames").mkdir()
        for number, step in enumerate(cases):
            step.update(id="different", seed=17)
            for empty in (False, True):
                with self.subTest(kind=step["kind"], empty=empty):
                    dest = self.root / f"{number}-{empty}"
                    dest.mkdir()
                    primary = dest / registry.primary(step)
                    if empty:
                        primary.touch()
                    report = {"inputs": {}}
                    for owner, field, _ in registry.inputs(step):
                        value = owner[field]
                        report["inputs"][value] = {"path": str(self.root / value), "sha256": "fixture"}
                    state = {"id": "run", "code_sha256": "code", "manifest": "output/run/manifest.json",
                             "steps": [{}], "provenance": {"models": []}}
                    with (patch.object(registry, "run_module", return_value=SimpleNamespace(run=Mock(return_value=primary))),
                          patch.object(execution.acceptance, "Gates", REAL_GATES),
                          self.assertRaises(execution.acceptance.Rejected if empty else FileNotFoundError)):
                        execution.dispatch(step, dest, self.root.joinpath, None, None, report, state, [], None,
                                           lambda path, payload: path.write_text(json.dumps(payload)),
                                           self.verifier, self.checkpoint)

    def test_segment_tracks_are_declared_for_pending_directory_reference(self):
        import contract

        used = {"movie": {"kind": "video", "outputs": {"": "video", "frames": "directory"}}}
        step = {"kind": "segment", "id": "track", "seed": 17,
                "input": "@movie/frames", "parts": {"coat": "coat"}}
        declared = contract.declaration(step, used)
        self.assertIn("tracks.json", declared["outputs"])
        self.assertNotIn("masks/coat.png", declared["outputs"])
        from runs import bundle_files
        self.assertIn("tracks.json", bundle_files([step], used={"track": declared})["track"])
        self.assertEqual(contract.reference("@track/tracks.json", {**used, "track": declared}),
                         ("tracks.json", "json"))

    def test_cache_hit_uses_selected_primary_and_rechecks_required_companions(self):
        step = {"kind": "fixture", "id": "look", "seed": 4, "looking": True}
        rules = {"preview.txt": {"deliver": True, "type": "text"},
                 "selection.txt": {"deliver": False, "type": "text"}}
        spec = {**self.plugin(), "checks": {}, "outputs": {"main.txt": {"deliver": True, "type": "text"}}}
        cache = step_cache.Cache(self.root)
        worker = Mock(side_effect=AssertionError("must restore the saved result"))
        backend = {"group": "cpu"}
        key = step_cache.key({"kind": "fixture", "seed": 4, "looking": True, "integrity": {}},
                             [], [], "code", backend)
        report = {"inputs": {}}
        state = {"id": "run", "code_sha256": "code", "manifest": "output/run/manifest.json",
                 "steps": [{}], "provenance": {"models": []}}
        payload = self.root / "fixture_cache_payload"
        payload.mkdir()
        (payload / "preview.txt").write_text("preview")
        (payload / "selection.txt").write_text("selection")
        cache.publish(key, payload, "preview.txt", "old/look")

        def hook(kind, name):
            return {"primary": lambda job: "preview.txt",
                    "outputs": lambda job: {"main.txt": None, **rules}}.get(name)

        with (patch.dict(registry.PLUGINS, {"fixture": spec}),
              patch.object(registry, "hook", side_effect=hook),
              patch.object(registry, "needs", return_value=backend),
              patch.object(registry, "run_module", return_value=SimpleNamespace(run=worker)),
              patch.object(execution, "_backend", return_value=backend),
              patch.object(execution.acceptance, "Gates", REAL_GATES)):
            dest = self.root / "hit"
            dest.mkdir()
            args = (step, dest, self.root.joinpath, None, None, report, state, [], cache,
                    lambda path, data: path.write_text(json.dumps(data)), self.verifier, self.checkpoint)
            result, _ = execution.dispatch(*args)
            self.assertEqual(result, dest / "preview.txt")
            self.assertEqual(report["cache"]["state"], "hit")

            incomplete = step_cache.Cache(self.root / "incomplete")
            (payload / "selection.txt").unlink()
            incomplete.publish(key, payload, "preview.txt", "old/look")
            bad = self.root / "bad-hit"
            bad.mkdir()
            with self.assertRaisesRegex(ValueError, "Missing output selection[.]txt"):
                execution.dispatch(step, bad, *args[2:8], incomplete, *args[9:])
        worker.assert_not_called()

    def test_acceptance_failure_writes_plain_sentence_without_traceback(self):
        import main
        import numpy as np
        from PIL import Image
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        import test_cutout_walk as tcw

        loc = self.root / "cutoutrig_fail"
        loc.mkdir()
        tcw.save(loc, tcw.FRONT)
        elems = json.loads((loc / "elements.json").read_text(encoding="utf-8"))
        for row in elems["elements"]:
            if row["name"] == "figure_arm_l":
                mpath = loc / row["mask"]
                arr = np.asarray(Image.open(mpath)).copy()
                arr[:, :138] = 0
                Image.fromarray(arr).save(mpath)
        job = {"steps": [{
            "id": "rig", "kind": "cutoutrig", "seed": 17,
            "images": ["figure.png"], "part_elements": "elements.json",
            "part_tree": "tree.json", "motion": "walk", "count": 8,
            "fps": 12, "loop": True, "spacing": 8,
        }]}
        with (patch.object(execution.acceptance, "Gates", REAL_GATES),
              patch.object(main, "ROOT", loc), patch.object(main, "OUT", loc / "output/artpipe"),
              self.assertRaises(RuntimeError) as ctx):
            main.run(job)
        self.assertEqual(getattr(ctx.exception, "code", None), "acceptance_failed")
        self.assertIsNone(ctx.exception.__cause__)
        self.assertIn("closed_joints", str(ctx.exception))
        self.assertNotIn("error.log", str(ctx.exception))
        log = (loc / ctx.exception.manifest).with_name("error.log").read_text(encoding="utf-8")
        self.assertNotIn("Traceback", log)
        self.assertIn("closed_joints", log)

    def test_qwenedit_lightning8_does_not_use_one_canvas_as_memory_baseline(self):
        import capacity
        import main
        import model_records

        baselines = model_records.vram_baselines()
        self.assertNotIn("qwenedit-lightning8", baselines)
        step = {"id": "run_qwen", "kind": "edit", "engine": "qwenedit", "variant": "qwenedit-lightning8",
                "input": "pic.png", "prompt": "recolor hat", "steps": 8, "seed": 17}
        sel = capacity.selections([step], main.locks())
        warnings = capacity.assess({"device_resolution": {"device": {"vram_mib": 16384}}}, sel)
        self.assertTrue(any("no matching memory estimate" in w for w in warnings), warnings)
