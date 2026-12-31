"""End-to-end offline checks for the user extension contracts."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import art_config
import main
import model_records
import vlm_client
from capabilities.comfygraph import plan as graph_plan
from capabilities.provider import run as provider
import image_inspect
import user_extensions as extensions


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.folder = self.home / "data/artpipe/extensions"
        self.out = self.home / "output/artpipe"
        self.env = {"ARTPIPE_HOME": str(self.home)}
        env = patch.dict(os.environ, {**self.env, "PATH": os.environ.get("PATH", "")}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        patched = patch.object(main, "OUT", self.out)
        patched.start()
        self.addCleanup(patched.stop)

    def write(self, relative, data):
        path = self.folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def program(self, group, script, **fields):
        manifest = self.write(f"{group}/demo/manifest.json",
                              {"schema": f"artpipe.{extensions.SCHEMAS[group]}/1",
                               "executable": "demo", **fields})
        exe = manifest.with_name("demo")
        exe.write_text(f"#!{sys.executable}\nimport json, os, sys\nfrom pathlib import Path\n"
                       f"request = json.load(sys.stdin)\n{script}\n", encoding="utf-8")
        exe.chmod(0o700)
        return exe

    def graph(self):
        self.write("graphs/demo/api.json", {
            "1": {"class_type": "EmptyImage", "inputs": {"width": 16, "height": 16}},
            "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "fixture"}},
        })
        return self.write("graphs/demo/manifest.json", {
            "schema": "artpipe.graph/1", "graph": "api.json", "block": "image",
            "nodes": ["EmptyImage", "SaveImage"], "models": [],
            "inputs": {"width": {"node": "1", "field": "width", "type": "integer"}},
            "outputs": {"tile.png": "2"},
        })

    def test_graph_binds_and_pins_manifest_and_api_graph(self):
        self.graph()
        result = main.plan({"goal": "image", "engine": "graph:demo", "width": 32, "seed": 17})
        step = result["steps"][0]
        self.assertEqual(step["kind"], "comfygraph")
        self.assertEqual(result["outputs"]["asset"]["tile"], {"type": "image", "path": "tile.png"})
        self.assertEqual(graph_plan.preflight(step)["1"]["inputs"]["width"], 32)
        self.assertEqual(graph_plan.needs(step)["nodes"], ["EmptyImage", "SaveImage"])
        with self.assertRaisesRegex(ValueError, "expects integer"):
            main.plan({"goal": "image", "engine": "graph:demo", "width": True})
        bad = {**step, "save": {"bad.png": "2"}}
        with self.assertRaisesRegex(ValueError, "bindings must match"):
            graph_plan.preflight(bad)
        graph = self.folder / "graphs/demo/api.json"
        graph.write_text(graph.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "changed since planning"):
            graph_plan.preflight(step)

    def test_project_default_and_needs_config(self):
        self.assertEqual(art_config.validate({"settings": {"defaults": {"particles": {"fps": 20}}}}), [])
        art_config.store(["defaults.particles.fps=20", "roles.generate=off"], home=self.home, project="demo")
        with patch.dict(os.environ, {"ARTPIPE_PROJECT": "demo"}):
            step = main.plan({"goal": "particles", "seed": 17})["steps"][0]
            self.assertEqual(step["fps"], 20)
            step = main.plan({"goal": "particles", "fps": 24, "seed": 17})["steps"][0]
            self.assertEqual(step["fps"], 24)
            result = main.plan({"goal": "image", "prompt": "A ceramic cup", "seed": 17})
        self.assertEqual(result["needs_config"][0]["key"], "roles.generate")
        self.assertEqual(result["needs_config"][0]["code"], "role_unset")

    def test_check_reply_is_advisory_and_project_limit_has_provenance(self):
        self.program("checks", 'print(json.dumps({"pass": False, "value": 7, "limit": request["limit"]}))',
                     measure="Byte count", inputs=["image"], cost={"cpu_s": 0.1}, limits={"min": 4})
        art_config.store(["limits.demo.min=8"], home=self.home, project="demo")
        cfg = art_config.load(self.home, project="demo")
        ext = extensions.load("checks", "demo", cfg)
        result = extensions.measure(ext, self.home / "tile.png", None, cfg)
        self.assertFalse(result["pass"])
        self.assertFalse(result["validated"])
        self.assertTrue(result["advisory"])
        self.assertEqual(result["limit_origin"], "project")
        self.assertIn("user:demo", image_inspect.list_checks()["checks"])
        from inspect_checks import inspect_images
        with patch.dict(os.environ, {"ARTPIPE_PROJECT": "demo"}):
            report = inspect_images([self.home / "tile.png"], checks=["user:demo"], short=True)
        self.assertTrue(report["pass"])
        self.assertFalse(report["user_checks"]["user:demo"]["pass"])
        with self.assertRaisesRegex(art_config.ConfigProblem, "consistent pass"):
            extensions.measure(ext, self.home / "tile.png", None, art_config.load(self.home))

    def test_adapter_writes_only_declared_file_paths_and_keeps_key_out_of_env(self):
        self.program("adapters", 'assert "PIPE_TEST_KEY" not in os.environ\n'
                     'assert request["key"] == "fixture-auth-value"\n'
                     'leaf = "sample.txt"\n(Path(request["output_dir"]) / leaf).write_text("sample")\n'
                     'print(json.dumps({"files": [leaf]}))',
                     roles=["generate"], blocks={"image": {"support": "native"}})
        art_config.store(["endpoints.demo.type=adapter:demo", "endpoints.demo.location=local",
                          "endpoints.demo.key.env=PIPE_TEST_KEY", "roles.generate=demo"], home=self.home)
        self.out.mkdir(parents=True)
        with patch.dict(os.environ, {"PIPE_TEST_KEY": "fixture-auth-value"}):
            step = main.plan({"goal": "provider", "block": "image", "request": {}, "save": {"sample.txt": "file"}})
            self.assertTrue(step["ok"], step)
            primary = provider.run(step["steps"][0], self.out, Path, None)
            self.assertEqual((self.out / "sample.txt").read_text(), "sample")
            self.assertNotIn("fixture-auth-value", primary.read_text())
            blocked = main.plan({"goal": "image", "prompt": "A ceramic cup"})
            self.assertEqual(blocked["needs_config"][0]["code"], "provider_unsupported")

    def test_provider_messages_name_settings_and_types_that_work(self):
        self.program("adapters", "", roles=["generate"], blocks={"image": {"support": "native"}})
        art_config.store(["endpoints.demo.type=adapter:demo", "roles.generate=demo"], home=self.home)
        facts = [p["fact"] for p in art_config.problems(art_config.load(self.home), network=False) if p["code"] == "location_undeclared"]
        self.assertTrue(facts[0].startswith("demo has no declared location"), facts)
        job = {"goal": "provider", "block": "image", "request": {}, "save": {"info.json": "json"}}
        with self.assertRaisesRegex(ValueError, "info.json: json. This extension has the type file"):
            main.plan(job)
        art_config.store(["endpoints.demo.type=comfy", "endpoints.demo.url=http://127.0.0.1:8188"], home=self.home)
        with self.assertRaisesRegex(art_config.ConfigProblem, "adapter") as caught:
            extensions.provider_for({"block": "image"}, art_config.load(self.home))
        self.assertIn("endpoints.NAME.type=adapter:ADAPTER roles.generate=NAME", str(caught.exception.as_dict()))

    def test_doctor_manifest_problems_without_running_program(self):
        self.graph()
        path = self.folder / "graphs/demo/manifest.json"
        self.write("graphs/demo/manifest.json", {**json.loads(path.read_text()), "nodes": []})
        issues = art_config.problems(art_config.load(self.home), network=False)
        self.assertEqual([issue["key"] for issue in issues if issue["code"] == "graph_invalid"], ["graphs.demo"])

    def test_judge_and_vision_share_explicitly_configured_adapter(self):
        from PIL import Image
        import reviewlog
        self.program("adapters", 'assert request["schema"] == "artpipe.adapter/1"\n'
                     'if request["role"] == "judge":\n'
                     '    assert request["block"] == "review_view" and Path(request["image"]).is_file()\n'
                     '    print(json.dumps({"accept": True, "score": 8.0, "summary": "clean"}))\n'
                     'else:\n'
                     '    assert request["role"] == "describe" and request["block"] == "ask"\n'
                     '    print(json.dumps({"text": "flat shading"}))',
                     roles=["judge", "describe"], blocks={"review_view": {"support": "native"},
                                                          "ask": {"support": "emulated", "method": "fixture"}})
        art_config.store(["endpoints.demo.type=adapter:demo", "endpoints.demo.location=local",
                          "roles.judge=demo", "roles.describe=demo"], home=self.home)
        image = self.home / "tile.png"
        Image.new("RGB", (2, 2)).save(image)
        with vlm_client.use_role("describe"):
            self.assertEqual(vlm_client.ask("How is this shaded?", [image], cache=False), "flat shading")
        with vlm_client.use_role("judge"):
            client = vlm_client.load_reviewer_client()(log=reviewlog.ReviewLog(self.home / "review.jsonl"))
            answer = client.review_view(image)
            self.assertEqual(answer["score"], 8.0)
            self.assertTrue(client.review_view(image)["cached"])
            self.assertEqual(answer["extension"]["schema"], "artpipe.adapter/1")

    def test_component_record_joins_locks_and_stays_out_of_public_table(self):
        import model_registry
        record = {"schema": "artpipe.model/1", "record": "component", "origin": "local", "id": "tile-lora",
                  "group": "tile-lora", "path": "models/loras/tile.safetensors", "sha256": "a" * 64,
                  "bytes": 10, "source": {"url": "https://example.com/tile"}, "terms": {"license": "mit"}}
        self.write("components/tile-lora.json", record)
        shipped = next(iter(model_records.components().values()))
        self.write("components/clash.json", {**record, "id": "clash", "path": shipped["path"]})
        records, problems = model_records.extension_components(self.home)
        self.assertEqual(list(records), ["tile-lora"])
        self.assertEqual([p["key"] for p in problems], ["components.clash"])
        rows = model_registry.load_locks()
        self.assertEqual([r["install_id"] for r in rows if r.get("origin") == "user"], ["tile-lora"])
        table = model_registry.model_table(model_registry.Registry(rows))
        self.assertNotIn("tile-lora", table)
        self.assertTrue(model_records.sync_indexes()["ok"])
