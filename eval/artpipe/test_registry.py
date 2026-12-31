import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry


class CapabilityRegistryTests(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "version": 1, "kind": "study", "summary": "Résumé capability.", "group": "visual",
            "inputs": {"source": {"types": ["image", "json"], "required": True, "many": True}},
            "options": {"limit": {"type": "num", "default": None, "min": 0, "max": 3},
                        "model": {"type": "str", "default": "a"}, "change": {"type": "str", "default": "coat", "enum": ["coat", "face"]},
                        "regions": {"type": "list", "default": [], "help": "See nested shape."},
                        "labels": {"type": "object", "default": {"note": ["green", "blue"]}, "help": "Labels by name."}},
            "primary": "result.png",
            "outputs": {"result.png": {"type": "image", "deliver": True}, "25d.json": {"type": "json", "deliver": False}},
            "models": ["a", "b"], "backend": "onnx+python", "needs": {"packages": ["numpy"], "nodes": ["Study"]},
            "resources": {"vram_mib": 3, "ram_mib": 16, "disk_mib": 12, "seconds": .3,
                          "measured_on": [{"type": "cpu", "vendor": None, "arch": "generic",
                                           "vram_gib": None, "shared_memory": True}]},
            "checks": {"rank": {"op": "<=", "option": "limit"}, "structural": {"structural": True}},
            "example": {"source": ["example.json"], "labels": {"tint": "vert"}},
            "review": "Check edges and labels.", "results": ["Preserved both values."], "issues": ["No region labels."],
            "tests": ["eval/test_fixture.py"], "doc": "Keep the annotated masking layer.", "cacheable": True,
        }

    def test_manifest_accepts_capabilities_and_rejects_independent_invalid_fields(self):
        self.assertIsNone(registry._validate(self.spec, "study"))
        engine = self.spec | {"kind": "audio_moss", "engine_for": "audio", "engines": {"moss": {"name": "MOSS"}}}
        self.assertIsNone(registry._validate(engine, "audio_moss"))
        invalid = [
            (("unknown",), True, "Missing or unknown manifest fields"),
            (("version",), True, "Invalid capability identity, backend or version"),
            (("backend",), "onnx+onnx", "Invalid capability identity, backend or version"),
            (("backend",), "unsupported", "Invalid capability identity, backend or version"),
            (("group",), "InvalidGroup", "Invalid capability identity, backend or version"),
            (("cacheable",), 1, "Invalid capability identity, backend or version"),
            (("short_guide",), "yes", "short_guide must be boolean"),
            (("engines",), {"engine": "invalid"}, "Expected engine facts"),
            (("engines",), {"NotNormal": {}}, "Expected engine facts"),
            (("engines",), [], "Expected engine facts"),
            (("engine_for",), "other", "Engine plugin name must be KIND_ENGINE with matching facts"),
            (("limitations",), "two\nlines", "limitations must be one line"),
            (("limitations",), True, "limitations must be one line"),
            (("untested",), " ", "untested must be one line"),
            (("results",), ["two\nlines"], "results must be a list of nonempty lines"),
            (("results",), [1], "results must be a list of nonempty lines"),
            (("needs", "unexpected"), True, "Invalid requirements"),
            (("needs", "nodes"), [0], "Expected string lists for tests, models and dependencies"),
            (("needs", "commands"), [7], "Expected string lists for tests, models and dependencies"),
            (("needs", "solid"), 2, "Invalid requirements"),
            (("models",), [], "Expected a model ID for the model option"),
            (("example", "health"), True, "Expected tests and example settings"),
            (("resources", "ram_mib"), -1, "ram_mib outside allowed range"),
            (("resources", "new"), 5, "Invalid resource fields"),
            (("resources", "measured_on"), {"type": "cpu"}, "Invalid resources.measured_on"),
            (("options", "source"), {"type": "str", "default": "x"}, "Invalid or duplicate field"),
            (("inputs", "source", "required"), "yes", "Invalid or duplicate field"),
            (("inputs", "source", "many"), 0, "Invalid input source"),
            (("inputs", "source", "types"), [], "Invalid input source"),
            (("inputs", "source", "types"), ["UPPER"], "Invalid input source"),
            (("options", "change", "required"), True, "change requires a type and either required or default"),
            (("options", "change", "enum"), ["coat", 1], "change must be str"),
            (("options", "change", "enum"), "coat", "Invalid enum for change"),
            (("options", "limit", "max"), -1, "Invalid bounds for limit"),
            (("options", "limit", "default"), 3.01, "limit outside allowed range"),
            (("primary",), "missing.png", "Missing primary output"),
            (("checks", "rank"), {"op": "!="}, "Invalid check rank"),
            (("checks", "invalid-name"), {"structural": True}, "Invalid check invalid-name"),
            (("checks", "rank", "op"), "!=", "Invalid check rank"),
            (("checks", "rank", "option"), "change", "Invalid check rank"),
            (("options", "limit", "default"), 1, "Invalid check rank"),
        ]
        for path, value, message in invalid:
            spec = copy.deepcopy(self.spec)
            obj = spec
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaisesRegex(ValueError, message):
                registry._validate(spec, "study")
        del engine["engines"]["moss"]
        with self.assertRaisesRegex(ValueError, "Engine plugin name must be KIND_ENGINE with matching facts"):
            registry._validate(engine, "audio_moss")

    def test_short_guide_keeps_instructions_and_leaves_the_contract_in_describe(self):
        intro = "Choose a source and preview its outline."
        compact = self.spec | {"short_guide": True, "guide_doc": intro}
        registry._validate(compact, "study")
        guide = registry.markdown(compact)
        self.assertIn(intro, guide)
        self.assertNotIn(self.spec["doc"], guide)
        self.assertIn(self.spec["review"], guide)
        self.assertIn("No region labels.", guide)
        self.assertIn("./art describe study --full", guide)
        self.assertNotIn("## Options", guide)
        described = registry.detail(compact, full=True, hidden=set())
        self.assertEqual(described["doc"], self.spec["doc"])
        self.assertEqual(described, registry.detail(self.spec, full=True, hidden=set()))
        for presentation in ({"short_guide": True}, {"short_guide": True, "guide_doc": " "}, {"guide_doc": intro}):
            with self.subTest(presentation=presentation), self.assertRaisesRegex(ValueError, "guide_doc"):
                registry._validate(self.spec | presentation, "study")

    def test_layerfind_full_description_keeps_ming_revision_rules(self):
        described = registry.detail(registry.PLUGINS["layerfind"], full=True, hidden=set())
        for rule in ("take-A.png", "take-B.png", "group: true", "post-rename names",
                     "moves_with is unavailable on a Ming give_to entry"):
            with self.subTest(rule=rule):
                self.assertIn(rule, described["doc"])

    def test_recording_new_documentation_rules_never_forgets_a_removed_rule(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rules = registry.doc_rules
            old = "Keep the annotated masking layer."
            new = "Review the mask overlay before continuing."
            path = root / rules.record(root, root, old)
            initial = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "Keep the annotated masking layer"):
                rules.record(root, root, new)
            self.assertEqual(path.read_bytes(), initial)
            rules.record(root, root, f"{old}\n{new}")
            self.assertEqual(len(json.loads(path.read_text())["rules"]), 2)

    def test_resource_and_option_units_reject_wrong_types_and_keep_inclusive_bounds(self):
        device = self.spec["resources"]["measured_on"][0]
        self.assertIsNone(registry._device_class_label(device))
        self.assertIsNone(registry._device_class_label([device, device | {"type": "gpu", "vram_gib": 4}]))
        for changes in [{"type": ""}, {"type": 8}, {"vendor": 2}, {"arch": []},
                        {"shared_memory": 1}, {"vram_gib": True}, {"vram_gib": "7"}]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "Invalid resources.measured_on"):
                registry._device_class_label(device | changes)
        rule = {"type": "num", "min": 1, "max": 3}
        for value in (1, 1.5, 3):
            self.assertIsNone(registry._option("cutoff", value, rule))
        for value in (0, 3.1, math.nan, math.inf):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "cutoff outside allowed range"):
                registry._option("cutoff", value, rule)
        with self.assertRaisesRegex(ValueError, "cutoff must be num"):
            registry._option("cutoff", True, rule)

    def test_null_options_require_an_explicit_optional_null_default(self):
        rig = {
            "kind": "cutoutrig", "images": ["flat.png"], "count": 2, "fps": 8,
            "layers": {"body": {"image": 0}}, "bones": {"root": {"pivot": [4, 4]}},
            "parts": {"torso": {"bone": "root", "layer": "body"}},
            "facings": {"front": {"order": ["torso"]}},
        }
        for name in ("count", "fps", "spacing"):
            with self.subTest(kind="cutoutrig", option=name), self.assertRaisesRegex(ValueError, f"{name} must be"):
                registry.validate({**rig, name: None})
        with self.subTest(kind="adaptive", option="bpm"), self.assertRaisesRegex(ValueError, "bpm must be"):
            registry.validate({"kind": "adaptive", "stems": ["stem.wav"], "bpm": None, "bars": 3})
        registry.validate({**rig, "pixel_exact": None})
        registry.validate({"kind": "tpjson", "input": "atlas.json", "name": None})

    def test_discovery_isolates_bad_manifests_without_importing_any_runtime(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            for name, text in [
                ("study", json.dumps(self.spec)),
                ("duplicate_key", '{"version":1,"version":2}'),
                ("bad_number", json.dumps(self.spec | {"kind": "bad_number", "resources": {"vram_mib": math.nan}})),
                ("missing_fields", "{}"),
            ]:
                folder = root / name
                folder.mkdir()
                (folder / "manifest.json").write_text(text)
                (folder / "run.py").write_text('raise AssertionError("discovery imports runtimes")\n')
            plugins, errors = registry.discover(root)
        self.assertEqual(plugins, {"study": self.spec})
        self.assertEqual(errors["duplicate_key"], "Duplicate manifest field")
        self.assertEqual(errors["missing_fields"], "Missing or unknown manifest fields")
        self.assertIn("Out of range float values", errors["bad_number"])

    def test_engine_dispatch_and_dynamic_hooks_preserve_normalized_spec_and_require_safe_outputs(self):
        engine_spec = self.spec | {"engine_for": "sfx"}
        plugins = {"study": self.spec, "sfx_moss": engine_spec}
        with patch.object(registry, "PLUGINS", plugins):
            for step, expected in [
                ({"kind": "audio", "engine": "moss", "mode": "sfx", "seed": 8}, {"kind": "sfx_moss", "engine": "moss", "seed": 8}),
                ({"kind": "audio", "engine": "moss"}, {"kind": "sfx_moss", "engine": "moss"}),
                ({"kind": "sfx", "engine": "moss"}, {"kind": "sfx_moss", "engine": "moss"}),
                ({"kind": "study", "engine": "moss"}, {"kind": "study", "engine": "moss"}),
                ({"kind": "audio", "engine": "other"}, {"kind": "audio", "engine": "other"}),
            ]:
                registry.select_engine(step)
                self.assertEqual(step, expected)
            with self.assertRaisesRegex(ValueError, "MOSS supports mode sfx only"):
                registry.select_engine({"kind": "audio", "engine": "moss", "mode": "voice"})
            hooks = {"NESTED": {"regions": [{"name": "str"}]},
                     "outputs": lambda s: {"extra.json": {"type": "json", "deliver": s["model"] == "a"}}}
            with patch.object(registry, "hook", side_effect=lambda kind, name: hooks.get(name)):
                step = {"kind": "study", "source": ["a.png", "b.json"]}
                invalid = step | {"regions": [{"name": False}]}
                with self.assertRaisesRegex(ValueError, r"regions\[0\].name must be str"):
                    registry.validate(invalid)
                self.assertEqual(registry.outputs(step)["extra.json"], {"type": "json", "deliver": True})
                self.assertEqual(registry.needs(step), {"group": "onnx", "packages": ["numpy"], "nodes": ["Study"]})
                self.spec["backend"] = "python"
                self.assertEqual(registry.needs(step)["group"], "cpu")
                self.spec.update(backend="comfy", models=[])
                self.assertEqual(registry.needs(step)["group"], "comfy/study")
                hooks["needs"] = lambda normalized: {"commands": ["fixture-tool"], "group": normalized["model"]}
                self.assertEqual(registry.needs(step), {"group": "a", "packages": ["numpy"], "nodes": ["Study"],
                                                       "commands": ["fixture-tool"]})
                locations = list(registry.inputs(step))
                self.assertEqual([(key, name) for _, key, name in locations], [(0, "source"), (1, "source")])
                locations[0][0][0] = "resolved.png"
                self.assertEqual(step["source"], ["resolved.png", "b.json"])
                hooks["outputs"] = lambda s: {"bad:name": {"type": "json", "deliver": True}}
                with self.assertRaisesRegex(ValueError, "^Unsafe output path$"):
                    registry.outputs(step)
                hooks["outputs"] = lambda s: {"result.png": None, "alt.png": {"type": "image", "deliver": True}}
                with self.assertRaisesRegex(ValueError, "Primary output result[.]png missing"):
                    registry.outputs(step)
                hooks["primary"] = lambda s: "alt.png"
                self.assertEqual(registry.primary(step), "alt.png")
                self.assertEqual(sorted(registry.outputs(step)), ["25d.json", "alt.png"])
                hooks["primary"] = lambda s: "../bad.png"
                with self.assertRaisesRegex(ValueError, "^Unsafe primary output path$"):
                    registry.primary(step)

    def test_describe_keeps_nested_defaults_and_conditional_runtime_facts(self):
        manifest = copy.deepcopy(self.spec)
        self.assertEqual(registry.compact(manifest), {
            "required": ["source"], "fields": ["source", "limit", "model", "change", "regions", "labels"],
            "types": {"source": "image|json[]", "limit": "num", "model": "str=a", "change": "str=coat",
                      "regions": "list=[]", "labels": 'object={"note":["green","blue"]}'},
        })
        defaults = {"render": [{"seed": 42}]}
        detail = {"NESTED": {"regions": [{"name": "str"}]}, "CONDITIONS": {"audio": ["mono", "stereo"]},
                  "DEFAULTS": defaults, "PROMPT_FACTS": {"style": "shaded"}, "DEPRECATED": {"old": "new"}}
        with patch.object(registry, "hook", side_effect=lambda kind, name: detail.get(name)):
            short = registry.detail(manifest)
            full = registry.detail(manifest, full=True)
        self.assertEqual(short["help"], {"labels": "Labels by name."})
        self.assertNotIn("help", full)
        self.assertNotIn("issues", full)
        self.assertNotIn("results", full)
        for label, expected in [("nested", detail["NESTED"]), ("conditions", detail["CONDITIONS"]),
                                ("prompt_facts", detail["PROMPT_FACTS"]), ("deprecated", detail["DEPRECATED"])]:
            self.assertEqual(short[label], expected)
            self.assertEqual(full[label], expected)
        short["defaults"]["render"][0]["seed"] = 1
        self.assertEqual(full["defaults"], {"render": [{"seed": 42}]})
        self.assertEqual(defaults, {"render": [{"seed": 42}]})

    def test_guide_keeps_one_sided_bounds_zero_defaults_and_literal_pipes(self):
        self.spec["options"].update(
            lower={"type": "int", "default": 0, "min": 0},
            upper={"type": "num", "default": 1.5, "max": 2},
            toggle={"type": "bool", "default": False, "help": "Literal `on|off`."})
        rendered = registry.markdown(self.spec)
        self.assertIn("| `lower` | `int` · at least 0 | `0` |", rendered)
        self.assertIn("| `upper` | `num` · at most 2 | `1.5` |", rendered)
        self.assertIn(r"| `toggle` | `bool` | `false` | Literal `on\|off`. |", rendered)

    def test_guide_explains_binding_only_when_example_has_a_slot(self):
        self.assertNotIn("--inputs", registry.markdown(self.spec))
        self.spec["example"]["source"] = ["$source"]
        guide = registry.markdown(self.spec)
        self.assertIn("Bind each `$name` slot", guide)
        self.assertIn("`./art plan BRIEF --inputs", guide)
        self.assertIn("relative to the checkout", guide)

    def test_guide_renders_contract_and_audit_requires_tracked_tests_and_export_hooks(self):
        rendered = registry.markdown(self.spec)
        self.assertTrue(rendered.startswith("# study\n\nRésumé capability.\n\nKeep the annotated masking layer.\n"))
        self.assertIn('{"goal": "study", "source": ["example.json"], "labels": {"tint": "vert"}}', rendered)
        self.assertIn("## Options\n\nSee `./art describe study --full`", rendered)
        self.assertIn("| `source` | list of `image` or `json` | Required |", rendered)
        self.assertIn("| `limit` | `num` · 0 to 3 | `null` |", rendered)
        self.assertIn('| `change` | `str` · `"coat"`, `"face"` | `"coat"` |', rendered)
        self.assertIn("Primary file `result.png` via `onnx+python`.", rendered)
        self.assertIn("| `25d.json` | `json` | No |", rendered)
        self.assertIn("| `rank` | <= `limit` |", rendered)
        self.assertIn("| `structural` | Structural |", rendered)
        self.assertIn("| Nodes | `Study` |", rendered)
        self.assertIn("| 3 | 16 | 12 | 0.3 |", rendered)
        self.assertIn("| Unknown | cpu | Unknown | generic | Yes |", rendered)
        self.assertIn("Models a, b\n\n## Review\n\nCheck edges and labels.", rendered)
        self.assertTrue(rendered.endswith("## Results\n\n- Preserved both values.\n\n## Known issues\n\n- No region labels.\n"))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "capabilities"
            plugin = base / "study"
            plugin.mkdir(parents=True)
            (root / "eval").mkdir()
            with patch.object(registry, "BASE", base), patch.object(registry, "code_root", root):
                self.assertEqual(registry.guide("study"), "capabilities/study/README.md")
                (plugin / "README.md").write_text(rendered, encoding="utf-8")
                registry.doc_rules.record(root, plugin, self.spec["doc"])
                source = plugin / "run.py"
                source.write_text("def run(): pass\n")
                with self.assertRaisesRegex(ValueError, "^Unknown model ID$"):
                    registry.audit(self.spec, {"a"})
                with self.assertRaisesRegex(ValueError, "^Missing test eval/test_fixture.py$"):
                    registry.audit(self.spec, {"a", "b"})
                (root / "eval/test_fixture.py").write_text("# synthetic test\n")
                with self.assertRaisesRegex(ValueError, r"Missing hooks \['asset', 'measure'\]"):
                    registry.audit(self.spec, {"a", "b"})
                source.write_text("def run(): pass\ndef asset(): pass\ndef measure(): pass\n")
                registry.audit(self.spec, {"a", "b"})

    def test_capabilities_declare_runtime_packages_in_needs(self):
        import ast

        stdlib = set(sys.stdlib_module_names) | {"__future__", "tomllib"}
        blender = {"bpy", "bmesh", "mathutils", "bpy_extras"}
        repo = registry.code_root / "tools/artpipe"
        parsed = {}

        def resolve_local(mod_name, cur_file=None, level=0):
            if level > 0 and cur_file is not None:
                base = cur_file.parent
                for _ in range(level - 1):
                    base = base.parent
                cand = base.joinpath(*mod_name.split(".")) if mod_name else base
                for p in (cand.with_suffix(".py"), cand / "__init__.py"):
                    if p.is_file():
                        return p
                return None
            if not mod_name:
                return None
            cand = repo.joinpath(*mod_name.split("."))
            if cand.with_suffix(".py").is_file():
                return cand.with_suffix(".py")
            if (cand / "__init__.py").is_file():
                return cand / "__init__.py"
            return None

        def parse_file(path):
            if path not in parsed:
                parsed[path] = ast.parse(path.read_text(encoding="utf-8"))
            return parsed[path]

        def collect_linear(stmts):
            """Collect imports and calls reached unconditionally before any early-returning branch."""
            imports, calls = [], set()
            for s in stmts:
                if isinstance(s, (ast.Import, ast.ImportFrom)):
                    imports.append(s)
                elif isinstance(s, ast.If):
                    for n in ast.walk(s.test):
                        if isinstance(n, ast.Call):
                            if isinstance(n.func, ast.Name):
                                calls.add(n.func.id)
                            elif isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name):
                                calls.add((n.func.value.id, n.func.attr))
                    if any(isinstance(b, ast.Return) for b in s.body) or any(
                        isinstance(b, ast.With) and any(isinstance(x, ast.Return) for x in b.body) for b in s.body
                    ):
                        break
                elif isinstance(s, (ast.Try, ast.For, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                elif isinstance(s, ast.With):
                    for item in s.items:
                        for n in ast.walk(item.context_expr):
                            if isinstance(n, ast.Call):
                                if isinstance(n.func, ast.Name):
                                    calls.add(n.func.id)
                                elif isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name):
                                    calls.add((n.func.value.id, n.func.attr))
                    sub_i, sub_c = collect_linear(s.body)
                    imports.extend(sub_i)
                    calls |= sub_c
                else:
                    for n in ast.walk(s):
                        if isinstance(n, ast.Call):
                            if isinstance(n.func, ast.Name):
                                calls.add(n.func.id)
                            elif isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name):
                                calls.add((n.func.value.id, n.func.attr))
            return imports, calls

        def trace_runner(path, entry, seen_mods, seen_funcs):
            pkgs = set()
            if path not in seen_mods:
                seen_mods.add(path)
                tree = parse_file(path)
                funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
                local_map = {}

                def record(node, target_map):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if loc := resolve_local(alias.name):
                                target_map[alias.asname or alias.name.split(".")[0]] = (loc, None)
                                pkgs.update(trace_runner(loc, None, seen_mods, seen_funcs))
                            else:
                                root = alias.name.split(".")[0]
                                if root not in stdlib and root not in blender and root != "capabilities":
                                    pkgs.add(root)
                    elif isinstance(node, ast.ImportFrom):
                        if node.level > 0:
                            if node.module:
                                if loc := resolve_local(node.module, path, node.level):
                                    for alias in node.names:
                                        target_map[alias.asname or alias.name] = (loc, alias.name)
                                    pkgs.update(trace_runner(loc, None, seen_mods, seen_funcs))
                            else:
                                for alias in node.names:
                                    if loc := resolve_local(alias.name, path, node.level):
                                        target_map[alias.asname or alias.name] = (loc, None)
                                        pkgs.update(trace_runner(loc, None, seen_mods, seen_funcs))
                        elif node.module:
                            if loc := resolve_local(node.module):
                                for alias in node.names:
                                    target_map[alias.asname or alias.name] = (loc, alias.name)
                                pkgs.update(trace_runner(loc, None, seen_mods, seen_funcs))
                            else:
                                root = node.module.split(".")[0]
                                if root not in stdlib and root not in blender and root != "capabilities":
                                    pkgs.add(root)

                for node in tree.body:
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        record(node, local_map)
                parsed[(path, "meta")] = (funcs, local_map)
            else:
                funcs, local_map = parsed[(path, "meta")]

            if entry and (path, entry) not in seen_funcs and entry in funcs:
                seen_funcs.add((path, entry))
                imps, calls = collect_linear(funcs[entry].body)
                fn_map = dict(local_map)
                for node in imps:
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if loc := resolve_local(alias.name):
                                fn_map[alias.asname or alias.name.split(".")[0]] = (loc, None)
                                pkgs.update(trace_runner(loc, None, seen_mods, seen_funcs))
                            else:
                                root = alias.name.split(".")[0]
                                if root not in stdlib and root not in blender and root != "capabilities":
                                    pkgs.add(root)
                    elif isinstance(node, ast.ImportFrom):
                        loc = resolve_local(node.module or "", path, node.level) if node.level > 0 else resolve_local(node.module)
                        if loc:
                            for alias in node.names:
                                fn_map[alias.asname or alias.name] = (loc, alias.name)
                            pkgs.update(trace_runner(loc, None, seen_mods, seen_funcs))
                        elif node.level == 0 and node.module:
                            root = node.module.split(".")[0]
                            if root not in stdlib and root not in blender and root != "capabilities":
                                pkgs.add(root)
                for call in calls:
                    if isinstance(call, str):
                        if call in funcs:
                            pkgs.update(trace_runner(path, call, seen_mods, seen_funcs))
                        elif call in fn_map and fn_map[call][1]:
                            pkgs.update(trace_runner(fn_map[call][0], fn_map[call][1], seen_mods, seen_funcs))
                    elif isinstance(call, tuple) and call[0] in fn_map and fn_map[call[0]][1] is None:
                        pkgs.update(trace_runner(fn_map[call[0]][0], call[1], seen_mods, seen_funcs))
            return pkgs

        missing = {}
        for kind, spec in sorted(registry.PLUGINS.items()):
            traced = trace_runner(repo / "capabilities" / kind / "run.py", "run", set(), set())
            steps = [
                {"kind": kind, **spec.get("example", {})},
                {"kind": kind, **{o: r["default"] for o, r in spec.get("options", {}).items() if r.get("default") is not None}},
            ]
            for step in steps:
                try:
                    eff = set(registry.needs(step).get("packages", []))
                except Exception:
                    eff = set(spec.get("needs", {}).get("packages", []))
                gap = sorted(traced - eff)
                if gap:
                    missing[kind] = sorted(set(missing.get(kind, ())) | set(gap))
        self.assertEqual(missing, {})

        expected = {
            "cutout": ("numpy",),
            "dress_stack": ("skimage",),
            "dresslook": ("cv2",),
            "lod": ("scipy",),
            "lookreview": ("numpy",),
            "loratrain": ("safetensors",),
            "objectfit": ("cv2",),
            "openends": ("skimage",),
            "phototile": ("scipy",),
            "pixelicon": ("PIL", "numpy", "cv2"),
            "segment": ("torch",),
            "splatgen": ("scipy",),
            "undress": ("skimage",),
            "videodepth": ("safetensors",),
        }
        for kind, required in expected.items():
            step = {"kind": kind}
            for opt, rule in registry.PLUGINS[kind].get("options", {}).items():
                if "default" in rule and rule["default"] is not None:
                    step[opt] = rule["default"]
            pkgs = set(registry.needs(step).get("packages", []))
            for pkg in required:
                self.assertIn(pkg, pkgs, f"{kind} missing {pkg} in effective needs.packages")
        self.assertIn("numpy", registry.PLUGINS["cutout"]["needs"]["packages"])

        with tempfile.TemporaryDirectory(dir=registry.code_root / "data/artpipe/tmp") as folder:
            for name, layers in (
                ("grown.json", [{"name": "tunic", "form": "grown_panel"}]),
                ("mixed.json", [{"name": "tunic", "form": "grown_panel"}, {"name": "buckle", "kind": "hard"}]),
            ):
                inv = Path(folder) / name
                inv.write_text(json.dumps({"layers": layers}), encoding="utf-8")
                rel = inv.relative_to(registry.code_root).as_posix()
                pkgs = set(registry.needs({"kind": "objectfit", "inventory": rel}).get("packages", []))
                self.assertTrue({"PIL", "cv2", "numpy", "rtree", "scipy", "skimage", "trimesh"} <= pkgs, (name, pkgs))
