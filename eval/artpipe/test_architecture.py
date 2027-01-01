"""No renderer, GPU or model files. Exercise the public contracts and isolated plugin discovery."""
import copy
import contextlib
import io
import json
from pathlib import Path
import re
import shlex
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import acceptance
import asset25d
import held
import main
from paths import Store
import registry
import step_cache


class AssetTests(unittest.TestCase):
    def record(self):
        return {"schema": asset25d.VERSION, "pages": [{
            "image": "page.png", "size": [16, 32], "alpha": "straight",
            "maps": {"normal": {"path": "n.png", "color_space": "linear", "space": "view", "y": "up"},
                     "depth": {"path": "z.png", "color_space": "linear", "encoding": "relative", "near": 1}}}],
            "frames": [{"rect": [0, 0, 16, 32], "page": 0, "offset": [0, 2], "rotated": True, "source_size": [32, 24]}],
            "directions": [{"id": "front", "vector": [0, 0, 1]}],
            "clips": [{"name": "walk", "direction": "front", "loop": True, "keys": [
                {"frame": 0, "duration_ms": 80, "events": ["step"], "root_motion": [0, 1, 0, 0]}]}],
            "palette": ["#ffffff"], "pivot": [0.5, 1], "pixels_per_unit": 64,
            "provenance": {"kind": "demo", "seed": 1, "code_sha256": "a"*64,
                           "inputs": [], "models": [{"id": "example", "sha256": "0"*64, "license": "unknown",
                                                    "source": "local", "commercial_use": "unknown"}]}}

    def test_schema_and_references(self):
        self.assertEqual(asset25d.validate(self.record()), {"page.png", "n.png", "z.png"})
        for chain, value in [
            (("pixels_per_unit",), 0), (("pivot",), [1, False]), (("pages", 0, "image"), "../x.png"),
            (("pages", 0, "image"), "a/../x.png"), (("pages", 0, "image"), "C:/x.png"),
            (("pages", 0, "maps", "normal", "space"), "other"), (("palette",), ["000000"]),
            (("pages", 0, "maps", "depth", "near"), True), (("frames", 0, "page"), 1),
            (("frames", 0, "offset"), [0, 10]), (("frames", 0, "rect"), [0, 1, 16, 32]),
            (("directions", 0, "vector"), [0, 0, 2]), (("clips", 0, "direction"), "west"),
            (("clips", 0, "keys", 0, "duration_ms"), 0), (("clips", 0, "keys", 0, "frame"), 2),
            (("provenance", "models", 0, "license"), ""), (("provenance", "seed"), -1),
            (("provenance", "code_sha256"), "invalid"), (("sort",), float("nan")),
        ]:
            record = self.record()
            parent = record
            for part in chain[:-1]:
                parent = parent[part]
            parent[chain[-1]] = value
            with self.subTest(chain=chain, value=value), self.assertRaises(ValueError):
                asset25d.validate(record)


class RegistryTests(unittest.TestCase):
    def test_checks_survive_multiple_batch_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "asset.json"
            path.write_text("{}")
            for size in (1, 2, 4):
                with self.subTest(size=size):
                    report = {}
                    names = ["asset.json"] + [f"batch/{index:04d}/asset.json" for index in range(2, size + 1)]
                    for leaf in names:
                        acceptance.Gates({}, report).inspect(path, leaf=leaf)
                    self.assertEqual([c["file"] for c in report["checks"] if c["name"] == "decode"], names)

    def test_check_lists_discovered_plugins(self):
        self.assertEqual(main.check()["plugins"], sorted(main.registry.PLUGINS))

    def test_examples_and_diagnostics(self):
        for kind in held.offered(list(main.ROUTE)):
            with self.subTest(kind=kind):
                route = main.steer.route(kind, main.KINDS, main.ROUTE)
                # A video is offered as a brief: it draws the opening picture first, which one step cannot say.
                main.validate(route["brief" if kind == "video" else "job"], slots={})
                self.assertIn("@asset", route["outputs"])
                self.assertIn("server", route["requires"])
                raw = main.contract.describe()[kind]
                typed = main.steer.describe(kind, raw)
                self.assertEqual(typed["fields"], raw["fields"])
                self.assertEqual(list(typed["types"]), raw["fields"])

    def test_diagnostics_repair_a_job(self):
        with self.assertRaises(ValueError) as failure:
            main.plan({"kind": "lathe", "profile": [[0, 0.2], [1, 0.2]], "height": 2})
        repaired = json.loads(shlex.split(failure.exception.fix_cmd)[-1])
        self.assertEqual(main.plan(repaired)["steps"][0]["height"], 2)
        for args in (["plan", '{"kind":"lathe","profile":[[0,0.2],[1,0.2]]}'], ["describe", "--unknown"]):
            output = io.StringIO()
            with mock.patch.object(sys, "argv", ["art", *args]), contextlib.redirect_stdout(output):
                self.assertEqual(main.cli(), 1)
            problem = json.loads(output.getvalue())
            self.assertEqual(problem["type"], "urn:artpipe:" + problem["code"])
            self.assertIn("error", problem)
            self.assertNotIn("detail", problem)
            self.assertIn("next", problem)

    def test_manifest_and_drift(self):
        spec = copy.deepcopy(registry.PLUGINS["lathe"])
        spec["summary"] = "A different summary for the same capability."
        with self.assertRaisesRegex(ValueError, "Stale guide"):
            registry.audit(spec, [])
        spec["options"]["sides"]["default"] = 0
        with self.assertRaisesRegex(ValueError, "sides"):
            registry._validate(spec, "lathe")

    def test_guide_only_fields_stay_out_of_describe(self):
        plain = {k: v for k, v in registry.PLUGINS["lathe"].items()
                 if k not in ("issues", "results", "short_guide", "guide_doc")}
        spec = dict(plain, issues=["Guide-only issue."], results=["Guide-only measurement."])
        registry._validate(spec, "lathe")
        guide = registry.markdown(spec)
        self.assertIn("## Known issues", guide)
        self.assertIn("## Results", guide)
        self.assertIn(spec["issues"][0], guide)
        self.assertIn(spec["results"][0], guide)
        short = dict(spec, short_guide=True, guide_doc="Choose a profile for the prop.")
        short_guide = registry.markdown(short)
        self.assertIn(spec["issues"][0], short_guide)
        self.assertNotIn(spec["results"][0], short_guide)
        for full in (True, False):
            described = registry.detail(plain, full=full)
            self.assertEqual(described, registry.detail(spec, full=full))
            self.assertEqual(described, registry.detail(short, full=full))
        self.assertNotIn("## Known issues", registry.markdown(plain))
        self.assertNotIn("## Results", registry.markdown(plain))
        for bad in ("text", [""], ["  "], [1], ["first\nsecond"], ["trailing\r"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "issues"):
                registry._validate({**plain, "issues": bad}, "lathe")
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "results"):
                registry._validate({**plain, "results": bad}, "lathe")

    def test_unknown_measurements_fail(self):
        for measurements in ({}, {"coverage": float("inf")}, {"coverage": "1"}):
            module = mock.Mock()
            module.measure.return_value = {"has_alpha": True, **measurements}
            gates = acceptance.Gates({"min_coverage": 0}, {})
            with self.assertRaisesRegex(acceptance.Rejected, "coverage"):
                gates.measure(registry.PLUGINS["cutout"], module, Path("unused"))
            json.dumps(gates.results, allow_nan=False)

    def test_key_variation(self):
        args = [{"kind": "cutout", "seed": 1}, [{"role": "input", "sha256": "a"}],
                [{"sha256": "b"}], "version", "backend"]
        key = step_cache.key(*args)
        for index in range(len(args)):
            changed = args.copy()
            changed[index] = "different"
            self.assertNotEqual(step_cache.key(*changed), key)

    def test_standalone_discovery_and_paths(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            base = Path(temp)
            plugin = base / "demo"
            plugin.mkdir()
            spec = {**registry.PLUGINS["cutout"], "kind": "demo"}
            (plugin / "manifest.json").write_text(json.dumps(spec))
            self.assertEqual(registry.discover(base), ({"demo": spec}, {}))
            (plugin / "manifest.json").write_text("{}")
            self.assertIn("demo", registry.discover(base)[1])
            (plugin / "manifest.json").write_text('{"kind":"x",' + json.dumps(spec)[1:])
            self.assertIn("Duplicate", registry.discover(base)[1]["demo"])
            store = Store(base / "tree", base / "home")
            name = "output/artpipe/take/a.png"
            self.assertEqual(store.local(name), store.home / name)
            with self.assertRaises(ValueError):
                store.local("output/artpipe/../../weights")
            with self.assertRaises(ValueError):
                store.local(store.home / "models/private")
            (store.root / name).parent.mkdir(parents=True)
            self.assertEqual(store.local(name), store.root / name)
            (store.home / name).parent.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                store.local(name)
            path = base / "report.json"
            for data, gate in [("", "nonempty"), ("{", "decode"), ('{"value":1e999}', "finite")]:
                path.write_text(data)
                with self.assertRaisesRegex(acceptance.Rejected, gate):
                    acceptance.Gates({}, {}).inspect(path)
                acceptance.Gates({"integrity": {gate: False}}, {}).inspect(path)


class RoadmapTests(unittest.TestCase):
    """Guide citations name a permanent backlog ID, never a rank that renumbers."""

    GUIDES = tuple(str(p.relative_to(ROOT / "docs/artpipe")) for p in sorted((ROOT / "docs/artpipe").rglob("*.md")))

    def roadmap(self):
        return (ROOT / "docs/dev/ROADMAP.md").read_text(encoding="utf-8")

    def test_backlog_ids_are_unique_and_rank_matches(self):
        rows = re.findall(r"^\| (B\d+) \| (\d+) \|", self.roadmap(), re.M)
        self.assertTrue(rows)
        ids = [row[0] for row in rows]
        self.assertEqual(len(ids), len(set(ids)), "duplicate backlog ID")
        for bid, rank in rows:
            self.assertEqual(bid, "B" + rank)

    def test_guide_citations_resolve_to_an_open_row(self):
        text = self.roadmap()
        closed = text.split("## Closed", 1)[-1].split("## Parked", 1)[0]
        closed_ids = set(re.findall(r"^\| (B\d+) \|", closed, re.M))
        open_ids = set(re.findall(r"^\| (B\d+) \| \d+ \|", text, re.M))
        self.assertFalse(closed_ids & open_ids, "a closed ID is still ranked")
        cited = set()
        for name in self.GUIDES:
            path = ROOT / "docs/artpipe" / name
            if not path.is_file():
                continue
            cited |= set(re.findall(r"\[(B\d+)\]\((?:\.\./)*(?:dev/)?ROADMAP", path.read_text(encoding="utf-8")))
        # A closed ID still resolves, so a guide may cite it as a resolved record.
        self.assertEqual(cited - open_ids - closed_ids, set(), "guide cites a missing ID")

    def test_no_guide_cites_a_bare_rank(self):
        for name in self.GUIDES:
            path = ROOT / "docs/artpipe" / name
            if not path.is_file():
                continue
            body = path.read_text(encoding="utf-8")
            self.assertNotRegex(body, r"Backlog \d+", f"{name} cites a rank")
            self.assertNotRegex(body, r"ROADMAP item \d+", f"{name} cites a rank")


class GuidePlanTests(unittest.TestCase):
    """Every stepped example in a guide must use kind, which is the only key steps accept."""

    def stepped_examples(self):
        decoder = json.JSONDecoder()
        for path in sorted((ROOT / "docs/artpipe").rglob("*.md")):
            body = path.read_text(encoding="utf-8")
            for match in re.finditer(r'\{"steps"', body):
                job, _ = decoder.raw_decode(body, match.start())  # a stepped example must be valid JSON
                for step in job["steps"]:
                    yield path.name, step

    def test_stepped_examples_name_kind_not_goal(self):
        checked = 0
        for name, step in self.stepped_examples():
            self.assertIn("kind", step, f"{name} step without kind: {step}")
            self.assertNotIn("goal", step, f"{name} step using goal: {step}")
            checked += 1
        self.assertGreater(checked, 0, "no stepped example found")

    def test_chaining_guide_states_the_kind_rule(self):
        body = (ROOT / "docs/artpipe/CHAINING.md").read_text(encoding="utf-8")
        self.assertIn("Name each step with `kind`", body)
