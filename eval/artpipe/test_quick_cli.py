"""Contracts for the discover-and-plan view of the public CLI."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import main
import route_fields
import ways


HARDWARE = {"devices": [], "ram_mib": 8192, "ram_available_mib": 8192, "device_resolution": {}}


def cli(*args):
    with patch.object(sys, "argv", ["art", *args]):
        return main.main()


@contextlib.contextmanager
def host(*, short=False, fit=None):
    def judge(step):
        verdict = {"id": step["id"], "verdict": "now", "reason": "fixture fits"}
        missing = []
        size = 0
        if short:
            name = step.get("model") or step.get("engine") or step["kind"]
            case = sum(map(ord, name)) % 3
            if case == 1:
                missing, size = ["fixture weights"], 4718592000
            elif case == 2:
                verdict.update(verdict=ways.UNFIT, reason="needs more GPU memory than the card has")
        if fit == "unmeasured":
            verdict.update(verdict="here", reason="its GPU memory need is not on record, so make one short run first")
        elif fit == "download":
            missing, size = ["fixture weights"], 4718592000
        inv = SimpleNamespace(problems=missing, download=size, required=[], optional=[], items=[], fixes=lambda: [])
        return verdict, inv

    with (patch.object(main, "diagnostic_hardware", return_value=HARDWARE),
          patch.object(main, "comfy_cache", return_value=None),
          patch.object(main, "card_load", return_value=None),
          patch.object(ways, "Judge") as factory,
          patch.object(ways, "commercial", return_value="yes"),
          patch.object(ways, "licences", return_value=[]),
          patch.object(ways, "cost", return_value={"seconds": 1})):
        factory.return_value.side_effect = judge
        yield


def text(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def token_counter():
    path = main.runtime_home / "models/qwen3-vl-4b-instruct/tokenizer.json"
    if path.is_file():
        try:
            from tokenizers import Tokenizer
        except ImportError:
            return None
        return Tokenizer.from_file(str(path))
    return None


class QuickCliTests(unittest.TestCase):
    def test_size_limit_for_every_named_goal_and_kind(self):
        # Measure actual tokens when the audit tokenizer is installed and keep a
        # wire-size gate that works on a checkout without model weights.
        self.enterContext(main.held.opened())
        tokenizer = token_counter()
        catalogue = cli("route", "--full")
        audiences = set(catalogue["workflows"].split()) | {"layers"}
        audiences.update(name for section in catalogue["blocks"].values() for name in section)
        audiences.update(name for section in catalogue["tools"].values() for name in section.split())
        audiences.update(main.ROUTE)
        audiences.update(main.steer.FLOWS)
        kinds = set(cli("describe", "--all")["step_fields"]) | audiences - {"layers"}
        kinds.update(set(main.held.offered(main.profiles.ALIAS_OF)))
        with host(short=True):
            named_routes = cli("route", *sorted(audiences))["routes"]
            named_routes.update({goal: cli("route", goal) for goal in main.flow.WISHES})
        self.assertEqual(named_routes.keys(), audiences | set(main.flow.WISHES))
        self.assertTrue(all(result["ok"] for result in named_routes.values()))
        descriptions = cli("describe", *sorted(kinds))
        described = {name for key in ("step_fields", "goals", "templates") for name in descriptions.get(key, {})}
        self.assertEqual(described, kinds)
        answers = {f"route {name}": value for name, value in named_routes.items()}
        largest = [name for name, reply in named_routes.items() if reply.get("way_count", 0) > 10]
        if largest:
            for fit in ("unmeasured", "download"):
                with host(fit=fit):
                    replies = cli("route", *largest)
                variants = replies.get("routes", {largest[0]: replies})
                answers.update({f"route {name} with {fit}": value for name, value in variants.items()})
        for key in ("step_fields", "goals", "templates"):
            for name, row in descriptions.get(key, {}).items():
                command = f"./art describe {name}"
                answers[f"describe {name}"] = {"ok": True, key: {name: row},
                                              "more": f"{command} --full or {command} --field NAME"}
        for name, reply in sorted(answers.items()):
            with self.subTest(command=name):
                wire = route_fields.route_json(reply) if "way_columns" in reply else text(reply)
                self.assertLessEqual(len(wire.encode()), 2600)
                if tokenizer is not None:
                    self.assertLessEqual(len(tokenizer.encode(wire, add_special_tokens=False).ids), 720)

    def test_full_contract_matches_the_pre_shortening_output(self):
        # Canonical replies captured from the previous CLI with the same host
        # fixture. Hash the complete JSON so even deeply nested fields count.
        expected = {
            "route layerise": "5423739cfca8ef5cd0a6d7a75870b2ce0eae66e749a5b8336baee9cf1c96ded4",
            "route animate": "3386e6f07e479562a236b619374b143663f3c2419dc76a6d1709f1267a67d4a1",
            "route chain_picture": "be8246a489337ff700152cf43b9338d25f3f117ff6e27f9a7107d08d05735347",
            "route picture": "f3efd731e09db14d0038f4f955a8cc303d57cb9b4ca668532d86289d8a171d77",
            "describe model": "ee570a8510d93378de79e1d51362725bd1dc5195cec814f35ef7652064df104a",
            "describe identity": "96f5e1296bbe6900f2a1ead74e3210af0b7378ac408fcc245eb1c9e87e2ec01d",
            "describe layerise": "33e957a9b4ee47fff4ace549c5958aef876f98fb81db78aa824fb1be45ed3dcc",
            "describe animate": "e62b127d97f5047f4336cf136255e01e8a05c63d4d0be6916507207ccf74378b",
            "describe faceanim": "53d425f99dc3829a261ebd065a5a5798aa240a83361656d4b055f437e86e989d",
        }
        with main.held.opened(), host():
            self.assertEqual(cli("route", "animate")["goal"], "animate")
            for command, fingerprint in expected.items():
                with self.subTest(command=command):
                    reply = cli(*command.split(), "--full")
                    canonical = json.dumps(reply, sort_keys=True, separators=(",", ":"), default=list)
                    self.assertEqual(hashlib.sha256(canonical.encode()).hexdigest(), fingerprint)
            stage = cli("route", "second_pass", "--full")
            self.assertEqual(stage["public_workflows"], main.flow.ranges("second_pass", None))
            chain = cli("route", "chain_talking_character", "--full")
            self.assertIn("text", chain["override_examples"]["voice"])

    def test_way_and_field_queries_keep_the_selected_details(self):
        with host(short=True):
            route = cli("route", "image")
            output = io.StringIO()
            with patch.object(sys, "argv", ["art", "route", "image"]), contextlib.redirect_stdout(output):
                self.assertEqual(main.cli(), 0)
            self.assertEqual(json.loads(output.getvalue()), route)
            self.assertEqual(len(output.getvalue().splitlines()), len(route["ways"]) + 2)
            full = cli("route", "image", "--full")
            self.assertEqual(route["way_count"], len(full["ways"]))
            for row in route["ways"]:
                args = shlex.split(row[-1])
                index = int(args[-1]) - 1
                self.assertEqual(cli(*args[1:])["way"], full["ways"][index])
                self.assertIn("liked", full["ways"][index])
            with self.assertRaisesRegex(ValueError, "Choose a way"):
                cli("route", "image", "--way", "0")
        compact = cli("describe", "animate")["step_fields"]["animate"]
        full = cli("describe", "animate", "--full")["step_fields"]["animate"]
        field = cli("describe", "animate", "--field", "parts")
        self.assertEqual(field["type"], full["types"]["parts"])
        self.assertEqual(field["shape"], full["nested"]["parts"])
        self.assertTrue(field["required"])
        self.assertIn("parts", compact["types"])
        self.assertNotIn("nested", compact)
        normalmap = cli("describe", "normalmap")["step_fields"]["normalmap"]
        self.assertEqual(normalmap["types"]["strength"], "num=2")
        self.assertIn("convention", normalmap["types"])
        with self.assertRaisesRegex(ValueError, "Unknown field"):
            cli("describe", "animate", "--field", "no_such_field")

    def test_picture_and_model_examples_plan_with_explicit_settings(self):
        with main.held.opened():
            for kind, group in (("image", "step_fields"), ("model", "goals")):
                with self.subTest(kind=kind):
                    info = cli("describe", kind)[group][kind]
                    args = shlex.split(info["plan"])
                    brief = json.loads(args[2])
                    self.assertEqual(brief["goal"], kind)
                    for key in ("engine", "steps", "sampler", "scheduler", "size"):
                        self.assertEqual(brief[key], "?")
                    brief.update(engine="sdxl", steps=24, cfg=5.5, sampler="euler",
                                 scheduler="normal", size=[832, 1216])
                    args[2] = json.dumps(brief)
                    reply = cli(*args[1:])
                    self.assertTrue(reply["ok"], reply)
                    self.assertTrue(info["outputs"])
                    self.assertTrue(info["review"])


if __name__ == "__main__":
    unittest.main()
