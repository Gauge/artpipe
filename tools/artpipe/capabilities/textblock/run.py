"""Runtime and structural verification for `textblock`."""

import json
import textblock


def run(step, dest, resolve, render):
    return textblock.run_textblock(step, dest, resolve, render)


def warnings(step, dest):
    return json.loads((dest / "text.json").read_text(encoding="utf-8")).get("warnings", [])


def measure(step, path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if step.get("mode", "find") != "remove":
        return {"outside_unchanged": True, "alpha_preserved": True}
    return {
        "outside_unchanged": doc.get("outside_changed", 0) == 0 and doc.get("outside_max", 0) == 0,
        "alpha_preserved": doc.get("alpha_max", 0) == 0,
    }
