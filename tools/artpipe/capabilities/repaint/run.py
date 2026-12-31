"""Runtime execution and structural verification for Building Block 6 (`repaint`)."""

import json
import repaint


def run(step, dest, resolve, render):
    return repaint.run_repaint(step, dest, resolve, render)


def measure(step, path):
    del step
    paste_doc = json.loads((path.parent / "paste.json").read_text(encoding="utf-8"))
    return {
        "outside_unchanged": paste_doc["outside_changed"] == 0 and paste_doc["outside_max"] == 0,
        "alpha_preserved": paste_doc["alpha_max"] == 0,
    }
