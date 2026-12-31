"""Runtime for `line_split` (line_split.run_step)."""
import json

import line_split


def run(step, dest, resolve, render):
    return line_split.run_step(step, dest, resolve)


def warnings(step, dest):
    facts = json.loads((dest / "lines.json").read_text(encoding="utf-8"))
    if not facts["line_pixels"]:
        reason = ", ".join(facts["reasons"]) or "no visible stroke pixels"
        return [f"lines.png is empty. No lines were separated from color.png ({reason})."]
    if not facts["has_line_art"]:
        return ["The forced split may include shading or texture. Check lines.png against the source."]
    return []
