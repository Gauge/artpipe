"""Runtime for `layerorder` (layer_steps.run_order)."""
import json

import layer_steps


def run(step, dest, resolve, render):
    if step.get("front_group"):
        return layer_steps.run_front_group(step, dest, resolve)
    return layer_steps.run_order(step, dest, resolve)


def warnings(step, dest):
    report = json.loads((dest / "order.json").read_text(encoding="utf-8"))
    questions = [r for r in report.get("review", report.get("unasked", ())) if "answer" not in r]
    if questions:
        return [f"Review {len(questions)} places with possibly missing paint in front-group.png and order.json."]
    return [*report.get("warnings", ()), *layer_steps.renamed_warnings(report)]
