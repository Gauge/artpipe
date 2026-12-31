"""Runtime for `relight` (relight.run_relight)."""
import json
from pathlib import Path

import relight


def run(step, dest, resolve, render):
    out = relight.run_relight(step, dest, resolve)
    if step.get("engine", "computed") != "redraw":
        return out
    import relight_redraw

    dest = Path(dest)
    (dest / "redraw").mkdir(parents=True, exist_ok=True)
    _source(resolve(step["input"])).save(dest / "redraw" / "source.png")
    facts = relight_redraw.run(step, dest, render)
    path = dest / "relight.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**doc, "redraw": facts}, indent=1) + "\n", encoding="utf-8")
    return dest / "relit.png"


def _source(path):
    """The picture as it was lit before, whatever the input is."""
    from PIL import Image
    import layerset

    kind, path = relight.input_kind(path)
    if kind == "layerset":
        return Image.fromarray(layerset.load(path).composite())
    if kind == "flatlit":
        split, lit = relight.from_flatlit(path)
        return Image.fromarray(relight.flatten([(lit[l.name], l.alpha) for l in split.layers]))
    with Image.open(path) as im:
        return im.convert("RGBA")


def warnings(step, dest):
    """An almost black picture, and lights that hardly show."""
    doc = json.loads((dest / "relight.json").read_text(encoding="utf-8"))
    notes = _dark(doc["input"].get("brightened", 1))
    if "redraw" not in doc:
        return notes + _unseen(doc)
    import relight_redraw

    canvas = doc["canvas"]
    return notes + relight_redraw.warnings(doc["redraw"], doc["lights"], (canvas["width"], canvas["height"]))


def _unseen(doc):
    """Lights that hardly show, such as one from behind on a whole picture."""
    notes = []
    for i, (light, share) in enumerate(zip(doc["lights"], doc["facts"].get("light_reach", []))):
        if share >= 0.03 or not light.get("intensity", 1):
            continue
        why = ("It stands behind the picture, and what is seen faces the viewer. Cut the figure out (cutout) for a lit rim, "
               "or give direction a z above 0." if light.get("direction", [0, 0, 1])[2] < 0 else
               "Nothing that is seen faces it, or something stands in its way.")
        notes.append(f"lights[{i}] reaches {share:.0%} of the picture, so the result shows little more than the ambient light. {why}")
    return notes


def _dark(gain):
    if gain == 0:
        return ["There is too little light in the picture to work with: it is black. Start from a brighter picture."]
    if gain > 1:
        return [f"The picture is almost black. Its colours were brightened {gain:g} times before the new light. "
                "The parts that were black stay black."]
    return []
