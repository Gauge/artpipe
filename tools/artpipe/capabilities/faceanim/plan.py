"""Keep timing and target validation independent of the glTF runtime."""
import math
import re


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def label(name):
    return isinstance(name, str) and bool(name.strip())


def unit_weight(value):
    return number(value) and 0 <= value <= 1


def mouth_names(step):
    return sorted({name for shapes in step["mapping"].values() for name in shapes})


def wanted(step):
    """The shapes the block can make: names of jaw shapes, and {name of a blink shape: "both", "left" or "right"}."""
    jaws = [n for n in mouth_names(step) if n == step.get("jaw") or re.search("jaw|open", n, re.I)]
    blinks = {}
    for name in step["expressions"]:
        if name == step.get("blink") or re.search("blink|eyes?.?clos", name, re.I):
            side = re.search(r"(left|right)|[._](l|r)$", name, re.I)
            blinks[name] = "both" if not side else "left" if side[0].lstrip("._")[0].lower() == "l" else "right"
    return jaws, blinks


def spot(point):
    return isinstance(point, list) and len(point) == 2 and all(unit_weight(v) for v in point)


def validate(step):
    engine = step.get("engine", "default")
    if engine not in ("default", "rhubarb", "wav2arkit"):
        raise ValueError(f"Unknown faceanim engine {engine!r}")
    if "input" in step and engine != "wav2arkit" and "cues" not in step:
        raise ValueError("cues is required unless engine is 'wav2arkit'")
    marks = step.get("marks")
    if marks is not None:
        if (not isinstance(marks, dict) or not marks or set(marks) - {"mouth", "width", "chin", "eyes"}
                or not all(spot(marks[k]) for k in ("mouth", "chin") if k in marks)
                or not isinstance(marks.get("eyes", []), list) or len(marks.get("eyes", [])) > 2 or not all(map(spot, marks.get("eyes", [])))
                or "width" in marks and not (unit_weight(marks["width"]) and marks["width"] > 0)):
            raise ValueError("marks needs mouth [x,y], width, chin [x,y] and up to two eyes [[x,y],...], as shares of front.png from its top left")
    if "expression_name" in step and (
            not step["expressions"] or step["expression_name"] == step.get("name", "Face")):
        raise ValueError("Use a distinct expression_name and at least one expression")
    mouth = set()
    if engine != "wav2arkit":
        for key, shapes in step["mapping"].items():
            if (not label(key) or not isinstance(shapes, dict)
                    or not all(label(name) and unit_weight(w) for name, w in shapes.items())):
                raise ValueError("mapping needs labels and named weights in [0,1]")
            mouth.update(shapes)
        if not mouth:
            raise ValueError("Map at least one mouth shape")
    for name, points in step["expressions"].items():
        if name in mouth or not label(name) or not isinstance(points, list) or not points:
            raise ValueError("Use independent named expression curves")
        previous = -1
        for point in points:
            if (not isinstance(point, list) or len(point) != 2 or not number(point[0])
                    or point[0] < 0 or point[0] <= previous or not unit_weight(point[1])):
                raise ValueError("Expressions need increasing [seconds, weight in 0..1] pairs")
            previous = point[0]
    if engine != "wav2arkit" and ("jaw" in step or "min_jaw_rms" in step) and step.get("jaw") not in mouth:
        raise ValueError("Select a mapped jaw target for audio checks")
    if "blink" in step and step["blink"] not in step["expressions"]:
        raise ValueError("Select a keyed blink target")


def outputs(step):
    if step.get("shapes") == "make" and step.get("engine", "default") != "wav2arkit" and any(wanted(step)):
        return {"front.png": {"type": "image", "deliver": False}}
    return {}


def weights(step, locks):
    groups = {name for name, used in (("face-points", step.get("shapes") == "make"),
                                      ("wav2arkit", step.get("engine") == "wav2arkit")) if used}
    return [row for row in locks if row["group"] in groups]


def needs(step):
    return {"packages": ["onnxruntime"]} if step.get("engine") == "wav2arkit" else {}
