"""Box prompts are in source pixels. Model pins stay local to this plugin."""

from model_records import lock_rows

import model_profiles
import soft_matte
from registry import IDENT

NESTED = {"parts": {"*": {"box": "int[4]", "joint?": "int[4]", "margin?": "int", "prompt?": "str"}}}
NESTED.update(correction_frames=["int"], correction_parts=["str"])
CONDITIONS = {"box,joint": "left,top,right,bottom pixels", "fill": "joint, margin and prompt together",
              "resources": "Joint fills use ComfyUI. Boxes alone run on CPU."}


def validate(step):
    soft_matte.validate(step)
    if not step["parts"]:
        raise ValueError("Specify at least one part")
    for name, part in step["parts"].items():
        if not IDENT.fullmatch(name) or not isinstance(part, dict) or set(part) - {"box", "joint", "margin", "prompt"}:
            raise ValueError("Expected a lowercase part ID and box, optionally joint, margin and prompt")
        for field in ("box", "joint"):
            if field == "joint" and field not in part:
                continue
            b = part.get(field)
            if (not isinstance(b, list) or len(b) != 4 or any(type(x) != int for x in b)
                    or not (0 <= b[0] < b[2] and 0 <= b[1] < b[3])):
                raise ValueError(f"{name}.{field} needs [left, top, right, bottom] pixels")
        if set(part) - {"box"}:
            if (type(part.get("margin")) != int or part["margin"] < 1 or "joint" not in part
                    or not isinstance(part.get("prompt"), str) or not part["prompt"].strip()):
                raise ValueError("For fill supply joint, positive margin in pixels and prompt together")


def needs(step):
    extra = {}
    if soft_matte.enabled(step):
        from registry import PLUGINS
        extra["packages"] = PLUGINS["maskparts"]["needs"]["packages"] + ["cv2"]
    if any("joint" in part for part in step["parts"].values()):
        return {"group": "comfy/" + step["engine"], "nodes": ["ImageToMask", "VAEEncodeForInpaint"], **extra}
    return {"group": "cpu", **extra}


def weights(step, locks):
    group = "sam2.1-hiera-tiny" if step.get("segmenter") == "tiny" else "sam2.1-hiera-small"
    rows = [row for row in locks if row["group"] == group]
    if not rows:
        lock = "tiny.lock.json" if step.get("segmenter") == "tiny" else "sam.lock.json"
        rows = lock_rows(f"tools/artpipe/capabilities/maskparts/{lock}")
        for row in rows:
            row["install_id"] = "plugin." + row["path"].replace("/", ".")
    if needs(step)["group"] != "cpu":
        name = step["engine"]
        rows.extend(model_profiles.weight_rows({name: model_profiles.load(name)}, locks))
    return rows


def outputs(step):
    return soft_matte.outputs(step) | {
        f"{folder}/{name}-0000.png": {"type": "image", "deliver": False}
        for name in step["parts"] for folder in ("layers", "masks")}


def install_options():
    return [{"segmenter": "tiny"}]
