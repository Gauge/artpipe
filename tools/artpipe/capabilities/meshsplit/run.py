import json

import glbcheck
import spatial


def run(step, dest, resolve, render):
    source = resolve(step["input"])
    report, _ = glbcheck._inspect(source, allow_open=True, check_quality=False)
    action = report["action_readiness"]
    if action["animation_count"] or action["skin_count"] or action["morph_target_primitives"]:
        raise ValueError("meshsplit needs a model without rig, clips or morphs. Split it before rig")
    spatial.write_json(dest / "request.json", dict(step, input=str(source)))
    (dest / "pieces").mkdir()
    spatial.run_blender(dest, "capabilities/meshsplit/scene.py")
    rows = json.loads((dest / "parts.json").read_text())["parts"]
    for row in rows:
        piece, errors = glbcheck._inspect(dest / row["file"], allow_open=True, check_quality=False)
        if errors:
            raise ValueError("; ".join(errors))
        row.update(triangles=piece["geometry"]["triangles"], size_m=piece["bounds"]["size"],
                   open_edges=piece["geometry"]["topology"]["open_edges"])
    result = {"by": step["by"], "parts": rows}
    if len(rows) == 1:
        result["note"] = f"The model is one piece by {step['by']}. Try by plane" + (
            " or material" if step["by"] == "loose" else "")
    spatial.write_json(dest / "parts.json", result)
    return dest / "parts.glb"
