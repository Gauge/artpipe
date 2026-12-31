"""Step 6 of a character: the vision model compares the dressed 3D figure with its drawings and says where to look."""
import json
from pathlib import Path

import six_eye
import spatial

from .plan import validate


def run(step, dest, resolve, render):
    validate(step)
    root, objects = Path(resolve(step["character"])).parent, Path(resolve(step["objects"]))
    found = six_eye.look(root, objects, step.get("poses", True), step.get("minutes", six_eye.MINUTES))
    spatial.write_json(dest / "step.json", {"look_here": found})
    said = six_eye.lines(found)
    (dest / "look.txt").write_text("\n".join(said or [f"Nothing named. Asked {found['asked']} of {found['of']}, answered {found['answered']}. {found.get('why', '')}".strip()]) + "\n", encoding="utf-8")
    print(json.dumps({"named": len(said), "asked": found["asked"], "of": found["of"], "answered": found["answered"]}))
    return dest / "look.txt"
