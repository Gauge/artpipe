"""What a job must say before any picture is read, and the file that bodysuit.py reads."""
from pathlib import PurePosixPath
import re

ANGLES = ("000", "090", "180", "270")


def validate(step):
    path = PurePosixPath(step["work"])
    if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("output",):
        raise ValueError("work must be a folder under output/")


def figure(character, sheet, work):
    """character.json in the words of bodysuit.py: who stands there, and of the layers only what tells how deep the body is.

    loose: things that stand out of the clothes and say nothing of the body; tight: cloth that lies on the skin."""
    age = character.get("age")
    if isinstance(age, bool) or not isinstance(age, int) or age < 18:
        raise ValueError("character.json: age must be a whole number from 18 up")
    if not str(character.get("words") or "").strip():
        raise ValueError("character.json: words must say who the figure is, such as \"a slim grown woman of 38\"")
    if character.get("trunk", "own") not in ("own", "block"):
        raise ValueError("character.json: trunk is own, or block for a short or big-headed figure")
    layers = character.get("layers") or []
    said = lambda what: [str(x["name"]) for x in layers if x.get("name") and what(x)]
    return {"figure": re.sub(r"[^A-Za-z0-9_-]", "_", str(character.get("id") or "figure")), "who": character["words"].strip().rstrip("."),
            "age": age, "seed": int(character.get("seed", 100)), "work": str(work),
            "views": {a: str(sheet / f"view_{a}.png") for a in ANGLES}, "layers": [],
            "loose": said(lambda x: x.get("form") == "band" or x.get("with") or x.get("views") == "flat" or x.get("kind") == "hard" and x.get("form") not in ("limb", "object")),
            "tight": said(lambda x: x.get("form") == "close")}
