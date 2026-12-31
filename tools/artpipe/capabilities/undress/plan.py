"""What a job must say before any picture is read, and the file that peel.py reads."""
from pathlib import PurePosixPath
import re

from capabilities.wardrobe import old_lists

ANGLES = ("000", "090", "180", "270")
GIVEN = {"000": "front", "090": "left", "180": "back", "270": "right"}      # pictures of the user in _given: they say who the figure is
FIELDS = ("say", "short", "parts", "under", "bare", "beside", "flat", "rises", "falls", "shows", "stand", "less", "half", "area", "only_area", "from_front", "hand", *(f"{k}_{a}" for k in ("under", "beside") for a in ANGLES))


SHADES = (138, 78)      # of 255: the grey of the dummy, and the darker one for a figure that wears cloth in the first
APART = 40              # cloth nearer than this to the dummy cannot be told from it


def accept_file(role, path):
    return role == "body" and path.suffix.lower() == ".npz"


def validate(step):
    path = PurePosixPath(step["work"])
    if (path.is_absolute() or ".." in path.parts or path.parts[:1] != ("output",)):
        raise ValueError("work must be a folder under output/")


def tones(layers):
    """{id: how light} of the grey things. #808080 stands for an unknown colour."""
    out = {}
    for x in layers:
        said = str(x.get("colour", ""))
        if x.get("kind") != "hair" and said != "#808080" and re.fullmatch(r"#[0-9a-fA-F]{6}", said):
            rgb = [int(said[i:i + 2], 16) for i in (1, 3, 5)]
            if max(rgb) - min(rgb) <= 24:
                out[x["id"]] = sum(rgb) / 3
    return out


def near(grey, best):
    return [n for n, v in grey.items() if abs(v - best) < APART]


def shade(layers):
    """(the grey of the dummy that lies farthest from the grey cloth of the figure, the things that are too near all the same)"""
    grey = tones(layers)
    room = lambda s: min([abs(v - s) for v in grey.values()] or [255])
    best = SHADES[0] if room(SHADES[0]) >= APART else max(SHADES, key=room)
    return best, near(grey, best)


def figure(character, sheet, body, work):
    """character.json in the words of peel.py. Its `under` says what is seen, ours names layers, so it lies in take_off."""
    age = character.get("age")
    if isinstance(age, bool) or not isinstance(age, int) or age < 18:
        raise ValueError("character.json: age must be a whole number from 18 up")
    layers, lacking = [], []
    for row in character.get("layers") or []:
        if row.get("with"):      # it comes off together with that layer
            continue
        own = dict(row.get("take_off") or {})
        lacking += [f"{row['id']} lacks take_off {k}" for k in ("say", "parts", "under") if not own.get(k)]
        lacking += [f"{row['id']} has an unknown take_off {k}" for k in own if k not in FIELDS]
        hand = own.pop("hand", None)      # true: it is closed round a hand
        hand = old_lists.hand(row) if hand is None else hand
        layers.append({"id": row["id"], **own, **{k: row[k] for k in ("kind", "colour", "natural") if k in row}, **({"glove": True} if hand and own.get("bare") and not own.get("shows") else {})})      # a grey hand has to come out
    if not layers:
        lacking = ["layers is empty: list what the figure wears, outermost first"]
    if lacking:
        raise ValueError("character.json: " + "; ".join(lacking))
    return {"dummy": shade(character["layers"])[0], "figure": re.sub(r"[^A-Za-z0-9_-]", "_", str(character["id"])), "who": character["words"].strip().rstrip("."), "medium": f"The first picture, a {character['style']},",
            "seed": character["seed"], "work": str(work), "views": {a: str(sheet / f"view_{a}.png") for a in ANGLES},
            "body": {a: str(body / f"body_{a}.png") for a in ANGLES}, **({"supplied": own} if (own := [a for a, n in GIVEN.items() if (sheet.parent / f"_given/{n}.png").is_file()]) else {}), **({k: character[k] for k in ("keep", "grown") if character.get(k) or k == "keep" and k in character}), "layers": layers}
