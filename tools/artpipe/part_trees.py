"""Ready part trees by body type, for callers that do not want to name every part.

`tree("person", "joints")` lists the parts to look for; `parts=[...]` trims the list. Names are the shared contract of every
finder, answer key and rig that works with parts:

- A sided part ends in `_l` or `_r`: the SUBJECT'S OWN left and right, as in `keypoints` and `layerset.RIG_PARTS`. A figure
  that faces the viewer has its `_l` at image right. Where the side is not known the parts are numbered from image left
  (`toe_1`, `toe_2`), never guessed.
- `parent` is what the part moves with. Sided parents take the same side. `body` is the remainder: trunk, hips, clothing.
- `level` is the depth that asks for the part. At `joints` a limb is replaced by its pieces (`whole` names what the
  pieces make up); at `fine` hands, feet and the face are taken apart as well. A part that cannot be cut safely stays in
  its `whole` or its parent.
- `count` is the most there can be per parent (per side for a sided part). More finds than that are a sign of an error.
- `phrases` are what a text-driven finder is asked. `joint` names the keypoint the part turns about, when a pose model has it.
"""

from __future__ import annotations

DEPTHS = ("limbs", "joints", "fine")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _p(name, parent, level, phrases=None, *, sided=False, count=1, whole=None, joint=None, folded=False, strands=None):
    return {"name": name, "parent": parent, "level": level, "phrases": phrases or [name.replace("_", " ")], "sided": sided,
            "count": count, "whole": whole, "joint": joint, "folded": folded, **({"strands": strands} if strands else {})}


_HEAD = [_p("head", "body", "limbs", joint="neck")]
# Folded: found so that the head is whole, but no row of its own until `fine`.
_EARS = [_p("ear", "head", "fine", sided=True, folded=True)]
_FACE = [
    _p("eye", "head", "fine", sided=True),
    _p("eye_white", "eye", "fine", ["white of the eye"], sided=True, whole="eye"),
    _p("iris", "eye", "fine", ["iris", "pupil"], sided=True, whole="eye"),
    _p("nose", "head", "fine"),
    _p("mouth", "head", "fine"),
]
_BROWS = [_p("brow", "head", "fine", ["eyebrow"], sided=True)]
_HAIR = [_p("hair", "head", "limbs", strands=True)]
_EXTRAS = [_p("horn", "head", "fine", sided=True, folded=True), _p("crown", "head", "fine", folded=True),
           _p("hat", "head", "fine", folded=True)]
_WORN = [_p("glasses", "head", "fine", ["glasses"]), _p("earring", "head", "fine", sided=True)]
_WHISKERS = [_p("whisker", "head", "fine", ["whiskers"], count=2, folded=True, strands="lines")]


def _arms(phrases=None):
    return [
        _p("arm", "body", "limbs", phrases, sided=True, joint="shoulder"),
        _p("upper_arm", "body", "joints", sided=True, whole="arm", joint="shoulder"),
        _p("forearm", "upper_arm", "joints", sided=True, whole="arm", joint="elbow"),
        _p("hand", "forearm", "joints", sided=True, whole="arm", joint="wrist"),
        *[_p(f, "hand", "fine", ["thumb"] if f == "thumb" else ["finger"], sided=True, whole="hand", joint=f"{f}_1") for f in FINGERS],
    ]


def _legs(toes=5):
    return [
        _p("leg", "body", "limbs", sided=True, joint="hip"),
        _p("upper_leg", "body", "joints", ["thigh"], sided=True, whole="leg", joint="hip"),
        _p("lower_leg", "upper_leg", "joints", sided=True, whole="leg", joint="knee"),
        _p("foot", "lower_leg", "joints", ["foot", "shoe"], sided=True, whole="leg", joint="ankle"),
        _p("toe", "foot", "fine", sided=True, count=toes, whole="foot"),
    ]


def _animal_leg(end, stem, joints):
    return [
        _p(f"{stem}leg", "body", "limbs", [f"{end} leg"], sided=True, joint=joints[0]),
        _p(f"upper_{stem}leg", "body", "joints", [f"upper {end} leg"], sided=True, whole=f"{stem}leg", joint=joints[0]),
        _p(f"lower_{stem}leg", f"upper_{stem}leg", "joints", [f"lower {end} leg"], sided=True, whole=f"{stem}leg", joint=joints[1]),
        _p(f"{stem}paw", f"lower_{stem}leg", "joints", ["paw", "hoof"], sided=True, whole=f"{stem}leg"),
        _p(f"{stem}toe", f"{stem}paw", "fine", ["toe"], sided=True, count=5, whole=f"{stem}paw"),
        _p(f"{stem}claw", f"{stem}paw", "fine", ["claw"], sided=True, count=5, whole=f"{stem}paw"),
    ]


_WING = [_p("wing", "body", "limbs", sided=True)]
_TAIL = [_p("tail", "body", "limbs", joint="tail_root")]

TREES = {
    "person": [*_HEAD, *_HAIR, _p("neck", "body", "joints"), *_arms(), *_legs(), *_EARS, *_FACE, *_BROWS, *_EXTRAS, *_WORN],
    "quadruped": [*_HEAD, *_animal_leg("front", "fore", ("shoulder", "elbow")), *_animal_leg("hind", "hind", ("hip", "knee")),
                  *_TAIL, *_EARS, *_FACE, *_EXTRAS, *_WHISKERS],
    "bird": [*_HEAD, *_WING, *_legs(toes=4), *_TAIL, _p("beak", "head", "fine"), *_FACE[:3]],
    "robot": [*_HEAD, _p("antenna", "head", "fine", count=4, folded=True), *_arms(["arm with shoulder armor"]), *_legs(toes=3), *_WING, *_TAIL,
              _p("eye", "head", "fine", sided=True), *_EARS, *_EXTRAS[:1]],
    "generic": [*_HEAD, *_HAIR, _p("arm", "body", "limbs", sided=True), _p("leg", "body", "limbs", count=8), *_TAIL, *_WING],
}


def tree(body, depth="limbs", parts=None):
    """Rows of the part tree `body` down to `depth`, parents before children. `parts`: only these names, and what they
    hang from."""
    if body not in TREES:
        raise ValueError(f"body must be one of {', '.join(TREES)}")
    if depth not in DEPTHS:
        raise ValueError(f"depth must be one of {', '.join(DEPTHS)}")
    rows = [dict(r) for r in TREES[body] if DEPTHS.index(r["level"]) <= DEPTHS.index(depth)]
    if parts:
        names = {r["name"]: r for r in rows}
        unknown = sorted(set(parts) - set(names))
        if unknown:
            raise ValueError(f"{unknown} not in the {body} tree at depth {depth}; it has {', '.join(names)}")
        keep, todo = set(), list(parts)
        while todo:
            n = todo.pop()
            if n in names and n not in keep:
                keep.add(n)
                todo += [names[n]["parent"], names[n]["whole"]]
        rows = [r for r in rows if r["name"] in keep]
    return rows
