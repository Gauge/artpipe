"""A person that a round has lifted, in parts that turn: head, trunk and the limbs at the joints the picture shows.

`propose` sets the person alone and large on an even ground (`Figure`) and asks the part finder (`part_split`) which pixel is which part and
where the joints are. `settle` decides what comes apart, the caller's answers first. `make_part` is the one place where a part is made: the part
itself, what lies beneath it and how both run on under each other at the joint. `apart` puts the parts into the layer set and its tree. The
person's own layer stays and becomes the trunk, so that names, orders and shadows go on holding. At rest the set looks as before."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

LONG = 1216             # longer side of the picture in which a person stands alone: what the drawing models work at
GROUNDS = ((133, 153, 170), (170, 150, 130), (120, 165, 125), (190, 190, 190), (70, 75, 85))
TURN = 15               # degrees each way: how far the run-on beneath a joint reaches, and what the sheet shows
STAY, WHOLE = "stay", "whole"
FREE, OVER = "free, no drawing", "lies over the body, what is beneath is drawn"
MIDDLE = ("neck", "torso", "body")          # between trunk and head: no part of its own
ON_HEAD = ("hat", "crown", "glasses", "earring", "hair")        # the finder's words, outermost first: each lies on the head, turns with it and hides a piece of it
FIND = ("head", "hair", "hat", "crown", "glasses", "earring", "neck", "arm", "upper_arm", "forearm", "hand", "leg", "upper_leg", "lower_leg", "foot")
ASKED = 2               # goes up when the finder answers differently, so that an older answer is not taken again
SURE = .3               # score from which a point of the pose finder counts
BENDS = {"arm": ("upper_arm", "forearm", "shoulder", "elbow", "wrist"), "leg": ("upper_leg", "lower_leg", "hip", "knee", "ankle")}


class Figure:
    """A person alone: `rgba` as the scene has it (scene canvas), `alone` large on an even ground, and the way back."""

    def __init__(self, rgba, seen=None):
        """`seen`: the person with all that is worn and held, for the finder; `rgba` alone is what is parted."""
        import cv2
        import numpy as np
        import layer_own

        self.rgba, seen = rgba, rgba if seen is None else seen
        self.made_of = None
        x0, y0, x1, y1 = (int(v) for v in layer_own.mask_box(seen[..., 3] > 0))
        pad = max(8, round(.06 * max(x1 - x0, y1 - y0)))
        self.box = [x0 - pad, y0 - pad, x1 + pad, y1 + pad]             # may reach past the canvas: there is even ground too
        wide, high = self.box[2] - self.box[0], self.box[3] - self.box[1]
        self.scale = max(1., LONG / max(wide, high))
        crop = np.zeros((high, wide, 4), np.uint8)
        a, b = max(0, self.box[0]), max(0, self.box[1])
        part = seen[b:self.box[3], a:self.box[2]]
        crop[b - self.box[1]:b - self.box[1] + part.shape[0], a - self.box[0]:a - self.box[0] + part.shape[1]] = part
        self.size = (round(wide * self.scale), round(high * self.scale))
        paint = crop[crop[..., 3] > 200][:, :3].astype(int)
        self.ground = max(GROUNDS, key=lambda g: float(np.percentile(np.abs(paint - g).sum(axis=1), 5)) if len(paint) else 0)
        alpha = crop[..., 3:].astype(np.float32) / 255
        flat = crop[..., :3] * alpha + np.float32(self.ground) * (1 - alpha)
        how = cv2.INTER_CUBIC if self.scale > 1 else cv2.INTER_AREA
        self.alone = np.clip(np.rint(cv2.resize(flat, self.size, interpolation=how)), 0, 255).astype(np.uint8)
        self.mask = np.clip(cv2.resize(alpha[..., 0], self.size, interpolation=cv2.INTER_LINEAR), 0, 1)

    def home(self, large):
        """A mask or picture on the large canvas, back on the scene's."""
        import cv2
        import numpy as np

        h, w = self.rgba.shape[:2]
        x0, y0, x1, y1 = self.box
        small = cv2.resize(large, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        out = np.zeros((h, w, *small.shape[2:]), small.dtype)
        a, b, c, d = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        out[b:d, a:c] = small[b - y0:d - y0, a - x0:c - x0]
        return out

    def point(self, x, y):
        return [round(x / self.scale + self.box[0], 1), round(y / self.scale + self.box[1], 1)]


def asked(figure):
    """The name of what is asked of the finder: a person seen before is not looked at again."""
    return hashlib.blake2b(figure.alone.tobytes() + figure.mask.tobytes() + repr((FIND, ASKED)).encode(), digest_size=8).hexdigest()


def _look_for(folder, older):
    """`named(figure, said)` -> {part: soft mask on the large canvas}: the parts of a body that is no person, looked for by the caller's words and points on
    the body alone. Kept like all that the finder says."""
    def named(figure, said):
        import numpy as np
        from PIL import Image
        import part_split

        spot = lambda q: [(q[0] - figure.box[0]) * figure.scale, (q[1] - figure.box[1]) * figure.scale]  # noqa: E731
        ask = {n: {"say": p.get("say"), "points": [spot(q) for q in p.get("points") or ()]} for n, p in said.items() if p.get("say") or p.get("points")}
        sign = hashlib.blake2b(figure.alone.tobytes() + figure.mask.tobytes() + json.dumps(ask, sort_keys=True).encode(), digest_size=8).hexdigest()
        home, was = Path(folder) / f"named_{sign}", Path(older) / f"named_{sign}" if older else None
        if was and (was / "found.json").is_file() and not home.exists():
            shutil.copytree(was, home)
        if ask and not (home / "found.json").is_file():
            home.mkdir(parents=True, exist_ok=True)
            Image.fromarray(figure.alone).save(home / "alone.png")
            body = {"name": "figure", "role": "figure", "figure": None, "mask": figure.mask.astype(np.float32), "score": 1.0}
            rows, _ = part_split.split_many([{"image": home / "alone.png", "elements": [body], "element": "figure", "raw": True,
                                              "parts": {n: a["say"] or n for n, a in ask.items()},
                                              "hints": {n: {"points": a["points"], "point_only": not a["say"]} for n, a in ask.items() if a["points"]}}], out_root=home / "look")[0]
            for row in rows:
                Image.fromarray(np.rint(row["mask"] * 255).astype(np.uint8)).save(home / f"{row['name']}.png")
            (home / "found.json").write_text(json.dumps([row["name"] for row in rows]), encoding="utf-8")
        names = json.loads((home / "found.json").read_text(encoding="utf-8")) if ask else []
        return {n: np.asarray(Image.open(home / f"{part_split._slug(n)}.png"), np.float32) / 255 for n in ask if part_split._slug(n) in names}
    return named


def finder(folder, older=None):
    """`find(figure)` -> (rows, tree) of `partsplit`, kept in `folder` and taken from `older`, the same folder of an earlier run. `find.named` does
    the same for the parts that a caller names on a body that is no person."""
    def find(figure):
        import numpy as np
        from PIL import Image
        import layer_discover
        import part_split

        name = asked(figure)
        home, was = Path(folder) / name, Path(older) / name if older else None
        if was and (was / "tree.json").is_file() and not home.exists():
            shutil.copytree(was, home)
        if not (home / "tree.json").is_file():
            home.mkdir(parents=True, exist_ok=True)
            Image.fromarray(figure.alone).save(home / "alone.png")
            Image.fromarray(np.rint(figure.mask * 255).astype(np.uint8)).save(home / "mask.png")
            part_split.run_step({"input": str(home / "alone.png"), "mask": str(home / "mask.png"), "element": "figure", "body": "person", "detail": "fine", "parts": list(FIND)}, home, lambda p: p)
        rows, _ = layer_discover.load_elements(home / "elements.json", size=figure.size)
        return rows, json.loads((home / "tree.json").read_text(encoding="utf-8"))
    find.named = _look_for(folder, older)
    return find


NAMED = {"say", "box", "points"}                    # how a caller finds a part of a body; one of them makes it a description
BODY = "body"                                       # what a part hangs on when `part_of` names no other part
SHAPE = ('{"cat": {"made_of": "short blue-grey fur", "head": {"say": "head with ears and whiskers", "joint": {"at": [x, y], "kind": "turn", "range": [-15, 15]}}, '
         '"tail": {"say": "tail", "joint": {"at": [x, y], "kind": "swing", "range": [-15, 15]}, "behind": "what lies beneath, in words"}}}')


def described(said):
    """Whether `said` of a thing names parts of its own, which the caller tells how to find. A person's parts are known without that."""
    return isinstance(said, dict) and any(isinstance(p, dict) and NAMED & set(p) for p in said.values())


def check_body(name, said):
    """{part: {"at", "front", "motion", "on"}} of a body in the caller's words, or one sentence on what cannot be meant."""
    import layer_things
    from layer_discover import _layer_name

    number = lambda v: type(v) in (int, float) and math.isfinite(v)  # noqa: E731
    wrong = lambda text: ValueError(f"parts: {text}. A body that is no person reads like {SHAPE}")  # noqa: E731
    text = lambda v: v is None or isinstance(v, str) and bool(v.strip())  # noqa: E731
    parts, out = {n: p for n, p in said.items() if n != "made_of"}, {}
    if not text(said.get("made_of")):
        raise wrong(f"made_of of {name} says in words what is seen on it")
    for n, p in parts.items():
        if not isinstance(p, dict) or not NAMED & set(p) or set(p) - NAMED - FIELDS - {"part_of", "made_of"}:
            raise wrong(f"{n} of {name} needs say, box or points to be found by, and takes joint, part_of, behind, made_of and the answers to its sheet")
        if _layer_name(n, "") != n or n == BODY or not all(text(p.get(k)) for k in ("say", "behind", "made_of", "part_of", "with", "sheet")):
            raise wrong(f"{n} of {name}: a name holds letters, digits and _, and say, behind, made_of and part_of are words")
        if p.get("box") is not None and not (isinstance(p["box"], list) and len(p["box"]) == 4 and all(map(number, p["box"])) and p["box"][0] < p["box"][2] and p["box"][1] < p["box"][3]):
            raise wrong(f"box of {n} is [left, top, right, bottom] in the picture")
        if p.get("points") is not None and not (isinstance(p["points"], list) and p["points"] and all(isinstance(q, list) and len(q) == 2 and all(map(number, q)) for q in p["points"])):
            raise wrong(f"points of {n} is a list of places [x, y] on it")
        if p.get("take") is not None and not p.get("sheet"):
            raise wrong(f"a drawing for {n} needs the sign printed on its sheet")
        joint = p.get("joint")
        joint = {"at": joint} if isinstance(joint, list) else {} if joint is None else joint
        if not isinstance(joint, dict) or joint.get("kind", "turn") not in ("turn", "swing", "slide", "hinge"):
            raise wrong(f"joint of {n} has a kind of turn, swing, slide or hinge")
        on = p.get("part_of")
        on = None if on in (None, name, BODY) else on
        if on is not None and on not in parts:
            raise wrong(f"{n} cannot hang on {on!r}: part_of is {name} or one of {', '.join(m for m in parts if m != n) or 'no other part'}")
        of = layer_things.check([{"name": n, "part_of": on or f"{n}_{BODY}", "joint": {"kind": "turn", "range": [-TURN, TURN], "at": [0, 0], **joint}}], check_drivers=False)[n]
        out[n] = {"at": of["at"] if joint.get("at") or joint.get("plane") else None, "front": joint.get("front"), "motion": of["motion"], "on": on}
    for n in parts:
        up, seen = out[n]["on"], {n}
        while up is not None:
            if up in seen:
                raise wrong(f"{n} hangs on itself")
            seen.add(up)
            up = out[up]["on"]
    return out


def held_on(saved, new):
    """What is said of a thing now over what was `saved`: the description of a body's parts holds, an answer to a sheet joins it."""
    if not described(saved) or not isinstance(new, dict) or isinstance(new.get("motion"), dict):
        return new
    out = {**saved}
    for n, p in new.items():
        was = saved.get(n)
        if not isinstance(was, dict):
            out[n] = p
        elif p == "ask":
            out[n] = {k: v for k, v in was.items() if k in NAMED | {"joint", "part_of", "behind", "made_of"}}
        elif p == STAY:
            out[n] = {**was, "with": was.get("part_of") or "trunk"}
        elif isinstance(p, dict):
            keep = {k: v for k, v in was.items() if k != "with" and not (k in ("take", "sheet") and {"seed", "behind", "say", "box", "points"} & set(p))}
            joint = {**was["joint"], "at": p["joint"]} if isinstance(p.get("joint"), list) and isinstance(was.get("joint"), dict) else None
            out[n] = {**keep, **p, **({"joint": joint} if joint else {})}
    return out


def named_parts(figure, name, said, find):
    """What `propose` returns, for a body that is no person: the parts are those the caller names, found on the body alone."""
    import numpy as np
    from scipy import ndimage

    told, parts = check_body(name, said), {n: p for n, p in said.items() if n != "made_of"}
    masks, findings = find(figure, parts), []
    body = figure.rgba[..., 3] > 127
    yy, xx = np.mgrid[:body.shape[0], :body.shape[1]]
    seen = {}
    for n, p in parts.items():
        mask = figure.home(masks[n]) > .5 if n in masks else np.zeros(body.shape, bool)
        if p.get("box"):
            x0, y0, x1, y1 = p["box"]
            inside = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
            if not (mask & inside & body).any():
                findings.append(f"{n} was not found by its words, so all of {name} within its box was taken. Name points on it, or other words, if that is too much")
                mask = inside
            mask &= inside
        mask &= body
        ids, k = ndimage.label(mask, np.ones((3, 3)))
        if k > 1:                                           # crumbs beside it are of what lies there
            size = np.bincount(ids.ravel())
            mask &= (size >= .05 * size[1:].max())[ids]
        if mask.any():
            seen[n] = mask
        else:
            findings.append(f"{n} was not found on {name}. Say it in other words, or give box or points")
    number = {n: k for k, n in enumerate(seen, 1)}
    owner = np.zeros(body.shape, np.int32)
    for n in sorted(seen, key=lambda n: -int(seen[n].sum())):          # the smaller lies on the larger
        owner[seen[n]] = number[n]
    owner = _with_rim(figure, owner)
    rows = []
    for n in seen:
        up = told[n]["on"]
        while up is not None and up not in number:
            up = told[up]["on"]
        of, motion, up = told[n], told[n]["motion"], number.get(up, 0)
        at = of["at"]
        if at is None and motion["kind"] != "slide":
            line = np.argwhere(_beside(owner == number[n], owner == up))
            at = [round(float(v), 1) for v in line.mean(axis=0)[::-1]] if len(line) else None
        reach = motion.get("range") or [-TURN, TURN]
        round_ = motion["kind"] in ("turn", "swing") and max(map(abs, reach)) > 90          # it goes right round, like a wheel on what bears it
        given = {} if motion["kind"] == "slide" else {"kind": "axle" if round_ else "hinge", "at": at, "front": of["front"] or "part"} if (round_ or motion["kind"] == "hinge") and at else None
        rows.append({"n": number[n], "name": n, "parent": up, "joint": [float(v) for v in at] if at else None, "motion": motion, "said": True, "told": of["at"] is not None, "range": [max(-90, reach[0]), min(90, reach[1])],
                     **({"given": given} if given is not None else {}), **({"front": of["front"]} if of["front"] else {}),
                     **({"made_of": m} if (m := parts[n].get("made_of") or said.get("made_of")) else {})})
    return {"owner": owner, "parts": [p for p in rows if (owner == p["n"]).any()], "findings": findings}


def _with_rim(figure, owner):
    """`owner` where the soft rim goes with the paint it hangs on, and -1 where nothing is."""
    import numpy as np
    from scipy import ndimage

    body = figure.rgba[..., 3] > 127
    if body.any():
        near = ndimage.distance_transform_edt(~body, return_distances=False, return_indices=True)
        owner = np.where(body, owner, owner[tuple(near)])
    owner[figure.rgba[..., 3] == 0] = -1
    return owner


def propose(figure, find):
    """{"owner": int (H, W) on the scene canvas, 0 the trunk, -1 nothing, "parts": [{"n", "name", "parent" (n), "joint" [x, y] or None}]}: what the
    finder sees. Every pixel of the person has one owner."""
    import cv2
    import numpy as np

    rows, tree = find(figure)
    seen = {t["name"]: t for t in tree["parts"]}
    trunk = next((t["name"] for t in tree["parts"] if t["parent"] is None), None)
    masks = {r["name"]: np.asarray(r["mask"], np.float32) for r in rows if r["name"] in seen and r["name"] != trunk}
    short = {n: n.removeprefix(f"{tree['figure']}_") for n in seen}
    names = [n for n in seen if n in masks and np.any(masks[n] > .5)]
    number = {n: k for k, n in enumerate(names, 1)}
    h, w = figure.rgba.shape[:2]
    owner, best = np.zeros((h, w), np.int32), np.full((h, w), .5, np.float32)
    for n in names:
        soft = figure.home(cv2.resize(masks[n], figure.size, interpolation=cv2.INTER_LINEAR))
        take = soft > best
        owner[take], best[take] = number[n], soft[take]
    owner = _with_rim(figure, owner)

    def carrier(n):
        up = seen[n]["parent"]
        while up is not None and up not in number and up != trunk:
            up = seen[up]["parent"]
        return number.get(up, 0)
    parts = [{"n": number[n], "name": short[n], "parent": carrier(n),
              "joint": figure.point(seen[n]["joint"]["x"], seen[n]["joint"]["y"]) if seen[n].get("joint") else None} for n in names]
    points = {n: figure.point(*v[:2]) for n, v in (tree.get("points") or {}).items() if len(v) < 3 or v[2] >= SURE}
    owner, parts = _bent(owner, parts, points)
    _hung(owner, parts, points, {n: figure.point(*v[:2]) for n, v in (tree.get("points") or {}).items()})
    return {"owner": owner, "parts": [p for p in parts if (owner == p["n"]).any()], "findings": tree.get("report", {}).get("findings") or []}


def given(figure, said):
    """What `propose` returns, for a thing whose parts and joints the caller names: `said` is {name: {"mask": bool (H, W) of the scene, "joint": what
    `part_make.make_part` takes, with `at`, `kind` and more, "motion": as in tree.json, "on": the part that carries it, else the thing itself}}. What slides
    has no joint, only a motion. All that comes after is the same as for a person."""
    import numpy as np

    number = {n: k for k, n in enumerate(said, 1)}
    owner = np.where(figure.rgba[..., 3] > 0, 0, -1).astype(np.int32)
    for n, of in said.items():
        if of.get("on") is not None and of["on"] not in number:
            raise ValueError(f"{n} cannot hang on {of['on']!r}. There are {', '.join(m for m in said if m != n) or 'no other parts'}")
        owner[np.asarray(of["mask"], bool) & (owner >= 0)] = number[n]
    parts = [{"n": number[n], "name": n, "parent": number.get(of.get("on"), 0), "joint": [float(v) for v in of["joint"]["at"]] if of.get("joint") else None, "given": dict(of.get("joint") or {}),
              **({"motion": of["motion"]} if of.get("motion") else {})} for n, of in said.items()]
    return {"owner": owner, "parts": [p for p in parts if (owner == p["n"]).any()], "findings": []}


def _bent(owner, parts, points):
    """A whole arm or leg on which elbow or knee is seen becomes two parts, cut across at that point, also where cloth covers it. The border is where
    a pixel lies as near to the one bone as to the other. A limb that shows less than its own width on one side of the point stays as it is."""
    import numpy as np
    from scipy import ndimage

    owner, parts = owner.copy(), [dict(p) for p in parts]
    yy, xx = np.mgrid[:owner.shape[0], :owner.shape[1]].astype(np.float32)

    def bone(a, b):
        a, b = np.float32(a), np.float32(b)
        t = np.clip(((xx - a[0]) * (b - a)[0] + (yy - a[1]) * (b - a)[1]) / max(float((b - a) @ (b - a)), 1), 0, 1)
        return np.hypot(xx - a[0] - t * (b - a)[0], yy - a[1] - t * (b - a)[1])

    for p in list(parts):
        word, _, side = p["name"].rpartition("_")
        if word not in BENDS or any(q["name"] in (f"{BENDS[word][0]}_{side}", f"{BENDS[word][1]}_{side}") for q in parts):
            continue
        upper, lower, *at = BENDS[word]
        root, bend, end = (points.get(f"{side}_{n}") for n in at)
        mine = owner == p["n"]
        if not (root and bend and end) or not mine.any():
            continue
        inside = ndimage.distance_transform_edt(np.pad(mine, 1))[1:-1, 1:-1]
        x, y = (min(max(round(v), 0), n - 1) for v, n in zip(bend, mine.shape[::-1]))
        far = mine & (bone(bend, end) < bone(root, bend))
        width = 2 * float(inside[y, x])
        along = lambda m, to: float(np.percentile(((xx - bend[0]) * (to[0] - bend[0]) + (yy - bend[1]) * (to[1] - bend[1]))[m], 95)) / max(math.dist(to, bend), 1) if m.any() else 0  # noqa: E731
        if not width or min(along(far, end), along(mine & ~far, root)) < width:
            continue
        n = max(q["n"] for q in parts) + 1
        owner[far] = n
        for q in parts:
            if q["parent"] == p["n"]:
                q["parent"] = n
        p["name"] = f"{upper}_{side}"
        parts.insert(parts.index(p) + 1, {"n": n, "name": f"{lower}_{side}", "parent": p["n"], "joint": [float(v) for v in bend]})
    return owner, parts


def _hung(owner, parts, points, every):
    """Limbs on the trunk learn from the pose where they hang. A limb that touches the body all along can be given its other end as the joint: where that
    lies nearer to elbow or knee than to shoulder or hip, the root point is the joint. An arm that begins at the hem of a sleeve that stays keeps the hem.
    A leg always turns in the hip, however low the cloth or the finder lets it begin.
    `points` are the sure ones, `every` all of them: `bone` is the line of the whole limb, for `measure`."""
    import numpy as np
    from scipy import ndimage

    for p in parts:
        word, _, side = p["name"].removeprefix("upper_").rpartition("_")
        if p["parent"] or word not in BENDS:
            continue
        names = [f"{side}_{n}" for n in BENDS[word][2:]]
        if all(n in every for n in names):
            p["bone"] = [every[n] for n in names]
        root, bend = points.get(names[0]), every.get(names[1])
        if not (root and bend and p["joint"]) or word != "leg" and math.dist(p["joint"], root) <= math.dist(p["joint"], bend):
            continue
        mine = np.isin(owner, list(_under(parts, p["n"])))
        ys, xs = np.nonzero(mine)
        reach = float(np.hypot(xs - root[0], ys - root[1]).min()) if len(xs) else math.inf
        if word == "leg" or reach <= 2 * float(ndimage.distance_transform_edt(np.pad(mine, 1)).max()):
            p["joint"] = [float(v) for v in root]


def _beside(a, b):
    """Pixels of `a` with a neighbour in `b`."""
    import numpy as np

    wide = np.pad(b, 1)
    return a & (wide[:-2, 1:-1] | wide[2:, 1:-1] | wide[1:-1, :-2] | wide[1:-1, 2:])


def _under(parts, n):
    """`n` and all that hangs on it."""
    out = {n}
    while more := {p["n"] for p in parts if p["parent"] in out} - out:
        out |= more
    return out


def measure(owner, parts, n):
    """How part `n` with all that hangs on it meets the rest: {"line": bool, where it meets its carrier, "way": FREE or OVER}. It lies on the body
    where it meets the rest along more than two of its own widths: a cut across a limb is about one. A shoe is thinner than the leg it is cut from,
    so what meets nothing but the limb that carries it is held against that limb too. An arm lies across the trunk, whose width says nothing.
    Two legs side by side touch all along and hide nothing of each other: a limb whose `bone` runs nowhere beneath this part does not count."""
    import numpy as np
    from scipy import ndimage

    mine = np.isin(owner, list(_under(parts, n)))
    row = next(p for p in parts if p["n"] == n)
    rest = (owner >= 0) & ~mine
    for other in parts:
        if other.get("bone") and row.get("bone") and other["n"] != n and other["n"] != row["parent"] and n not in _under(parts, other["n"]):
            along = np.concatenate([np.linspace(a, b, 100) for a, b in zip(other["bone"], other["bone"][1:])]).round().astype(int)
            along = along[((along >= 0) & (along < mine.shape[::-1])).all(axis=1)]
            if not mine[along[:, 1], along[:, 0]].any():
                rest &= ~np.isin(owner, list(_under(parts, other["n"])))
    line, contact = _beside(mine, owner == row["parent"]), int(_beside(mine, rest).sum())
    limbs = {n, row["parent"]} if row["parent"] and line.sum() == contact else {n}
    import part_make
    def _max_width(m):
        if not m.any():
            return 0.0
        y0, x0, y1, x1 = part_make._box(m, 1)
        return 2 * float(ndimage.distance_transform_edt(np.pad(m[y0:y1, x0:x1], 1)).max())
    width = max(_max_width(owner == k) for k in limbs)
    return {"line": line, "width": width, "contact": contact, "way": FREE if contact <= 2 * width else OVER}


FIELDS = {"with", "joint", "front", "take", "sheet", "seed", "behind", "whole"}


def _worn(p):
    return None if p.get("said") else next((k for k, word in enumerate(ON_HEAD) if p["name"].split("_")[0] == word), None)


def _held(p):
    return p["name"].startswith("held") and not p.get("said")


def _loose(p):
    """Whether part `p` only lies there, or slides: it has no pivot, so nothing runs on beneath it at a joint."""
    return _worn(p) is not None or _held(p) or p.get("given") == {}


def _way(owner, parts, p):
    """What part `p` is on the thing that `owner` shows now: FREE, OVER, or in words why it has no joint there."""
    met = measure(owner, parts, p["n"])
    p.update(width=met["width"], contact=met["contact"])
    if _loose(p) or (p.get("given") or {}).get("kind") in ("axle", "hinge"):
        return OVER
    if not met["line"].any() or not p["joint"]:
        return "no joint is seen, stays with what carries it"
    if p.get("front") == "rest":                                # the caller says it comes out from beneath: it hides nothing
        return FREE
    return met["way"]


def _join(parts, owner, p, to):
    """Part `p` stays with `to`, and so does what hangs on it."""
    owner[owner == p["n"]] = to
    for q in parts:
        if q["parent"] == p["n"]:
            q["parent"] = to
    p["made"] = False


def settle(seen, answer=None):
    """`seen` of `propose` with what comes apart: each part has `way` and `made` (bool), and `owner` gives what stays to its carrier. `answer`:
    "whole", or {part: "stay" | {"with": other part} | {"joint": [x, y], "front": "part" | "rest", "take": draft, "sheet": its sign, "seed", "behind": words,
    "whole": {"take", "sheet"} for the held thing behind the hand}}.
    Without an answer everything with a joint comes apart; what lies over the body does so with a drawing (`apart`)."""
    import numpy as np

    parts, owner = [dict(p) for p in seen["parts"]], seen["owner"].copy()
    by = {p["name"]: p for p in parts}
    answer = {p["name"]: STAY for p in parts} if answer == WHOLE else dict(answer or {})
    if unknown := sorted(set(answer) - set(by)):
        raise ValueError(f"parts: {', '.join(unknown)} is not on the sheet. There are {', '.join(by) or 'no parts'}")
    hands = [owner == p["n"] for p in parts if p["name"].split("_")[0] == "hand"]          # before one goes with its arm
    deep = lambda p: 0 if not p["parent"] else 1 + deep(next(q for q in parts if q["n"] == p["parent"]))  # noqa: E731

    def join(p, to):
        _join(parts, owner, p, to)

    for name, said in answer.items():
        if said != STAY and not (isinstance(said, dict) and said and set(said) <= FIELDS and said.get("front") in (None, "part", "rest")):
            raise ValueError(f'parts: {name} takes "stay" or some of {", ".join(sorted(FIELDS))}, where front is "part" or "rest"')
        if isinstance(said, dict) and said.get("take") is not None and not said.get("sheet"):
            raise ValueError(f'parts: a drawing for {name} needs the sign printed on its sheet, such as {{"take": 2, "sheet": "1f3a90c2"}}')
        if isinstance(said, dict):
            by[name].update({k: v for k, v in said.items() if k not in ("with", "joint")})
        if isinstance(said, dict) and said.get("with"):
            other = said["with"]
            if other not in by and other != "trunk" or other == name:
                raise ValueError(f"parts: {name} cannot go with {other!r}. There are trunk, {', '.join(n for n in by if n != name)}")
            to = by[other]["n"] if other in by else 0
            if to in _under(parts, by[name]["n"]):
                raise ValueError(f"parts: {other} hangs on {name}, so {name} cannot go with it")
            by[name]["way"] = f"goes with {other}"
            join(by[name], to)
        elif said != STAY and said.get("joint"):
            by[name].update(joint=[float(v) for v in said["joint"]], told=True)
    for p in sorted(parts, key=deep, reverse=True):
        if p.get("made") is False:
            continue
        if answer.get(p["name"]) == STAY or p["name"].split("_")[0] in MIDDLE and not p.get("said"):
            p["way"] = "stays with what carries it"
            join(p, p["parent"])
            continue
        p.update(way=_way(owner, parts, p), made=True)
    return {**seen, "owner": owner, "parts": parts, "hands": hands}


def _same_cloth(rgba, a, b, line, reach):
    """Whether `a` and `b` (bool) are of one paint at `line`: their colours differ by less than each varies."""
    import cv2
    import numpy as np
    import part_make
    from scipy import ndimage

    if not line.any():
        return False
    y0, x0, y1, x1 = part_make._box(line, int(math.ceil(reach)) + 2)
    sl = np.s_[y0:y1, x0:x1]
    lab = cv2.cvtColor(rgba[sl][..., :3].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    near = ndimage.distance_transform_edt(~line[sl]) <= reach
    one, two = lab[a[sl] & near], lab[b[sl] & near]
    if len(one) < 8 or len(two) < 8:
        return False
    return float(np.linalg.norm(np.median(one, axis=0) - np.median(two, axis=0))) <= float(np.linalg.norm(np.minimum(one.std(axis=0), two.std(axis=0))) * 1.5)


def joint_of(rgba, owner, parts, p):
    """The joint of part `p` as `part_make.make_part` takes it: where it turns, whether both sides are one cloth, and who lies in front.
    What the caller gave (`given`) goes before what is measured."""
    import numpy as np
    import layer_order

    if {"kind", "front"} <= set(p.get("given") or ()):
        return {"range": p.get("range") or [-TURN, TURN], **p["given"]}
    mine = np.isin(owner, list(_under(parts, p["n"])))
    his = (owner >= 0) & ~mine
    line = _beside(mine, owner == p["parent"])
    at = np.argwhere(line)[:, ::-1].astype(float)
    middle, joint = at.mean(axis=0), np.float64(p["joint"])
    half = max(2., float(np.hypot(*(at - middle).T).max()))
    rows = [{"name": n, "mask": m, "whole": m, "role": "object"} for n, m in (("rest", his), ("part", mine))]
    said = [m for m in layer_order._meetings(rgba[..., :3], rows, np.full(owner.shape, .5, np.float32)) if m["sure"] in ("sure", "likely")]
    deep = np.hypot(*(joint - middle)) > half                   # a hip under a coat: the part comes out from beneath
    same = _same_cloth(rgba, mine, owner == p["parent"], line, half)
    if p["way"] == OVER or p.get("folded"):
        front = "part"
    else:
        front = "rest" if deep or any(m["front"] == "rest" for m in said) else "part"
        same = same and not said and not deep                   # an edge the picture draws is a hem, whatever the colours
    return {"at": [round(float(v), 1) for v in (joint if deep or p["way"] == OVER or p.get("folded") or p.get("told") else middle)], "kind": "same" if same else "cover",
            "front": p.get("front") or front, "range": p.get("range") or [-TURN, TURN], **(p.get("given") or {})}


def beneath(p):
    """(what lies beneath part `p`, what a model is asked), in words. The caller's `behind` takes the place of the first."""
    if (material := p.get("made_of")) and not p["name"].endswith("_whole"):                # no person: the caller says what is seen beside the joint, in the same words for every body
        words = p.get("behind") or f"the same {material} goes on, whole and closed, as it is seen beside this place, and where the body ends there is nothing but the plain even background"
        return words, words if p.get("behind") else f"Take off the {p['name'].replace('_', ' ')}. Where it was, {words}. Keep everything else exactly as it is."
    word = p["name"].split("_")[0] if p["name"][-2:] not in ("_l", "_r") else p["name"][:-2].replace("_", " ")
    keep = "The plain even background goes on. Keep everything else exactly as it is: the face, the clothes, the light, the framing and the drawing style."
    if _worn(p) is not None:
        words = "the adult head goes on beneath, in its own shape, with " + ("the bare skin of the scalp" if word == "hair" else "the hair and skin that were under it")
        ask = f"Take off the {word}."
    elif word == "head":
        words = "only the neck goes on, up to where the chin was, with the collar and the shoulders in the same cloth and colours, and above it there is nothing but the plain even background"
        ask = "Remove the head with its hair and all that is on it, as if the clothes were worn by a tailor's dummy without a head."
        keep = keep.replace("the face, ", "")
    elif "leg" in word or word == "foot":
        words = "the other leg, which stands behind it, and the clothes go on in the same cloth, folds and colours"
        ask = f"Remove the {word} in front with its trouser leg and its shoe, as if the clothes were worn by a tailor's dummy without that leg. No stump is left."
    elif p["name"].endswith("_whole"):
        words, ask = "the held thing goes on in its own shape, colours and material", "Remove the hand. Only the thing that it holds is left, whole."
    elif word == "held":
        words, ask = "the hand and the clothes behind it", "Remove the thing that the hand holds. The hand keeps its grip."
    else:
        words = "the clothes and the body go on in the same cloth, folds and colours down to their own side seam"
        ask = f"Remove the {word} that lies in front of the body, with its sleeve and its hand, as if the clothes were worn by a tailor's dummy without that arm. No sleeve and no stump is left."
    words = p.get("behind") or words
    return words, f"{ask} Where it was, {words}. {keep}"


def drafter(folder, runner=None, older=None, seed=17):
    """`draw(p, thing, mask, joint, flat)` -> {"drafts": [{"id", "picture", "rest", ...}], "sign", "sheet"} or None: what lies beneath a part, drawn from the
    person alone. Each place is drawn once and kept in `folder`; `older` is the folder of an earlier run."""
    def draw(p, thing, mask, joint, flat):
        import numpy as np
        from PIL import Image
        import part_make

        words, prompt = beneath(p)
        # A limb is painted out before the model looks: one that is still seen is drawn again. What is worn or held comes off by a request in words.
        way = "words" if _loose(p) or p["name"].endswith("_whole") else "hole"
        wide = bool(p.get("made_of"))
        own = p.get("behind") if wide else None
        prompt_fields = {"prompt": prompt} if way == "words" else {"hole_prompt": own} if own else {}
        seed_ = p.get("seed", seed)
        signature = [words, prompt if way == "words" else None, seed_, way]
        if wide:
            signature += [prompt_fields, "visible figure context"]
        sign = hashlib.blake2b(thing.tobytes() + mask.tobytes() + json.dumps(signature).encode(), digest_size=4).hexdigest()
        home, was = Path(folder) / f"behind_{sign}", Path(older) / f"behind_{sign}" if older else None
        if was and (was / "drafts.json").is_file() and not home.exists():
            shutil.copytree(was, home)
        if not (home / "drafts.json").is_file():
            if runner is None:
                return None
            home.mkdir(parents=True, exist_ok=True)
            got = part_make.make_part(part_make.over(flat, thing), thing, mask, joint, flat,
                                      draw={"words": words, "way": way, **prompt_fields, **({"wide": True} if wide else {}),
                                            "thing": "covered place", "seed": seed_, "folder": home / "work", "runner": runner})
            rows = []
            for k, d in enumerate(got["drafts"], 1):
                Image.fromarray(d["picture"]).save(home / f"{k}.png")
                Image.fromarray(np.uint8(d["rest"]) * 255).save(home / f"{k}_rest.png")
                rows.append({"take": k, "edge_step": d.get("edge_step"), "notes": d.get("notes") or []})
            (home / "drafts.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        rows = [{**r, "picture": np.asarray(Image.open(home / f"{r['take']}.png").convert("RGB")),
                 "rest": np.asarray(Image.open(home / f"{r['take']}_rest.png")) > 127} for r in json.loads((home / "drafts.json").read_text(encoding="utf-8"))]
        # A draft in which the part still stands fits its edge best of all, so the step at the edge is held against what changed inside it.
        was = part_make.over(flat, thing).astype(np.int16)
        for r in rows:
            r["changed"] = round(float(np.abs(r["picture"].astype(np.int16) - was)[mask].mean()), 1)
        return {"sign": sign, "drafts": sorted(rows, key=lambda r: (r.get("edge_step") or 0) / max(r["changed"], .1))}
    return draw


def may_part(layers, tree, done=()):
    """A line for each animal or other body that has left whole and that nobody has named parts for: that it can come apart, and how."""
    import layer_rounds

    rows = {p["name"]: p for p in tree.get("parts") or ()}
    persons = set(people(layers, tree))
    hung = {p["hangs"].get("on") for p in rows.values() if p.get("hangs")}
    out = []
    for n in dict.fromkeys(n for f in tree.get("rounds") or () for n in f.get("lifted") or ()):
        row = rows.get(n) or {}
        if n in layers.names() and n not in persons and n not in done and n not in hung and not row.get("hangs") and (
                row.get("person") is False or row.get("made_of") or layer_rounds._role(row, rows) == layer_rounds.PEOPLE):
            out.append(f'{n} is one layer and can come apart at its joints: resume the last round with parts such as {{"{n}": {{"made_of": "what is seen on it", "head": {{"say": "head", '
                       '"joint": {"at": [x, y], "kind": "turn", "range": [-15, 15]}}}}.')
    return out


def people(layers, tree):
    """Names of the persons that have left the picture, in the order of the rounds."""
    import layer_rounds

    rows = {p["name"]: p for p in tree.get("parts") or ()}
    here = layers.names()
    return [n for f in tree.get("rounds") or () for n in f.get("lifted") or () if n in here and n in rows and layer_rounds._person(rows[n], rows) and not rows[n].get("hangs")]


def _family(layers, tree, name):
    """The layers that hang on a person: what is worn and held and left with it, without shades and resting patches."""
    rows = {p["name"]: p for p in tree.get("parts") or ()}
    out = []
    for la in layers.ordered():
        row, seen, n = rows.get(la.name, {}), set(), la.name
        while n and n not in seen and n != name:
            seen.add(n)
            n = rows.get(n, {}).get("parent")
        if n == name and la.name != name and row.get("role") not in ("shadow", "reflection") and not la.extra.get("rest_only"):
            out.append(la.name)
    return out


def _over_all(layers, names):
    """The named layers laid over each other, straight RGBA."""
    import numpy as np

    shape = layers.height, layers.width
    colour, cover = np.zeros((*shape, 3), np.float32), np.zeros((*shape, 1), np.float32)
    for la in layers.ordered():
        if la.name in names:
            a = la.rgba[..., 3:].astype(np.float32) / 255
            colour, cover = la.rgba[..., :3] * a + colour * (1 - a), a + cover * (1 - a)
    paint = np.divide(colour, cover, out=np.zeros_like(colour), where=cover > 0)
    return np.dstack([np.rint(paint), np.rint(cover * 255)]).clip(0, 255).astype(np.uint8)


def _spoken_of(changes):
    """The names that the caller's `changes` speak of, the pieces of a split among them."""
    import layer_tree

    out = set()
    for change in changes or ():
        for value in (*(change.get(verb) for verb in layer_tree.CHANGE_VERBS), change.get("into"), change.get("name")):
            for one in value if isinstance(value, (list, tuple)) else (value,):
                out.add(one.get("name") if isinstance(one, dict) else one)
    return out - {None}


def kept_whole(tree, rows, changes=()):
    """(tree, rows, notes): a person whom the finder took apart by its own words is one thing again, before anything is planned. Their clothes
    and shoes would otherwise leave in rounds of their own, each with a drawing of what no one asked to see. What the caller named or changed
    stays a layer, and so does what lies over cloth and comes off by itself."""
    import layer_tree
    import numpy as np

    notes, said, parts = [], _spoken_of(changes), {p["name"]: p for p in tree["parts"]}
    for rest in [r for r in rows if r.get("rest_of") in parts and r.get("role") == "character"]:
        whole = rest["rest_of"]
        own = lambda r: "caller" not in (r.get("source"), parts[r["name"]].get("found")) and r["name"] not in said  # noqa: E731
        pieces = [r for r in rows if r is not rest and r.get("of") == whole and own(r) and "over" not in (r.get("worn"), parts[r["name"]].get("worn"))]
        if not own(rest) or whole in said or not pieces or any(r["name"] == whole for r in rows):
            continue
        names, was = [rest["name"], *(r["name"] for r in pieces)], [rest, *pieces]
        tree, rows, _ = layer_tree.apply(tree, rows, [{"join": [*names, whole], "name": whole}])
        row = next(r for r in rows if r["name"] == whole)
        for key in ("whole", "soft"):
            if held := [r[key] for r in was if r.get(key) is not None]:
                row[key] = np.maximum.reduce(held)
        for thing in (row, next(p for p in tree["parts"] if p["name"] == whole)):
            for key in ("rest_of", "of"):
                thing.pop(key, None)
        parts = {p["name"]: p for p in tree["parts"]}
        notes.append(f"{whole}: the finder saw {', '.join(names)} by themselves. They leave as one person, who then comes apart at the joints. "
                     "Name a garment in `elements` to have it as a layer of its own.")
    return tree, rows, notes


def _figure(layers, tree, name):
    figure = Figure(layers.get(name).rgba, _over_all(layers, {name, *_family(layers, tree, name)}))
    figure.made_of = next((row.get("made_of") for row in tree["parts"] if row["name"] == name), None)
    return figure


def look(layers, tree, name, find, answer=None):
    """(figure, settled) of one person: what the finder saw and what comes apart."""
    figure = _figure(layers, tree, name)
    return figure, settle(propose(figure, find), answer)


def _to_hip(thing, own, mask, p):
    """A limb over the body whose pivot lies deep in what carries it, such as a leg that begins below the hip: {"run": bool, where it goes on beneath the
    cloth up to the pivot, as wide as it begins, "paint": RGB of it, "flap": RGBA of the cloth that lies over it there, "half": its half width}. None where
    the pivot lies at the seam. Of one cloth both sides show the same paint there and the flap fades out at the seam."""
    import numpy as np
    import part_make
    from scipy import ndimage

    his, solid = own == p["parent"], thing[..., 3] == 255
    line = _beside(mask, his)
    if not line.any() or not p["joint"]:
        return None
    x, y = (min(max(round(float(v)), 0), n - 1) for v, n in zip(p["joint"], own.shape[::-1]))
    if not his[y, x]:
        return None
    seam, hip = np.argwhere(line)[:, ::-1].astype(float), np.float64(p["joint"])
    mid = seam.mean(axis=0)
    deep = float(np.hypot(*(hip - mid)))
    half = max(2., float(np.abs((seam - mid) @ (np.array([-(hip - mid)[1], (hip - mid)[0]]) / max(deep, 1e-6))).max()))
    if deep <= half:
        return None
    u = (hip - mid) / deep
    yy, xx = np.mgrid[:own.shape[0], :own.shape[1]]
    along, off, far = (xx - mid[0]) * u[0] + (yy - mid[1]) * u[1], np.abs((yy - mid[1]) * u[0] - (xx - mid[0]) * u[1]), np.hypot(xx - hip[0], yy - hip[1])
    # At the pivot it is no wider than the cloth reaches there on its nearer side, so that nothing of it swings out above.
    end = min(half, float(ndimage.distance_transform_edt(np.pad(his, 1))[1:-1, 1:-1][y, x]))
    run = his & solid & ((along >= -half) & (along <= deep) & (off <= half + (end - half) * np.clip(along / deep, 0, 1)) | (far <= end))
    # Scraps along the outline would stand off from the cloth when it turns, so only what is broad goes on.
    thin = max(2., .06 * half)
    core = ndimage.distance_transform_edt(np.pad(run | mask & solid, 1))[1:-1, 1:-1] > thin
    run &= ndimage.distance_transform_edt(~core) <= thin
    ids, _ = ndimage.label(run | mask, np.ones((3, 3)))
    run &= np.isin(ids, np.unique(ids[line]))
    if not run.any():
        return None
    same, paint = _same_cloth(thing, mask, his, line, half), thing[..., :3]
    if not same:
        inner = ndimage.binary_erosion(mask & solid, iterations=2)
        paint = part_make.carried_on(paint, inner if inner.any() else mask, run)
    # The soft rim is in the cloth beneath already: twice it would be denser than the picture.
    flap = np.where((his & solid & (far <= far[run].max() + 2))[..., None], thing, 0).astype(np.uint8)
    if same:
        flap[..., 3] = np.rint(flap[..., 3] * np.clip(ndimage.distance_transform_edt(~line) / max(2., .25 * half), 0, 1))
        flap[flap[..., 3] == 0] = 0
    # The seam itself is closed: there the part's own edge is soft.
    run |= mask & solid & ndimage.binary_dilation(line, iterations=4)
    return {"run": run, "paint": np.where(mask[..., None], thing[..., :3], paint), "flap": flap, "half": half}


def _parted(figure, plan, draw):
    """The person `figure` in pieces, front to back: {"things": {n: RGBA}, "made": {n: bool}, "joints": {n: joint}, "stack": [n], back to front, "drawn":
    {part: its drafts}, "notes": [str]}. A whole limb comes off first, then it is divided by itself. `plan["parts"]` learns what stayed after all."""
    import numpy as np
    import part_make
    from scipy import ndimage

    parts, flat = plan["parts"], np.broadcast_to(np.uint8(figure.ground), (*figure.rgba.shape[:2], 3))
    things, owners, below, above = {0: figure.rgba}, {0: plan["owner"].copy()}, {}, {}
    made, joints, drawn, notes = {0: np.zeros(figure.rgba.shape[:2], bool)}, {}, {}, []

    def beneath_it(p, key, thing, mask, joint):
        """(the drafts, {"take", "picture", "rest"} of the one taken): the caller's, else the first. (what is wrong, None) where there is none; a choice
        that does not fit is never replaced by another drawing."""
        if draw and figure.made_of and not p.get("made_of"):
            p = {**p, "made_of": figure.made_of}
        found, asked = draw(p, thing, mask, joint, flat) if draw else None, p.get("take")
        chosen = f"drawing {asked} of sheet {p.get('sheet')} was chosen for {key}, but " if asked is not None else ""
        if not found or not found["drafts"]:
            return f"{chosen}nothing was drawn beneath it", None
        drawn[key] = {**found, "taken": None, "before": part_make.over(flat, thing)}
        if chosen and p.get("sheet") != found["sign"]:
            return f"{chosen}the sheet now is {found['sign']}: look at it and choose again", None
        taken = next((d for d in found["drafts"] if d["take"] == asked), None) if chosen else found["drafts"][0]
        if taken is None:
            return f"{chosen}there is no drawing {asked}, only {', '.join(str(d['take']) for d in found['drafts'])}", None
        drawn[key]["taken"] = taken["take"]
        return found, {k: taken[k] for k in ("take", "picture", "rest")}

    def strip(n):
        """Take off thing `n` what hangs on it, the nearest first: what is off no longer lies before the rest, so each part is measured when its turn comes."""
        below[n], above[n] = [], []
        while todo := [p for p in parts if p.get("made") and p["n"] != n and p["n"] not in things and (owners[n] == p["n"]).any()
                       and (p["parent"] == n or _worn(p) is not None or _held(p))]:
            thing, own = things[n], owners[n]
            for q in todo:
                q["way"] = _way(own, parts, q)
                if n and q["way"] == OVER and q["joint"] and not _loose(q) and not q.get("given"):
                    q.update(way=FREE, folded=True)             # a limb by itself hides no body: it is cut at its joint
            whole = lambda q: 2 if _worn(q) is None else 1  # noqa: E731
            p = min(todo, key=lambda q: (not _held(q), q["way"] != OVER, -whole(q), _worn(q) or 0, q["way"] != FREE, -q["contact"]))
            mask = np.isin(own, list(_under(parts, p["n"]))) & (thing[..., 3] > 0)
            if p["way"] not in (FREE, OVER):
                _join(parts, own, p, p["parent"])
                continue
            joint, behind = None if _loose(p) else joint_of(thing, own, parts, p), None
            hip = _to_hip(thing, own, mask, p) if p["way"] == OVER and (p.get("said") or p["name"].split("_")[-2:-1] == ["leg"]) and not p.get("front") and not p.get("given") else None
            turns, joint = joint, None if hip else joint
            if p["way"] == OVER:
                found, behind = beneath_it(p, p["name"], thing, mask, joint)
                if behind is None:
                    p["way"] = f"lies over the body and {found}, stays on it"
                    _join(parts, own, p, p["parent"])
                    continue
                p["way"] = f"lay over the body, drawing {behind.pop('take')} of sheet {found['sign']} is beneath it"
            got = part_make.make_part(part_make.over(flat, thing), thing, mask, joint, flat, behind=behind)
            if hip:
                run, k = hip["run"], max(q["n"] for q in parts) + 1
                got["part"][run] = np.dstack([hip["paint"], np.full(run.shape, 255, np.uint8)])[run]
                got["made"]["part"] = got["made"]["part"] | run & ~mask
                got["joint"] = {**turns, "radius": hip["half"]}
                parts.append({"n": k, "name": f"over_{p['name']}", "parent": n, "joint": None, "made": True, "way": f"what lies over {p['name']} up to its joint"})
                things[k], owners[k], joints[k] = hip["flap"], np.where(hip["flap"][..., 3] > 0, k, -1), None
                made[k], below[k], above[k] = made[n] & (hip["flap"][..., 3] > 0), [], []
                above[n].append(k)
            if _held(p):                    # what the hand covers of the thing it holds is hidden like any other place
                grip = np.isin(own, list(_under(parts, p["parent"]) - _under(parts, p["n"]))) & (thing[..., 3] > 0) & (p["parent"] > 0)
                both = np.where((grip | mask)[..., None], thing, 0).astype(np.uint8)
                found, behind = beneath_it({**p, "name": f"{p['name']}_whole", **{"take": None, "sheet": None, **(p.get("whole") or {})}}, f"{p['name']}_whole", both, grip, None) if grip.any() else (None, None)
                if behind is None and (p.get("whole") or {}).get("take") is not None:
                    notes.append(f"{p['name']}: {found or 'the hand covers nothing of it, so the chosen drawing was not needed'}.")
                if behind:
                    behind.pop("take")
                    whole = part_make.make_part(part_make.over(flat, both), both, grip, None, flat, behind=behind)
                    got["part"], got["made"]["part"] = whole["rest"], got["made"]["part"] | whole["made"]["rest"]
                    over = grip & (whole["rest"][..., 3] > 0)       # these fingers lie before it, while the palm lies behind
                    if over.any():
                        k, hand = max(q["n"] for q in parts) + 1, next(q for q in parts if q["n"] == p["parent"])
                        parts.append({"n": k, "name": f"{hand['name']}_over_{p['name']}", "parent": hand["n"], "joint": None, "made": True, "way": "the fingers before the held thing"})
                        things[k], owners[k], joints[k] = np.where(over[..., None], thing, 0).astype(np.uint8), np.where(over, k, -1), None
                        made[k], below[k], above[k] = np.zeros_like(over), [], []
                        above[n].append(k)
            things[n], things[p["n"]], joints[p["n"]] = got["rest"], got["part"], got["joint"]
            made[p["n"]] = got["made"]["part"]
            made[n] = made[n] | got["made"]["rest"]
            notes.extend(f"{p['name']}: {note['text']}" for note in got["notes"])
            owners[p["n"]] = np.where(got["part"][..., 3] > 0, np.where(mask, own, p["n"]), -1)
            left = (own >= 0) & ~mask                           # what was drawn beneath belongs to what is seen beside it
            rest_nz = got["rest"][..., 3] > 0
            need = rest_nz & ~left
            owners[n] = np.where(rest_nz & left, own, -1)
            if need.any():
                if not left.any():
                    owners[n][need] = own[0, 0]
                else:
                    ny0, nx0, ny1, nx1 = part_make._box(need, 48)
                    nsl = np.s_[ny0:ny1, nx0:nx1]
                    ok = False
                    iy = ix = None
                    if left[nsl].any():
                        dist_l, (iy, ix) = ndimage.distance_transform_edt(~left[nsl], return_indices=True)
                        ed_l = part_make._dist_to_interior_edge(ny1 - ny0, nx1 - nx0, ny0, nx0, ny1, nx1, own.shape[0], own.shape[1])
                        ok = bool((dist_l[need[nsl]] < ed_l[need[nsl]]).all())
                    if ok and iy is not None and ix is not None:
                        owners[n][nsl][need[nsl]] = own[nsl][iy, ix][need[nsl]]
                    else:
                        by0, bx0, by1, bx1 = part_make._box(left | need, 0)
                        bsl = np.s_[by0:by1, bx0:bx1]
                        iy, ix = ndimage.distance_transform_edt(~left[bsl], return_distances=False, return_indices=True)
                        owners[n][bsl][need[bsl]] = own[bsl][iy, ix][need[bsl]]
            (above if got["order"].startswith("part") else below)[n].append(p["n"])
            strip(p["n"])

    strip(0)
    for p in parts:
        if p.get("take") is not None and p["name"] not in drawn and "was chosen" not in p["way"]:
            notes.append(f"{p['name']}: drawing {p['take']} of sheet {p.get('sheet')} was chosen, but no drawing was needed or asked for, so it was not used ({p['way']}).")
    order = lambda n: [*(k for c in reversed(below[n]) for k in order(c)), n, *(k for c in reversed(above[n]) for k in order(c))]  # noqa: E731
    return {"things": things, "made": made, "joints": joints, "stack": order(0), "drawn": drawn, "notes": notes}


def _only(layers, names):
    """The picture of the named layers."""
    low = layers.copy()
    low.layers = [la for la in low.layers if la.name in names]
    return low.composite()


def _carrier(row, mask, front, near, hands):
    """The part (its number) that carries the thing of `row` with the pixels `mask`: the one its pivot lies in, then for what is held the one whose
    hand touches it, else the one it lies on most. `front`: the part seen at each pixel or -1, `near`: the nearest one, `hands`: masks of the hands."""
    import numpy as np
    from scipy import ndimage

    at = row.get("joint") or {}
    if at.get("x") is not None and at.get("y") is not None:
        x, y = round(at["x"]), round(at["y"])
        if 0 <= y < front.shape[0] and 0 <= x < front.shape[1] and front[y, x] >= 0:
            return int(front[y, x])
    if row.get("gripped") and row.get("role") != "clothing":
        meets = [int((ndimage.binary_dilation(h, np.ones((3, 3))) & mask).sum()) for h in hands]
        if any(meets):
            hand = hands[int(np.argmax(meets))]
            return int(np.bincount(near[hand]).argmax())
    on = near[mask]
    return int(np.bincount(on).argmax()) if on.size else None


def apart(layers, tree, name, figure, plan, draw=None):
    """The person `name` in its parts, in place: its own layer stays as the trunk, every part becomes a layer and a row under it. Returns
    (their names, what `_parted` tells)."""
    import numpy as np
    import layer_cleanup
    import layerset
    from scipy import ndimage

    got = _parted(figure, plan, draw)
    stack = got["stack"]
    if len(stack) < 2:
        return [], got
    person, by = layers.get(name), {p["n"]: p for p in plan["parts"]}
    beneath = {la.name for la in layers.layers if la.z <= person.z}             # what comes off nearer than the person is in neither picture
    seen_before = _only(layers, beneath)
    all_before = np.asarray(seen_before) if len(beneath) == len(layers.layers) else np.asarray(layers.composite())
    rows, taken = tree["parts"], layers.names() | {p["name"] for p in tree["parts"]}
    own_row = next(p for p in rows if p["name"] == name)
    named = {0: name}
    for n in (n for n in stack if n):
        base = by[n]["name"] if by[n]["name"].startswith(f"{name}_") else f"{name}_{by[n]['name']}"[:60]
        named[n] = next(b for b in (base, *(f"{base}_{k}" for k in range(2, 99))) if b not in taken)
        taken.add(named[n])
    was_made, table = person.made, [*person.ways, {"way": "run on", "say": "drawn beneath a part, or the part goes on beneath the joint from its own paint"}]
    step = 1 / (len(stack) + 2)
    for k, n in enumerate(stack):
        rgba = np.ascontiguousarray(got["things"][n])
        if n:
            layer = layerset.Layer(named[n], rgba, id=layers.next_id(), z=person.z + (k - stack.index(0)) * step, role=person.role, blend=person.blend,
                                   source={**person.source, "part_of": name})
            layers.layers.append(layer)
            joint, up = got["joints"][n], by[n]["parent"]
            rows.append({"name": layer.name, "role": "part" if own_row.get("role") == "part" else own_row.get("role") or "character", "parent": named[up], "id": layer.id, "part": by[n]["name"],
                         **({"joint": {"x": float(joint["at"][0]), "y": float(joint["at"][1]), "half": round(float(joint.get("radius") or 0), 1)},
                             "motion": by[n].get("motion") or {"kind": "swing", "range": [-TURN, TURN]}} if joint else {"motion": by[n]["motion"]} if by[n].get("motion") else {}),
                         "over": [named[up]] if stack.index(n) > stack.index(up) else [], "say": by[n]["way"], "box": layer.bbox(), "area": int((rgba[..., 3] > 0).sum()),
                         **({"depth": own_row["depth"]} if own_row.get("depth") else {})})
        else:
            person.rgba = rgba
    # Where the picture itself is not opaque, no patch laid over it can take back what a hidden part adds. There only the front part keeps its paint, the
    # person's own, and nothing runs on beneath it.
    clear = np.asarray(seen_before)[..., 3] < 255
    if clear.any():
        clear &= (np.asarray(_only(layers, beneath | set(named.values()))) != np.asarray(seen_before)).any(axis=2)
    if clear.any():
        top = np.zeros(clear.shape, int)
        for n in stack:
            top[got["things"][n][..., 3] > 0] = n
        for n in stack:
            rgba = got["things"][n].copy()
            rgba[clear] = np.where((top == n)[clear][:, None], figure.rgba[clear], 0)
            got["things"][n], got["made"][n] = rgba, got["made"][n] & ~clear
            layers.get(named[n]).rgba = np.ascontiguousarray(rgba)
        got["notes"].append(f"Nothing runs on beneath the parts at {int(clear.sum())} pixels where the picture is not opaque, so a gap can show there when a part turns.")
    # What hangs on the person hangs on one of its parts from now on (`_carrier`), and so do the resting patches of its rim. A row without a layer, such
    # as the pivot of a rope, is where the things are that hang on it.
    front = np.full(person.rgba.shape[:2], -1)
    for n in stack:
        front[got["things"][n][..., 3] > 127] = n
    _near_cache = [None]
    def get_near():
        if _near_cache[0] is None:
            _near_cache[0] = front[tuple(ndimage.distance_transform_edt(front < 0, return_distances=False, return_indices=True))]
        return _near_cache[0]
    for row in rows:
        if row.get("parent") == name and row["name"] not in named.values() and row.get("role") not in ("shadow", "reflection"):
            its = {row["name"], *_family(layers, tree, row["name"])} & layers.names()
            mask = np.any([layers.get(n).rgba[..., 3] > 127 for n in ([row["name"]] if row["name"] in its else its)] or [front < -1], axis=0)
            if (on := _carrier(row, mask, front, get_near(), plan.get("hands") or ())) is not None:
                row["parent"] = named[on]
    # Two layers that share a soft edge do not add up to the picture there. What lacks is shown while nothing of it moves: it goes with the outermost
    # part that lies there, and so with all that carries it. It lies right above the front one of them, so that what moves goes on before it.
    seen_now = _only(layers, beneath | set(named.values()))
    off = (np.asarray(seen_now) != np.asarray(seen_before)).any(axis=2)
    patches = set()
    changed_after_seen = False
    if off.any():
        changed_after_seen = True
        near = get_near()
        deep = lambda n: 0 if not n else 1 + deep(by[n]["parent"])  # noqa: E731
        place = np.zeros(max(stack) + 1, int)
        place[stack] = np.arange(len(stack))
        whose, front = near.copy(), place[near]
        for n in sorted(stack, key=lambda n: (deep(n), stack.index(n))):
            whose[got["things"][n][..., 3] > 0] = n
        for k, n in enumerate(stack):
            front[got["things"][n][..., 3] > 0] = k
        for n, k in np.unique(np.stack([whose[off], front[off]], axis=1), axis=0).tolist():
            patch = np.where((off & (whose == n) & (front == k))[..., None], np.asarray(seen_before), 0).astype(np.uint8)
            patch_name = next(b for b in (f"{named[n]}_joint_rest"[:63], *(f"{named[n]}_joint_rest"[:60] + f"_{k}" for k in range(2, 99))) if b not in layers.names())
            layer = layerset.Layer(patch_name, patch, id=layers.next_id(), z=person.z + (k - stack.index(0) + .5) * step, role="element", extra={"rest_only": True, "seen_of": named[n]})
            layers.layers.append(layer)
            patches.add(layer.name)
            rows.append({"name": layer.name, "role": "object", "parent": named[n], "id": layer.id, "box": layer.bbox(), "over": []})
    # The edge of the whole person is shown while it rests. Each piece goes with the part it rounds and lies right above what is seen there, so that
    # another part that moves goes on before it. What lies beside the person is ground and goes beneath all parts. Where a thing of its own lies
    # between, the piece stays above that. One that lies on the ground beneath the person already (`layer_things`) stays there.
    for rim in [la for la in layers.layers if la.extra.get("seen_of") == name and la.name not in patches]:
        changed_after_seen = True
        near = get_near()
        old = next((r for r in rows if r["name"] == rim.name), None)
        level, paint = np.full(near.shape, -1), rim.rgba.copy()
        for k, n in enumerate(stack):
            level[got["things"][n][..., 3] > 0] = k
        level[level < 0] = -2
        for la in layers.layers:
            if person.z < la.z < rim.z and la.name not in named.values() and la.name not in patches:
                level[la.rgba[..., 3] > 0] = -1
        rim_z, first = rim.z, True
        rim.rgba = np.zeros_like(paint)                         # a new one: the pixels of a loaded set are read-only
        for n, k in np.unique(np.stack([near, level], axis=-1)[paint[..., 3] > 0], axis=0).tolist():
            piece, z = np.where(((near == n) & (level == k))[..., None], paint, 0), rim_z + n * step * .001 if k == -1 or rim_z < person.z else person.z + (max(k, -1) - stack.index(0) + .7) * step
            if n == 0 and first:
                rim.rgba, rim.z, first = np.ascontiguousarray(piece), z, False
                continue
            base = f"{named[n]}_rim_rest"
            new = rim.copy(name=next(b for b in (base[:63], *(f"{base[:60]}_{j}" for j in range(2, 99))) if b not in layers.names()), rgba=piece, id=layers.next_id(), z=z, made=None,
                           completed=None, ways=[], extra={**rim.extra, "seen_of": named[n]})
            layers.layers.append(new)
            if old:
                rows.append({**old, "name": new.name, "id": new.id, "box": new.bbox(), **{key: named[n] for key in ("parent", "of", "seen_of") if old.get(key) == name}})
    # Made is what nobody sees at rest. A front side that goes on over a joint in the colours of the picture is seen paint, twice.
    hidden = off.copy()
    for n in reversed(stack):
        layer, rgba = layers.get(named[n]), got["things"][n]
        index = np.zeros(off.shape, np.uint16) if was_made is None else np.where(rgba[..., 3] > 0, was_made, 0).astype(np.uint16)
        index[got["made"][n] & (rgba[..., 3] > 0) & hidden] = len(table)
        layer.made, layer.ways, layer.completed = (index, table, index > 0) if index.any() else (None, [], None)
        hidden |= rgba[..., 3] == 255
    # The whole set at rest is what it was, also where a correction of another thing meets the person.
    all_now = np.asarray(seen_now) if (not changed_after_seen and len(beneath | set(named.values())) == len(layers.layers)) else np.asarray(layers.composite())
    off = (all_now != all_before).any(axis=2) & (all_before[..., 3] == 255)
    if off.any():
        near = get_near()
        for n in np.unique(near[off]).tolist():
            at = off & (near == n)
            patch = layer_cleanup.rest_patch(layers, layers.get(named[n]), at, all_before[at], top=True, suffix="joint_rest")
            if patch.name in layers.names() and all(r["name"] != patch.name for r in rows):
                rows.append({"name": patch.name, "role": "object", "parent": named[n], "id": patch.id, "box": patch.bbox(), "over": []})
    layers.renumber()
    return [named[n] for n in stack if n], got


COLOURS = ((230, 60, 60), (40, 130, 240), (60, 180, 75), (245, 150, 30), (160, 70, 210), (20, 190, 190), (240, 80, 180), (150, 160, 30), (120, 90, 50), (90, 100, 230))


def sheet(figure, plan, before, path):
    """The person at up to 200 % with the numbered parts the finder saw, a dot at each joint, and what becomes of each: `before` is `propose`, `plan`
    `settle` of it. A full line rounds what comes apart, a thin one what stays. Returns the rows as printed."""
    import cv2
    import joint_under
    import numpy as np
    from PIL import Image, ImageDraw

    x0, y0, x1, y1 = figure.box
    h, w = figure.rgba.shape[:2]
    a, b, c, d = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    alpha = figure.rgba[b:d, a:c, 3:].astype(np.float32) / 255
    plain = figure.rgba[b:d, a:c, :3] * alpha + np.float32(figure.ground) * (1 - alpha)
    big = cv2.resize(plain, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8)
    owner = cv2.resize(before["owner"][b:d, a:c].astype(np.int32).astype(np.float32), (big.shape[1], big.shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    rows = []
    for k, p in enumerate(plan["parts"], 1):
        mask, colour = (owner == p["n"]).astype(np.uint8), COLOURS[(k - 1) % len(COLOURS)]
        if p["made"]:
            big[mask > 0] = (big[mask > 0] * .75 + np.array(colour) * .25).astype(np.uint8)
        lines = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        cv2.drawContours(big, lines, -1, colour, 3 if p["made"] else 1)
        rows.append({"number": k, "part": p["name"], "made": p["made"], "way": p["way"], "joint": p["joint"]})
    font, line = joint_under._ui_font(18), 26
    page = Image.new("RGB", (max(big.shape[1], 700), big.shape[0] + line * (len(rows) + 1) + 12), (255, 255, 255))
    page.paste(Image.fromarray(big), (0, 0))
    draw = ImageDraw.Draw(page)
    for k, (row, p) in enumerate(zip(rows, plan["parts"])):
        colour = COLOURS[k % len(COLOURS)]
        spot = cv2.distanceTransform(np.pad((owner == p["n"]).astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        y, x = np.unravel_index(int(np.argmax(spot)), spot.shape)
        if spot[y, x]:                                          # fingers copied before a held thing have no place of their own
            draw.text((int(x), int(y)), str(row["number"]), fill="white", stroke_width=3, stroke_fill="black", font=font, anchor="mm")
        if p["joint"]:
            jx, jy = 2 * (p["joint"][0] - a), 2 * (p["joint"][1] - b)
            draw.ellipse((jx - 7, jy - 7, jx + 7, jy + 7), fill=colour if p["made"] else None, outline="white" if p["made"] else colour, width=2)
        at = big.shape[0] + 8 + line * k
        draw.rectangle((8, at + 3, 24, at + 19), fill=colour)
        draw.text((32, at), f"{row['number']}  {p['name']}: {'comes apart, ' if p['made'] else ''}{p['way']}", fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save(path)
    return rows


def drawings(figure, drawn, path):
    """One sheet of what was drawn beneath the parts, at 200 %: before, then each drawing with its number, and the sign that an answer names."""
    import cv2
    import joint_under
    import numpy as np
    from PIL import Image, ImageDraw

    a, b, c, d = figure.box
    h, w = figure.rgba.shape[:2]
    crop = np.s_[max(0, b):min(h, d), max(0, a):min(w, c)]
    font, lines = joint_under._ui_font(18), []
    for name, of in drawn.items():
        cells = [("before", of["before"]), *((f"{r['take']}" + (", taken" if r["take"] == of["taken"] else ""), r["picture"]) for r in of["drafts"])]
        lines.append((f"{name}, sheet {of['sign']}", [(t, Image.fromarray(cv2.resize(p[crop], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))) for t, p in cells]))
    page = Image.new("RGB", (max(sum(i.width + 8 for _, i in row) for _, row in lines), sum(row[0][1].height + 60 for _, row in lines)), (255, 255, 255))
    draw, y = ImageDraw.Draw(page), 0
    for title, row in lines:
        draw.text((6, y + 4), title, fill="black", font=font)
        x = 0
        for text, im in row:
            draw.text((x + 6, y + 30), text, fill="black", font=font)
            page.paste(im, (x, y + 56))
            x += im.width + 8
        y += row[0][1].height + 60
    page.save(path)
    return path


def moves(layers, tree, name, said):
    """A lid, a door or a wheel that left in a round of its own turns as the caller says: `motion` as in tree.json, `joint` [x, y] and `on`, what
    carries it. Its ground and what it covered came with its round, so nothing is cut."""
    import copy
    import layer_tree

    rows = {p["name"]: p for p in tree["parts"]}
    if said.get("on") and said["on"] not in layers.names():
        raise ValueError(f"parts: {name} cannot hang on {said['on']!r}, which is no layer")
    row, was = rows[name], copy.deepcopy(rows[name])
    row["motion"] = copy.deepcopy(said["motion"])
    if said.get("joint"):
        row["joint"] = {"x": float(said["joint"][0]), "y": float(said["joint"][1])}
    if said.get("on"):
        row["parent"] = said["on"]
    wrong = [p for p in layer_tree.problems(tree, layers) if repr(name) in p]
    if wrong:
        row.clear()
        row.update(was)
        raise ValueError(f"parts: {name}: {'; '.join(wrong)}")


def turned(layers, tree, name, names, path):
    """One sheet: each of the parts `names` turned both ways about its joint, in the picture, at 200 %."""
    import joint_under
    import numpy as np
    import layer_move
    from PIL import Image, ImageDraw

    stack = layer_move.Stack(layers, tree=tree)
    pairs = []
    for n in names:
        if not stack.rows[n].get("motion"):                    # a hat turns with the head
            continue
        lo, hi = stack.rows[n]["motion"].get("range") or (-TURN, TURN)
        turns = stack.rows[n]["motion"]["kind"] in ("turn", "swing", "hinge")
        if turns and hi - lo >= 360:                            # a wheel looks the same at both ends: an eighth of the way shows more
            lo, hi = -3 * TURN, 3 * TURN
        reach = [m for m in stack.names if n in stack.chain(m)]
        crop = layer_move.around(stack, reach, [("", {n: v}, {}) for v in (lo, 0, hi)], margin=.05, least=80)
        shown = []
        for v in (lo, hi):
            got = stack.stack({n: v}, crop)
            shown.append(Image.fromarray(np.rint((got[..., :3] + 1 - got[..., 3:]).clip(0, 1) * 255).astype(np.uint8)))
        pairs.append((f"{n}: {lo:g} and {hi:g}" + (" degrees" if turns else ""), [i.resize((2 * i.width, 2 * i.height), Image.Resampling.LANCZOS) for i in shown]))
    if not pairs:
        return None
    wide = max(sum(i.width for i in two) + 8 for _, two in pairs)
    page = Image.new("RGB", (wide, sum(two[0].height + 34 for _, two in pairs)), (255, 255, 255))
    draw, y, font = ImageDraw.Draw(page), 0, joint_under._ui_font(18)
    for n, two in pairs:
        draw.text((6, y + 5), n, fill="black", font=font)
        page.paste(two[0], (0, y + 30))
        page.paste(two[1], (two[0].width + 8, y + 30))
        y += two[0].height + 34
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save(path)
    return path


def parted(layers, tree, name, figure, seen, folder, answer=None, draw=None):
    """One thing of the set in its parts, with its sheets: `seen` is what `propose` found on a person or what `given` made of the caller's joints. Here
    both ways meet. `draw(p, thing, mask, joint, flat)` hands in what lies beneath a part, as `drafter` does."""
    known, wrong = [p["name"] for p in seen["parts"]], []
    if isinstance(answer, dict) and (wrong := sorted(set(answer) - set(known))):
        answer = {k: v for k, v in answer.items() if k in known}
    plan, folder = settle(seen, answer), Path(folder)
    names, got = apart(layers, tree, name, figure, plan, draw)
    rows = sheet(figure, plan, seen, folder / f"{name}_parts.png") if plan["parts"] else []
    told = [*(f"{n} is not on the sheet, so the answer for it changed nothing. There are {', '.join(known) or 'no parts'}" for n in wrong), *seen["findings"], *got["notes"]]
    return {"parts": rows, "made": names, **({"sheet": folder / f"{name}_parts.png"} if rows else {"why": "no part could be told"}),
            **({"drawings": drawings(figure, got["drawn"], folder / f"{name}_drawings.png")} if got["drawn"] else {}),
            **({"turned": turned(layers, tree, name, names, folder / f"{name}_turned.png")} if names else {}), **({"notes": told} if told else {})}


def take_apart(layers, tree, find, folder, answers=None, draw=None):
    """Every person that has left the picture comes apart, and what the caller says turns gets its motion. `answers`: {person: what `settle` takes, or
    thing: what `moves` takes}. `draw`: a `drafter`; without it what lies over the body stays on it. Returns {person: {"sheet", "drawings", "turned", "parts", "made"}}
    with files in `folder`; a person that nothing could be told of has "why"."""
    import layer_rounds

    answers = dict(answers or {})
    here, out = people(layers, tree), {}
    gone = {n for f in tree.get("rounds") or () for n in f.get("lifted") or ()} & layers.names()
    rows = {p["name"]: p for p in tree.get("parts") or ()}
    for n in (n for n in answers if n not in here or described(answers[n])):
        if n in gone and described(said := answers[n]):
            here = [m for m in here if m != n]
            if layer_rounds._person(rows.get(n, {}), rows) and not (said.get("made_of") or rows[n].get("made_of")):
                out[n] = {"why": f"it counts as a person, who comes apart without naming parts, so it stays whole. If it is none, say in made_of what is seen on it, such as {{\"{n}\": {{\"made_of\": \"short grey fur\", ...}}}}"}
                continue
            figure = _figure(layers, tree, n)
            figure.made_of = said.get("made_of") or figure.made_of or "surface"
            try:
                seen = named_parts(figure, n, said, find.named)
            except ValueError:
                raise
            except Exception as exc:  # noqa: BLE001 - no fault of the finder may cost the rounds, which are done
                out[n] = {"why": f"the part finder does not run ({type(exc).__name__}: {str(exc)[:200]}), so {n} stays whole"}
                continue
            answer = {p: {k: v for k, v in of.items() if k in FIELDS and k != "joint"} for p, of in said.items() if p != "made_of"}
            out[n] = parted(layers, tree, n, figure, seen, folder, {p: of for p, of in answer.items() if of and any(q["name"] == p for q in seen["parts"])}, draw)
        elif n not in gone:
            out[n] = {"why": "it has not left the picture yet, so the answer waits"}
        elif isinstance(answers[n], dict) and (answers[n].get("motion") or answers[n].get("joint") or answers[n].get("part_of")):
            said = answers[n]
            if not said.get("motion") and (said.get("joint") or said.get("part_of")):
                import layer_things

                of = layer_things.check([{"name": n, **{k: v for k, v in said.items() if k in ("part_of", "joint")}}])[n]
                said = {k: v for k, v in (("motion", of["motion"]), ("joint", of["at"]), ("on", of["on"])) if v is not None}
            moves(layers, tree, n, said)
            out[n] = {"made": [], "turned": turned(layers, tree, n, [n], Path(folder) / f"{n}_turned.png")}
        else:
            raise ValueError(f'parts: {n} is no person, so say how it moves with elements (part_of and joint), or {{"{n}": {{"motion": {{"kind": "turn", "range": [-20, 20]}}, "joint": [x, y], "on": what carries it}}}}')
    for name in here:
        try:
            figure = _figure(layers, tree, name)
            seen = propose(figure, find)
        except Exception as exc:  # noqa: BLE001 - no fault of the finder may cost the rounds, which are done
            if isinstance(exc, ValueError) and str(exc).startswith("no parts of "):
                out[name] = {"why": f"the finder sees no head and no limb on it, so {name} stays whole. If it is no person, name its parts: {SHAPE}"}
                continue
            out[name] = {"why": f"the part finder does not run ({type(exc).__name__}: {str(exc)[:200]}), so {name} stays whole"}
            continue
        out[name] = parted(layers, tree, name, figure, seen, folder, answers.get(name), draw)
    return out
