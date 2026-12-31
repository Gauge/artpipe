"""Parts of parts: from whole limbs down to hands, face parts and fingers, by a ready part tree.

`split_figures` takes a body type and a depth (`part_trees`), finds the whole parts first (`part_split.whole_many`), then
looks into each on an enlarged crop. A piece is returned only when two independent signs agree (`part_joints`);
everything else stays in its parent and is listed with the reason. The pieces of one parent fill it exactly.
"""

from __future__ import annotations

from pathlib import Path

INSIDE = 0.6         # crop margin for looking into a part, share of its longer side; tighter crops lose what a paw is
SUBJECT = {"person": "person", "robot": "person", "quadruped": "animal"}
TIPS = {"hand": ("index", "middle", "ring", "pinky", "thumb"), "foot": ("big_toe", "small_toe"), "forepaw": ("front_paw",),
        "hindpaw": ("back_paw",)}
FACE_POINTS = {"eye": ("eye", "eyelid"), "nose": ("nose", "nose_bridge", "nose_base"), "mouth": ("mouth_outer", "mouth_inner"),
               "brow": ("brow",), "ear": ("ear",)}
CENTRED = ("eye", "iris", "eye_white", "nose", "mouth", "brow")      # they grow and slide, they do not hang
LIMB_POINTS = {"arm": ("shoulder", "elbow", "wrist", "hand_wrist"), "leg": ("hip", "knee", "ankle"),
               "foreleg": ("shoulder", "elbow", "front_paw"), "hindleg": ("hip", "knee", "back_paw")}
ENDS = ("hand", "foot", "forepaw", "hindpaw")
DIGITS = ("thumb", "index", "middle", "ring", "pinky", "toe", "claw")
LIMB = 0.35          # score under which a whole limb that no second finder saw is left in the body
SIDE_SURE = 0.5      # summed pose confidence needed to call a limb left or right, and twice that of the other side


def split_figures(jobs, *, out_root, engine="sam3", priority=1, predictor=None, find=None, pose=None, hand=None, whole_find=None):
    """[(rows, report)] per job {"image", "elements", "element"?, "body", "detail"?, "parts"?, "phrases"?, "sides"?, "depth"?}.

    Rows and report as `part_own.own_parts`, body first. `report["parts"]` lists every part the tree asked for:
    {"name", "status", "why"?, "in"?, "find"?, "signs"?, "side_px"?} with status found, not_found, not_visible, too_small,
    joined (no border or joint to cut at) or unsure (only one sign); `in` is the row that still holds it.
    `report["points"]` holds the pose points of the body ({name: [x, y, confidence]}, no fingers or face contour).
    `report["bend"]` gives pose points inside hands and feet that were not taken apart.
    find, pose, hand: stand-ins for `part_find.split_many`, `poses` and `part_find.hand_points` (tests, other finders)."""
    import numpy as np
    from PIL import Image
    import part_find
    import part_own
    import part_split
    import part_trees

    find = find or (lambda jobs, folder: part_find.split_many(jobs, out_root=folder, engine=engine, margin=INSIDE,
                                                               priority=priority, predictor=predictor))
    out_root = Path(out_root)
    trees = [part_trees.tree(j["body"], j.get("detail") or "limbs", j.get("parts")) for j in jobs]
    for job, rows in zip(jobs, trees):
        for r in rows:
            said = (job.get("phrases") or {}).get(r["name"])
            r["phrases"] = [said] if isinstance(said, str) else said or r["phrases"]
    first = []
    for job, rows in zip(jobs, trees):
        whole = {r["name"]: r["phrases"] for r in rows if r["level"] == "limbs"}
        if job.get("detail") in part_trees.DEPTHS[1:]:           # hands and feet are also looked for from afar, see `_limbs`
            whole.update({r["name"]: r["phrases"] for r in rows if r["name"] in ENDS})
        first.append({**{k: job[k] for k in ("image", "elements", "element", "body", "phrases", "sides", "depth") if job.get(k) is not None}, "parts": whole})
    doubts, seen = [[] for _ in jobs], []
    for job in jobs:                                              # the pose is a sign for the whole limbs already
        shape = part_split._chosen(job["elements"], job.get("element") or [e["name"] for e in job["elements"] if e.get("role") != "part"][:1])
        with Image.open(job["image"]) as im:
            seen.append((pose or poses)(np.asarray(im.convert("RGBA")), shape[0]["mask"] > 0.5, job["body"]))
    level = part_split.whole_many(first, out_root=out_root / "whole", engine=engine, priority=priority, predictor=predictor,
                                  find=lambda asked, **k: _limbs(asked, (whole_find or part_find.split_many)(asked, **k), trees, doubts, seen))
    work = []
    for job, rows_t, (rows, report), doubt, points in zip(jobs, trees, level, doubts, seen):
        with Image.open(job["image"]) as im:
            rgb = np.asarray(im.convert("RGBA"))
        report.update(parts=[], bend={})
        w = Figure(rgb[..., :3], rows, report, rows_t, points, job)
        w.hand_points = hand or part_find.hand_points
        w.name_sides({d["name"] for d in doubt})
        report["parts"] += doubt
        work.append(w)
    for k, name in enumerate(("limbs", "digits")):
        asks, slots = [], []
        for w in work:
            for parent, parts in w.asks(name):
                asks.append({"image": w.job["image"], "body": w.job["body"], "elements": [{**parent, "mask": parent["mask"].astype(np.float32)}], "parts": parts})
                slots.append((w, parent))
        found = find(asks, out_root / name) if asks else []
        for (w, parent), (got, told) in zip(slots, found):
            if lost := told.get("finders", {}).get("missing"):
                known = w.report.setdefault("finders", {})
                known["missing"] = {**lost, **known.get("missing", {})}
            finds = {}
            for r in got:
                finds.setdefault(r["key"].split(".", 1)[1], []).append(
                    (r["mask"] > 0.5, float(r.get("instance_score") or r["score"]), *[s for s in r.get("signs", ()) if s != engine]))
            w.take(name, parent, finds)
    return [w.finish() for w in work]


def _limbs(asked, found, trees, doubts, seen):
    """Check the first finds before their pixels are shared out: weak or surplus limbs go back to the body, and a hand
    or foot joins the limb of its own kind that it touches, also when another limb's mask had swallowed it."""
    import numpy as np
    import part_joints
    import part_own

    for job, (rows, _), tree, doubt, points in zip(asked, found, trees, doubts, seen):
        specs = {t["name"]: t for t in tree}
        drop, ends = set(), []
        for name, spec in specs.items():
            mine = sorted((r for r in rows if r["key"] == f"p.{name}"), key=lambda r: -_score(r))
            for row in mine:
                row["part"] = row.get("part") or name
                if spec.get("strands"):
                    row.setdefault("strands", spec["strands"])
            if name in ENDS:
                drop |= {id(r) for r in mine}
                ends += [r for r in mine if _score(r) >= part_joints.FIND]
                continue
            if spec["level"] != "limbs" or spec.get("strands") or name == part_own.HEAD:
                continue
            most = spec["count"] * (2 if spec["sided"] else 1)
            # People have a second finder and a good pose: one weak sign is not enough there. Tails are often something else.
            least = part_joints.FIND if job.get("body") == "person" or name == "tail" else LIMB
            joints = [p for n, p in points.items() if _stem(n) in LIMB_POINTS.get(name, ())]
            twins = name == "leg" and _twins(mine, [r["mask"] > 0.5 for r in rows])
            for i, r in enumerate(mine):
                held = twins or _score(r) >= LIMB and part_joints.part_near(r["mask"] > 0.5, [p for p in joints if p[2] >= part_joints.POINT_ALONE], 1)
                why = "the finder is not sure of it" if _score(r) < least and len(r.get("signs", ())) < 2 and not held else \
                    f"{len(mine)} finds where there can be {most}" if i >= most and spec["sided"] else None
                if why:
                    drop.add(id(r))
                    doubt.append({"name": name, "status": "unsure", "why": why, "find": round(_score(r), 2)})
        rows[:] = [r for r in rows if id(r) not in drop]
        limbs = [r for r in rows if r["key"].split(".", 1)[1] in {specs[e]["whole"] for e in ENDS if e in specs}]
        import layer_own
        for e in sorted(ends, key=lambda r: -_score(r)):
            m = e["mask"] > 0.5
            near = layer_own.grow(m, max(3, round(0.004 * np.hypot(*m.shape))))
            word = e["key"].split(".", 1)[1]
            # Every paw passes for a fore and a hind paw, so the leg it hangs from decides, and only if there is one.
            own = limbs if word.endswith("paw") else [r for r in limbs if r["key"] == f"p.{specs[word]['whole']}"]
            meets = [int((near & (r["mask"] > 0.5)).sum()) for r in own]
            if word.endswith("paw") and sum(k > 0 for k in meets) != 1:
                continue
            if not own or not max(meets):
                continue
            keep = own[int(np.argmax(meets))]
            inside = (m & (keep["mask"] > 0.5)).sum() > 0.8 * m.sum()
            for r in limbs:
                # In its limb already: only a limb of the other kind that holds it too gives it up (a fist on the knee).
                if not inside or r["key"] != keep["key"]:
                    r["mask"] = np.where(m, 1.0 if r is keep else 0.0, r["mask"]).astype(np.float32)
    return found


def _twins(legs, seen):
    """True for exactly two finds of like size that both stand where the figure ends: the weaker one is the other leg.
    A fold of a robe, which also passes for a leg at a low score, does not come as a pair of standing feet."""
    import numpy as np
    if len(legs) != 2 or min(map(_score, legs)) < LIMB:
        return False
    masks = [r["mask"] > 0.5 for r in legs]
    rows = np.nonzero(np.any(seen, axis=0).any(1))[0]
    ends = [np.nonzero(m.any(1))[0].max() for m in masks]
    size = [m.sum() for m in masks]
    return bool(min(size) >= 0.5 * max(size) and min(ends) >= rows.max() - 0.12 * np.ptp(rows)
                and (masks[0] & masks[1]).sum() < 0.1 * min(size))


def _score(row):
    return float(row.get("instance_score") or row["score"])


def poses(rgba, mask, body):
    """{point: (x, y, confidence)} of the figure from the keypoints block (CPU); {} for bodies it has no model for."""
    import keypoints
    import part_own

    if body not in SUBJECT:
        return {}
    doc = keypoints.detect(rgba, subject=SUBJECT[body], box=part_own._box(mask), min_confidence=0.05)
    if not doc["subjects"]:
        return {}
    return {k: (v["x"], v["y"], v["confidence"]) for k, v in doc["subjects"][0]["points"].items()}


def _stem(point):
    """Point name without side and number: `l_brow_3` -> `brow`, `r_index_4` -> `index`."""
    p = point[2:] if point[:2] in ("l_", "r_") else point
    return p.rsplit("_", 1)[0] if p.rsplit("_", 1)[-1].isdigit() else p


def _which(masks, joints):
    """The finger each mask is, by the joints in it; None where two fingers claim one mask or one finger two masks."""
    import part_joints
    out = []
    for m in masks:
        hits = {f: sum(part_joints.part_near(m, [(*joints[f"{f}_{j}"][:2], 1.0)], 0) for j in (2, 3, 4)) for f in DIGITS[:5] if f"{f}_4" in joints}
        best = sorted(hits, key=hits.get)[-2:]
        out.append(best[-1] if len(best) == 2 and hits[best[-1]] >= 2 and hits[best[-1]] > hits[best[0]] else None)
    return out if None not in out and len(set(out)) == len(out) else [None] * len(masks)


class Figure:
    """One figure on its way down the tree."""

    def __init__(self, rgb, rows, report, tree, points, job):
        import numpy as np
        import part_joints
        import part_own

        self.rgb, self.rows, self.report, self.tree, self.points, self.job = rgb, rows, report, tree, points, job
        self.figure = rows[0]["name"][:-len(part_own.BODY) - 1]
        ys, xs = np.nonzero(np.any([r["mask"] for r in rows], axis=0))
        self.r = max(2, round(part_own.BAND * float(np.hypot(np.ptp(ys) + 1, np.ptp(xs) + 1))))
        self.edge = part_joints.edges(rgb, self.r)
        self.specs = {t["name"]: t for t in tree}
        self.side = {}                                    # row name -> "_l", "_r", "_1" or ""
        self.limb_of = {}                                 # hand or foot row -> its tree name

    # names -----------------------------------------------------------------------------------------------------------

    def name_sides(self, doubted=()):
        """Sided parts get the subject's own `_l` or `_r` where the pose says so, else they stay numbered."""
        import part_own
        names = {}
        for word, spec in self.specs.items():
            rows = [r for r in self.rows[1:] if part_own.base_word(r["name"]) == word]
            if spec["level"] != "limbs":
                continue
            if not rows and word in doubted:
                continue
            if not rows:
                self.note(word, "not_found", why="hidden, or the finder does not know it here")
                continue
            sides = [(f"_{r['side']}" if r.get("side") in ("l", "r") else self._side_of(r["mask"], word)) if spec["sided"] else "" for r in rows]
            if len(rows) == 2 and spec["count"] == 1 and sorted(sides) in (["", "_l"], ["", "_r"]):
                sides = [s or ("_r" if "_l" in sides else "_l") for s in sides]      # one of each: the other one is known too
            for r, s in zip(rows, sides):
                if s and sides.count(s) == 1:
                    names[r["name"]] = f"{word}{s}"
                self.side[names.get(r["name"], r["name"])] = s if s and sides.count(s) == 1 else r["name"][len(word):]
                self.note(names.get(r["name"], r["name"]), "found", find=round(float(r.get("instance_score") or r["score"]), 2))
        for r in self.rows:
            for key in ("name", "parent", "stratum_of"):
                r[key] = names.get(r.get(key), r.get(key))

    def _side_of(self, mask, word):
        import layer_own
        stems = LIMB_POINTS.get(word)
        if not stems or self.job["body"] == "robot":        # on ten exact robots the pose had left and right wrong 7 times of 11
            return ""
        near, (h, w) = layer_own.grow(mask, self.r), mask.shape
        total = {"l": 0.0, "r": 0.0}
        for p, (x, y, c) in self.points.items():
            if p[:2] in ("l_", "r_") and p[2:] in stems and 0 <= x < w and 0 <= y < h and near[int(y), int(x)]:
                total[p[0]] += c
        best = max(total, key=total.get)
        return f"_{best}" if total[best] >= max(SIDE_SURE, 2 * min(total.values())) else ""

    def note(self, name, status, **facts):
        self.report["parts"].append({"name": name, "status": status, **{k: v for k, v in facts.items() if v is not None}})

    def pick(self, *stems, side=None):
        return [p for n, p in self.points.items() if _stem(n) in stems and (side not in ("_l", "_r") or n[:2] == side[1] + "_")]

    # what to ask -----------------------------------------------------------------------------------------------------

    def pieces(self, limb):
        """Tree rows that together make up `limb`, from the body outwards."""
        return [t for t in self.tree if t["whole"] == limb and t["level"] == "joints"]

    def asks(self, level):
        import part_own
        out = []
        for row in self.rows[1:]:
            if level == "digits":
                kids = [t for t in self.tree if t["parent"] == self.limb_of.get(row["name"]) and t["level"] == "fine"]
                phrases = {"finger" if t["name"] in DIGITS[1:5] else t["name"]: t["phrases"] for t in kids}
            else:
                word = part_own.base_word(row["name"])
                kids = [t for t in self.tree if t["parent"] == part_own.HEAD and t["level"] == "fine"] if word == part_own.HEAD else self.pieces(word)
                phrases = {t["name"]: t["phrases"] for t in kids}
            if phrases:
                out.append((row, phrases))
        return out

    # answers ---------------------------------------------------------------------------------------------------------

    def take(self, level, row, finds):
        import part_own
        if level == "digits":
            self.take_digits(row, finds)
        elif part_own.base_word(row["name"]) == part_own.HEAD:
            self.take_face(row, finds)
        else:
            self.take_limb(row, finds)

    def take_limb(self, row, finds):
        import layer_own
        import numpy as np
        import part_joints
        import part_own

        word = part_own.base_word(row["name"])
        side = self.side.get(row["name"], row["name"][len(word):])
        upper, lower, end = (self.pieces(word) + [None] * 3)[:3]
        limb = row["mask"]
        near = layer_own.grow(limb, self.r)

        def here(*stems):
            h, w = limb.shape
            return [p for p in self.pick(*stems, side=side) if 0 <= p[0] < w and 0 <= p[1] < h and near[int(p[1]), int(p[0])]]

        root = [p for p in here(self.specs[word]["joint"]) if p[2] >= part_joints.POINT_ALONE]
        if root and SUBJECT.get(self.job["body"]) == "person":
            # An arm laid over the chest touches the body with its hand too: a sure shoulder says which end is the root.
            (x, y, _), old = max(root, key=lambda p: p[2]), row["joint"]
            if old is None or np.hypot(old["x"] - x, old["y"] - y) > 0.35 * np.hypot(*np.ptp(np.argwhere(limb), axis=0)):
                row["joint"] = {"x": round(float(x), 1), "y": round(float(y), 1), "contact_px": 0, "from": "pose"}
        if row["joint"] is None:
            for t in filter(None, (upper, lower, end)):
                self.note(t["name"] + side, "joined", why="the limb has no clear joint to the body", **{"in": row["name"]})
            return
        way = part_joints.along(limb, (row["joint"]["x"], row["joint"]["y"]))
        tip = mid = None
        if end:
            tip, facts = part_joints.cut_end(limb, way, self.edge, finds.get(end["name"], []), here("wrist", "hand_wrist") if end["name"] == "hand"
                                             else here("ankle"), here(*TIPS.get(end["name"], ())), self.r)
            if facts["status"] == "not_found" and self._leaves(limb, way):
                facts = {"status": "not_visible", "why": "the limb leaves the picture"}
            self.note(end["name"] + side, facts.pop("status"), **facts, **({} if tip is not None else {"in": row["name"]}))
        if upper and lower and SUBJECT.get(self.job["body"]) != "person":
            for t in (upper, lower):
                self.note(t["name"] + side, "joined", why="there is no sure sign for an elbow or knee on this body", **{"in": row["name"]})
        elif upper and lower:
            mid, facts = part_joints.cut_middle(self.rgb, limb, tip, way, self.edge, finds.get(upper["name"], []), finds.get(lower["name"], []),
                                                here(lower["joint"]), self.r)
            status = facts.pop("status")
            for t in (upper, lower):
                self.note(t["name"] + side, status, **facts, **({} if mid is not None else {"in": row["name"]}))
        none = np.zeros(limb.shape, bool)
        parts, parents = [], {}
        if mid is not None:
            parts.append({"name": lower["name"], "mask": mid & ~(none if tip is None else tip)})
        if tip is not None:
            parts.append({"name": end["name"], "mask": tip})
            parents[end["name"]] = lower["name"] if mid is not None else None
        if parts:
            self.replace(row, parts, parents, rest=(upper["name"] if mid is not None else word) + side, suffix=side, limb=True)
            if tip is not None:
                self.limb_of[end["name"] + side] = end["name"]

    def _leaves(self, limb, way):
        """True when the free end of the limb lies on the picture's border."""
        import numpy as np
        far = np.isfinite(way) & (way >= 0.9 * way[np.isfinite(way)].max())
        rim = far[:2].sum() + far[-2:].sum() + far[:, :2].sum() + far[:, -2:].sum()
        return bool(rim > 0.02 * far.sum())

    def take_face(self, row, finds):
        import part_joints
        import part_own

        head, cands = row["mask"], []
        for name, got in finds.items():
            cands += [{"name": name, "mask": m & head, "score": s} for m, s, *_ in got if (m & head).any()]
        clash = part_joints.one_name(cands)
        keep = []
        for name in [t["name"] for t in self.tree if t["parent"] == "head" and t["level"] == "fine"]:
            if self.specs[name].get("strands") == "lines":
                self.note(name, "joined", why="single lines are not cut out; they move with the head", **{"in": row["name"]})
                continue
            spec, mine = self.specs[name], [(i, c) for i, c in enumerate(cands) if c["name"] == name]
            if not mine:
                self.note(name, "not_found", why="hidden, or the finder does not know it here", **{"in": row["name"]})
                continue
            good, bad = [], []
            for i, c in mine:
                points = self.pick(*FACE_POINTS.get(name, ()))
                facts = {"status": "unsure", "why": clash[i], "find": round(c["score"], 2)} if i in clash else part_joints.face_part(self.rgb, c["mask"], c["score"], points)
                (good if facts["status"] == "found" else bad).append((c, facts))
            most = spec["count"] * (2 if spec["sided"] else 1)
            if len(good) > most:
                bad += [(c, {**f, "status": "unsure", "why": f"{len(good)} finds where there can be {most}"}) for c, f in good]
                good = []
            sides = self._face_sides([c["mask"] for c, _ in good], name) if spec["sided"] else [""] * len(good)
            for (c, f), s in zip(good, sides):
                keep.append({"name": name + s, "mask": c["mask"]})
                self.note(name + s, f.pop("status"), **f)
            for c, f in bad[:max(0, most - len(good))]:
                self.note(name, f.pop("status"), **f, **{"in": row["name"]})
        if keep:
            self.replace(row, keep, {}, rest=row["name"], suffix="")

    def _face_sides(self, masks, name):
        import numpy as np
        import part_joints

        out = []
        for m in masks:
            hit = {s for s in "lr" if part_joints.part_near(m, [p for n, p in self.points.items() if n[:2] == s + "_" and _stem(n) in FACE_POINTS.get(name, ())], 2)}
            out.append(f"_{hit.pop()}" if len(hit) == 1 else None)
        l, r = self.points.get("l_eye"), self.points.get("r_eye")
        if len(masks) == 2 and None in out and l and r and min(l[2], r[2]) >= part_joints.POINT:
            at = [np.argwhere(m).mean(0)[::-1] for m in masks]
            along = [float(np.dot(p, (l[0] - r[0], l[1] - r[1]))) for p in at]
            out = ["_l", "_r"] if along[0] > along[1] else ["_r", "_l"]
        if None in out or len(set(out)) < len(out):
            out = [f"_{i}" for i in range(1, len(masks) + 1)] if len(masks) > 1 else [""]
        return out

    def take_digits(self, row, finds):
        import part_joints

        word, side = self.limb_of[row["name"]], self.side_of_piece(row["name"])
        keep, joints, sure, facts = [], {}, False, {"why": "it is not known which hand it is"}
        if word == "hand" and side in ("_l", "_r"):
            joints, facts = self.hand_points(self.rgb, row["mask"], side[1], self.points)
            sure = facts["sure"]
            # The verdict is about the whole hand; single scores of the second model are low even where it is right.
            joints = {n[2:]: (x, y, 1.0 if sure else c) for n, (x, y, c) in joints.items()}
        finds = {n: [(f[0], f[1]) for f in got] for n, got in finds.items()}
        if word == "hand" and not sure:
            for f in DIGITS[:5]:
                self.note(f + side, "joined", why=f"the hand stays whole: {facts['why']}", **{"in": row["name"]})
            finds = {}
        # A thumb is a finger too: where both names meet, the thumb keeps it if it is sure enough, else it is a finger.
        thumbs = [m for m, s in finds.get("thumb", ()) if s >= part_joints.FIND_FACE]
        if "finger" in finds:
            finds["finger"] = [(m, s) for m, s in finds["finger"] if not any((m & t).sum() > 0.5 * min(m.sum(), t.sum()) for t in thumbs)]
        for name, got in finds.items():
            most = (5 - len(thumbs)) if name == "finger" else next(t["count"] for t in self.tree if t["name"] == name)
            points = [p for n, p in joints.items() if sure and _stem(n) in (TIPS["hand"][:4] if name == "finger" else (name,)) and n[-1:] in "34"]
            good, why = [], None
            for m, s in got:
                f = part_joints.face_part(self.rgb, m & row["mask"], s, points) if (m & row["mask"]).any() else {"status": "unsure"}
                if f["status"] == "found":
                    good.append((m & row["mask"], f))
                else:
                    why = why or f
            if len(good) > most:
                why, good = {"status": "unsure", "why": f"{len(good)} finds where there can be {most}"}, []
            called = _which([m for m, _ in good], joints) if name == "finger" and sure else [None] * len(good)
            for i, ((m, f), which) in enumerate(zip(good, called), 1):
                n = f"{which}{side}" if which else f"{name}{side}" if most == 1 else f"{name}{side}_{i}"
                keep.append({"name": n, "mask": m})
                self.note(n, f.pop("status"), **f)
            if not good:
                why = why or {"status": "joined", "why": "the finder saw none apart"}
                self.note(name + side, why.pop("status"), **why, **{"in": row["name"]})
        if word == "hand" and sure and not any(k["name"] != f"thumb{side}" for k in keep):
            cut, refused = part_joints.fingers_by_points(self.rgb, row["mask"], joints, self.r)
            keep = [{"name": f + side, "mask": m} for f, m, _ in cut] or keep
            for f, _, facts in cut:
                self.note(f + side, "found", **facts)
            for f, why in refused.items():
                self.note(f + side, "too_small" if why.endswith("across") else "joined", why=why, **{"in": row["name"]})
        if keep:
            toes = [k for k in keep if "toe" in k["name"]]
            parents = {k["name"]: t["name"] for k in keep if "claw" in k["name"] for t in toes if (k["mask"] & t["mask"]).sum() > 0.5 * k["mask"].sum()}
            self.replace(row, keep, parents, rest=row["name"], suffix="")
        else:
            stems = TIPS.get(word, ())
            bend = {n: [round(x, 1), round(y, 1), round(c, 2)] for n, (x, y, c) in ({f"{side[1]}_{n}": p for n, p in joints.items()} if sure else self.points).items()
                    if _stem(n) in stems and part_joints.part_near(row["mask"], [(x, y, c)], 1)}
            if bend:
                self.report["bend"][row["name"]] = bend

    def side_of_piece(self, name):
        return name[len(self.limb_of[name]):]

    # rows ------------------------------------------------------------------------------------------------------------

    def replace(self, row, parts, parents, *, rest, suffix, limb=False):
        """Put the pieces of `row` in its place; what is left of it goes on as `rest`."""
        import numpy as np
        import part_joints
        import part_own

        got, _ = part_own.own_parts(self.rgb, row["mask"], parts, name=row["name"], parents=parents, tips=False)
        core, new = got[0], got[1:]
        for r in new:                                            # a cut turns about its middle, a face part about its own
            up = next(o["mask"] for o in got if o["name"] == r["parent"])
            middle = part_own.base_word(r["name"]) in CENTRED
            at = np.argwhere(r["mask"] if middle else part_joints.border(r["mask"], r["mask"] | up))
            if len(at):
                y, x = at.mean(0)
                r["joint"] = {"x": round(float(x), 1), "y": round(float(y), 1), "contact_px": len(at), "from": "centre" if middle else "cut"}
                if not middle:                                   # the parent keeps the piece's pixels this far, under it
                    r["joint"]["under_px"] = round(float(np.hypot(*np.ptp(at, axis=0))) / 2, 1)
        full = {core["name"]: rest, **{r["name"]: r["name"] + suffix for r in new}}
        core = {**row, "mask": core["mask"], "name": rest}
        new = [{**r, "name": full[r["name"]], "parent": full[r["parent"]], "score": 1.0} for r in new]
        rows = [core] + new
        for other in self.rows:                                  # what hung from the limb hangs from the piece it touches
            if limb and other["parent"] == row["name"]:
                other["parent"] = min(rows, key=lambda r: _distance(r["mask"], other["joint"]))["name"] if other["joint"] else rest
        i = next(k for k, r in enumerate(self.rows) if r is row)
        self.rows[i:i + 1] = rows
        if rest != row["name"]:
            self.side[rest] = suffix

    def finish(self):
        import part_own
        for r in self.rows:
            r["area"], r["box"] = int(r["mask"].sum()), part_own._box(r["mask"])
        for r in self.rows:
            r["moves"] = part_own._followers(r, self.rows)
        self.report["points"] = {n: [round(float(v), 3) for v in p] for n, p in self.points.items() if not n[-1].isdigit()}
        return self.rows, self.report


def _distance(mask, joint):
    import numpy as np
    ys, xs = np.nonzero(mask)
    return float(np.hypot(ys - joint["y"], xs - joint["x"]).min()) if len(ys) else float("inf")
