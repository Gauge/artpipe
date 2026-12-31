"""What belongs together: a row without pixels between a whole and its pieces, found by measurement.

A door taken apart into planks, hinges and a window was itself found as one outline: that outline is the door. Every member can
still be taken alone; no pixel changes hands."""
import numpy as np

import layer_own

IN = .75             # least share of a row that lies in an outline, for it to be a piece of it
FULL = .8            # least overlap of an outline with all its pieces together
SEEN = .5            # least score of an outline no caller asked for
SAME = .85           # overlap from which two outlines are one


def regroup(parts, within):
    """Restore the group links of an earlier proposal without changing its other links."""
    for p in parts:
        p.update(within.get(p["name"], {}))
    while empty := [p for p in parts if p.get("found") == "group" and not any(p["name"] in (q.get("parent"), q.get("of")) for q in parts)]:
        parts[:] = [p for p in parts if not any(p is e for e in empty)]


def groups(rows, parts, finds):
    """Add container rows to `parts` (the tree's list), in place. `finds` are outlines ({"word", "score", "mask"}) no row
    holds as such. A container has `found` "group", its members name it as `of` and, where they lay on nothing nearer
    within it, as `parent`. Returns the containers."""
    nodes = _Nodes(rows, parts)
    for find in _distinct(finds):
        members = nodes.filled(find)
        if members:
            nodes.add(find["word"], members, find["called"])
    return nodes.made


class _Nodes:
    """The tree's rows by name, with the pixels each holds together with all below it."""

    def __init__(self, rows, parts):
        self.parts, self.by_name, self.made = parts, {p["name"]: p for p in parts}, []
        self.rows = {r["name"]: r for r in rows if r.get("role") not in ("shadow", "reflection")}
        self.names = list(self.rows)
        self.owner = np.full(next(iter(self.rows.values()))["mask"].shape, -1, np.int32) if self.rows else None
        self.boxes, self.area = {}, {}
        for k, (name, row) in enumerate(self.rows.items()):
            at = row.get("box")
            x0, y0, x1, y1 = at if at is not None else layer_own.box(row["mask"])
            win = np.s_[y0:y1, x0:x1]
            mask = row["mask"][win]
            self.owner[win][mask] = k
            self.boxes[name] = x0, y0, x1, y1
            self.area[name] = int(np.count_nonzero(mask))
        self.known = {}

    def up(self, name):
        part = self.by_name[name]
        return next((part[k] for k in ("parent", "of", "stratum_of") if part.get(k) in self.by_name and part[k] != name), None)

    def chain(self, name):
        out = []
        while name is not None and name not in out:
            out.append(name)
            name = self.up(name)
        return out

    def below(self, name):
        if not self.known:
            for n in self.names:
                for above in self.chain(n):
                    self.known.setdefault(above, set()).add(n)
        return self.known.get(name, set())

    def size(self, node):
        return sum(self.area[n] for n in self.below(node["name"]))

    def mask(self, name, within=np.s_[:, :]):
        below = self.below(name)
        table = np.array([*(n in below for n in self.names), False])       # the last one stands for no owner
        return table[self.owner[within]]

    def filled(self, find):
        """Rows that make up an outline, or None: at least two, none the whole of it, and not all that a node already holds."""
        inside = np.bincount(self.owner[find["mask"] & (self.owner >= 0)], minlength=len(self.names))
        size = int(np.count_nonzero(find["mask"]))
        inner = {n for k, n in enumerate(self.names) if inside[k] >= IN*self.area[n]}
        held, both = [self.area[n] for n in inner], sum(int(inside[k]) for k, n in enumerate(self.names) if n in inner)
        if len(inner) < 2 or both < FULL*(sum(held)+size-both) or max(held) > SAME*size:
            return None
        return self.free(inner)

    def free(self, inner):
        """`inner` without what lies on another member, or None where a node is already just that or the set cuts one."""
        for name in {a for n in inner for a in self.chain(n)}:
            below = self.below(name)
            both = below & inner
            if both == below == inner or len(below) > 1 and below <= inner and len(below) >= SAME*len(inner) and sum(
                    self.area[n] for n in below) >= SAME*sum(self.area[n] for n in inner):
                return None
            if name not in self.rows and both and both != below and both != inner:
                return None                             # it would cut a group
        # A container that lies in it whole goes in as one.
        whole = {n for n in self.by_name if n not in self.rows and (b := self.below(n)) and b < inner}
        every = inner | whole
        return [n for n in sorted(every) if not any(a in every for a in self.chain(n)[1:])]

    def add(self, word, members, called=None):
        members = list(dict.fromkeys(members))
        if len(members) < 2:
            return
        above = [self.chain(n)[1:] for n in members]
        common = next((a for a in above[0] if all(a in c for c in above[1:])), None)
        base = called if called and called not in self.by_name else layer_own.named(f"{layer_own.named(word)}_group")
        name = next(n for n in (base, *(f"{base}_{k}" for k in range(2, 999))) if n not in self.by_name)
        rows = [self.rows[n] for m in members for n in self.below(m)]
        boxes = [self.boxes[r["name"]] for r in rows]
        role = {self.by_name[m].get("role") for m in members}
        part = dict(name=name, parent=common, of=common, role=role.pop() if len(role) == 1 else "object", over=[], found="group",
                    say=f"{word}: {len(members)} pieces that belong together ({', '.join(members[:6])}{' and others' if len(members) > 6 else ''})",
                    box=[min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)],
                    area=sum(self.area[r["name"]] for r in rows),
                    depth=[min(r["depth"][0] for r in rows), max(r["depth"][1] for r in rows)])
        if common is None:
            part.pop("of")
        for m in members:
            self.by_name[m].update(parent=name, of=name)
        self.known = {}
        self.parts.append(part)
        self.by_name[name] = part
        self.made.append(dict(part, word=word, members=members))


def _distinct(finds):
    """Outlines that are not one row's own, the surest of alike ones, small ones first."""
    kept = []
    for f in sorted(finds, key=lambda f: -f["score"]):
        mask = layer_own.above(f["mask"])
        if f["score"] < SEEN and f.get("source") != "caller" or not mask.any():
            continue
        size, at = int(np.count_nonzero(mask)), layer_own.box(mask)
        if any(min(size, k["size"]) >= SAME*max(size, k["size"]) and np.count_nonzero(mask & k["mask"]) >= SAME*max(size, k["size"]) for k in kept):
            continue
        kept.append(dict(word=f["word"], called=f.get("called"), score=f["score"], mask=mask, size=size, box=at))
    return sorted(kept, key=lambda k: k["size"])
