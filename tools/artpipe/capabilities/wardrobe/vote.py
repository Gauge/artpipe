"""Several passes over the same pictures, one list: the model's answer changes from pass to pass, what most of them say counts."""
import re

import numpy as np

from .plan import lined_up, placed, role

SAME = .4           # share of both marks together that two passes must have in common to mean one thing
ALONE = .5          # a thing only one pass saw stays when more than this share of its place belongs to nothing else


def size(got):
    return sum(int(m.sum()) for m in got.values())


def common(a, b):
    """how much two marks {view: mask} are one"""
    both = sum(int((m & b[v]).sum()) for v, m in a.items() if v in b)
    return both / max(1, size(a) + size(b) - both)


def groups(passes):
    """[{pass: id}]: the entries of different passes that mean one thing, by their place in the pictures. Without a mark the type and the role say it."""
    out, by = [], [{x["id"]: x for x in rows} for rows, _ in passes]
    def like(k, n, g):
        got = [common(passes[k][1][n], passes[j][1][m]) for j, m in g.items() if n in passes[k][1] and m in passes[j][1]]
        if got:
            return max(got)
        x = by[k][n]
        return SAME if any((x["type"], role(x), x.get("half")) == (y["type"], role(y), y.get("half")) for j, m in g.items() for y in [by[j][m]]) else 0
    for k, (rows, _) in enumerate(passes):
        pairs = sorted(((like(k, x["id"], g), i, x["id"]) for x in rows for i, g in enumerate(out)), key=lambda p: -p[0])
        done = {}
        for much, i, n in pairs:
            if much >= SAME and n not in done and i not in done.values():
                done[n] = i
        for x in rows:
            if x["id"] in done:
                out[done[x["id"]]][k] = x["id"]
            else:
                out.append({k: x["id"]})
    return out


def voted(passes, asked=None):
    """(rows, marks, notes, names) of [(rows, marks {id: {view: mask}})]; names tells for each pass how its ids are called in the joined list. An entry counts when more than half of the passes have it, or when it alone explains its place.
    Its mark is what at least half of those passes gave it; where two entries still meet, the surer and then the smaller one keeps the place,
    and one that too few passes have gets only what is left over.
    asked: {id: (row, marks, the thing that has its place)} of those that would be left out -> {id: "own", "part" or None}. The vote alone loses a shirt that two passes took for the front of the coat"""
    if len(passes) == 1:
        return passes[0][0], passes[0][1], [], [{x["id"]: x["id"] for x in passes[0][0]}]
    found, notes = groups(passes), []
    many = [g for g in found if len(g) > len(passes) / 2]
    def taken(those):
        held = {}
        for g in those:
            for k, n in g.items():
                for a, m in passes[k][1].get(n, {}).items():
                    held[a] = held.get(a, m & False) | m
        return held

    def best(g):                                                     # (its id, its row, its marks) in the pass that shows most of it
        k, n = max(g.items(), key=lambda p: size(passes[p[0]][1].get(p[1], {})))
        return n, next(x for x in passes[k][0] if x["id"] == n), passes[k][1].get(n, {})

    def alone_there(got, held):
        return bool(got) and sum(int((m & ~held.get(a, m & False)).sum()) for a, m in got.items()) > ALONE * size(got)
    held, few, what = taken(many), {}, {}
    for i, g in enumerate(found):
        n, x, got = best(g)
        if g not in many and got and x["type"] not in ("hair", "beard") and not alone_there(got, held):
            lies = {c: sum(int((m & passes[k][1].get(o, {}).get(a, m & False)).sum()) for k, o in h.items() for a, m in got.items()) / len(h) for c, h in enumerate(many)}
            on = max(lies, key=lies.get, default=None)
            few[f"{n}.{i}"] = (x, got, best(many[on])[1] if on is not None else None)
    if few and asked:
        what = {int(n.rpartition(".")[2]): v for n, v in asked(few).items()}
        many = [g for i, g in enumerate(found) if g in many or what.get(i) == "own"]
        held = taken(many)
    keep = list(many)
    for i, g in enumerate(found):
        n, x, got = best(g)
        name = x["name"]
        if g in many:
            if what.get(i) == "own":
                notes.append(f"{n} ({name}): seen in {len(g)} of {len(passes)} passes only, asked once more it is a thing of its own")
            continue
        if alone_there(got, held):
            keep.append(g)
            notes.append(f"{n} ({name}): seen in {len(g)} of {len(passes)} passes only, kept because nothing else explains its place")
        else:
            said = next((v[2] for k, v in few.items() if k == f"{n}.{i}" and v[2]), None)
            why = f"left out: asked once more it is a part of {said['id']}" if said and what.get(i) == "part" else \
                f"left out, but nobody knows whether it is a thing of its own: look at {said['id']} in the pictures, add a row by hand if it is" if said else "left out"
            notes.append(f"{n} ({name}): seen in {len(g)} of {len(passes)} passes only, {why}")
    lead = max(range(len(passes)), key=lambda k: (sum(k in g for g in keep), -sum(k in g for g in found if g not in keep), -k))      # its words and its order count
    source = {i: (lead if lead in g else min(g)) for i, g in enumerate(keep)}
    rows, ids = [], {}
    for x in passes[lead][0]:
        if (i := next((i for i, g in enumerate(keep) if g.get(lead) == x["id"]), None)) is not None:
            rows.append(x)
            ids[i] = x["id"]
    for i, g in enumerate(keep):
        if i in ids:
            continue
        k = source[i]
        x, n = next(x for x in passes[k][0] if x["id"] == g[k]), 2
        while x["id"] in ids.values():
            x, n = x | {"id": f"{g[k]}_{n}"}, n + 1
        order = [y["id"] for y in passes[k][0]]                      # it goes in front of the first thing it lay on in its own pass
        under = next((ids[j] for y in order[order.index(g[k]) + 1:] for j, h in enumerate(keep) if h.get(k) == y and j in ids), None)
        ids[i] = x["id"]
        rows = placed(rows, [x | {"over": under}])
    by = [{x["id"]: x for x in p[0]} for p in passes]
    ids_in = lambda k, i, what, j: keep[j][k] in (by[k][keep[i][k]].get(what) or ())
    where = {x["id"]: next(i for i, n in ids.items() if n == x["id"]) for x in rows}
    for r, x in enumerate(rows):
        i, on = where[x["id"]], x.get("hangs_on")
        over = lambda j: sum((ids_in(k, i, "lies_over", j)) - (ids_in(k, j, "lies_over", i)) for k in keep[i] if k in keep[j])
        rows[r] = x | {"lies_over": sorted(ids[j] for j in ids if j != i and over(j) > 0), "hangs_on": next((ids[j] for j, h in enumerate(keep) if on and h.get(source[i]) == on), None),
                       "less": [ids[j] for j, h in enumerate(keep) if h.get(source[i]) in (x.get("less") or ())]}
    at = [{x["id"]: r for r, x in enumerate(p[0])} for p in passes]
    def first(i, j):                                                 # in how many passes i comes off before j, less those that say the opposite
        return sum(1 if at[k][keep[i][k]] < at[k][keep[j][k]] else -1 for k in keep[i] if k in keep[j])
    pairs = [(i, j) for i in where.values() for j in where.values() if i != j and first(i, j) > 0]
    both = lambda i, j: sum(k in keep[j] for k in keep[i])
    pairs.sort(key=lambda p: (-(both(*p) + first(*p)), -first(*p)))  # most passes for it first; without a majority the order of the leading pass stays
    line = lined_up(list(where.values()), pairs)
    rows.sort(key=lambda x: line.index(where[x["id"]]))
    share, marks, alone = {}, {}, {ids[i] for i, g in enumerate(keep) if g not in many}
    for i, g in enumerate(keep):
        got = [passes[k][1][n] for k, n in g.items() if n in passes[k][1]]
        for a in {a for m in got for a in m}:
            share[ids[i], a] = sum(m[a].astype(float) for m in got if a in m) / len(got)
    for a in {a for _, a in share}:
        here = {n: s for (n, b), s in share.items() if b == a}
        order = sorted(here, key=lambda n: (n in alone, int((here[n] >= .5).sum())))
        best, owner = np.zeros(next(iter(here.values())).shape), np.full(next(iter(here.values())).shape, -1)
        for j, n in enumerate(order):
            wins = (here[n] >= .5) & (here[n] > best) & ((owner < 0) | (n not in alone))
            owner[wins], best[wins] = j, here[n][wins]
        for j, n in enumerate(order):
            if (owner == j).any():
                marks.setdefault(n, {})[a] = owner == j
    return rows, marks, notes, [{g[k]: ids[i] for i, g in enumerate(keep) if k in g} for k in range(len(passes))]


def renamed(text, names):
    """a note of one pass with the ids of the joined list, where it speaks of things by their id"""
    return re.sub(r"^\w+(?: and \w+(?= cannot))?|(?<=the mark of )\w+", lambda m: " and ".join(names.get(n, n) for n in m[0].split(" and ")), text)
