"""The pieces of one person or thing lie together in the stack, so that it can be moved as a whole.

Only two pieces that touch or cover each other bind the order between them. Among all orders that keep these pairs,
`together` takes one with the fewest runs: a run is a stretch of the stack that holds pieces of one thing and nothing
else. A thing needs more than one run only when something lies over one of its pieces and under another, like a table
between a hand and the legs. `runs` lists them and names what lies between, and where."""

from __future__ import annotations

import heapq

LOOK = 1500      # settled states looked at before the rest is laid greedily


def _merge_rows(rows):
    """Merge rows by name, keeping the first non-empty parent, figure and role so later partial rows never clobber them."""
    by_name = {}
    for r in rows:
        name = r.get("name")
        if not name:
            continue
        cur = by_name.get(name)
        if cur is None:
            by_name[name] = dict(r)
        else:
            for k in ("parent", "figure", "role"):
                if r.get(k) and not cur.get(k):
                    cur[k] = r[k]
    return by_name


def things(rows):
    """Name of the person or thing each row belongs to: its highest parent that is no surface. Parents forming a ring
    share one canonical name. `rows` need `name`, and `parent` (or `figure`) and `role` where they have them."""
    by_name = _merge_rows(rows)
    out = {}
    for name in by_name:
        trail, seen, at = [name], {name: 0}, name
        while at in by_name:
            up = by_name[at].get("parent") or by_name[at].get("figure")
            if not up or by_name.get(up, {}).get("role") in ("scene", "background"):
                break
            if up in seen:
                at = min(trail[seen[up]:])       # one canonical name for the whole ring
                break
            seen[up] = len(trail)
            trail.append(up)
            at = up
        out[name] = at
    return out


def _parents(rows):
    """Direct non-surface parent of each row, used to keep smaller nested things together inside a run."""
    by_name = _merge_rows(rows)
    out = {}
    for name, r in by_name.items():
        up = r.get("parent") or r.get("figure")
        if up and up != name and by_name.get(up, {}).get("role") not in ("scene", "background"):
            out[name] = up
    return out


def _under(names, pairs):
    """For each name (as a bit) the set of names that must lie below it. A pair that would close a ring is left out."""
    n = len(names)
    bit = {name: k for k, name in enumerate(names)}
    under = [0] * n
    reach = [1 << k for k in range(n)]
    for front, behind in pairs:
        f, b = bit.get(front), bit.get(behind)
        if f is None or b is None or f == b or (under[f] >> b & 1) or (reach[b] >> f & 1):
            continue
        under[f] |= 1 << b
        add = reach[b]
        if add & ~reach[f]:
            reach[f] |= add
            for a in range(n):
                if reach[a] >> f & 1:
                    reach[a] |= add
    return under


def _nest_run(run, pairs, parents, root):
    """Within one run of `root`, keep pieces of each smaller nested thing (box, tray) together at zero extra runs."""
    if len(run) <= 2:
        return run
    sub = {}
    for n in run:
        at, seen = n, {n}
        while parents.get(at) and parents[at] != root and parents[at] not in seen:
            at = parents[at]
            seen.add(at)
        sub[n] = at
    if len(set(sub.values())) in (1, len(run)):
        return run
    inside = set(run)
    local = [(f, b) for f, b in pairs if f in inside and b in inside]
    ordered = together(run, sub, local)
    out, chunk, last = [], [], None
    for n in ordered:
        k = sub[n]
        if k != last and chunk:
            out.extend(_nest_run(chunk, local, parents, last))
            chunk = []
        chunk.append(n)
        last = k
    if chunk:
        out.extend(_nest_run(chunk, local, parents, last))
    return out


def together(names, thing, pairs, *, parents=None):
    """`names` (back to front) in an order that keeps all `pairs` (front, behind) and has the fewest runs. Where nothing
    binds, the given order decides. When `parents` is given, smaller nested things stay together inside each run."""
    names = list(names)
    if len(names) <= 1:
        return names
    under, groups = _under(names, pairs), {}
    for k, n in enumerate(names):
        groups.setdefault(thing.get(n, n), []).append(k)
    roots = list(groups.keys())
    groups = list(groups.values())
    masks = [sum(1 << k for k in g) for g in groups]
    everything = (1 << len(names)) - 1

    def take(done, g):
        """All pieces of a thing that can lie on `done` in one run."""
        run, now, grew = [], done, True
        while grew:
            grew = False
            for k in groups[g]:
                if not (now >> k & 1) and not (under[k] & ~now):
                    run.append(k)
                    now |= 1 << k
                    grew = True
        return run, now

    def settle(done, path):
        """Lay every thing that can be laid whole: that never costs a split. Returns what is left to choose from."""
        while True:
            choice = []
            for g, mask in enumerate(masks):
                if mask & ~done:
                    run, now = take(done, g)
                    if run and not (mask & ~now):
                        path, done = (path, (g, run)), now
                        break
                    if run:
                        choice.append((g, run, now))
            else:
                return done, path, choice

    count = 0
    start = settle(0, None)
    # Admissible A* priority: splits + (1 if not done else 0). Total runs = len(groups) + splits.
    heap = [(int(start[0] != everything), -start[0].bit_count(), 0, 0, *start)]
    seen = {start[0]}
    looked = 1
    while True:
        _, _, _, splits, done, path, choice = heapq.heappop(heap)
        if done == everything:
            break
        if looked > LOOK:                # too many states: finish greedily taking the largest run each step
            heap, choice = [], [max(choice, key=lambda c: len(c[1]))]
        for g, run, now in choice:
            looked += 1
            now, way, more = settle(now, (path, (g, run)))
            if now in seen and looked <= LOOK:
                continue
            seen.add(now)
            count += 1
            nxt = splits + 1
            heapq.heappush(heap, (nxt + int(now != everything), -now.bit_count(), count, nxt, now, way, more))
    laid = []
    while path:
        path, item = path
        laid.append(item)
    laid.reverse()
    out = []
    for g, run in laid:
        chunk = [names[k] for k in run]
        out.extend(_nest_run(chunk, pairs, parents, roots[g]) if parents else chunk)
    return out


def runs(names, thing, pairs, places=None):
    """The runs of each thing that has more than one: `[{"thing", "runs": [[names], ..], "between": [{"piece", "over",
    "under", "at"}]}]`, back to front. `between` names what holds two neighbouring runs apart: `piece` lies over `over`
    and under `under`; `at` is the box where it touches the lower one, from `places` {(front, behind): box}."""
    names, places = list(names), places or {}
    pos = {n: i for i, n in enumerate(names)}
    found, last = {}, None
    for n in names:
        t = thing.get(n, n)
        if t != last:
            found.setdefault(t, []).append([])
        found[t][-1].append(n)
        last = t
    above, below = {}, {}
    for front, behind in pairs:
        above.setdefault(behind, []).append(front)
        below.setdefault(front, []).append(behind)
    out = []
    for t, parts in found.items():
        if len(parts) < 2:
            continue
        between = []
        for idx, (low, high) in enumerate(zip(parts, parts[1:])):
            ordered_low = [*low, *(n for q in reversed(parts[:idx]) for n in q)]
            lower, upper = set(ordered_low), set(high)
            way = {n: None for n in ordered_low}
            todo, hit = list(ordered_low), None
            while todo and hit is None:
                at = todo.pop(0)
                for up in above.get(at, ()):
                    if up in way or (up in upper and at in lower):
                        continue
                    way[up] = at
                    if up in upper:
                        hit = up
                        break
                    if thing.get(up, up) != t:
                        todo.append(up)
            if hit is not None:
                chain = [hit]
                while way[chain[-1]] is not None:
                    chain.append(way[chain[-1]])
                chain.reverse()
                between.append({"piece": chain[1], "over": chain[0], "under": hit, "at": places.get((chain[1], chain[0])),
                                **({"through": chain[2:-1]} if len(chain) > 3 else {})})
                continue
            # Interlocking other thing: one of its pieces lies over `lower`, another lies under `upper`.
            down = {n: None for n in high}
            btodo = list(high)
            while btodo:
                at = btodo.pop(0)
                for dn in below.get(at, ()):
                    if dn in down or dn in lower:
                        continue
                    down[dn] = at
                    if thing.get(dn, dn) != t:
                        btodo.append(dn)
            mid = names[pos[low[-1]] + 1:pos[high[0]]]
            by_other = {}
            for m in mid:
                u = thing.get(m, m)
                if u != t:
                    by_other.setdefault(u, []).append(m)
            for u, pieces in by_other.items():
                bo = next((m for m in pieces if way.get(m) is not None), None)
                bu = next((m for m in pieces if down.get(m) is not None), None)
                if bo is None or bu is None:
                    continue
                cur = bo
                while way[cur] not in lower:
                    cur = way[cur]
                a_low, step_over = way[cur], cur
                cur = bu
                while down[cur] not in upper:
                    cur = down[cur]
                a_high, step_under = down[cur], cur
                box = places.get((step_over, a_low)) or places.get((a_high, step_under))
                between.append({"piece": u, "over": a_low, "under": a_high, "at": box, "interlock": [bo, bu]})
                break
        out.append({"thing": t, "runs": parts, "between": between})
    return out


def notes(found):
    """The findings of `runs` in words, one sentence for each thing."""
    out = []
    for row in found:
        bits = []
        for b in row["between"]:
            if b.get("interlock"):
                bo, bu = b["interlock"]
                part = f"{b['piece']} lies between ({bo} over {b['over']}, {b['under']} over {bu})"
            else:
                part = f"{b['piece']} lies over {b['over']} and under {b['under']}"
                if b.get("through"):
                    part += f", through {', '.join(b['through'])}"
            if b.get("at"):
                part += f", at {b['at']}"
            bits.append(part)
        why = "; ".join(bits)
        out.append(f"{row['thing']} lies in {len(row['runs'])} runs of the stack: {why or 'the given order keeps them apart'}.")
    return out


def lay(layers, *, reorder=True):
    """Bring the pieces of each thing in a finished LayerSet together. Only real contacts (overlap or directly abutting
    edges) and satisfied `tree["orders"]` pairs bind the order, so the picture at rest stays exact. With `reorder=False`
    (a caller's own full order), the stack is left untouched and only split runs are reported."""
    import cv2
    import numpy as np

    stack = layers.ordered()
    names = [la.name for la in stack]
    pos = {n: i for i, n in enumerate(names)}
    tree = layers.tree or {}
    rows = [p for p in tree.get("parts", ()) if p.get("name")]
    thing = things(rows)
    parents = _parents(rows)
    has_sub = any(parents.get(n) not in (None, thing.get(n, n)) for n in names)
    pairs, places = [], {}
    need_contacts = bool(runs(names, thing, ())) or (reorder and has_sub)
    if need_contacts:
        seen = []
        k3 = np.ones((3, 3), np.uint8)
        for la in stack:
            on = (la.alpha > 0).astype(np.uint8)
            x, y, w, h = cv2.boundingRect(on)
            if not w:
                continue
            y0, x0 = max(0, y - 1), max(0, x - 1)
            y1, x1 = min(on.shape[0], y + h + 1), min(on.shape[1], x + w + 1)
            wide = cv2.dilate(on[y0:y1, x0:x1], k3) > 0
            cur = on[y:y + h, x:x + w] > 0
            for name, (by, bx), below in seen:
                t, l = max(y0, by), max(x0, bx)
                b, r = min(y1, by + below.shape[0]), min(x1, bx + below.shape[1])
                if t >= b or l >= r:
                    continue
                touch = wide[t - y0:b - y0, l - x0:r - x0] & below[t - by:b - by, l - bx:r - bx]
                if not touch.any():
                    continue
                pairs.append((la.name, name))
                ot, ol = max(y, by), max(x, bx)
                ob, or_ = min(y + h, by + below.shape[0]), min(x + w, bx + below.shape[1])
                ov = cur[ot - y:ob - y, ol - x:or_ - x] & below[ot - by:ob - by, ol - bx:or_ - bx] if ot < ob and ol < or_ else None
                if ov is not None and ov.any():
                    tx, ty, tw, th = cv2.boundingRect(ov.astype(np.uint8))
                    places[la.name, name] = [int(ol + tx), int(ot + ty), int(ol + tx + tw), int(ot + ty + th)]
                else:
                    tx, ty, tw, th = cv2.boundingRect(touch.astype(np.uint8))
                    places[la.name, name] = [int(l + tx), int(t + ty), int(l + tx + tw), int(t + ty + th)]
            seen.append((la.name, (y, x), cur))
        # Satisfied explicit pairs from tree["orders"] stay fixed conditions for lay().
        seen_pairs = set(pairs)
        for o in tree.get("orders") or ():
            pf, pb = o.get("front"), o.get("behind")
            if pf in pos and pb in pos and pos[pf] > pos[pb] and (pf, pb) not in seen_pairs:
                pairs.append((pf, pb))
                seen_pairs.add((pf, pb))
        if reorder:
            at = {n: k for k, n in enumerate(together(names, thing, pairs, parents=parents))}
            for la in stack:
                la.z = float(at[la.name])
            names.sort(key=at.get)
    places |= {(o.get("front"), o.get("behind")): o["at"] for o in tree.get("orders", ()) if o.get("at")}
    return runs(names, thing, pairs, places)


def groups(names, thing, numbered=" {}", taken=()):
    """Folder of each piece for PSD and ORA: one per run of a thing with several pieces, with its name and, when it has
    more than one run, the number of the run from the back. Avoids colliding with other things or `taken` folders."""
    size, total_runs, last = {}, {}, None
    for n in names:
        t = thing.get(n, n)
        size[t] = size.get(t, 0) + 1
        if t != last:
            total_runs[t] = total_runs.get(t, 0) + 1
        last = t
    several = {t for t, c in total_runs.items() if c > 1}
    blocked = set(taken) | set(size)
    assigned = set(taken)
    label_for = {}

    def pick_run_labels(t, n_runs):
        for fmt in (numbered, " ({})", " #{}"):
            cands = [t + fmt.format(k) for k in range(1, n_runs + 1)]
            if not (set(cands) & ((blocked - {t}) | assigned)):
                return cands
        cands, k = [], 1
        while len(cands) < n_runs:
            cand = f"{t} ({k})"
            if cand not in (blocked - {t}) | assigned:
                cands.append(cand)
            k += 1
        return cands

    # Assign unsplit multi-piece things first, then split things so split suffixes never collide with them.
    for t, n in size.items():
        if n > 1 and t not in several:
            cand = t
            k = 2
            while cand in assigned:
                cand = f"{t} ({k})"
                k += 1
            label_for[t] = [cand]
            assigned.add(cand)
    for t in (t for t in size if t in several):          # in the order of the stack, so that the names are the same in every run
        cands = pick_run_labels(t, total_runs[t])
        label_for[t] = cands
        assigned.update(cands)

    count, out, last = {}, {}, None
    for n in names:
        t = thing.get(n, n)
        if t != last:
            count[t] = count.get(t, 0) + 1
        last = t
        if size[t] > 1:
            out[n] = label_for[t][count[t] - 1]
    return out
