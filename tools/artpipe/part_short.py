"""Legs and arms that the segmenter cut too short: only the boots, or only what a short sleeve leaves bare.

`short` compares each limb with the pose: one that begins well below the hip or shoulder, though the figure is seen there,
lacks its upper half. `repair` asks the segmenter's own clothes answer what lies over that bone. Trousers or a sleeve go
to the limb, cut from the body. Under a skirt, a long coat or an apron the limb is hidden: it stays short, and that is
right. Whatever is neither becomes a finding that names the limb and the place. An arm that is in no part at all, though
the pose is sure of it (`absent`), is made from its sleeve and takes its own hand along.
"""

LINES = {"leg": ("hip", "knee", "ankle"), "arm": ("shoulder", "elbow", "wrist")}
OWN = {"leg": ("pants", "trousers", "shorts"), "arm": ("sleeve",)}
OVER = {"leg": ("skirt", "dress", "coat", "robe", "apron", "cape"), "arm": ("cape",)}
TRUNK = {"leg": (), "arm": ("shirt", "jacket", "coat", "dress", "robe")}     # a sleeve is part of these: they hide an arm only where no sleeve is
WORDS = tuple(dict.fromkeys(w for d in (OWN, OVER, TRUNK) for ws in d.values() for w in ws))
LATE = 0.5           # share of the upper bone after which a limb begins too late
SURE = 0.45          # score of a garment, and of the pose points the limb is measured by
FAINT = 0.3          # the hip and the shoulder lie under cloth, so the pose is less sure of them
BESIDE = 0.2         # how far beside the bone a limb is looked for, share of the upper bone
SEEN = 0.5           # share of the missing bone a garment covers when it is what is seen there


def short(rows, points):
    """[{"row", "word", "side", "line", "from"}]: the limbs that begin too late. `line`: the missing bone pixels (x, y)
    from hip or shoulder down to the limb. `from`: share of the bone above its start."""
    import numpy as np
    import part_own

    figure = np.any([r["mask"] for r in rows], axis=0)
    h, w = figure.shape
    out = []
    for word, names in LINES.items():
        starts = [r for r in rows[1:] if part_own.part_kind(r) == word]
        for side in "lr":
            top, mid, end = (points.get(f"{side}_{n}", (0, 0, 0)) for n in names)
            if top[2] < FAINT or min(mid[2], end[2]) < SURE:
                continue
            upper, lower = ([(int(x), int(y)) for x, y in np.linspace(a[:2], b[:2], 80) if 0 <= x < w and 0 <= y < h]
                            for a, b in ((top, mid), (mid, end)))
            limbs = _below(rows, starts, lower)
            held = [sum(bool(r["mask"][y, x]) for x, y in lower) for r in limbs]
            if not upper or max(held, default=0) < 0.25 * len(lower):
                continue
            row = limbs[int(np.argmax(held))]
            # Beside the bone counts too: a thing in the hand can hide the bone and leave the leg to be seen next to it.
            along = np.subtract(mid[:2], top[:2]) / max(1e-6, float(np.hypot(*np.subtract(mid[:2], top[:2]))))
            wide = np.arange(-1, 1.01, 0.1) * BESIDE * float(np.hypot(*np.subtract(mid[:2], top[:2])))
            inside = [any(row["mask"][int(np.clip(y + along[0] * d, 0, h - 1)), int(np.clip(x - along[1] * d, 0, w - 1))] for d in wide) for x, y in upper]
            start = inside.index(True) if any(inside) else len(upper)
            if start > LATE * len(upper) and np.mean([figure[y, x] for x, y in upper[:start]]) > 0.5:
                out.append({"row": row["name"], "word": word, "side": side, "line": upper[:start], "from": round(start / len(upper), 2),
                            "bones": [top[:2], mid[:2], end[:2]]})
    return out


def _below(rows, limbs, lower):
    """`limbs` with the pieces that hold the lower bone: a limb already cut at knee or elbow is still one limb here."""
    held = lambda r: sum(bool(r["mask"][y, x]) for x, y in lower) >= 0.25 * max(1, len(lower))  # noqa: E731
    out = []
    for row in limbs:
        mask = row["mask"]
        for piece in rows[1:]:
            if piece.get("parent") == row["name"] and (piece.get("joint") or {}).get("from") == "cut" and held(piece):
                mask = mask | piece["mask"]
        out.append({**row, "mask": mask})
    return out


def absent(rows, points):
    """[{"side", "line", "wrist"}]: arms the pose is sure of, elbow to wrist inside the figure, that no arm part holds."""
    import numpy as np
    import part_own

    arms = [r["mask"] for r in rows[1:] if part_own.part_kind(r) in ("arm", "upper_arm", "forearm")]
    if not arms:
        return []                                            # arms were not asked for
    figure, arms = np.any([r["mask"] for r in rows], axis=0), np.any(arms, axis=0)
    h, w = figure.shape
    out = []
    for side in "lr":
        elbow, wrist = (points.get(f"{side}_{n}", (0, 0, 0)) for n in ("elbow", "wrist"))
        if min(elbow[2], wrist[2]) < SURE:
            continue
        line = [(int(x), int(y)) for x, y in np.linspace(elbow[:2], wrist[:2], 60) if 0 <= x < w and 0 <= y < h]
        if line and np.mean([figure[y, x] for x, y in line]) > 0.8 and np.mean([rows[0]["mask"][y, x] for x, y in line]) > 0.5 \
                and np.mean([arms[y, x] for x, y in line]) < 0.25:
            out.append({"side": side, "line": line, "wrist": wrist[:2]})
    return out


def restore(rows, found, missing, points):
    """(rows, facts, findings): `absent` arms as rows of their own, cut from the body by the sleeve the segmenter saw."""
    import numpy as np
    import part_own

    rows, facts, findings = [dict(r) for r in rows], {}, []
    for arm in missing:
        body = rows[0]["mask"]
        y, x = np.array([(b, a) for a, b in arm["line"]]).T
        sleeves = [(float(m[y, x].mean()), score, m) for score, m in found.get("sleeve", []) if score >= SURE and (m & body).sum() > 0.6 * m.sum()]
        share, score, sleeve = max(sleeves, key=lambda t: t[:2], default=(0, 0, None))
        hand = _hand(rows, arm["side"], points)
        side = "left" if arm["side"] == "l" else "right"
        if share < SEEN:
            if hand:
                hand["parent"] = rows[0]["name"]
            findings.append(f"arm: the {side} one is in no part, near ({x[len(x) // 2]}, {y[len(y) // 2]}); it stays with the body"
                            + (f", and so does its hand ({hand['name']})" if hand else ""))
            continue
        names = {r["name"] for r in rows}
        name = next(n for n in (f"arm_{i}" for i in range(2, 99)) if n not in names)
        mask = sleeve & body
        figure = np.any([r["mask"] for r in rows], axis=0)
        # Its cuff and the crumbs between sleeve and hand go with it, not with the trunk.
        label, n = part_own._label(body & ~mask)
        size = np.bincount(label.ravel(), minlength=n + 1)
        size[0] = 0
        import layer_own
        near = np.unique(label[layer_own.grow(mask, 2)])
        crumbs = np.isin(label, [k for k in near if k and size[k] < 0.1 * size.max()])
        mask = mask | crumbs
        rows[0]["mask"] = body & ~mask
        r = max(3, round(0.004 * float(np.hypot(*figure.shape))))
        rest = figure & ~mask & ~(hand["mask"] if hand else False)
        row = {"name": name, "role": "part", "part": "arm", "mask": mask, "parent": rows[0]["name"], "stratum": None, "score": round(score, 4), "source": "part_short",
               "joint": part_own._joint(mask, rows[0]["mask"], rest, rows[0]["mask"], r)}
        rows.append(row)
        if hand:
            hand["parent"] = name
            hand["joint"] = part_own._joint(hand["mask"], mask, figure & ~hand["mask"], mask, r) or hand["joint"]
        facts[name] = "made from its sleeve"
    for row in rows:
        row["area"], row["box"], row["moves"] = int(row["mask"].sum()), part_own._box(row["mask"]), part_own._followers(row, rows)
    return rows, facts, findings


def _hand(rows, side, points):
    """The hand part that lies at this side's wrist and nearer to it than to the other one."""
    import numpy as np
    import part_own

    def far(mask, s):
        at = points.get(f"{s}_wrist", (0, 0, 0))
        ys, xs = np.nonzero(mask)
        return float(np.hypot(xs - at[0], ys - at[1]).min()) if at[2] >= FAINT and len(xs) else np.inf
    other = "r" if side == "l" else "l"
    hands = [r for r in rows[1:] if part_own.part_kind(r) == "hand" and far(r["mask"], side) < far(r["mask"], other)]
    fore = [points[f"{side}_{n}"][:2] for n in ("elbow", "wrist")]
    best = min(hands, key=lambda r: far(r["mask"], side), default=None)
    return best if best and far(best["mask"], side) < 0.5 * float(np.hypot(*np.subtract(*fore))) else None


def repair(rgb, rows, found, limbs):
    """(rows, facts, findings). found: {word of WORDS: [(score, mask), ...]}. facts: {limb: "completed", or the garment
    or the part that hides it}."""
    import numpy as np
    from scipy import ndimage
    import part_own

    body = rows[0]["mask"]
    figure = np.any([r["mask"] for r in rows], axis=0)
    best = {}                                                # per garment word: its best score at each pixel
    for word in WORDS:
        best[word] = np.zeros(figure.shape, np.float32)
        for score, mask in found.get(word, []):
            if score >= SURE and (mask & figure).sum() > 0.6 * mask.sum():
                best[word] = np.maximum(best[word], np.where(mask, score, 0))
    facts, findings, grown = {}, [], {}
    for limb in limbs:
        own, over, trunk = (np.max([best[w] for w in d[limb["word"]]] or [np.zeros(figure.shape, np.float32)], axis=0) for d in (OWN, OVER, TRUNK))
        y, x = np.array([(b, a) for a, b in limb["line"]]).T
        cloth = body & (own > 0) & (own >= over)
        seen, hidden = float(cloth[y, x].mean()), float(((over > own) | ((trunk > 0) & (own == 0)))[y, x].mean())
        before = [r for r in rows[1:] if r["name"] != limb["row"] and r["mask"][y, x].any()]
        front = float(np.any([r["mask"] for r in before] or [~figure], axis=0)[y, x].mean())
        named = f"{limb['word']}: the {'left' if limb['side'] == 'l' else 'right'} one ({limb['row']})"
        place = f"between {LINES[limb['word']][0]} and {LINES[limb['word']][1]}"
        if seen >= SEEN:
            mine = _touching(cloth, next(r["mask"] for r in rows if r["name"] == limb["row"]))
            if mine[y, x].mean() >= SEEN:
                grown.setdefault(limb["word"], []).append((limb, mine))
                continue
            findings.append(f"{named} is not joined to its {'sleeve' if limb['word'] == 'arm' else 'trousers'} {place}, near "
                            f"({x[0]}, {y[0]}); that cloth stays with the body")
        elif front >= SEEN or front > hidden and front + hidden >= SEEN:
            facts[limb["row"]] = max(before, key=lambda r: int(r["mask"][y, x].sum()))["name"]
        elif front + hidden >= SEEN:
            facts[limb["row"]] = max(OVER[limb["word"]] + TRUNK[limb["word"]], key=lambda w: float(best[w][y, x].sum()))
        else:
            findings.append(f"{named} begins {limb['from']:.0%} down {place}, near ({x[-1]}, {y[-1]}), and what is seen above that is "
                            "not clear; it stays with the body and will not move with the limb")
    if grown:
        rows = [dict(r) for r in rows]
        smooth, lab = part_own._lab(rgb)
        r = max(3, round(0.004 * float(np.hypot(*figure.shape))))
        for word, some in grown.items():
            owner = np.where(figure, len(rows), -1)
            for i, row in enumerate(rows):
                owner[row["mask"]] = i
            index = {row["name"]: i for i, row in enumerate(rows)}
            every = [i for i, row in enumerate(rows[1:], 1) if part_own.part_kind(row) == word]
            yy, xx = np.nonzero(np.any([m for _, m in some], axis=0))
            far = np.stack([_away(b, xx, yy) for b in _uncrossed([limb["bones"] for limb, _ in some])])
            reach = np.stack([m[yy, xx] for _, m in some])
            pick = np.where(reach, far, np.inf).argmin(0)
            owner[yy, xx] = np.array([index[limb["row"]] for limb, _ in some])[pick]
            new = part_own._smooth_border(part_own._snap(owner, smooth, r), max(1.2, r / 3))
            part_own._tidy(new, lab, r, set(range(len(rows))))
            part_own._tidy(new, lab, r, set(range(len(rows))))
            new = np.where(body & (np.isin(new, every) | (new == 0)), new, np.where(body, 0, owner))
            for i, row in enumerate(rows):
                row["mask"] = new == i
            for limb, _ in some:
                facts[limb["row"]] = "completed"
        limbed = [row["mask"] for row in rows[1:] if part_own.part_kind(row) in part_own._LIMB_PARTS]
        for row in rows:
            if facts.get(row["name"]) == "completed":
                below = np.any([o["mask"] for o in rows if o["name"] == row["name"] or o["name"] in row["moves"]], axis=0)
                rest = figure & ~below
                trunk = rest & ~np.any([m for m in limbed if m is not row["mask"]] or [~figure], axis=0)
                row["joint"] = part_own._joint(row["mask"], rows[0]["mask"], rest, trunk, r) or row["joint"]
            row["area"], row["box"] = int(row["mask"].sum()), part_own._box(row["mask"])
    return rows, facts, findings


def _touching(cloth, limb):
    """The patches of the cloth that meet the limb."""
    import layer_own
    import numpy as np
    import part_own
    label, _ = part_own._label(cloth)
    near = np.unique(label[layer_own.grow(limb, 6) & cloth])
    return np.isin(label, near[near > 0])


def _uncrossed(bones):
    """Seen from the side both legs come from one hip. Where two thighs cross on the way down, they start at the middle."""
    import numpy as np
    if len(bones) != 2:
        return bones
    (a, b, *_), (c, d, *_) = (np.array(line, float) for line in bones)

    def turn(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    if turn(a, b, c) * turn(a, b, d) >= 0 or turn(c, d, a) * turn(c, d, b) >= 0:
        return bones
    return [[(a + c) / 2, *line[1:]] for line in bones]


def _away(bones, x, y):
    """Distance of the pixels from the line through these joints."""
    import numpy as np
    out = np.full(len(x), np.inf)
    for a, b in zip(bones, bones[1:]):
        a, b = np.array(a, float), np.array(b, float)
        t = np.clip(((x - a[0]) * (b - a)[0] + (y - a[1]) * (b - a)[1]) / max(1e-6, float((b - a) @ (b - a))), 0, 1)
        out = np.minimum(out, np.hypot(x - a[0] - t * (b - a)[0], y - a[1] - t * (b - a)[1]))
    return out
