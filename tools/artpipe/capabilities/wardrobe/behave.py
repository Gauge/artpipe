"""How the things of a list behave: where the body comes out of them, soft or stiff, lying, hanging or going round, what lies under them, where bands begin and end.
Later steps decide by these words and never by the name of a thing. The model says no number: places and widths are measured from the marks."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import scipy.ndimage as nd

from . import look
from .plan import TYPES, before_hair, layers, natural

OPENINGS = {
    "neck": "the neck or the head comes out at the top", "arm_left": "the left arm goes through a hole or a sleeve made for it", "arm_right": "the right arm does",
    "waist": "its upper edge goes round the waist and the trunk comes out there", "hem": "its lower edge is open, at whatever height it ends, and the trunk or both legs come out there together",
    "wrist": "it ends round the wrist, also where a long sleeve ends", "thigh": "one leg comes out of it at the thigh", "knee": "one leg comes out of it at the knee", "ankle": "one leg comes out of it at the ankle",
    "front": "it opens or stands open down the front, or is closed there with buttons, a lace or a clasp", "side_left": "it is open along the left side of the body", "side_right": "it is open along the right side",
    "back": "it is open down the back, also when ties or straps hold it there"}
BINDING = {"soft": "it bends and folds with the body, as cloth or thin leather", "stiff": "it keeps its own shape, as metal, a hard shell or thick moulded leather"}
LIES = {"on": "it lies flat on the body or on another thing and follows it", "hangs": "it is held at its upper edge only, and most of it hangs free below", "round": "it is closed all round a limb, the trunk, the neck or the head"}
HELD = {"sewn": "fixed there for good: stitched, riveted or in one piece with it", "buckled": "a buckle, a clasp, a hook or a button closes it", "tied": "a knot or a bow closes it"}
HANGS = "hangs"        # held of a free end; never asked for, it is seen in the marks
BODY = "body"          # what is under a thing when nothing of the list is
SELF = "itself"        # a band that comes back to its own beginning
FREE = "free"          # an end of a band that is held nowhere: it hangs
FIELDS = ("openings", "binding", "lies", "over", "courses")
NOT_WORN = ("hair", "beard")
LIMB = (({"arms", "hands"}, {"arms", "hands", "shoulders"}), ({"legs", "feet"}, {"legs", "feet", "hips"}))      # what lies on one limb only, and what it can lie on


def fixed(words):
    return "\n".join(f"{k}: {v}." for k, v in words.items())


def heading(rows):
    return f"""The first three pictures show one grown figure from the front, from its left side and from behind. The last picture has {len(rows)} numbered fields, each leaves one thing of the figure bright with a red outline and dims all the rest: {"; ".join(f"{i}: {x['id']} ({x['name']})" for i, x in enumerate(rows, 1))}.
Left and right are those of the figure itself: its left arm is on the right side of the front picture. """


EDGES = {"neck": "round the neck", "waist": "round the waist", "hem": "a lower edge out of which the trunk or both legs come together, at whatever height it ends", "wrist": "round a wrist",
         "thigh": "round one thigh", "knee": "round one leg at the knee", "ankle": "round one leg at the ankle", "none": "nothing comes out there, it is laid on, or it ends elsewhere"}
ARMS = {"none": "no arm goes through a hole or a sleeve of it, also when the arms come out below its edge or it lies on a shoulder or an arm", "holes": "the arms go through holes without sleeves",
        "short": "it has sleeves that end above the wrist", "long": "it has sleeves that end at the wrist"}
OPENS = {"front": "down the front, also when buttons, a lace, a belt or a clasp close it", "side_left": "along the left side of the body", "side_right": "along the right side", "back": "down the back, also when ties or straps hold it there"}


def ask_openings(rows):
    return heading(rows) + f"""
For every number say four things. Judge the thing as it is made, also where another thing hides that place now. A pair is judged as one of the two.
upper: where the body comes out at its upper edge. lower: where the body comes out at its lower edge. Both with one word:
{fixed(EDGES)}
arms, one word:
{fixed(ARMS)}
opens: a list of the places where it is open from the upper to the lower edge or can be opened there, empty when it is closed all round or only laid on:
{fixed(OPENS)}
Answer with JSON only:
{{"things": [{{"n": 1, "upper": "neck", "lower": "hem", "arms": "long", "opens": ["front"]}}]}}"""


def ask_manner(rows):
    return heading(rows) + f"""
For every number say two things about it, each with one word.
binding:
{fixed(BINDING)}
lies:
{fixed(LIES)}
Go by what is seen, not by the name. When a thing is round at the top and hangs free for the larger part of its length, it hangs.
Answer with JSON only:
{{"things": [{{"n": 1, "binding": "soft", "lies": "round"}}]}}"""


def ask_over(rows):
    return heading(rows) + f"""
For every number say in over what lies directly under this thing, touching its inner side: the ids of the other things of the list, and {BODY} when for a good part only skin, hair or nothing of the list is under it. Only the next thing below counts, not what lies still deeper.
Answer with JSON only:
{{"things": [{{"n": 1, "over": ["id", "{BODY}"]}}]}}"""


def ask_courses(rows, bands):
    at = {x["id"]: i for i, x in enumerate(rows, 1)}
    return heading(rows) + f"""
Only these are asked about, they are bands: {", ".join(f"{at[x['id']]} ({x['id']})" for x in bands)}. Follow each of them from one end to the other, in the front and in the back picture.
One course is one run of the band between two places where it is held. A band that goes once round and closes on itself is one course. Two straps that cross are two courses. A band end that hangs down free is no course.
For every course say in ends the two places it is held at, each with piece, the id of the thing it is held on there, or {SELF} when it is held on its own other end or on another run of the same band, and with held, one of these words:
{fixed(HELD)}
Answer with JSON only:
{{"things": [{{"n": {at[bands[0]["id"]]}, "courses": [{{"ends": [{{"piece": "id", "held": "sewn"}}, {{"piece": "{SELF}", "held": "buckled"}}]}}]}}]}}"""


def by_id(v, rows):
    """an answer with the numbers of the last picture turned into ids: small models write "3" where the id was asked for"""
    if isinstance(v, dict):
        return {k: by_id(w, rows) if k in ("ends", "piece") else w for k, w in v.items()}
    if isinstance(v, list):
        return [by_id(w, rows) for w in v]
    n = int(v) if isinstance(v, int) and not isinstance(v, bool) or isinstance(v, str) and v.strip().isdigit() else 0
    return rows[n - 1]["id"] if 0 < n <= len(rows) else v


def said(got, rows, key):
    """{id: answer} of one answer, whatever else stands in it"""
    out = {}
    for t in got.get("things") if isinstance(got, dict) and isinstance(got.get("things"), list) else []:
        if isinstance(t, dict) and type(t.get("n")) is int and 0 < t["n"] <= len(rows) and t.get(key) is not None:
            out[rows[t["n"] - 1]["id"]] = by_id(t[key], rows)
    return out


def most(votes):
    """what more than half say, else None"""
    best = Counter(votes).most_common(1)
    return best[0][0] if best and best[0][1] > len(votes) / 2 else None


def many(votes, allowed):
    """of lists: every word that more than half of them have, in the fixed order"""
    lists = [{w for w in v if isinstance(w, str)} for v in votes if isinstance(v, list)]
    return [w for w in allowed if sum(w in v for v in lists) > len(lists) / 2] if lists else None


def openings(got, rows):
    """{id: openings} of the four small questions, in the words of the list: one word of the many would be forgotten too often"""
    parts = {k: [said(g, rows, k) for g in got] for k in ("upper", "lower", "arms", "opens")}
    out = {}
    for x in rows:
        had = {k: [v[x["id"]] for v in votes if x["id"] in v] for k, votes in parts.items()}
        edge = [most([v for v in had[k] if v in EDGES]) for k in ("upper", "lower")]
        arms, opens = most([v for v in had["arms"] if v in ARMS]), many(had["opens"], OPENS)
        if None in edge or arms is None or opens is None:
            continue
        has = {*edge, *opens} - {"none"} | ({"arm_left", "arm_right"} if arms != "none" else set()) | ({"wrist"} if arms == "long" else set())
        if x.get("half") and arms != "none":                         # one of a pair that differs has one arm
            has -= {"arm_right" if x["half"] == "left" else "arm_left"}
        out[x["id"]] = [w for w in OPENINGS if w in has]
    return out


def runs(votes, me, names):
    """the courses most answers agree on: first how many there are and on what they are held, then how"""
    told = []
    for v in votes:
        out = []
        for c in v if isinstance(v, list) else []:
            ends = c.get("ends") if isinstance(c, dict) else None
            if isinstance(ends, list) and len(ends) == 2 and all(isinstance(e, dict) for e in ends):
                pieces = [SELF if e.get("piece") == me else e.get("piece") for e in ends]
                if all(p == SELF or p in names for p in pieces):
                    out.append(tuple(sorted((p, e.get("held") if e.get("held") in HELD else "") for p, e in zip(pieces, ends))))
        told.append(tuple(sorted(out)))
    if not told or not (what := most([tuple(tuple(p for p, _ in c) for c in t) for t in told])):
        return None
    same = [t for t in told if tuple(tuple(p for p, _ in c) for c in t) == what]
    return [{"ends": [{"piece": p, "held": most([t[i][k][1] for t in same]) or ""} for k, p in enumerate(c)]} for i, c in enumerate(what)]


def beside(one, other):
    """do these only meet in the picture? A hand that hangs before the hip lies on no skirt. one and other: the parts of the body they cover"""
    return any(a and b and a <= limb and not b & reach for a, b in ((set(one), set(other)), (set(other), set(one))) for limb, reach in LIMB)


# of a standing figure, 0 at the crown and 1 at the soles: hip and lowest rib, and where thigh, knee and ankle part
CHEST, WAIST, THIGH, CALF = (.24, .45), (.33, .545), .62, .83


def without_specks(m):
    """the mark without what is less than a tenth of its largest piece"""
    lb, k = nd.label(m)
    size = np.bincount(lb.ravel(), minlength=k + 1)
    size[0] = 0
    return (size > .1 * size.max())[lb]


class Seen:
    """what the marks say about the edges of the things. figures: {view: mask of the figure}. order: the ids as they come off"""

    def __init__(self, marks, figures, order):
        self.marks, self.at, self.trunk, self.h, self.fig = marks, {n: i for i, n in enumerate(order)}, {}, {}, figures
        for a in [a for a in ("000", "180") if a in figures and figures[a].any()]:
            f = figures[a]
            rows = np.flatnonzero(f.any(1))
            top, tall = rows[0], max(1, np.ptp(rows))
            mid = int(np.median(np.nonzero(f[top + int(.3 * tall):top + int(.45 * tall)])[1]))
            lb = np.zeros(f.shape, "int32")
            edge = np.diff(np.pad(f, ((0, 0), (1, 0))).astype("int8"), axis=1) == 1      # every run of a row has a number of its own
            lb = np.where(f, np.cumsum(edge, 1), 0)
            self.trunk[a] = f & (lb == lb[:, mid][:, None]) & f[:, mid][:, None]
            self.h[a] = (np.arange(len(f)) - top) / tall

    def over(self, n, a):
        """everything in this view that comes off before it"""
        out = [m[a] for o, m in self.marks.items() if o != n and a in m and self.at.get(o, 99) < self.at.get(n, -1)]
        return np.any(out, 0) if out else np.zeros_like(self.trunk[a])

    def views(self, n):
        return [a for a in self.trunk if a in self.marks.get(n, {}) and self.marks[n][a].sum() > 50]

    def crossing(self, n, a, place, whole=True):
        """the largest share of the trunk it covers in one row of that place, with what hides it; less than .4 of its own is no crossing"""
        m, t = self.marks[n][a], self.trunk[a]
        rows = (self.h[a] >= place[0]) & (self.h[a] <= place[1]) & t.any(1)
        width, mine = np.maximum(t.sum(1), 1), (m & t).sum(1)
        got = ((m | self.over(n, a) if whole else m) & t).sum(1) / width
        got = np.where(mine / width >= (.4 if whole else 0), got, 0)[rows]
        return float(np.sort(got)[-min(4, len(got))]) if len(got) else 0.      # a belt is low: a few rows are enough, one alone is a rough edge

    def edge(self, n, low):
        """(height, does it end round each leg?, are the legs apart there?) of its upper or lower edge, None when other things hide it"""
        for a in sorted(self.views(n), key=lambda a: -self.marks[n][a].sum()):
            m = without_specks(self.marks[n][a])                     # a speck of the mark at the feet is no hem
            ys = np.nonzero(m)[0]
            y = int(np.percentile(ys, 99 if low else 1))
            r = max(2, len(m) // 150)
            band = np.zeros_like(m)
            band[max(0, y - 2 * r):y + 2 * r + 1] = True
            rim = look.near(m & band, r) & ~m
            rim[:y] &= not low
            if not low:
                rim[y + 1:] = False
            if not rim.any() or (rim & self.over(n, a)).sum() > .4 * rim.sum():
                continue
            f = self.fig[a][max(0, y - r)]
            apart = not self.trunk[a][max(0, y - r)].any()               # between the legs is nothing
            on = (m[max(0, y - r)] & f).sum() > .6 * f.sum()            # a cape hangs behind two legs and is no trouser
            return float(self.h[a][y]), apart and on, apart
        return None

    def ring(self, n, lies=None):
        """does it go round the trunk between hip and lowest rib? Of a belt half hidden under a coat what is seen lies there, and that it goes round was said"""
        return any(self.crossing(n, a, WAIST) >= .7 or lies == "round" and self.crossing(n, a, WAIST, False) > .1 for a in self.views(n))

    def bare_side(self, n):
        """the side on which the trunk is seen though the other side covers it: an apron is open behind"""
        def share(a, m):                                             # of what no kerchief or cape covers there, when enough of it is left
            t = self.trunk[a] & ((self.h[a] >= CHEST[0]) & (self.h[a] <= CHEST[1]))[:, None]
            free = t & (~self.over(n, a) | self.marks[n][a])
            return (free & m).sum() / free.sum() if free.sum() > .3 * t.sum() else 0
        if len(self.views(n)) == 2:
            for a, b, word in (("000", "180", "back"), ("180", "000", "front")):
                mine = self.marks[n]
                if share(a, mine[a]) > .4 and share(b, ~mine[b]) > .6 or share(a, mine[a]) > .25 and share(b, ~mine[b]) > .9:      # a big head pushes the chest down
                    return word
        return None

    def on_head(self, n, type_=None):
        """does it sit on the head alone? Nothing worn on the trunk lies on it or is held by it"""
        low = [float(self.h[a][int(np.percentile(np.nonzero(self.marks[n][a])[0], 99))]) for a in self.views(n)]
        return type_ in ("hat", "hairpiece") or type_ is None and bool(low) and max(low) < CHEST[0]

    def touches(self, n, lies, over, aside=()):
        """for a band that is no ring: what holds its upper and its lower end. FREE where it ends on what lies under it"""
        a = max(self.views(n), key=lambda a: self.marks[n][a].sum(), default=None)
        if a is None:
            return None
        m, out = self.marks[n][a], []
        ys = np.nonzero(m)[0]
        for lo, hi in ((0, 12), (88, 100)):
            end = m.copy()
            end[:int(np.percentile(ys, lo))] = False
            end[int(np.percentile(ys, hi)) + 1:] = False
            rim = look.near(end, max(3, len(m) // 100)) & ~m
            meets = {o: int((rim & k[a]).sum()) for o, k in self.marks.items() if o != n and o not in aside and a in k}
            on_top = {o: k for o, k in meets.items() if self.at.get(o, 99) < self.at.get(n, -1) and k > .1 * rim.sum()}      # it disappears under that
            below = [o for o in over or () if o in meets and meets[o]] if lo == 0 or lies != "hangs" else []      # it ends on what it lies on
            out.append(max(on_top, key=on_top.get) if on_top else max(below, key=meets.get) if below else FREE)
        return out


def measured(x, new, seen, grown=False):
    """the openings, put right by what the marks show; what is hidden stays as it was said. x: the row, new: its words"""
    n, has, covers = x["id"], set(new.get("openings") or ()), set(x.get("covers") or ())
    if grown:                                                        # nothing comes out of a horn or a tail
        return []
    if TYPES[x["type"]][1] == "band":                                # a ring round the trunk, or laid on
        return ["waist"] if seen.ring(n, new.get("lies")) or "waist" in has and not seen.views(n) else []
    limb_only = covers and any(covers <= limb for limb, _ in LIMB)
    if limb_only or "arms" not in covers and new.get("binding") == "stiff":
        has -= {"wrist"} if "arms" not in covers and "hands" not in covers else set()
    if limb_only:
        has -= {"arm_left", "arm_right"} | ({"waist", "hem"} if covers <= LIMB[0][0] else set())
    upper, lower = seen.edge(n, False), seen.edge(n, True)
    legs = {"thigh", "knee", "ankle", "hem"}
    leg = lambda h: "thigh" if h < THIGH else "knee" if h < CALF else "ankle"
    if "feet" in covers and "hips" not in covers:
        if upper:
            has = has - legs | {leg(upper[0])}
    elif lower and lower[0] > .5 and has & legs and not (limb_only and covers <= LIMB[0][1]):
        word = leg(lower[0]) if lower[1] else "hem" if not lower[2] or new.get("lies") == "hangs" else next((w for w in ("ankle", "knee", "thigh", "hem") if w in has))
        top = {leg(upper[0])} if limb_only and upper and has & legs and len(has & legs) > 1 else set()
        has = has - legs | {word} | top
    if upper and upper[0] > WAIST[1] and not covers & {"chest", "belly"}:
        has -= {"waist"}
    if new.get("lies") == "hangs" and new.get("binding") == "soft" and covers & {"back", "shoulders", "chest"}:
        has |= {"neck"}                                              # it can only hang from there
    if side := seen.bare_side(n):
        has |= {side}
    return [w for w in OPENINGS if w in has]


def bound(x, new, seen, votes, aside=()):
    """the courses of a band: a ring closes on itself, any other ends where the marks show it. held is what was said about such an end"""
    n = x["id"]
    said_ = [e.get("held") for v in votes for c in (v if isinstance(v, list) else []) if isinstance(c, dict) for e in (c.get("ends") or []) if isinstance(e, dict) and e.get("held") in HELD]
    held = Counter(said_).most_common(1)[0][0] if said_ else ""
    if seen.ring(n, new.get("lies")):
        had = [e["held"] for c in new.get("courses") or () for e in c["ends"] if e["piece"] == SELF and e["held"] not in ("", "sewn")]
        how = had[0] if had else next((h for h in (k for k, _ in Counter(said_).most_common()) if h != "sewn"), held)
        return [{"ends": [{"piece": SELF, "held": how}] * 2}]
    ends = seen.touches(n, new.get("lies"), new.get("over"), aside)
    if not ends:
        return new.get("courses")
    many_ = max(1, len(new.get("courses") or ()))
    return [{"ends": [{"piece": p, "held": HANGS if p == FREE else held} for p in ends]} for _ in range(many_)]


def beneath(marks, order, covers=None):
    """{id: {id: share}}: which later things of the order the edge of a thing meets, and how much of the edge that meets any of them. What goes on under a thing comes out at its edge"""
    out, edges = {n: {} for n in marks}, {}
    at = {n: i for i, n in enumerate(order)}
    rims = {n: {a: look.near(m, max(2, len(m) // 200)) & ~m for a, m in of.items()} for n, of in marks.items()}
    edges = {n: sum(int(m.sum()) for m in of.values()) for n, of in rims.items()}
    for n, of in marks.items():
        for a, m in of.items():
            rim = rims[n][a]
            for o, other in marks.items():
                if covers and beside(covers.get(o) or (), covers.get(n) or ()):
                    continue
                if o != n and at.get(o, -1) > at.get(n, len(at)) and a in other and (k := int((rim & other[a]).sum())):
                    out[n][o] = out[n].get(o, 0) + k
    row = lambda n, o: len({*(covers[n] or ()), *(covers[o] or ())}) == 1      # both on one part of one limb, or growing on the body
    if covers:                                                       # two plates on one arm that stand beside each other, a horn beside an ear: only a long common edge says that one goes on under the other
        out = {n: {o: k for o, k in v.items() if not row(n, o) or k > .3 * min(edges[n], edges[o])} for n, v in out.items()}
    return {n: {o: k / sum(v.values()) for o, k in v.items()} for n, v in out.items()}


def under(over, meets):
    """what lies under each thing: what its edge meets for a good part, and what was said when the edge meets it at all"""
    out = {}
    for n, below in over.items():
        near_ = meets.get(n, {})
        has = [m for m, k in sorted(near_.items(), key=lambda t: -t[1]) if k >= .25 or m in below and k >= .08]
        out[n] = has + ([BODY] if BODY in below or not has else [])
    return out


def told(rows, answers, bands, meets):
    """(rows with their words, what stays open). answers: per question the answers of all passes. A word nobody agrees on is left out and named, never guessed.
    meets: what the edge of each thing meets of the things below it"""
    names, out, open_ = {x["id"] for x in rows}, [], []
    votes = {k: [said(g, rows, k) for g in answers.get(k, ())] for k in FIELDS}
    opened = openings(answers.get("openings", ()), rows)
    band = {x["id"] for x in bands}
    for x in rows:
        n, had = x["id"], {k: [v[x["id"]] for v in votes[k] if x["id"] in v] for k in FIELDS}
        new = {"openings": opened.get(n), "binding": most([v for v in had["binding"] if v in BINDING]), "lies": most([v for v in had["lies"] if v in LIES]),
               "over": many(had["over"], [m for m in names if m != n] + [BODY])}
        if n in band:
            new["courses"] = runs(had["courses"], n, names)
        new["over"] = sorted(new["over"], key=lambda m: (m == BODY, m)) if new["over"] else None
        split = [k for k in ("binding", "lies") if len(set(had[k])) > 1] + (["openings"] if len({str(sorted(v.get(n) or [])) for g in answers.get("openings", ()) if (v := openings([g], rows))}) > 1 else [])
        if split:
            new["unsure"] = split                                    # the passes did not say the same: named first to whoever may correct it
        open_ += [f"{n}: the answers do not agree on {k}, it is left out; write it into this row by hand" for k, v in new.items() if v is None]
        out.append(x | {k: v for k, v in new.items() if v is not None})
    over = under({x["id"]: x.get("over") or [] for x in out}, meets)
    open_ = [t for t in open_ if not t.endswith(" over, it is left out; write it into this row by hand")]      # always settled by what the marks show
    return [x | {"over": over[x["id"]]} for x in out], open_


def behaving(rows, marks, views, work, more, count=3, grown=(), figures=None):
    """({id: its words}, what stays open). One question per group, asked count times. more(pictures, words, seed) asks the model. grown: the parts of the body that come off after the clothes"""
    order = [x["id"] for x in before_hair(layers(rows), natural(grown, rows)[0])]
    asked = [x for x in (*rows, *(x for x in grown if x["id"] in order)) if x.get("type") not in NOT_WORN and marks.get(x["id"])]
    if not asked:
        return {}, []
    bands = [x for x in asked if "type" in x and TYPES[x["type"]][1] == "band"]
    pictures = [str(views[a]) for a in ("000", "090", "180")] + [str(look.marked(views, {x["id"]: marks[x["id"]] for x in asked}, work / "behave.png"))]
    group = {"openings": ask_openings(asked), "manner": ask_manner(asked), "over": ask_over(asked), **({"courses": ask_courses(asked, bands)} if bands else {})}
    with ThreadPoolExecutor(count) as pool:
        jobs = {k: [pool.submit(more, pictures, words, i) for i in range(count)] for k, words in group.items()}
        got = {k: [g for j in v if isinstance(g := j.result(), dict)] for k, v in jobs.items()}
    answers = {"openings": got["openings"], "binding": got["manner"], "lies": got["manner"], "over": got["over"], "courses": got.get("courses", [])}
    sleeves = openings(answers["openings"], asked)                   # what an arm goes through reaches onto the arm, whatever the list says it covers
    own = {x["id"] for x in grown}
    covers = {x["id"]: ["skin"] if x["id"] in own else [*(x.get("covers") or ()), *(["arms"] if {"arm_left", "arm_right"} & set(sleeves.get(x["id"], ())) else [])] for x in asked}
    new, open_ = told(asked, answers, bands, beneath({x["id"]: marks[x["id"]] for x in asked}, order, covers))
    if any(answers.values()):
        if not figures:
            figures = {a: np.any([m[a] for m in marks.values() if a in m] or [np.zeros((1, 1), bool)], 0) for a in ("000", "180")}
        seen, by = Seen({x["id"]: marks[x["id"]] for x in asked}, figures, order), {x["id"]: x for x in asked}
        votes = [said(g, asked, "courses") for g in answers["courses"]]
        head = {n for n, x in by.items() if seen.on_head(n, x.get("type"))}      # what grows on the body has no type
        for x in new:
            x["openings"] = measured(by[x["id"]], x, seen, x["id"] in own)
        for x in new:
            if x["id"] not in head:
                x["over"] = [o for o in x["over"] if o not in head] or [BODY]
            if x["id"] in {b["id"] for b in bands} and (got_ := bound(by[x["id"]], x, seen, [v[x["id"]] for v in votes if x["id"] in v], head)):
                x["courses"] = got_
        open_ = [t for t in open_ if not any(t.startswith(f"{x['id']}: ") and f" {k}, it is left out" in t for x in new for k in ("openings", "courses") if k in x)]
    else:
        return {}, ["the vision model said nothing about how the things behave: start this step again, or write openings, binding, lies and over into the rows of character.json"]
    return {x["id"]: {k: x[k] for k in (*FIELDS, "unsure") if k in x} for x in new}, open_


def carried(rows, before):
    """rows made anew, with the words the rows before them had"""
    had = {x["id"]: {k: x[k] for k in FIELDS if k in x} for x in before}
    return [x | had.get(x["id"], {}) for x in rows]


def wrong(row, names=()):
    """what is no fixed word in a row somebody wrote or corrected"""
    who, bad = row.get("id"), []
    for k, words in (("binding", BINDING), ("lies", LIES)):
        if k in row and row[k] not in words:
            bad.append(f"{who}: {k} must be one of {', '.join(words)}")
    if "openings" in row and (not isinstance(row["openings"], list) or set(map(str, row["openings"])) - set(OPENINGS)):
        bad.append(f"{who}: openings must be a list out of {', '.join(OPENINGS)}")
    if "over" in row and (not isinstance(row["over"], list) or set(map(str, row["over"])) - {*names, BODY}):
        bad.append(f"{who}: over must be a list of ids of this list or {BODY}")
    if "courses" in row and not (isinstance(row["courses"], list) and all(isinstance(c, dict) and isinstance(c.get("ends"), list) and len(c["ends"]) == 2 and all(
            isinstance(e, dict) and e.get("piece") in {*names, SELF, FREE} and e.get("held") in {*HELD, HANGS, ""} for e in c["ends"]) for c in row["courses"])):
        bad.append(f"{who}: every course needs two ends, each with piece (an id of this list, {SELF} or {FREE}) and held ({', '.join(HELD)}, {HANGS} for a free end)")
    return bad
