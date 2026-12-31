"""The hand that grips a thing. The source shows of it what fits round the thing, so once the thing has gone it comes whole from a draft,
up to the wrist. The source's pieces of it then belong to the thing's resting correction and hide when the thing moves."""

WORDS = ("hand", "arm", "sleeve")
SURE = .6            # score from which the finder means a whole hand; a cut one stays below
LIMB = .3            # score from which an arm or a sleeve counts
STILL = .85          # least overlap of the arm beyond the wrist in draft and picture: below it the arm moved
UPON = 1 / 3         # least share of the hand that the picture shows on which the draft's hand lies: a hand closing on nothing leaves much of it
WRIST = .3           # most that the two wrists may be apart, against the hand's size
SAME = .5            # overlap from which two finds are one hand
ALIKE = 40           # levels: more than that apart, the draft shows something else there than the picture
MARGIN = .004        # share of the longer side by which a hand is taken wider than the finder's outline


POSE = "The arms and hands stay exactly where they are, in the same pose."      # a model draws a person anew that has less on, and lets empty arms hang down
KEEP = POSE[:-1] + ", with nothing in them."
TAKEN = "the hand on {name} comes whole from the drawing {giver}, up to the wrist; what the picture shows of it rests on {name} and hides when that moves"
LOOSE = "no hand is seen that touches {name}, so none was drawn anew: name the hand that holds it in elements if there is one"
CUT = "no drawing without {name} shows this hand whole with its arm in place, so pieces of it may not fit together: `redo` with another seed, or a drawing of its own"


def said(name, giver):
    return TAKEN.format(name=name, giver=giver) if giver else CUT.format(name=name)


def _grown(mask, by):
    from scipy import ndimage

    return ndimage.binary_dilation(mask, iterations=int(by))


def between(here, one, two):
    """bool: which of the colours `here` lie between those of `one` and `two` (float rows), and the share of `one` in each."""
    import numpy as np

    way, off = one - two, here - two
    share = (off * way).sum(axis=1) / np.maximum((way ** 2).sum(axis=1), 1)
    return (np.abs(way).max(axis=1) >= 30) & (np.abs(off - share[:, None] * way).max(axis=1) < 24), share


def touches(hand, thing, picture=None):
    """Whether the outline of a hand touches or covers the thing. One that is only near it holds something else. In a soft `picture` the
    outlines end a little apart: there it touches where nothing but a passage from one to the other lies between them."""
    import numpy as np
    from scipy import ndimage

    if (ndimage.binary_dilation(hand, np.ones((3, 3))) & thing).any():
        return True
    if picture is None or not hand.any() or not thing.any():
        return False
    reach = 4 * max(2, round(max(hand.shape) * MARGIN))
    (one, at), (two, on) = (ndimage.distance_transform_edt(~m, return_indices=True) for m in (hand, thing))
    way = one + two
    gap = ~hand & ~thing & (way <= way[~hand & ~thing].min() + 1)
    deep = [ndimage.binary_erosion(m, iterations=2) for m in (hand, thing)]
    if way[gap].min() > reach + 1 or not (deep[0].any() and deep[1].any()):
        return False
    rims = ndimage.binary_dilation(gap, iterations=2)
    place = gap | rims & (hand | thing)
    paint = [picture[tuple(i[place] for i in ndimage.distance_transform_edt(~d, return_distances=False, return_indices=True))].astype(np.float32) for d in deep]
    fits, share = between(picture[place].astype(np.float32), *paint)
    of = lambda m: share[m[place]].mean() if (m & place).any() else 0.  # noqa: E731
    soft = 1 - of(hand) + of(thing) > .1                            # their edges are soft, and it runs from one to the other: ground between them stays even
    return bool(soft and (fits & (share > -.1) & (share < 1.1)).mean() >= .9 and (way[gap].min() < 4 or of(gap & (one < two)) - of(gap & (one > two)) >= .2))


def _limb(finds, shape):
    import numpy as np

    return np.any([np.zeros(shape, bool), *(m for w, s, m in finds if w != "hand" and s >= LIMB)], axis=0)


def seen_hands(finds, shape):
    """([bool: each hand], bool: the arms and sleeves) of what the finder saw in one picture."""
    return [m for w, s, m in finds if w == "hand" and s >= SURE], _limb(finds, shape)


def _same(a, b):
    import numpy as np

    return np.count_nonzero(a & b) >= SAME * np.count_nonzero(a | b)


def _wrist(hand, limb, unit):
    """Middle of the place where the arm or the sleeve meets the hand, or None."""
    import numpy as np

    y, x = np.nonzero(_grown(hand, 2 * unit) & limb & ~hand)
    return np.array([y.mean(), x.mean()]) if len(y) else None


def handed_on(rows, hands, hole):
    """Give each drawn hand to the thing in `rows` whose hand it was, and what of the old one it leaves free to the ground. `hands`:
    [(id, old, new)], bool; `hole`: where the round painted."""
    import numpy as np
    import layer_own

    things = [r for r in rows if r.get("role") != "scene"]
    ground = [r for r in rows if r.get("role") == "scene"]
    for _, old, new in hands:
        held = lambda r, m: np.count_nonzero(r["mask"] & m)  # noqa: E731
        whose = max(things, key=lambda r: (held(r, old), held(r, _grown(new, 3))), default=None)
        if whose is None or not held(whose, _grown(old | new, 3)):
            continue
        free = old & ~new & hole
        under = max(ground, key=lambda r: held(r, _grown(old | new, 12)), default=None)
        for r in rows:
            mask = r["mask"] & ~((new | free) & hole)
            mask = mask | new & hole if r is whose else mask | free if r is under else mask if under is not None else r["mask"] & ~(new & hole)
            if not np.array_equal(mask, r["mask"]):
                r.update(mask=mask, made=mask & hole, area=int(mask.sum()), box=layer_own.box(mask) if mask.any() else [0, 0, 0, 0])


class Grip:
    """What the drafts of one removal show of the hands on the thing. `drawn`: {draft: the whole picture as drawn}. `look(pictures)`
    finds `WORDS` in each: [(word, score, bool mask)]. `others`: masks of what else stays; a hand is never laid over those, nor over
    what the picture shows of the arm and the sleeve. Only a hand that touches the thing is one of its hands. A draft's hand counts where it lies on the hand of the picture and ends at its wrist."""

    def __init__(self, picture, gone, drawn, look, others=()):
        from functools import reduce
        import numpy as np

        self.gone, self.drawn, shape = gone, drawn, gone.shape
        self.unit = unit = max(2, round(max(shape) * MARGIN))
        first, *rest = look([picture, *drawn.values()])
        self.hands, apart = [], []
        for _, m in sorted(((s, m) for w, s, m in first if w == "hand" and s >= SURE), key=lambda f: -f[0]):
            if not any(_same(m, o) for o in self.hands):
                (self.hands if touches(m, gone, picture) else apart).append(m)
        limb, self.whole, self.own, self.still = _limb(first, shape), [{} for _ in self.hands], [{} for _ in self.hands], {}
        self.taken = np.any([np.zeros(shape, bool), *(m for m in apart if not any(_same(m, o) for o in self.hands))], axis=0)
        for hand in self.hands:
            arm = _grown(hand, 3 * unit) & limb & ~hand     # who has the arm has the hand, also where that left before as a thing of its own
            for m in others:
                if np.count_nonzero(m & hand) * 2 < np.count_nonzero(hand) and np.count_nonzero(m & arm) * 2 <= np.count_nonzero(arm):
                    self.taken |= m
        self.taken |= limb & ~gone & ~reduce(np.logical_or, self.hands, np.zeros(shape, bool))
        for (name, _), finds in zip(drawn.items(), rest):
            arm = _limb(finds, shape)

            def still(place, arm=arm):
                ring = _grown(place, 3 * unit) & ~place & ~_grown(gone, unit)
                return np.count_nonzero(limb & arm & ring) / max(1, np.count_nonzero((limb | arm) & ring))
            alike = np.abs(drawn[name].astype(np.int16) - picture).max(axis=2) < ALIKE
            self.still[name] = 0.
            for k, hand in enumerate(self.hands):
                self.still[name] += still(_grown(hand, unit))
                reach = _grown(hand, 4 * unit)
                self.own[k][name] = np.any([np.zeros(shape, bool), *(m for w, s, m in finds if w == "hand" and s >= LIMB and (m & reach).sum() * 2 > m.sum()
                                                                     and not any(j != k and (m & o).sum() > (m & hand).sum() for j, o in enumerate(self.hands)))], axis=0)
                there = [(int((m & reach).sum()), s, m) for w, s, m in finds if w == "hand" and s >= SURE and np.count_nonzero(m & hand) >= UPON * np.count_nonzero(hand)
                         and not any(j != k and (m & o).sum() > (m & hand).sum() for j, o in enumerate(self.hands))]
                if not there:
                    continue
                new = max(there, key=lambda t: t[:2])
                place = _grown(hand | new[2], unit)
                ends = _wrist(hand, limb, unit), _wrist(new[2], arm, unit)
                meets = all(e is not None for e in ends) and np.hypot(*(ends[0] - ends[1])) <= WRIST * np.sqrt(np.count_nonzero(hand))
                if meets and still(place) >= STILL:
                    kept = np.count_nonzero(hand & new[2] & alike) / np.count_nonzero(hand)
                    self.whole[k][name] = (kept, place & ~self.taken, new[2])

    def rank(self, name):
        """(how many of the hands draft `name` shows whole, how much of those it leaves as the picture has them, how still its arms are)."""
        whole = [w[name][0] for w in self.whole if name in w]
        return len(whole), sum(whole), self.still[name]

    def donors(self, name):
        """The draft each hand comes from when `name` is laid: that one where it shows the hand whole, else the best of the others, else None."""
        return [name if name in w else max(w, key=lambda n: w[n][0], default=None) for w in self.whole]

    def drawn_hands(self, name):
        """[(the hand as the picture shows it, the draft that gives it, the hand as that one draws it)] when `name` is laid."""
        return [(hand, giver, w[giver][2]) for hand, w, giver in zip(self.hands, self.whole, self.donors(name)) if giver]

    def lay(self, image, name, *, pixel_art=False):
        """(`image` with the hands whole, bool: where that wrote)."""
        import numpy as np
        from draft_join import evened

        out, wrote = image, np.zeros(self.gone.shape, bool)
        givers = self.donors(name)
        for giver in dict.fromkeys(g for g in givers if g):
            place = np.any([w[giver][1] for w, g in zip(self.whole, givers) if g == giver], axis=0)
            for own, g in zip(self.own, givers):            # where the chosen draft draws that hand elsewhere, it would stand beside it
                if g == giver != name and name in own:
                    place = place | _grown(own[name], self.unit)
            place &= ~self.taken                    # the hand and no more: all else beneath the thing is the chosen draft's
            laid = np.where(place[..., None], self.drawn[giver], out)
            out = laid if pixel_art else evened(laid, place, self.drawn[giver], seen=~place & ~self.gone)
            wrote |= place
        return out, wrote
