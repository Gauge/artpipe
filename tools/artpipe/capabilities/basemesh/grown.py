"""Whether a finished body has the proportions of a grown person. An outline alone does not tell."""
import numpy as np
from scipy.spatial import ConvexHull

from .figure import FINGERS, heavy, person, weight_of

AWAY = .3    # most a held value may go from the brief
HEAVY = .5   # and the weight, when the words call the person heavy
DRAWN = .04  # and then the waist is held to the drawing, this far off at most, and not to the limits below
HEADS, LARGE = 6., 7.  # height in heads: less than the first is refused, less than the second is a large head. Grown bodies have 7.7
SHARE = .04  # most a head may be larger, against the height, than on the figure's own dressed sheet
STYLE = .06  # a cartoon figure (trunk=block) may have a large head: so far from its own sheet
# Of the grown bodies of the base (25 to 90 years, thin to heavy) the one nearest to a child: for a woman and for a man.
# Legs are a share of the height below the chin, and the drawing may go a tenth beyond them.
LIMITS = {"waist to hips": (.735, .858, "most"), "waist to chest": (.832, .871, "most"), "legs to height": (.529, .541, "least")}
SHOULDERS = .215, .235  # least between the shoulder joints, as a share of the height below the chin
LOOK = ("Large head: {heads:.1f} heads to the height. Whoever looks at this step has to answer in words: does the bald base alone read as {age} years old? "
        "\"Unsure\" counts as no and stops the figure. No number replaces this answer, and the local vision model may not give it.")


def round_of(points, tris, height):
    """How far it is around the trunk at a height, as a tape measures."""
    a, b = (points[tris[:, k]].reshape(-1, 3) for k in ([0, 1, 2], [1, 2, 0]))
    cut = (a[:, 1] - height) * (b[:, 1] - height) < 0
    a, b = a[cut], b[cut]
    if len(a) < 3:
        return 0.
    return ConvexHull((a + (b - a) * ((height - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None])[:, [0, 2]]).area


def measures(common, points, joints):
    names = list(common.base.joint_names)
    arm = weight_of(common, ("upperarm", "lowerarm", "hand", "thumb", *FINGERS))
    trunk = common.tris[(arm[common.tris] < .5).all(1)]
    top, low, chin = points[:, 1].max(), points[:, 1].min(), common.spots(points)[152, 1]
    tall = top - low
    hip, neck = (joints[names.index(n)][1] for n in ("thigh_l", "neck_01"))
    ways = [round_of(points, trunk, y) for y in np.linspace(hip, neck, 60)]
    waist, chest = min(ways[15:36]), max(ways[33:51])
    hips = max(round_of(points, trunk, y) for y in np.linspace(hip - .06 * tall, hip + .08 * tall, 12))
    wide = np.linalg.norm(joints[names.index("upperarm_l")] - joints[names.index("upperarm_r")])
    return {"height in heads": tall / (top - chin), "waist to hips": waist / hips, "waist to chest": waist / chest,
            "shoulders to height": wide / (chin - low), "legs to height": (hip - low) / (chin - low)}


def waist_drawn(common, points, joints, cameras, masks):
    """Waist to hips and waist to chest of the drawing against the same of the body, both read from the outlines at 000 and one side. None without them."""
    from capabilities.charbase import outline

    side = next((y for y in (90, 270) if y in masks and y in cameras), None)
    if side is None or 0 not in masks:
        return None
    names, tall = list(common.base.joint_names), np.ptp(points[:, 1])
    hip, neck = (joints[names.index(n)][1] for n in ("thigh_l", "neck_01"))

    def width(mask, camera, height):
        row = mask[int(np.clip(camera.row_at(height), 0, len(mask) - 1))]
        middle = int(np.clip(camera(np.array([0, height, 0.]))[0][0], 0, len(row) - 1))
        if not row[middle]:
            return 0.
        ends = np.flatnonzero(np.diff(np.r_[False, row, False]))
        i = np.searchsorted(ends, middle, "right") - 1
        return float(ends[i + 1] - ends[i]) / camera.focal

    def ratios(shown):
        around = lambda ys: [np.pi * np.sqrt((width(shown[0], cameras[0], y) ** 2 + width(shown[side], cameras[side], y) ** 2) / 2) for y in ys]
        ways = around(np.linspace(hip, neck, 60))
        waist, chest, hips = min(ways[15:36]), max(ways[33:51]), max(around(np.linspace(hip - .06 * tall, hip + .08 * tall, 12)))
        return np.array([waist / max(hips, 1e-6), waist / max(chest, 1e-6)])
    own = ratios({y: outline.silhouette(cameras[y](points)[0], common.quads, masks[y].shape) for y in (0, side)})
    return dict(zip(("waist to hips", "waist to chest"), ratios(masks) / np.maximum(own, 1e-6)))


def side_of(words, age, she, he):
    return round(float(she + (he - she) * np.clip((person(words, age)["gender"] - .1) / .8, 0, 1)), 3)


def head(heads, shoulders, words, age, larger=None, block=False):
    """Rows about head and shoulders, the same for a drawing and for a finished body. larger: the head against the dressed sheet, as a share."""
    out = []
    if not block:
        least = side_of(words, age, *SHOULDERS)
        out = [dict(what="grown: height in heads", value=round(float(heads), 2), limit=HEADS, good=bool(heads >= HEADS)),
               dict(what="grown: shoulders to height, at least", value=round(float(shoulders), 3), limit=least, good=bool(shoulders >= least))]
    if larger is not None:
        most = STYLE if block else SHARE
        good = abs(larger) <= most if block else larger <= most
        out.append(dict(what="grown: head against the dressed sheet, larger by", value=round(float(larger), 3), limit=most, good=bool(good)))
    return out


def face_size(found):
    """Size of the face against the figure in one front picture. Eyes, nose and ankles: hair, beard and shoes hide the rest."""
    face, body = np.array(found["face"]), np.array(found["body"])
    eyes = face[[33, 263], 1].mean()
    long = body[[27, 28], 1].mean() - eyes
    return np.array([np.linalg.norm(face[468, :2] - face[473, :2]), np.linalg.norm(face[33, :2] - face[263, :2]), face[1, 1] - eyes]) / long


def drawn(found, mask, camera, words, age, sheet=None, block=False):
    """The same rows on the bald front drawing, before any shape is made. sheet: what was found in the front of the dressed sheet."""
    face, body, rows_ = np.array(found["face"]), np.array(found["body"]), np.flatnonzero(mask.any(1))
    top, low, chin = (camera.height_at(v) for v in (rows_[0], rows_[-1] + 1, face[152, 1]))
    wide = abs(body[11, 0] - body[12, 0]) * camera.distance / camera.focal
    larger = float(np.median(face_size(found) / face_size(sheet))) - 1 if sheet and "face" in sheet and "body" in sheet else None
    return [{**r, "what": "drawing, " + r["what"]} for r in head((top - low) / (top - chin), wide / (chin - low), words, age, larger, block)]


def rows(common, points, joints, words, age, away=None, waist=None):
    """Rows for check.json. away: how far each held value of the fit went from the brief. waist: what waist_drawn gives."""
    out, large = [], heavy(words)
    if away:
        most = {n: HEAVY if n == "weight" and large else AWAY for n in away}
        name = max(away, key=lambda n: abs(away[n]) / most[n])
        out.append(dict(what=f"build and age as in the brief, largest step ({name})", value=round(away[name], 2), limit=most[name], good=abs(away[name]) <= most[name]))
    got = measures(common, points, joints)
    out += head(got["height in heads"], got["shoulders to height"], words, age)
    for name, (she, he, side) in LIMITS.items():
        if waist and name in waist and heavy(words, age):  # a belly is as large as drawn
            off = 1 / waist[name] - 1
            out.append(dict(what=f"grown: {name} against the drawing, off by", value=round(float(off), 3), limit=DRAWN, good=bool(abs(off) <= DRAWN), body=round(float(got[name]), 3)))
            continue
        limit = side_of(words, age, she, he)
        good = bool(got[name] <= limit if side == "most" else got[name] >= limit)
        out.append(dict(what=f"grown: {name}, at {side}", value=round(float(got[name]), 3), limit=limit, good=good))
    return out


def look(rows_, age):
    """What the person who looks has to answer, when a head is large. None if there is nothing to ask."""
    heads = [r["value"] for r in rows_ if r["what"].endswith("height in heads")]
    return LOOK.format(heads=min(heads), age=f"{age:g}") if heads and min(heads) < LARGE else None
