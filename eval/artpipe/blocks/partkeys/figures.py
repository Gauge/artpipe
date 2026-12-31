"""Original CC0 segmented figures. +X is subject left and -Y faces forward."""

from dataclasses import dataclass
from itertools import pairwise
from math import cos, radians, sin


@dataclass
class Piece:
    parent: str | None
    joint: tuple
    tip: tuple
    solids: list


MODELS = {
    "tall_adult": ("person", "dev"),
    "broad_adult": ("person", "dev"),
    "longhair_adult": ("person", "holdout"),
    "hound": ("quadruped", "dev"),
    "cat": ("quadruped", "holdout"),
    "shorebird": ("bird", "dev"),
    "service_robot": ("robot", "dev"),
    "armoured_robot": ("robot", "holdout"),
    "sixleg_creature": ("generic", "dev"),
}

# Ten takes per mesh identity. Camera yaw, canvas occupancy and style vary
# across each split. Seeds identify takes even when the rig itself is fixed.
TAKES = (
    ("open", 0, .82, "cel_anime"),
    ("fist", 28, .64, "painterly"),
    ("grip", -28, .76, "plain"),
    ("touch", 22, .68, "realistic"),
    ("on_body", 0, .46, "painterly"),
    ("crossed", -18, .76, "cel_anime"),
    ("feet_side", 85, .68, "realistic"),
    ("feet_front", 0, .32, "plain"),
    ("lift", -47, .52, "cel_anime"),
    ("half_closed", 31, .82, "painterly"),
)

INK = (.021, .018, .028)
IVORY = (.82, .75, .62)
SKIN = (.47, .205, .105)


def midpoint(a, b):
    return tuple((x + y) / 2 for x, y in zip(a, b))


class Figure:
    def __init__(self, model, pose):
        self.kind, _ = MODELS[model]
        self.pieces = {}
        self.pose = pose
        if self.kind in ("person", "robot"):
            self.biped(model)
        else:
            self.other(model)

    def ell(self, name, parent, centre, scale, colour, *, joint=None, tip=None,
            angles=(0, 0, 0), shape="ellipsoid"):
        self.pieces.setdefault(name, Piece(parent, joint or centre,
                                           tip or (centre[0], centre[1], centre[2] + scale[2]), []))
        self.pieces[name].solids.append((shape, centre, scale, colour, angles, None))

    def limb(self, name, parent, start, end, radius, colour, *, shape="ellipsoid"):
        length = sum((a - b) ** 2 for a, b in zip(start, end)) ** .5
        self.pieces.setdefault(name, Piece(parent, start, end, []))
        rx, ry = radius if isinstance(radius, tuple) else (radius, radius)
        self.pieces[name].solids.append((shape, midpoint(start, end),
                                         (rx, ry, .5 * length + min(rx, ry) * .65),
                                         colour, (0, 0, 0), tuple(b - a for a, b in zip(start, end))))

    def eyes(self, x, y, z, size, colour, robot=False):
        for side, sign in (("l", 1), ("r", -1)):
            tag = "_" + side
            eye = "eye" + tag
            cx = sign * x
            p = (cx, y, z)
            self.ell(eye, "head", p, (size * 1.10, size * .52, size * .70),
                     INK if robot else colour)
            if robot:
                self.ell(eye, "head", (cx, y - size * .42, z),
                         (size * .68, size * .27, size * .40), (.09, .68, .72))
                continue
            self.ell("eye_white" + tag, eye, (cx, y - size * .34, z),
                     (size, size * .35, size * .52), IVORY)
            self.ell("iris" + tag, eye, (cx, y - size * .62, z),
                     (size * .38, size * .14, size * .45), (.07, .20, .14))
            self.ell("pupil" + tag, "iris" + tag, (cx, y - size * .73, z),
                     (size * .19, size * .09, size * .28), INK)
            self.ell("highlight" + tag, "iris" + tag, (cx - size * .12, y - size * .81, z + size * .16),
                     (size * .10, size * .05, size * .11), IVORY)
            if self.pose == "half_closed":
                self.ell(eye, "head", (cx, y - size * .47, z + size * .33),
                         (size * 1.035, size * .43, size * .39), colour)
            if self.kind == "person":
                self.limb("brow" + tag, "head", (cx - size, y + .005, z + size * .93),
                          (cx + size, y + .005, z + size * 1.09), size * .16, INK)

    def biped(self, model):
        robot = self.kind == "robot"
        armoured = model == "armoured_robot"
        width, coat, pants, skin, hair = {
            "tall_adult": (.95, (.055, .26, .29), (.045, .067, .11), SKIN, (.033, .015, .008)),
            "broad_adult": (1.20, (.48, .12, .046), (.08, .11, .15), (.28, .103, .049), INK),
            "longhair_adult": (1.04, (.28, .13, .42), (.064, .18, .16), (.61, .32, .19), (.08, .038, .017)),
            "service_robot": (1.07, (.11, .39, .42), (.07, .13, .21), (.37, .41, .46), INK),
            "armoured_robot": (1.23, (.55, .24, .06), (.14, .10, .09), (.38, .31, .25), INK),
        }[model]
        shell = "box" if robot else "ellipsoid"
        self.ell("body", None, (0, 0, 1.10), (.22 * width, .115 * width, .39), coat, shape=shell)
        self.ell("body", None, (0, 0, .91), (.195 * width, .117, .19), pants)
        # Front trim stays on the body and supplies seam-like visual distractors.
        if armoured:
            self.ell("body", None, (0, -.135, 1.29), (.242, .064, .145), pants)
            self.ell("body", None, (0, -.173, 1.29), (.226, .043, .119), coat)
            self.ell("body", None, (0, -.129, 1.04), (.184, .047, .057), skin)
        else:
            self.ell("body", None, (0, -.121, 1.30), (.10, .03, .08), pants, shape=shell)
        if model == "longhair_adult":
            self.ell("body", None, (0, -.008, 1.024), (.215, .137, .224), coat)
            self.ell("body", None, (0, -.134, 1.063), (.206, .014, .027), pants)
        elif model == "broad_adult":
            self.limb("body", None, (0, -.119, 1.34), (0, -.131, .97), .012, pants)
            self.limb("body", None, (-.095, -.114, 1.14), (-.163, -.114, 1.18), .012, pants)
            self.limb("body", None, (.095, -.114, 1.14), (.163, -.114, 1.18), .012, pants)
        elif not armoured:
            for x in (-.09, .09):
                self.ell("body", None, (x * width, -.108, 1.01), (.062, .019, .059),
                         tuple(c * .72 for c in coat), shape="box")
        if not robot:
            self.limb("neck", "body", (0, 0, 1.41), (0, 0, 1.54), .066, skin)
        self.ell("head", "body", (0, -.006, 1.65), (.123 * width, .103, .153), skin,
                 joint=(0, 0, 1.51), shape="ellipsoid" if armoured else shell)
        if not robot:
            self.ell("head", "body", (0, -.026, 1.588), (.097 * width, .086, .083), skin)
            self.ell("hair", "head", (0, .018, 1.737), (.13 * width, .109, .097), hair)
            for sign in (-1, 1):
                length = .19 if model == "longhair_adult" else .082
                self.ell("hair", "head", (sign * .101 * width, .056, 1.70 - length * .44),
                         (.046, .064, length), hair, angles=(0, sign * -.16, 0))
                self.ell("hair", "head", (sign * .05, -.052, 1.767), (.083, .048, .049),
                         hair, angles=(0, sign * .32, 0))
            for tag, sign in (("_l", 1), ("_r", -1)):
                self.ell("ear" + tag, "head", (sign * .12 * width, -.003, 1.633), (.031, .021, .044), skin)
            self.ell("nose", "head", (0, -.108, 1.629), (.025, .041, .034), skin)
            self.ell("mouth", "head", (0, -.108, 1.587), (.043, .019, .009), (.17, .039, .028))
        else:
            self.ell("head", "body", (0, -.108, 1.66), (.112, .025, .072), pants, shape="box")
            if armoured:
                self.ell("head", "body", (0, .003, 1.742), (.147, .106, .080), coat)
                self.ell("head", "body", (0, -.071, 1.581), (.115, .077, .042), skin)
            else:
                self.limb("antenna", "head", (.055, .026, 1.77), (.077, .026, 1.91), .011, pants)
                self.ell("antenna", "head", (.077, .026, 1.91), (.026, .026, .026), coat)
        self.eyes(.054 * width, -.105, 1.674, .027 if not robot else .043, skin, robot)

        wrists = {
            "open": (.54, -.16, 1.33), "fist": (.45, -.19, 1.44), "grip": (.36, -.26, 1.20),
            "touch": (.153, -.33, 1.28), "on_body": (.10, -.155, 1.13),
            "crossed": (-.15, -.22, 1.22), "feet_side": (.32, -.02, .94),
            "feet_front": (.34, -.04, .94), "lift": (.37, -.12, 1.03),
            "half_closed": (.32, -.025, .93),
        }
        for side, sign in (("l", 1), ("r", -1)):
            t = "_" + side
            shoulder = (.19 * width * sign, 0, 1.34)
            up = self.pose in ("open", "fist") and sign == 1
            elbow = (sign * (.34 if up else .32) * width, -.03, 1.12)
            wx, wy, wz = wrists[self.pose] if sign == 1 or self.pose in ("touch", "crossed") else (.33, -.035, .94)
            wrist = (sign * wx, wy - (.075 if sign == -1 and self.pose == "crossed" else 0), wz)
            self.limb("upper_arm" + t, "body", shoulder, elbow, (.081, .073), coat, shape=shell)
            if armoured:
                self.ell("upper_arm" + t, "body", (shoulder[0] + .053 * sign, -.012, shoulder[2]),
                         (.119, .115, .103), skin)
            self.limb("forearm" + t, "upper_arm" + t, elbow, wrist, (.063, .059), coat, shape=shell)
            mode = self.pose if sign == 1 or self.pose == "touch" else "relaxed"
            self.hand(t, sign, wrist, mode, skin, shell)
            hip = (sign * .104 * width, .005, .94)
            knee = (sign * .126 * width, -.031, .54)
            ankle = (sign * .144 * width, .005, .145)
            if self.pose == "lift" and sign == 1:
                knee = (sign * .16, -.24, .69)
                ankle = (sign * .16, -.26, .32)
            self.limb("upper_leg" + t, "body", hip, knee, (.106 * width, .099), pants, shape=shell)
            self.limb("lower_leg" + t, "upper_leg" + t, knee, ankle, (.080 * width, .073), pants, shape=shell)
            x, y, z = ankle
            self.ell("foot" + t, "lower_leg" + t, (x, y - .055, z - .037), (.084, .135, .067),
                     hair if not robot else coat, joint=ankle, shape=shell)
            if robot:
                for i in range(3):
                    self.ell(f"toe{t}_{i + 1}", "foot" + t,
                             (x + (i - 1) * .048, y - .161, z - .044), (.029, .054, .035),
                             skin, shape=shell)

    def hand(self, tag, sign, wrist, mode, colour, shell):
        angle = {"open": 51, "fist": 62, "grip": 7, "touch": 180,
                 "on_body": 192, "crossed": 178}.get(mode, -86)
        a = radians(angle)
        along = (cos(a) * sign, 0, sin(a))
        across = (-sin(a) * sign, 0, cos(a))

        def point(u, v, depth=0):
            return tuple(wrist[i] + u * along[i] + v * across[i] + (depth if i == 1 else 0) for i in range(3))

        hand = "hand" + tag
        self.limb(hand, "forearm" + tag, wrist, point(.088, 0), (.044, .026), colour, shape=shell)
        curl = {"fist": .85, "grip": .65, "relaxed": .24, "crossed": .17}.get(mode, .04)
        for i, finger in enumerate(("thumb", "index", "middle", "ring", "pinky")):
            v = (.021, .024, .008, -.010, -.025)[i]
            u = .044 if i == 0 else .082
            length = (.062, .077, .089, .078, .057)[i]
            spread = (.042, .012, .003, -.007, -.015)[i]
            path = [point(u, v), point(u + length * .5, v + spread * .52, -.022 * curl),
                    point(u + length * (1 - .40 * curl), v + spread, -.054 * curl),
                    point(u + length * (1 - 1.04 * curl), v + spread, -.070 * curl)]
            if mode == "fist":
                if i == 0:
                    path = [point(.044, .021), point(.064, .041, -.017),
                            point(.093, .033, -.035), point(.095, .012, -.042)]
                else:
                    knuckle = u + length * .46
                    path = [point(u, v), point(knuckle, v, -.010),
                            point(knuckle - .006, v, -.037), point(u - .013, v, -.027)]
            for k, (start, end) in enumerate(pairwise(path)):
                self.limb(finger + tag, hand, start, end, (.012 if i == 0 else .010) - k * .001, colour)
            self.pieces[finger + tag].tip = path[-1]
        if mode == "grip":
            c = point(.11, 0, -.040)
            self.limb("prop", None, (c[0], c[1], c[2] - .12), (c[0], c[1], c[2] + .15),
                      .035, (.51, .23, .048), shape="cylinder")
            self.ell("prop", None, (c[0], c[1], c[2] + .155), (.052, .052, .052), (.65, .42, .105))

    def other(self, model):
        bird = self.kind == "bird"
        odd = self.kind == "generic"
        cat = model == "cat"
        fur = {"hound": (.39, .17, .061), "cat": (.14, .14, .20),
               "shorebird": (.27, .34, .40), "sixleg_creature": (.12, .46, .32)}[model]
        light = tuple(c * .56 + .22 for c in fur)
        dark = tuple(c * .40 for c in fur)
        self.ell("body", None, (0, .10, .64), (.155, .355, .185) if cat else (.206, .38 if not odd else .31, .245), fur)
        self.ell("body", None, (0, -.156, .68), (.129, .16, .179) if cat else (.158, .19, .224), light)
        hz = 1.18 if bird else (.84 if cat else .91)
        hy = -.19 if bird else -.28
        self.limb("head", "body", (0, -.09, .73), (0, hy, hz), .092 if bird else .13, fur)
        self.ell("head", "body", (0, hy, hz), (.151, .106, .105) if cat else (.132, .144, .124), fur)
        if bird:
            self.limb("beak", "head", (0, hy - .10, hz - .019), (0, hy - .32, hz - .055),
                      (.045, .026), (.48, .23, .045))
        elif not odd:
            self.ell("head", "body", (0, hy - (.084 if cat else .117), hz - .06),
                     (.086, .052, .049) if cat else (.092, .121, .059), light)
            self.ell("nose", "head", (0, hy - (.132 if cat else .224), hz - .043),
                     (.026, .013, .019) if cat else (.047, .034, .031), INK)
            self.ell("mouth", "head", (0, hy - (.115 if cat else .17), hz - .096), (.050, .022, .012), dark)
            for side, sign in (("l", 1), ("r", -1)):
                self.limb("ear_" + side, "head", (sign * .105, hy + .025, hz + .067),
                          (sign * .155, hy + .015, hz + (.168 if cat else -.067)),
                          (.066, .030) if cat else (.047, .029), dark, shape="cone" if cat else "ellipsoid")
        if not odd:
            self.eyes(.081 if cat else .092, hy - (.090 if cat else .104), hz + .019, .029, dark)
        else:
            for x, z, size in ((0, hz + .046, .049), (-.086, hz, .03), (.086, hz, .03)):
                self.ell("head", "body", (x, hy - .133, z), (size, .034, size), IVORY)
                self.ell("head", "body", (x, hy - .159, z), (size * .49, .019, size * .59), INK)
        tail = [(0, .40, .68), (0, .60, .64 if bird else .79), (.11, .74, .63 if bird else .93)]
        if cat:
            tail = [(0, .39, .64), (.026, .51, .73), (.041, .59, .92), (.03, .54, 1.05)]
        for start, end in pairwise(tail):
            self.limb("tail", "body", start, end, (.094, .049) if bird else (.032 if cat else .046), dark)
        for side, sign in (("l", 1), ("r", -1)):
            t = "_" + side
            if bird:
                self.limb("wing" + t, "body", (sign * .14, -.14, .77),
                          (sign * .24, .36, .64), (.11, .14), dark)
                for i in range(4):
                    self.limb("wing" + t, "body", (sign * .22, .10 + i * .04, .71 - i * .03),
                              (sign * .23, .49 + i * .034, .63 - i * .033), .032, fur)
            for i, y in enumerate((.04,) if bird else ((-.22, .06, .30) if odd else (-.22, .30))):
                x = (.10 if bird else .11 if cat else .145) * sign
                lift = .22 if self.pose == "lift" and sign == 1 and i == 0 else 0
                hip = (x, y, .62)
                knee = (x * (1.65 if odd else 1.03), y + .07, .31 + lift * .50)
                ankle = (x * (2.20 if odd else 1.07), y - lift * .4, .14 + lift)
                if odd:
                    name = f"leg_{i + 1 + (3 if sign < 0 else 0)}"
                    self.limb(name, "body", hip, knee, .056, dark)
                    self.limb(name, "body", knee, ankle, .044, fur)
                    continue
                if bird:
                    upper, lower, foot = ("upper_leg", "lower_leg", "foot")
                elif i == 0:
                    upper, lower, foot = ("upper_foreleg", "lower_foreleg", "forepaw")
                else:
                    upper, lower, foot = ("upper_hindleg", "lower_hindleg", "hindpaw")
                self.limb(upper + t, "body", hip, knee, .033 if bird else (.062 if cat else .080), fur)
                self.limb(lower + t, upper + t, knee, ankle, .022 if bird else (.041 if cat else .052), light)
                ax, ay, az = ankle
                foot_colour = (.43, .22, .081) if bird else dark
                self.ell(foot + t, lower + t, (ax, ay - .041, az - .027), (.044, .075, .033),
                         foot_colour, joint=ankle)
                for j in range(3):
                    toe = ("toe" if bird else foot.replace("paw", "toe")) + t + f"_{j + 1}"
                    self.limb(toe, foot + t, (ax + (j - 1) * .020, ay - .070, az - .026),
                              (ax + (j - 1) * .037, ay - (.14 if bird else .11), az - .029),
                              .012 if bird else .015, foot_colour)
