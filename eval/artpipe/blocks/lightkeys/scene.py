"""Original CC0 3D fixture geometry and orthographic ray intersections."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Ellipsoid:
    centre: tuple
    radii: tuple
    colour: tuple
    angle: float = 0.0
    gloss: float = 0.04

    def intersect(self, origin, direction):
        """First forward ray hit and its analytic outward normal. Miss distance is infinity."""
        c, s = math.cos(self.angle), math.sin(self.angle)
        basis = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        local = ((origin - self.centre) @ basis) / self.radii
        ray = (direction @ basis) / self.radii
        a = np.sum(ray * ray, axis=-1)
        b = np.sum(local * ray, axis=-1)
        disc = b * b - a * (np.sum(local * local, axis=-1) - 1)
        root = np.sqrt(np.maximum(disc, 0))
        near, far = (-b - root) / a, (-b + root) / a
        t = np.where(near > 1e-5, near, far)
        hit = (disc >= 0) & (t > 1e-5)
        n = ((local + np.where(hit, t, 0)[..., None] * ray) / self.radii) @ basis.T
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        return np.where(hit, t, np.inf), n


@dataclass(frozen=True)
class Element:
    name: str
    role: str
    solids: tuple


SUBJECTS = ("garden_robot", "marsh_bird", "horned_beetle")
FLOOR_SLOPE = 0.48
FLOOR_HEIGHT = -1.17
HORIZON_Z = -2.28


def layout(subject, rig, rng):
    """Build a small diorama in view space, with disjoint element depth slabs."""
    side = (-1, 1, -1, 1)[rig]
    palettes = (
        ((81, 170, 168), (42, 95, 109), (245, 183, 94), (213, 122, 101)),
        ((220, 134, 101), (121, 65, 92), (243, 198, 107), (112, 151, 165)),
        ((136, 154, 207), (72, 76, 134), (219, 221, 144), (189, 118, 127)),
        ((139, 174, 101), (57, 104, 89), (246, 159, 93), (136, 124, 178)),
    )
    coat, dark, trim, clay = palettes[rig]
    ink, ivory = (29, 38, 62), (243, 236, 205)
    drift = float(rng.uniform(-0.09, 0.09))

    def make(x, y, z, radii, colour, angle=0.0, gloss=0.04):
        return Ellipsoid((float(side * (x + drift)), y, z), radii, colour, side * angle, gloss)

    if subject == "garden_robot":
        body = [
            make(0, -0.37, 0, (.48, .52, .28), coat),
            make(0.05, 0.36, 0.02, (.57, .39, .26), coat),
            make(.06, .33, .234, (.43, .20, .071), dark),
            make(-.13, .36, .294, (.071, .082, .026), ivory),
            make(.22, .36, .294, (.071, .082, .026), ivory),
            make(.07, -.24, .251, (.13, .12, .04), trim),
            make(-.48, -.28, .02, (.13, .32, .14), dark, -.30),
            make(.49, -.12, .035, (.13, .33, .14), dark, -.48),
            make(-.23, -.87, .01, (.13, .24, .15), dark),
            make(.23, -.87, .01, (.13, .24, .15), dark),
            make(-.22, -1.08, .04, (.23, .105, .18), coat),
            make(.24, -1.08, .04, (.23, .105, .18), coat),
            make(.14, .77, .01, (.037, .20, .04), dark, -.30),
            make(.20, .96, .01, (.10, .087, .09), trim),
        ]
    elif subject == "marsh_bird":
        body = [
            make(-.20, -.27, 0, (.60, .45, .28), coat, .24),
            make(-.58, -.22, -.02, (.39, .12, .11), dark, -.34),
            make(.22, .24, .015, (.20, .49, .22), coat, -.21),
            make(.34, .65, .03, (.29, .25, .244), coat),
            make(.57, .62, .05, (.26, .09, .15), trim, -.12),
            make(.37, .69, .248, (.067, .072, .036), ivory),
            make(.39, .695, .277, (.031, .041, .018), ink),
            make(-.28, -.22, .188, (.41, .27, .118), dark, .35),
            make(-.38, -.27, .279, (.24, .10, .032), coat, .30),
            make(-.18, -.81, 0, (.041, .39, .07), trim, -.13),
            make(.13, -.81, 0, (.041, .39, .07), trim, .11),
            make(-.05, -1.14, .04, (.15, .04, .10), trim),
            make(.21, -1.14, .04, (.15, .04, .10), trim),
        ]
    else:
        body = [
            make(0, -.29, 0, (.59, .55, .29), dark),
            make(-.23, -.34, .17, (.31, .42, .155), coat, -.22, .11),
            make(.23, -.34, .17, (.31, .42, .155), coat, .22, .11),
            make(-.32, -.26, .305, (.093, .084, .034), trim),
            make(.32, -.26, .305, (.093, .084, .034), trim),
            make(0, .29, .055, (.41, .32, .27), coat),
            make(-.19, .33, .266, (.077, .091, .049), ink),
            make(.18, .33, .266, (.077, .091, .049), ink),
            make(-.26, .68, .03, (.095, .28, .086), trim, .38),
            make(.25, .68, .03, (.095, .28, .086), trim, -.38),
        ]
        for x in (-1, 1):
            for j in range(3):
                body.append(make(x * (.55 - .05 * j), -.45 - .16 * j, .02,
                                 (.08, .28, .10), dark, x * (.70 - .23 * j)))
            body.append(make(x * .38, -1.045, .10, (.19, .13, .16), dark))

    scarf_x, scarf_y, scarf_width = {
        "garden_robot": (.02, .015, .47),
        "marsh_bird": (.27, .31, .235),
        "horned_beetle": (0, .04, .46),
    }[subject]
    scarf = (166, 63, 97) if rig in (0, 3) else (76, 139, 129)
    body.extend((
        make(scarf_x, scarf_y, .13, (scarf_width, .092, .18), scarf, .06, .008),
        make(scarf_x + .10, scarf_y - .075, .287, (.085, .09, .042), scarf, 0, .008),
        make(scarf_x + .18, scarf_y - .17, .275, (.064, .15, .048), scarf, .46, .008),
    ))

    rear = []
    for i in range(4):
        rear.append(make(-.72 - .18 * i, -.16 + .17 * i, -.94, (.28, .79 - .09 * i, .22),
                         (104 + 10 * i, 141 + 7 * i, 129 + 6 * i), .15 + .21 * i))
    front_x = .68 + (.12 if rig % 2 else 0)
    front = [
        make(front_x, -1.17, .92, (.42, .45, .29), clay),
        make(front_x, -.85, .92, (.44, .16, .295), dark),
        make(front_x, -.82, 1.05, (.33, .086, .17), ink),
        make(front_x - .07, -.61, .93, (.09, .30, .10), trim, .49),
        make(front_x + .13, -.57, .91, (.10, .36, .12), coat, -.45),
        make(front_x + .05, -.54, 1.06, (.075, .28, .10), coat, -.12),
    ]
    return (
        Element("reeds", "element", tuple(rear)),
        Element(subject, "figure", tuple(body)),
        Element("planter", "element", tuple(front)),
    )


def camera(size):
    """Orthographic rays sampled at pixel centres, with +Y up and +Z camera-facing."""
    w, h = size
    y, x = np.mgrid[0:h, 0:w]
    origin = np.stack(((x + .5 - w / 2) * 3.16 / h, (h / 2 - y - .5) * 3.16 / h,
                       np.full((h, w), 4.0)), axis=-1)
    return origin, np.array([0.0, 0.0, -1.0])


def surfaces(element, origin, ray):
    """Find the first surface within this element, in isolation from all other elements."""
    best = np.full(origin.shape[:2], np.inf)
    normal = np.zeros_like(origin)
    normal[..., 2] = 1
    albedo = np.zeros_like(origin)
    gloss = np.zeros_like(best)
    for solid in element.solids:
        t, n = solid.intersect(origin, ray)
        wins = t < best
        best[wins], normal[wins] = t[wins], n[wins]
        albedo[wins], gloss[wins] = solid.colour, solid.gloss
    mask = np.isfinite(best)
    point = origin + np.where(mask, best, 0)[..., None] * ray
    return point, normal, albedo, gloss, mask
