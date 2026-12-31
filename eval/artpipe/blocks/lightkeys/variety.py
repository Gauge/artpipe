"""Additional original 3D layouts and coverage-resolved antialiasing."""

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from lightkeys.build_cases import background, byte, flatlit, layerset, light_split, maps_for_surface, render
from lightkeys.scene import FLOOR_HEIGHT, FLOOR_SLOPE, Element, Ellipsoid, camera, surfaces

LAYOUTS = ("studio_kettle", "display_helmet", "courtyard_courier", "greenhouse_gardener",
           "reading_room", "desert_pass")


@dataclass(frozen=True)
class Box:
    centre: tuple
    half: tuple
    colour: tuple
    gloss: float = .01

    def intersect(self, origin, direction):
        local = origin - self.centre
        d = np.broadcast_to(direction, local.shape)
        moving = d != 0
        inside = np.abs(local) <= self.half
        divisor = np.where(moving, d, 1)
        lo = (-np.asarray(self.half) - local) / divisor
        hi = (np.asarray(self.half) - local) / divisor
        near = np.where(moving, np.minimum(lo, hi), np.where(inside, -np.inf, np.inf)).max(axis=-1)
        far = np.where(moving, np.maximum(lo, hi), np.where(inside, np.inf, -np.inf)).min(axis=-1)
        t = np.where(near > 1e-5, near, far)
        hit = (near <= far) & (t > 1e-5) & np.isfinite(t)
        p = local + np.where(hit, t, 0)[..., None] * d
        axis = np.argmax(np.abs(p) / self.half, axis=-1)
        n = np.eye(3)[axis] * np.sign(p)
        return np.where(hit, t, np.inf), n


def solids_for(name, variant, rng):
    ink, cream, skin = (37, 41, 61), (233, 213, 163), (164, 104, 79)
    primary, secondary = (
        ((179, 73, 61), (84, 143, 153)), ((83, 121, 171), (213, 134, 67)),
        ((72, 129, 99), (211, 126, 101)), ((166, 108, 150), (129, 151, 94)),
    )[variant]
    flip = -1 if variant % 2 else 1
    drift = float(rng.uniform(-.13, .13))

    def e(x, y, z, r, colour, angle=0, gloss=.04):
        return Ellipsoid((flip * (x + drift), y, z), r, colour, angle * flip, gloss)

    def b(x, y, z, r, colour):
        return Box((flip * (x + drift), y, z), r, colour)

    def el(label, *parts, role="element"):
        return Element(label, role, parts)

    if name == "studio_kettle":
        # A ring handle in the XY plane, with a real gap between it and the vessel.
        angles = np.linspace(.65, 5.63, 15)
        handle = [e(-.52 - .43*np.cos(a), -.18 + .46*np.sin(a), 0, (.089, .089, .10), ink)
                  for a in angles]
        return (el("kettle", *handle,
                   e(.09, -.58, 0, (.69, .57, .46), primary, gloss=.26),
                   e(.82, -.28, .03, (.18, .52, .16), primary, -.51, .22),
                   e(.09, -.10, .02, (.46, .13, .39), cream, gloss=.18),
                   e(.09, .04, .01, (.15, .11, .12), ink)),)
    if name == "display_helmet":
        return (el("helmet", e(0, -.45, 0, (.78, .74, .49), secondary, gloss=.28),
                   e(.04, -.36, .30, (.66, .33, .22), ink, gloss=.28),
                   e(-.58, -.58, .13, (.18, .24, .30), primary, gloss=.18),
                   e(.58, -.58, .13, (.18, .24, .30), primary, gloss=.18),
                   e(.11, -.41, .511, (.40, .038, .045), cream, .12, .01)),)
    if name in ("courtyard_courier", "greenhouse_gardener"):
        gardener = name == "greenhouse_gardener"
        x = -.22 if gardener else .16
        jacket = secondary if gardener else primary
        adult = [
            e(x-.14, -.68, 0, (.116, .44, .118), ink, -.08),
            e(x+.15, -.65, .02, (.123, .46, .13), ink, .12),
            e(x-.19, -1.095, .07, (.162, .085, .17), (72, 58, 49)),
            e(x+.17, -1.09, .10, (.17, .085, .18), (72, 58, 49)),
            e(x, .0, .025, (.30, .47, .194), jacket),
            b(x+.03, -.25, .16, (.28, .051, .06), ink),
            e(x-.30, -.06, .008, (.105, .36, .11), jacket, -.28),
            e(x+.30, -.04, .035, (.11, .33, .106), jacket, .30),
            e(x-.385, -.40, .045, (.072, .11, .076), skin),
            e(x+.385, -.35, .055, (.072, .11, .076), skin),
            e(x, .40, .03, (.082, .11, .09), skin),
            e(x, .61, .03, (.174, .234, .153), skin),
            e(x, .77, .015, (.18, .12, .155), (88, 81, 76)),
            e(x+.028, .593, .162, (.047, .055, .066), skin, -.17),
            e(x-.066, .652, .16, (.030, .013, .024), ink),
            e(x+.068, .651, .161, (.030, .013, .024), ink),
            e(x+.01, .52, .142, (.106, .042, .038), (115, 101, 94)),
            e(x+.03, .24, .186, (.063, .19, .032), cream, -.22),
        ]
        if gardener:
            adult += [e(x, .795, .01, (.28, .048, .21), cream),
                      e(x, .837, .01, (.15, .085, .14), secondary),
                      b(x, -.125, .202, (.174, .24, .043), (154, 115, 74))]
            rear = el("trellis", b(-.78, -.21, -.92, (.043, .83, .05), ink),
                      b(-.38, -.23, -.92, (.043, .81, .05), ink),
                      *(b(-.58, y, -.92, (.48, .031, .05), cream) for y in (.44, .12, -.24)))
            front = el("planter", b(.13, -1.16, .79, (.39, .27, .25), (146, 95, 68)),
                       e(.11, -.77, .83, (.098, .41, .089), secondary, -.42),
                       e(-.10, -.64, .82, (.105, .37, .093), (81, 139, 92), .32))
        else:
            adult += [e(x-.17, -.06, .19, (.037, .35, .036), cream, -.49),
                      b(x-.21, -.29, .21, (.115, .14, .065), secondary)]
            rear = el("arch", b(.91, -.20, -.93, (.22, .72, .13), cream),
                      b(-.17, -.20, -.93, (.20, .72, .13), cream),
                      e(.38, .61, -.93, (.67, .24, .13), cream))
            front = el("crate", b(.46, -1.19, .81, (.39, .32, .32), secondary),
                       b(.46, -.99, 1.14, (.32, .056, .025), cream))
        return (rear, el("gardener" if gardener else "courier", *adult, role="figure"), front)
    if name == "reading_room":
        rear = el("bookshelf", b(-.82, -.09, -1.16, (.53, .84, .15), (114, 70, 62)),
                  *(b(-1.16 + .13*i, .23 - .035*(i % 3), -.964, (.043, .20, .047), c)
                    for i, c in enumerate((cream, secondary, primary, secondary, cream, ink))))
        table = el("table", b(.25, -.47, -.25, (.78, .103, .26), primary),
                   b(-.35, -.81, -.25, (.078, .43, .10), primary),
                   b(.86, -.81, -.25, (.078, .43, .10), primary))
        lamp = el("lamp", e(.51, -.37, .14, (.25, .072, .08), ink),
                  b(.52, -.04, .14, (.035, .34, .039), ink),
                  e(.52, .25, .17, (.34, .23, .13), cream, gloss=.15),
                  e(.52, .125, .228, (.29, .093, .087), (255, 185, 91)))
        chair = el("chair", b(-.53, -.65, .87, (.37, .10, .22), secondary),
                   b(-.53, -.24, .87, (.36, .32, .10), secondary),
                   b(-.82, -.99, .89, (.060, .30, .08), primary),
                   b(-.24, -.99, .89, (.060, .30, .08), primary))
        return rear, table, lamp, chair

    ridge = el("mesa", b(.82, -.25, -.94, (.48, .54, .13), primary),
               e(.82, .30, -.94, (.64, .14, .17), cream),
               e(.35, -.34, -.94, (.46, .40, .19), secondary, -.36))
    bluff = el("rock_arch", e(-.93, -.26, -.03, (.32, .76, .22), primary, -.33),
               e(-.19, -.24, -.03, (.25, .69, .22), primary, .25),
               e(-.56, .45, -.03, (.60, .22, .22), secondary, .13))
    cactus = el("cactus", e(.12, -.99, .96, (.18, .59, .11), (81, 133, 95)),
                e(-.11, -.84, .94, (.10, .34, .12), (89, 149, 100), .48),
                e(.38, -.82, .94, (.10, .39, .12), (89, 149, 100), -.43))
    return ridge, bluff, cactus


def scenery(origin, name, style, rig_id):
    field, floor = background(origin, style, rig_id)
    x, y, z = np.moveaxis(field["point"], -1, 0)
    if name in ("studio_kettle", "display_helmet"):
        studio = np.clip(.73 + .17*y - .05*x*x, .38, .94)
        rgb = studio[..., None] * ([207, 203, 207] if name == "studio_kettle" else [144, 178, 202])
    elif name in ("reading_room", "greenhouse_gardener"):
        walls = np.where((np.sin(18*x) > .05)[..., None], [164, 159, 133], [183, 176, 153])
        boards = np.where((np.cos(15*(x + .08*z)) > .20)[..., None], [153, 106, 79], [171, 124, 95])
        rgb = np.where(floor[..., None], boards, walls)
    elif name == "desert_pass":
        clouds = .47 + .12*np.sin(2*x + rig_id) + .13*np.sin(5*x)
        sky = np.where((y > clouds)[..., None], [216, 179, 160], [181, 144, 155])
        dunes = np.where((np.sin(4*x - 1.3*z) > 0)[..., None], [194, 144, 101], [204, 157, 120])
        rgb = np.where(floor[..., None], dunes, sky)
    else:
        garden = np.where((y > .54 + .17*np.cos(3*x))[..., None], [189, 205, 201], [133, 165, 147])
        pavement = np.where((np.cos(12*x) * np.cos(10*z) > 0)[..., None], [189, 168, 150], [171, 150, 136])
        rgb = np.where(floor[..., None], pavement, garden)
    return maps_for_surface(field["point"], field["normal"], rgb, field["gloss"],
                            np.ones_like(floor), style), floor


def perturb(elements, rng):
    """Change coherent silhouettes, placement and pigment while preserving depth order."""
    out = []
    for element in elements:
        scale = rng.uniform(.87, 1.10)
        dx = rng.uniform(-.17, .17)
        middle_x = float(np.mean([shape.centre[0] for shape in element.solids]))
        solids = []
        for shape in element.solids:
            x, y, z = shape.centre
            floor_y = FLOOR_HEIGHT - FLOOR_SLOPE*z
            centre = (middle_x+(x-middle_x)*scale+dx, floor_y+(y-floor_y)*scale, z)
            axes = "half" if isinstance(shape, Box) else "radii"
            radii = tuple(v*scale if i < 2 else v for i, v in enumerate(getattr(shape, axes)))
            colour = shape.colour
            if colour != (255, 185, 91) and max(colour)-min(colour) > 30:
                colour = tuple(int(v) for v in np.roll(colour, 1))
            solids.append(replace(shape, centre=centre, colour=colour, **{axes: radii}))
        out.append(replace(element, solids=tuple(solids)))
    return tuple(out)


def geometry(index, size, seed, *, holdout=False):
    name = LAYOUTS[index % len(LAYOUTS)]
    variant = (index // len(LAYOUTS)) % 4
    style = "cel" if variant in (0, 1) else "painterly"
    aa = variant in (1, 2)
    samples = 2 if aa else 1
    outline = ((24, 24, 28), (99, 53, 96), None, None)[variant]
    origin, ray = camera(tuple(n * samples for n in size))
    backdrop, floor = scenery(origin, name, style, variant)
    rng = np.random.default_rng(seed)
    elements = solids_for(name, variant, rng)
    if holdout:
        elements = perturb(elements, rng)
    fields = [("background", "background", backdrop)]
    for element in elements:
        point, normal, rgb, gloss, mask = surfaces(element, origin, ray)
        mask &= ~floor | (point[..., 2] >= backdrop["point"][..., 2] - 1e-10)
        if outline is not None:
            edge = mask & (ndimage.distance_transform_edt(mask) <= origin.shape[0] / 250)
            rgb[edge] = outline
            gloss[edge] = 0
        field = maps_for_surface(point, normal, rgb, gloss, mask, style)
        glow = (rgb[..., 0] == 255) & (rgb[..., 1] == 185) & (rgb[..., 2] == 91) & mask
        if glow.any():
            field["emission"] = glow[..., None] * np.array([.31, .13, .045])
        fields.append((element.name, element.role, field))
    subject_type = ("object", "object", "character", "character", "scene", "scene")[index % len(LAYOUTS)]
    backdrop_type = {"studio_kettle": "gradient", "display_helmet": "gradient",
                     "reading_room": "stripes", "greenhouse_gardener": "stripes"}.get(name, "textured")
    return style, name, variant, elements, fields, floor, {
        "layout": name, "samples": samples ** 2, "subject_type": subject_type,
        "backdrop": backdrop_type, "outline": outline,
    }


def average(a):
    return (a[::2, ::2].astype(np.float32) + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) * .25


def render_antialiased(elements, fields, floor, light, style, size):
    """Resolve four subpixel samples per isolated element, then composite the resolved layers."""
    w, h = size
    high, key = render(elements, fields, floor, light, style, (w * 2, h * 2))
    lit = layerset.LayerSet(w, h, source=high.source)
    splits, shadows = [], []
    by_name = {layer.name: layer for layer in key.layers}
    shadow_map = {row["name"]: row for row in key.shadows}
    for layer in high.ordered():
        coverage = layer.alpha.astype(np.float32)[..., None] / 255
        weight = np.maximum(average(coverage), 1e-9)
        alpha = byte(weight[..., 0] * 255)
        if layer.name in shadow_map:
            rgba = np.dstack((layer.rgba[::2, ::2, :3], alpha))
            shadows.append({**shadow_map[layer.name], "rgba": rgba})
        else:
            ls = by_name[layer.name]
            pigment = coverage * ls.albedo
            pigment_avg = average(pigment)
            albedo = byte(pigment_avg / weight)
            shading = byte(average(pigment * ls.shading) / np.maximum(pigment_avg, 1e-9))
            highlight = byte(average(coverage * ls.highlight) / weight)
            normal = average(coverage * ls.normal)
            normal[alpha == 0] = [0, 0, 1]
            normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
            depth = average(coverage[..., 0] * ls.depth) / weight[..., 0]
            residual = shading / 255 - light_split.encode(np.minimum(light_split.shade(normal, light), 1))
            rgba = layerset.bleed_colour(np.dstack((light_split.recompose(albedo, shading, highlight), alpha)), 2)
            splits.append(light_split.LayerSplit(ls.name, alpha, albedo, shading, highlight, normal, depth,
                                                 residual, np.full(alpha.shape, -1, np.int16), role=ls.role, z=ls.z))
        lit.add(layer.name, rgba, role=layer.role, z=layer.z, blend=layer.blend, source=layer.source)
    return lit, light_split.Split(w, h, splits, shadows, light, {"engine": "analytic_3d", "samples": 4})
