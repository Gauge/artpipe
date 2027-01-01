"""One description of a part for three meshes: `shape` with sharp edges, `high` with round edges, `low` with cut edges.

    from partkit import Kit, box
    def build(level):
        k = Kit(level)
        body = k.ease(box(-90, 90, -35, 35, 0, 232), lambda c, e: c.Z > 231, 2)
        return {"body": body, "grip": k.turned([(0, 9), (.1, 12), (.9, 12), (1, 9)], (0, 0, 232), (0, 0, 300))}

`high` is the source for baking, `low` the light mesh. For the CAD Python, in millimetres with Z up."""
from pathlib import Path

from build123d import (Axis, Box, CenterOf, Plane, Polyline, Pos, ShapeList, Text, Vector, chamfer, fillet, make_face, revolve)

LEVELS = ("shape", "high", "low")
FINE = {"shape": (.03, .15), "high": (.01, .1), "low": (.07, .32)}      # distance in mm and angle in radians for tessellate()
CUT = .7            # a cut edge takes less than a round one, so both look equally wide


def lettering(text, size, font_file, **style):
    """A text sketch from an explicit font file in the closed area's inputs."""
    font = Path(font_file)
    if not font.is_file():
        raise ValueError(f"missing lettering font {font}; pass a font file from --inputs")
    return Text(text, size, font_path=str(font), **style)


def box(x0, x1, y0, y1, z0, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def closed_body(shape, fine=FINE["shape"]):
    """A closed body for mesh cuts: a build123d solid or (points, faces), welded. An open one is refused."""
    import manifold3d
    import numpy as np
    from assemble import arrays
    if isinstance(shape, manifold3d.Manifold):
        return shape
    points, faces = arrays(shape, fine)
    _, first, same = np.unique(np.round(points, 5), axis=0, return_index=True, return_inverse=True)
    faces = same.reshape(-1)[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    out = manifold3d.Manifold(manifold3d.Mesh(np.asarray(points[first], np.float32), np.asarray(faces, np.uint32)))
    if out.status() != manifold3d.Error.NoError or out.is_empty():
        raise ValueError(f"the body is not closed: {out.status()}")
    return out


def screw(wide, pitch, long, at=(0, 0, 0), *, play=0., deep=.6, count=32):
    """A right-handed thread on its core as one closed body along Z from `at`. The nut is `closed_body(nut) - screw(..., play=.12)`: the
    same thread, wider by `play` mm all round. `deep` is the depth of the thread in shares of the pitch. Join and cut with + and -."""
    import manifold3d
    import numpy as np
    share = np.arange(count) / count
    flank = np.clip(np.minimum(np.abs(share - .5) * 2 - .12 + play / pitch, .76) / .76, 0, 1)     # narrow crest, wide root, straight flanks
    r, turn = wide / 2 - deep * pitch * (1 - flank) + play, 2 * np.pi * share
    section = manifold3d.CrossSection([np.column_stack((r * np.cos(turn), r * np.sin(turn)))])
    turns = long / pitch
    return section.extrude(long, max(8, int(turns * 16)), 360. * turns).translate(tuple(float(v) for v in at))


def prism(outline, low, high, axis="y"):
    """A closed body from an outline, lifted from `low` to `high`: corners are (x, z) for axis y as `sight.py trace` reads them from the
    front, (y, z) for x and (x, y) for z. Either way round; doubled corners are dropped."""
    import manifold3d
    import numpy as np
    p = np.asarray(outline, float)
    p = p[np.linalg.norm(p - np.roll(p, 1, 0), axis=1) > 1e-6]
    if len(p) < 3:
        raise ValueError("an outline needs three corners")
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
        p = p[::-1]
    out = manifold3d.CrossSection([p.tolist()]).extrude(float(high - low))
    return {"z": lambda: out.translate((0, 0, float(low))), "y": lambda: out.rotate((90, 0, 0)).translate((0, float(high), 0)),
            "x": lambda: out.rotate((90, 0, 90)).translate((float(low), 0, 0))}[axis]()


def worn_plate(outline, holes=(), half=5., radius=2., edge=2., cell=.5):
    """A thick plate around y = 0 whose rim is rounded, as castings, grips and worn boards are. `outline` and `holes` are (x, z) corners;
    `half` its thickness and `radius` may be numbers or functions of x and z. `edge` is the length of the triangles in mm."""
    import manifold3d
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy import ndimage
    half, radius = (v if callable(v) else (lambda x, z, v=v: v) for v in (half, radius))
    outline = np.asarray(outline, float)
    low = outline.min(0) - 6
    n = np.ceil((outline.max(0) + 6 - low) / cell).astype(int)
    image = Image.new("1", tuple(n.tolist()))
    draw, px = ImageDraw.Draw(image), lambda p: [tuple(v) for v in ((np.asarray(p, float) - low) / cell).tolist()]
    draw.polygon(px(outline), fill=1)
    for hole in holes:
        draw.polygon(px(hole), fill=0)
    inside = np.asarray(image).T
    deep = ndimage.gaussian_filter((ndimage.distance_transform_edt(inside) - ndimage.distance_transform_edt(~inside)) * cell, 1.2)
    grid = [low[i] + cell * np.arange(n[i]) for i in (0, 1)]
    half, radius = (np.array([[float(v(x, z)) for z in grid[1][::4]] for x in grid[0][::4]]) for v in (half, radius))
    most = float(half.max())

    def at(field, x, z, step):
        u, v = (x - low[0]) / step, (z - low[1]) / step
        i, j = min(max(int(u), 0), field.shape[0] - 2), min(max(int(v), 0), field.shape[1] - 2)
        u, v = u - i, v - j
        return (field[i, j] * (1 - u) + field[i + 1, j] * u) * (1 - v) + (field[i, j + 1] * (1 - u) + field[i + 1, j + 1] * u) * v

    def inward(x, y, z):
        r = at(radius, x, z, 4 * cell)
        a, b = r - at(deep, x, z, cell), abs(y) - at(half, x, z, 4 * cell) + r
        return float(r - min(max(a, b), 0) - (max(a, 0) ** 2 + max(b, 0) ** 2) ** .5)

    box = (low[0], -most - 2, low[1], low[0] + n[0] * cell, most + 2, low[1] + n[1] * cell)
    # Flat faces need few triangles; the rim keeps its own. A dense part makes every later check slow.
    return manifold3d.Manifold.level_set(inward, [float(v) for v in box], float(edge)).simplify(.04)


def taken(body):
    """A cut body as a part for `quads.write`; crumbs left by a cut are dropped."""
    import numpy as np
    import quads
    mesh = max(body.decompose(), key=lambda b: b.volume()).to_mesh()
    return quads.taken(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts).tolist())


def middle(edge):
    return edge.center(CenterOf.BOUNDING_BOX)


class Kit:
    def __init__(self, level):
        if level not in LEVELS:
            raise ValueError(f"level is one of {', '.join(LEVELS)}")
        self.level, self.sharp = level, []

    def _one(self, body, edges, r):
        return fillet(edges, r) if self.level == "high" else chamfer(edges, r * CUT)

    def ease(self, body, which, r):
        """Round or cut the edges for which `which(middle, edge)` is true. A size that does not fit is made smaller, an edge that
        cannot be eased stays sharp alone. `self.sharp` counts those edges."""
        edges = ShapeList([e for e in body.edges() if which(middle(e), e)])
        if self.level == "shape" or not edges:
            return body
        for share in (1, .7, .4):
            try:
                out = self._one(body, edges, r * share)
                if out.is_valid and abs(out.volume / body.volume - 1) < .25:
                    return out
            except Exception:       # the CAD kernel names no reason
                pass
        left = 0
        for at in [middle(e) for e in edges]:
            near, done = [e for e in body.edges() if (middle(e) - at).length < .6 * r][:1], False
            for share in (1, .5) if near else ():
                try:
                    out = self._one(body, near, r * share)
                    if out.is_valid and len(out.solids()) == len(body.solids()) and abs(out.volume / body.volume - 1) < .1:
                        body, done = out, True
                        break
                except Exception:
                    pass
            left += not done
        if left:
            self.sharp.append(left)
            print(f"{left} of {len(edges)} edges stay sharp")
        return body

    def turned(self, outline, start, end):
        """A turned part between two points. `outline` lists (share of the length, radius) from start to end."""
        start, end = Vector(*start), Vector(*end)
        long, points = (end - start).length, [(0, 0)]
        for r, z in [*((r, t * long) for t, r in outline), (0, long)]:
            if (r - points[-1][0]) ** 2 + (z - points[-1][1]) ** 2 > 1e-6:
                points.append((r, z))
        body = revolve(make_face(Polyline(*[(r, 0, z) for r, z in points], close=True)), Axis.Z)
        way = (end - start).normalized()
        side = (Vector(0, 1, 0) if abs(way.Z) > .9 else Vector(0, 0, 1)).cross(way)
        return Plane(start, x_dir=side, z_dir=way) * body
