"""Surfaces for baking, made from colour, edges, corners and noise. For Blender in the closed area; used by finishing.py.

A surface is {"kind", "color": "#rrggbb"} and, as wanted, "rough", "wear" and "dirt" (0 to 1), "edge" (width of worn edges, mm), "reach"
(how far corners darken, mm). "own" takes no colour: the part brings its maps from the detailed mesh, as `strips` paints them. wood takes "along" (X, Y or Z), metal "brush", stone and tiles "block" (width, height), glass "pane".
With "style": {"texel": mm, "line": mm, "ink", "tint"} in the job, all surfaces become a picture of square colour steps with dark lines."""
import bpy

KINDS = ("paint", "plastic", "rubber", "metal", "leather", "wood", "stone", "tiles", "glass", "own")


def linear(color):
    return [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in (int(color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))] + [1]


def times(color, share, plus=0.):
    return [min(1, c * share + plus) for c in color[:3]] + [1]


class Nodes:
    """Short words for shader nodes. A value is a number, a colour or the output of another node."""

    def __init__(self, material):
        self.tree = material.node_tree
        self.tree.nodes.clear()

    def set(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def add(self, kind, inputs=(), **settings):
        node = self.tree.nodes.new("ShaderNode" + kind)
        for name, value in settings.items():
            setattr(node, name, value)
        for name, value in dict(inputs).items():
            self.set(node.inputs[name], value)
        return node

    def math(self, how, a, b=0.):
        return self.add("Math", {0: a, 1: b}, operation=how).outputs[0]

    def times(self, a, b):
        return self.math("MULTIPLY", a, b)

    def plus(self, a, b):
        return self.math("ADD", a, b)

    def over(self, a, limit):
        return self.math("GREATER_THAN", a, limit)

    def under(self, a, limit):
        return self.math("LESS_THAN", a, limit)

    def ramp(self, value, low, high, a=0., b=1.):
        return self.add("MapRange", {"Value": value, "From Min": low, "From Max": high, "To Min": a, "To Max": b}, clamp=True, interpolation_type="SMOOTHSTEP").outputs[0]

    def mix(self, share, a, b):
        return self.add("Mix", {0: share, 6: a, 7: b}, data_type="RGBA").outputs[2]

    def between(self, share, a, b):
        return self.add("Mix", {0: share, 2: a, 3: b}, data_type="FLOAT").outputs[0]

    def vector(self, how, a, b=None, scale=None):
        inputs = {0: a, **({1: b} if b is not None else {}), **({"Scale": scale} if scale is not None else {})}
        return self.add("VectorMath", inputs, operation=how).outputs["Value" if how == "DOT_PRODUCT" else 0]

    def noise(self, at, scale, detail=3., rough=.55, stretch=None, colour=False):
        at = self.add("Mapping", {"Vector": at, "Scale": stretch}).outputs[0] if stretch else at
        return self.add("TexNoise", {"Vector": at, "Scale": scale, "Detail": detail, "Roughness": rough}).outputs["Color" if colour else 0]

    def shade(self, color, value):
        return self.add("HueSaturation", {"Color": color, "Value": value}).outputs[0]

    def corners(self, reach, samples=12):
        """1 in the open, 0 in a corner; `reach` in mm."""
        return self.add("AmbientOcclusion", {"Distance": reach / 1000}, samples=samples).outputs["AO"]

    def bricks(self, x, y, width, height, joint, shift):
        flat = self.add("CombineXYZ", {0: x, 1: y, 2: 0.}).outputs[0]
        node = self.add("TexBrick", {"Vector": flat, "Color1": (0, 0, 0, 1), "Color2": (1, 1, 1, 1), "Mortar": (.5, .5, .5, 1), "Scale": 1., "Mortar Size": joint,
                                     "Mortar Smooth": .3, "Brick Width": width, "Row Height": height}, offset=shift)
        return self.add("SeparateColor", {0: node.outputs[0]}).outputs[0], node.outputs[1]


def along(axis, long, across):
    return tuple(long if a == axis else across for a in "XYZ")


def real(g, row):
    """(colour, roughness, metal, normal) of a surface as it would look in the hand."""
    kind, base, wear, rough_at = row["kind"], linear(row["color"]), row.get("wear", .5), row.get("rough", {"glass": .12, "stone": .75, "wood": .55, "metal": .25}.get(row["kind"], .42))
    at = g.vector("SCALE", g.add("TexCoord").outputs["Object"], scale=1000.)
    normal = g.add("NewGeometry").outputs["Normal"]
    noise = lambda *q, **k: g.noise(at, *q, **k)
    edge = g.math("SUBTRACT", 1., g.vector("DOT_PRODUCT", g.add("Bevel", {"Radius": row.get("edge", .9) / 1000}, samples=8).outputs[0], normal))
    near = g.corners(3)
    outside = g.times(g.ramp(edge, .008, .06), g.ramp(near, .45, .8))       # an inner corner bends too, but lies in the shade
    worn, light = g.times(outside, g.ramp(noise(.09), .35, .7, .25, 1.)), times(base, 1.5, .03)
    dirt = g.times(g.times(g.ramp(near, .35, .95, 1., 0.), g.ramp(noise(.12), .3, .7, .35, 1.)), row.get("dirt", .55))
    broad, fine, metal, bump = noise(.018, 4.), noise(.5, 4.), 0., 0.
    color, rough = g.shade(base, g.between(broad, .9, 1.1)), g.between(noise(.05, 4.), rough_at - .07, rough_at + .08)
    if kind == "paint":
        chips = g.times(outside, g.ramp(noise(.32, 5., .65), .62 - .22 * wear, .72 - .2 * wear))
        scuffs = g.times(g.ramp(noise(.045, 7., .72), .56, .68), wear)
        turned = g.add("Mapping", {"Vector": at, "Rotation": (.3, .9, .5), "Scale": (.02, 1.6, .02)}).outputs[0]
        lines = g.times(g.ramp(g.noise(turned, 1., 2.), .7, .74), g.ramp(noise(.03), .55, .7))
        rough = g.plus(g.between(noise(.035, 4.), rough_at - .13, rough_at + .13), g.between(fine, -.05, .05))
        rough = g.plus(g.plus(rough, g.times(scuffs, .14)), g.times(lines, .12))
        for share, tone in ((g.times(scuffs, .22), light), (g.times(worn, .76 * wear), times(base, 1.9, .03)), (g.times(lines, .6 * wear), times(base, 1.8, .03)), (chips, (.42, .42, .41, 1))):
            color = g.mix(share, color, tone)
        rough, metal = g.between(chips, rough, .34), chips
        bump = g.plus(g.times(noise(row.get("grain", 1.1), 2.), row.get("grain_h", .06)), g.times(chips, -.05))
    elif kind in ("plastic", "rubber"):
        color, rough = g.mix(g.times(worn, .44 * wear), color, light), g.between(worn, rough, rough_at - .08)
        bump = g.times(noise(2.2, 2.), .012 if kind == "plastic" else .05)
    elif kind == "metal":
        brushed = noise(1., 3., stretch=along(row.get("brush", "Z"), .02, 3.))
        rough, metal, bump = g.plus(g.between(noise(.06, 4.), rough_at - .06, rough_at + .09), g.between(brushed, -.05, .05)), 1., g.times(brushed, .008)
        color = g.mix(g.times(g.ramp(noise(.09, 5.), .55, .75), .25), color, times(base, .62))
    elif kind == "leather":
        bent = g.vector("ADD", at, g.vector("SCALE", noise(.8, colour=True), scale=.8))
        folds = g.ramp(g.add("TexVoronoi", {"Vector": bent, "Scale": row.get("grain", .85)}, feature="SMOOTH_F1").outputs["Distance"], .25, .75)
        color = g.mix(g.times(folds, .35), g.shade(base, g.between(noise(.05, 5.), .78, 1.25)), times(base, .5))
        rough, bump = g.between(folds, rough_at - .06, rough_at + .16), g.times(folds, -.09)
    elif kind == "wood":
        shift = row.get("shift", 0.)
        grown = g.add("Mapping", {"Vector": at, "Location": (shift * 37.1, shift * 17.7, shift * 51.3), "Scale": along(row.get("along", "X"), .018, .3)}).outputs[0]
        bent = g.vector("ADD", grown, g.vector("SCALE", g.noise(grown, .55, colour=True), scale=2.2))
        rings = g.add("TexWave", {"Vector": bent, "Scale": row.get("rings", .22), "Distortion": 1.2, "Detail": 3., "Detail Scale": 1.4}, bands_direction="DIAGONAL", wave_profile="SAW").outputs[1]
        fibres = g.noise(grown, 4.8, 5., .7)
        color = g.mix(g.times(g.ramp(rings, .35, 1.), .55), g.shade(base, g.between(broad, .85, 1.15)), times(base, .52))
        color = g.mix(g.times(g.ramp(fibres, .52, .72), .45), color, times(base, .52))
        color, rough = g.mix(g.times(worn, .9 * wear), color, light), g.between(fibres, rough_at - .05, rough_at + .15)
        bump = g.plus(g.times(g.ramp(fibres, .45, .75), -.07), g.times(g.ramp(rings, .6, 1.), -.04))
    elif kind in ("stone", "tiles"):
        x, y, z = g.add("SeparateXYZ", {0: at}).outputs
        width, height = row.get("block", (9., 4.5))
        tone, joints = g.bricks(g.plus(x, y), z, width, height, row.get("joint", .14), .5)
        if kind == "stone":     # a lying face shows no courses
            joints = g.times(joints, g.ramp(g.math("ABSOLUTE", g.add("SeparateXYZ", {0: normal}).outputs[2]), .75, .9, 1., 0.))
        vary = row.get("vary", .12)
        color = g.mix(g.times(g.ramp(noise(.05, 6., .7), .5, .72), .35), g.shade(base, g.between(tone, 1 - vary, 1 + vary)), linear(row.get("stain", "#a98f86")))
        color = g.mix(g.times(joints, .5), g.mix(g.times(worn, wear), color, times(base, 1.25, .03)), times(base, .35))
        rough = g.between(fine, rough_at - .1, rough_at + .1)
        bump = g.plus(g.times(joints, -.16), g.times(noise(1.2, 5., .65), .1))
        if kind == "tiles":     # each row lies over the one below
            bump = g.plus(bump, g.times(g.math("FRACT", g.math("DIVIDE", z, height)), -.22))
    elif kind == "glass":
        x, y, z = g.add("SeparateXYZ", {0: at}).outputs
        pane = row.get("pane", 2.6)
        tone, lead = g.bricks(g.plus(x, y), z, pane, 1.3 * pane, .16, 0.)
        color = g.mix(lead, g.mix(tone, times(base, .55), times(base, 1.5)), (.02, .02, .025, 1))
        rough, bump = g.between(lead, rough_at, .5), g.times(lead, .2)
    color, rough = g.mix(dirt, color, (.028, .025, .02, 1)), g.between(dirt, rough, .82)
    metal = metal if metal == 0. else g.between(dirt, metal, 0.)
    return color, rough, metal, g.add("Bump", {"Strength": 1., "Distance": .001, "Height": bump}).outputs[0], g.corners(row.get("reach", 14.))


def drawn(g, name, row, style):
    """The same as a picture would show it: square steps, few tones, dark lines along edges and where parts touch.

    Bake it from the `shape` mesh: the lines need sharp edges, the round ones come from the normal map."""
    base, ink, texel = linear(row["color"]), linear(style.get("ink", "#17110f")), style.get("texel", 8.)
    normal = g.add("NewGeometry").outputs["Normal"]
    up = g.add("SeparateXYZ", {0: normal}).outputs[2]
    at = g.vector("SCALE", g.add("TexCoord").outputs["Object"], scale=1000.)
    inner = g.vector("SUBTRACT", at, g.vector("SCALE", normal, scale=.3 * texel))        # else a face lies on the border of two cells
    shift = row.get("shift", sum(map(ord, name)) % 97)
    cell = g.vector("ADD", g.vector("SNAP", inner, (texel,) * 3), tuple(texel / 2 + shift * k for k in (3.1, 7.7, 5.3)))
    color, axis = base, row.get("along")
    tint = style.get("tint", 0.) * row.get("tint", 1.)
    if tint:
        patch = g.add("TexWhiteNoise", {"Vector": g.vector("SNAP", cell, row.get("patch", (150, 110, 400)))}, noise_dimensions="3D").outputs[0]
        tint = g.plus(.35 * tint, g.times(g.over(up, .45), .65 * tint))
        color = g.mix(g.times(g.over(patch, .66), tint), color, linear(row.get("tint_a", "#c96f45")))
        color = g.mix(g.times(g.under(patch, .3), tint), color, linear(row.get("tint_b", "#bd9a4e")))
    grain, wide = g.noise(cell, 1., 2., stretch=along(axis, .006, .11) if axis else (.03,) * 3), g.corners(row.get("reach", 90.))
    steps = [(g.times(g.over(grain, .56), .35), .62), (g.times(g.under(grain, .41), .4), 1.45), (g.times(g.over(up, .45), .28), 1.55), (g.times(g.under(up, -.4), .45), .4),
             (g.times(g.under(wide, .62), .38), .33), (g.times(g.under(wide, .4), .45), .16)]
    if row["kind"] == "metal":
        steps.append((g.times(g.over(g.noise(cell, 1., 3., stretch=(.012,) * 3), .62), .16), 1.4))
    for share, tone in steps:
        color = g.mix(share, color, times(base, tone))
    if axis:
        color = g.mix(g.times(g.over(g.noise(cell, .9, 1., stretch=along(axis, .0048, .125)), row.get("cracks", .725)), .85), color, times(ink, 1.6))
    line = row.get("line", style.get("line", 2.5 * texel))
    bend = g.math("SUBTRACT", 1., g.vector("DOT_PRODUCT", g.add("Bevel", {"Radius": line / 1000}, samples=32).outputs[0], normal))
    lines = g.math("MAXIMUM", g.ramp(bend, .03, .042), g.ramp(g.corners(1.6 * line), .42, .62, 1., 0.))
    metal = row.get("metal", 0.)
    return (g.mix(lines, color, ink), g.between(lines, row.get("rough", .75), .8), g.between(lines, metal, 0.) if metal else 0.,
            g.add("Bevel", {"Radius": row.get("round", 3.) / 1000}, samples=12).outputs[0], g.corners(60))


def own(g, name, source, row):
    """The maps a part came with, shaded like all others."""
    def image(socket):
        while socket.is_linked:
            node = socket.links[0].from_node
            if node.type == "TEX_IMAGE":
                return node.image
            socket = next((s for s in node.inputs if s.is_linked), socket)
            if not socket.is_linked:
                break
        raise SystemExit(f"{name}: kind own needs color, orm and normal maps on the detailed mesh")
    given = next((n for n in source.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if source and source.use_nodes else None
    if not given:
        raise SystemExit(f"{name}: kind own needs color, orm and normal maps on the detailed mesh")
    color, orm, normal = (g.add("TexImage", image=image(given.inputs[n])).outputs[0] for n in ("Base Color", "Roughness", "Normal"))
    _, rough, metal = g.add("SeparateColor", {0: orm}).outputs
    return color, rough, metal, g.add("NormalMap", {"Color": normal}).outputs[0], g.corners(row.get("reach", 14.))


def material(name, row, job, source=None):
    """{"material", "show": function that makes the material give the map `normal`, `color` or `orm`}"""
    if row.get("kind") not in KINDS:
        raise SystemExit(f"{name}: kind is one of {', '.join(KINDS)}")
    made = bpy.data.materials.new(name)
    made.use_nodes = True
    g = Nodes(made)
    color, rough, metal, normal, open_ = own(g, name, source, row) if row["kind"] == "own" else drawn(g, name, row, job["style"]) if job.get("style") else real(g, row)
    orm = g.add("CombineColor", {0: open_, 1: rough, 2: metal}).outputs[0]
    marked = g.add("CombineColor", {0: 1., 1: rough, 2: metal}).outputs[0]
    ao = g.add("CombineColor", {0: open_, 1: 1.}).outputs[0]
    passes = {"color": color, "orm": orm, "marked": marked, "ao": ao}
    surface = g.add("BsdfPrincipled", {"Base Color": color, "Roughness": rough, "Metallic": metal, "Normal": normal})
    light, out = g.add("Emission"), g.add("OutputMaterial")

    def show(what):
        if what in passes:
            g.set(light.inputs[0], passes[what])
        g.set(out.inputs[0], (light if what in passes else surface).outputs[0])
    return {"material": made, "show": show}


def textured(made, images):
    """The finished material: only the three maps, wired so that the GLB export finds them."""
    g = Nodes(made)
    picture = {what: g.add("TexImage", image=image).outputs[0] for what, image in images.items()}
    parts = g.add("SeparateColor", {0: picture["orm"]}).outputs
    surface = g.add("BsdfPrincipled", {"Base Color": picture["color"], "Roughness": parts[1], "Metallic": parts[2], "Normal": g.add("NormalMap", {"Color": picture["normal"]}).outputs[0]})
    if "emissive" in picture:
        g.set(surface.inputs["Emission Color"], picture["emissive"])
        surface.inputs["Emission Strength"].default_value = 1
    g.add("OutputMaterial", {0: surface.outputs[0]})
    group = bpy.data.node_groups.get("glTF Material Output")
    if group is None:
        group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        group.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    node = made.node_tree.nodes.new("ShaderNodeGroup")
    node.node_tree = group
    g.set(node.inputs[0], parts[0])
