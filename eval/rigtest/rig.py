"""Minimal 2D hierarchy, image warps and lighting for a standalone stack."""

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageChops, ImageFilter

from stack import semantic


BLEND_MODES = {"multiply": ImageChops.multiply, "add": ImageChops.add,
               "additive": ImageChops.add, "linear dodge": ImageChops.add, "screen": ImageChops.screen}

STRESS_KEYS = (0, 0.125, 0.25, 0.50, 0.625, 0.75, 1)
STRESS_VALUES = (0, 1, 1.4, 0, -1, -1.4, 0)


@dataclass
class FrameChecks:
    fill: Image.Image | None = None
    seam: Image.Image | None = None
    halo: Image.Image | None = None


def affine(pivot, degrees=0, scale=(1, 1), shift=(0, 0)):
    """Map canvas coordinates forward. Positive angles turn clockwise."""
    radians = math.radians(degrees)
    c, s = math.cos(radians), math.sin(radians)
    rotation = np.array(((c, -s), (s, c))) * scale
    matrix = np.eye(3)
    matrix[:2, :2] = rotation
    matrix[:2, 2] = np.asarray(pivot) + shift - rotation @ pivot
    return matrix


def resolve_parents(locals_by_name, parents):
    resolved = {}
    active = set()

    def visit(name):
        if name in active:
            raise ValueError(f"Pivot parent cycle at {name!r}")
        if name not in resolved:
            active.add(name)
            parent = parents.get(name)
            if parent is not None and parent not in locals_by_name:
                raise ValueError(f"Unknown parent {parent!r} for {name!r}")
            local = locals_by_name[name]
            resolved[name] = visit(parent) @ local if parent is not None else local
            active.remove(name)
        return resolved[name]

    for name in locals_by_name:
        visit(name)
    return resolved


def motion_kind(layer):
    if layer.motion:
        return layer.motion
    words = semantic(layer.name)
    if layer.role in {"background", "shadow", "element", "scene_element"}:
        return layer.role
    for kind, synonyms in (
        ("arm", {"arm", "forearm", "upperarm"}),
        ("limb", {"leg", "foot", "paw", "wing", "tail", "fin"}),
        ("hand", {"hand", "wrist"}),
        ("head", {"head", "face"}),
        ("sway", {"hair", "cloth", "cape", "scarf", "skirt", "coat", "dress", "fabric"}),
    ):
        if words & synonyms:
            return kind
    if any(semantic(group) & {"clothing", "hair"} for group in layer.group):
        return "sway"
    return "body" if words & {"body", "torso", "figure"} or layer.role == "figure" else "part"


def clips_for(stack):
    kinds = {motion_kind(layer) for layer in stack.layers}
    optional = (("idle", {"body"}), ("head_tilt", {"head"}), ("arm_wave", {"arm"}),
                ("sway", {"sway", "joint_sway", "element", "scene_element"}))
    return [name for name, required in optional if kinds & required] + ["parallax", "relight", "stress"]


def pose(stack, clip, phase):
    """One loop, returning absolute part matrices and local sway amplitudes."""
    width, height = stack.size
    size = min(width, height)
    wave = math.sin(math.tau * phase)
    beat = (1 - math.cos(math.tau * phase)) / 2
    stress = float(np.interp(phase, STRESS_KEYS, STRESS_VALUES)) if clip == "stress" else 0
    transforms, parents, warps, camera_depth = {}, {}, {}, {}
    kinds = {layer.name: motion_kind(layer) for layer in stack.layers}
    arms = [layer for layer in stack.layers if kinds[layer.name] == "arm"]
    upper_arms = [layer for layer in arms if "forearm" not in semantic(layer.name)]
    arm = max(upper_arms or arms, key=lambda layer: layer.image.width * layer.image.height, default=None)
    leading_arm = arm.name if arm else None
    names = set(kinds)
    for layer in stack.layers:
        kind = kinds[layer.name]
        angle, scale, shift = 0, (1, 1), (0, 0)
        if clip == "idle" and kind == "body":
            scale = (1 + 0.012 * beat, 1 + 0.022 * beat)
        if clip == "head_tilt" and kind == "head":
            angle, shift = 10 * wave, (0, -0.005 * size * beat)
        if clip == "arm_wave":
            sign = -1 if layer.pivot[0] < width / 2 else 1
            if kind == "arm" and layer.name == leading_arm:
                angle = -sign * beat * (34 + 10 * math.sin(3 * math.tau * phase))
            if kind == "arm" and layer.parent == leading_arm:
                angle = -sign * beat * 21 * math.sin(3 * math.tau * phase)
            if kind == "hand" and layer.parent == leading_arm:
                angle = -sign * beat * 13 * math.sin(3 * math.tau * phase)
        if clip == "stress":
            sign = -1 if semantic(layer.name) & {"r", "right"} else 1
            if kind in {"arm", "hand", "limb"}:
                angle = 30 * stress * sign
            elif kind == "head":
                angle = 15 * stress
            elif kind == "body":
                scale = (1 + 0.025 * abs(stress), 1 + 0.04 * abs(stress))
            elif kind == "part":
                angle = 9 * stress
            elif kind in {"element", "scene_element"}:
                angle = 4 * stress
            elif kind == "joint_sway":
                angle = 7 * stress
        if clip == "sway" and kind == "joint_sway":
            angle = 3.5 * wave
        if clip in {"sway", "stress"} and kind in {"sway", "element", "scene_element"}:
            is_fabric = kind == "sway"
            is_foliage = bool(semantic(layer.name) & {"tree", "plant", "grass", "bush", "leaves"})
            amplitude = 0.025 if is_fabric else 0.013 if is_foliage else 0.004
            amount = beat if clip == "sway" else abs(stress)
            warps[layer.name] = (size * amplitude * amount, math.tau * phase, not is_fabric)
        transforms[layer.name] = affine(layer.pivot, angle, scale, shift)
        parent = layer.parent
        if kind == "shadow":
            # A caster may be drawn later in the stack.
            parent = layer.caster or parent
        parents[layer.name] = parent if parent in names else None
        camera_depth[layer.name] = layer.depth

    matrices = resolve_parents(transforms, parents)
    if clip == "parallax":
        figure_depth = next((layer.depth for layer in stack.layers if kinds[layer.name] == "body"), None)
        sx, sy = size * 0.057 * wave, size * 0.016 * beat
        zoom = 1 + 0.048 * max(abs(wave), beat)
        for layer in stack.layers:
            root = layer.name
            while parents[root]:
                root = parents[root]
            depth = camera_depth[root]
            kind = kinds[layer.name]
            if figure_depth is not None and kind in {"body", "part", "head", "sway", "joint_sway", "arm", "hand", "limb"}:
                depth = figure_depth
            if kind == "shadow" and layer.caster is None and figure_depth is not None:
                depth = figure_depth
            travel = 0.14 + depth * 0.86
            camera = affine((width / 2, height / 2), scale=(zoom, zoom), shift=(sx * travel, sy * travel))
            matrices[layer.name] = camera @ matrices[layer.name]
    return matrices, warps


def sine_warp(image, warp):
    if not warp or warp[0] == 0:
        return image, 0
    amount, phase, anchor_bottom = warp
    padding = math.ceil(amount)
    width, height = image.size
    padded = Image.new(image.mode, (width + 2 * padding, height))
    padded.paste(image, (padding, 0))
    mesh = []
    bands = min(16, height)
    for band in range(bands):
        y0, y1 = round(band * height / bands), round((band + 1) * height / bands)
        def offset(y):
            fraction = y / height
            weight = 1 - fraction if anchor_bottom else fraction
            return amount * weight * math.sin(phase + fraction * math.pi)
        a, b = offset(y0), offset(y1)
        right = padded.width
        mesh.append(((0, y0, right, y1), (-a, y0, -b, y1, right - b, y1, right - a, y0)))
    return padded.transform(padded.size, Image.Transform.MESH, mesh, Image.Resampling.BILINEAR), padding


def positioned(image, origin, matrix, canvas, warp=None):
    image, padding = sine_warp(image, warp)
    ox, oy = origin[0] - padding, origin[1]
    if np.array_equal(matrix, np.eye(3)):
        x, y = max(0, ox), max(0, oy)
        x1, y1 = min(canvas[0], ox + image.width), min(canvas[1], oy + image.height)
        if x1 <= x or y1 <= y:
            return None
        if (x, y, x1, y1) == (ox, oy, ox + image.width, oy + image.height):
            return image, (x, y)
        return image.crop((x - ox, y - oy, x1 - ox, y1 - oy)), (x, y)
    corners = np.array(((ox, oy, 1), (ox + image.width, oy, 1),
                        (ox, oy + image.height, 1), (ox + image.width, oy + image.height, 1))).T
    points = matrix @ corners
    x, y = np.clip(np.floor(points[:2].min(axis=1)).astype(int) - 1, 0, canvas)
    x1, y1 = np.clip(np.ceil(points[:2].max(axis=1)).astype(int) + 1, 0, canvas)
    if x1 <= x or y1 <= y:
        return None
    inverse = np.linalg.inv(matrix)
    inverse[:2, 2] = (inverse @ (x, y, 1))[:2] - (ox, oy)
    image = image.transform((x1 - x, y1 - y), Image.Transform.AFFINE,
                            tuple(inverse[:2].flat), Image.Resampling.BILINEAR)
    return image, (int(x), int(y))


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / max(1e-6, float(np.linalg.norm(vector)))


def srgb_to_linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb):
    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)


def encode(rgb, alpha):
    image = Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    image.putalpha(alpha)
    return image


def light_at(preset, phase, ambient=(0.35, 0.35, 0.35)):
    angle = math.tau * phase
    if preset == "sunset":
        return unit((-0.86, 0.27, 0.37)), (1, 0.63, 0.36), 1.15, (0.24, 0.22, 0.34), None
    if preset == "night":
        point = (0.52 + 0.30 * math.sin(angle), 0.54, 0.28)
        return unit((-0.42, 0.52, 0.7)), (1, 0.60, 0.25), 1.55, (0.035, 0.061, 0.15), point
    return (unit((0.81 * math.sin(angle), 0.34 + 0.25 * math.cos(angle), 0.67)), (0.86, 0.94, 1),
            0.94, np.maximum(0.24, np.asarray(ambient, dtype=np.float32) * 0.8), None)


def over(canvas, image, origin, blend):
    operation = BLEND_MODES.get(blend.lower())
    if operation:
        x, y = origin
        under = canvas.crop((x, y, x + image.width, y + image.height)).convert("RGB")
        color = image.convert("RGB")
        result = operation(color, under)
        # Preserve source color where the backdrop itself is translucent.
        result = Image.composite(result, color, canvas.crop((x, y, x + image.width, y + image.height)).getchannel("A"))
        result.putalpha(image.getchannel("A"))
        image = result
    canvas.alpha_composite(image, origin)


class Renderer:
    def __init__(self, stack):
        self.stack = stack
        self.color = {}
        self.alpha = {}
        self.fill = {}
        self.source = {}
        self.halos = {}
        for layer in stack.layers:
            albedo = np.asarray(layer.image.convert("RGB"), dtype=np.float32) / 255
            self.color[layer.name] = srgb_to_linear(albedo)
            alpha = layer.image.getchannel("A")
            if layer.opacity != 1:
                alpha = alpha.point(lambda value: min(255, max(0, round(value * layer.opacity))))
            self.alpha[layer.name] = alpha
            if layer.completion_mask is not None:
                self.fill[layer.name] = ImageChops.multiply(layer.completion_mask, alpha)
            if layer.shading is not None:
                shade = np.asarray(layer.shading, dtype=np.float32) / 255
                highlight = np.asarray(layer.highlight, dtype=np.float32) / 255
                if stack.linear_passes:
                    rgb = linear_to_srgb(self.color[layer.name] * srgb_to_linear(shade) + srgb_to_linear(highlight))
                else:
                    rgb = albedo * shade + highlight
                self.source[layer.name] = encode(rgb, alpha)
            else:
                source = layer.image.copy()
                source.putalpha(alpha)
                self.source[layer.name] = source

    def halo_mask(self, layer):
        if layer.name not in self.halos:
            alpha = np.asarray(self.alpha[layer.name])
            opaque = (alpha >= 240).astype(np.uint8) * 255
            opaque_nearby = np.asarray(Image.fromarray(opaque).filter(ImageFilter.MaxFilter(5))) > 0
            rgb = np.asarray(layer.image.convert("RGB"), dtype=np.int16)
            # Find translucent edge colours outside the range of adjacent solid colours.
            low, high = [], []
            for channel in np.moveaxis(rgb, -1, 0):
                low.append(np.asarray(Image.fromarray(np.where(opaque, channel, 255).astype(np.uint8))
                                      .filter(ImageFilter.MinFilter(5))))
                high.append(np.asarray(Image.fromarray(np.where(opaque, channel, 0).astype(np.uint8))
                                       .filter(ImageFilter.MaxFilter(5))))
            deviation = np.maximum(np.stack(low, axis=-1) - rgb, rgb - np.stack(high, axis=-1)).max(axis=-1)
            outlier = (alpha >= 24) & (alpha < 232) & opaque_nearby & (deviation > 32)
            self.halos[layer.name] = Image.fromarray(outlier.astype(np.uint8) * 255)
        return self.halos[layer.name]

    def illuminate(self, layer, matrix, lighting, depth_falloff):
        direction, color, power, ambient, point = lighting
        angle = math.atan2(matrix[1, 0], matrix[0, 0])
        c, s = math.cos(angle), math.sin(angle)
        nx, ny, nz = (layer.normal[..., axis] for axis in range(3))
        falloff = 1
        if point is None:
            lx, ly, lz = direction
            lambert = nx * (c * lx - s * ly) + ny * (s * lx + c * ly) + nz * lz
            if depth_falloff:
                falloff = 0.73 + 0.27 * (layer.height if layer.height is not None else layer.depth)
        else:
            ox, oy = layer.origin
            x = np.arange(ox, ox + layer.image.width, dtype=np.float32)[None, :]
            y = np.arange(oy, oy + layer.image.height, dtype=np.float32)[:, None]
            width, height = self.stack.size
            ref = min(width, height)
            lx = (point[0] * width - (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2])) / ref
            ly = ((matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) - point[1] * height) / ref
            lz = point[2]
            if depth_falloff:
                lz = lz + (1 - (layer.height if layer.height is not None else layer.depth)) * 0.20
            distance2 = lx * lx + ly * ly + lz * lz
            lambert = (nx * (c * lx - s * ly) + ny * (s * lx + c * ly) + nz * lz) / np.sqrt(distance2)
            falloff = 0.13 / (0.13 + distance2)
        diffuse = np.maximum(lambert, 0) * falloff * power
        rim = (1 - np.clip(nz, 0, 1)) ** 2 * diffuse * 0.45
        specular = np.clip(lambert, 0, 1) ** 14 * falloff * power * 0.075
        color = np.asarray(color, dtype=np.float32)
        ambient = np.asarray(ambient, dtype=np.float32)
        rgb = self.color[layer.name] * (ambient + diffuse[..., None] * color)
        rgb += (rim + specular)[..., None] * color
        return encode(linear_to_srgb(rgb), self.alpha[layer.name])

    def render(self, clip="rest", preset="source", phase=0, depth_falloff=True, diagnostic=False, edges=False):
        matrices, warps = pose(self.stack, clip, phase)
        canvas = Image.new("RGBA", self.stack.size)
        checks = FrameChecks(
            Image.new("L", self.stack.size) if diagnostic and self.fill else None,
            Image.new("L", self.stack.size) if edges else None,
            Image.new("L", self.stack.size) if edges else None,
        )
        part_coverage = Image.new("L", self.stack.size) if edges else None
        lighting = light_at(preset, phase, self.stack.ambient)
        source_dir = unit(self.stack.light.get("direction") or (-0.42, 0.52, 0.7))
        for layer in self.stack.layers:
            matrix = matrices[layer.name]
            warp = warps.get(layer.name)
            if layer.role == "effect":
                if preset != "source":
                    continue
                image = self.source[layer.name]
            elif layer.role == "shadow":
                if preset == "flat":
                    continue
                if preset != "source":
                    direction, _, _, _, point = lighting
                    if point:
                        caster = next((item for item in self.stack.layers if item.name == layer.caster), layer)
                        cx, cy = (matrices[caster.name] @ (*caster.pivot, 1))[:2]
                        width, height = self.stack.size
                        ref = min(width, height)
                        direction = unit(((point[0] * width - cx) / ref, (cy - point[1] * height) / ref, point[2]))
                    dx, dy = source_dir[:2] - direction[:2]
                    distance = min(self.stack.size) * 0.065
                    matrix = affine((0, 0), shift=(dx * distance, -dy * distance)) @ matrix
                image = self.source[layer.name]
            elif preset == "source":
                image = self.source[layer.name]
            elif preset == "flat":
                image = layer.image.copy()
                image.putalpha(self.alpha[layer.name])
            else:
                image = self.illuminate(layer, matrix, lighting, depth_falloff)
            placement = positioned(image, layer.origin, matrix, self.stack.size, warp)
            if not placement:
                continue
            warped, (x, y) = placement
            if layer.role not in {"effect", "shadow"} and layer.blend.lower() == "normal" and (checks.fill is not None or edges):
                box = (x, y, x + warped.width, y + warped.height)
                alpha = warped.getchannel("A")
                through = ImageChops.invert(alpha)
                if checks.fill is not None:
                    contribution = ImageChops.multiply(checks.fill.crop(box), through)
                    if layer.name in self.fill:
                        mask, _ = positioned(self.fill[layer.name], layer.origin, matrix, self.stack.size, warp)
                        contribution = ImageChops.add(contribution, mask)
                    checks.fill.paste(contribution, (x, y))
                if edges:
                    prior_parts = part_coverage.crop(box)
                    prior_seams = ImageChops.multiply(checks.seam.crop(box), through)
                    prior_halos = ImageChops.multiply(checks.halo.crop(box), through)
                    if layer.role != "background":
                        # Mark contrasting joins between translucent edges and earlier non-background parts.
                        under = canvas.crop(box).convert("RGB")
                        difference = np.asarray(ImageChops.difference(warped.convert("RGB"), under)).max(axis=-1)
                        a = np.asarray(alpha)
                        seam = (a >= 24) & (a < 232) & (np.asarray(prior_parts) >= 128) & (difference > 38)
                        prior_seams = ImageChops.lighter(prior_seams, Image.fromarray(seam.astype(np.uint8) * 255))
                        halo, _ = positioned(self.halo_mask(layer), layer.origin, matrix, self.stack.size, warp)
                        prior_halos = ImageChops.lighter(prior_halos, halo)
                        part_coverage.paste(ImageChops.add(ImageChops.multiply(prior_parts, through), alpha), (x, y))
                    checks.seam.paste(prior_seams, (x, y))
                    checks.halo.paste(prior_halos, (x, y))
            over(canvas, warped, (x, y), layer.blend)
        return canvas, checks
