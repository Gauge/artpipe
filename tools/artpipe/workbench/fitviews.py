"""Fit opaque, UV-unwrapped glTF parts to a registered sheet with Mitsuba 3.

    python fitviews.py MODEL.glb SHEET --out FOLDER

The sheet folder contains sheet_views.json, colour-managed reference images
and, when known, its lighting recipe. Reports and comparison images use
reserved cameras. The source GLB is kept intact.
"""
import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")     # fragmented memory makes huge pages very slow
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")     # no unused gaps on the card

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage, optimize

from capabilities.retexture import mesh, raster
from depth_map import eight_bit
import glb_maps
import glbcheck
from spatial import GLBuffer
from workbench import fitviews_detail, fitviews_gloss, fitviews_paint, fitviews_surface, fitviews_unwrap, outline_check
from workbench.sheet_render import sun_for
from workbench.sight import Sight, from_glb, to_glb
from workbench_jobs import FIT_RENDERER, fit_install_command

cv2.setNumThreads(1)
SEED = 17
OUTLINE_LIMIT = 3.0
WRAP = {10497: "repeat", 33071: "clamp", 33648: "mirror"}
HELD_OUT = {"diagonal_045", "diagonal_225", "below", "raised_225"}
CLEARCOAT = "KHR_materials_clearcoat"


@dataclass(frozen=True)
class View:
    name: str
    path: Path
    camera: Sight
    low_side: bool
    pair: str | None = None

    def frame(self):
        axes = to_glb(np.stack([self.camera.right, self.camera.up, self.camera.back])) * 1000
        w, h = self.camera.size
        x, y = (np.array([w, h]) / 2 - self.camera.pixel) / (1000 * self.camera.scale)
        center = to_glb(self.camera.at) + axes[0] * x - axes[1] * y
        return axes, center, w / (2000 * self.camera.scale)


def read_sheet(folder, *, all_views=False, hold_out=()):
    whole, details, recipe, _, _ = read_sheet_inputs(folder)
    train, validation, test = partition_views(whole, details, all_views=all_views, hold_out=hold_out)
    return train, validation, test, whole, recipe


def view_key(view):
    axes, center, width = view.frame()
    return tuple(np.round(np.r_[axes.ravel(), center, width, view.camera.distance or 0.], 8))


def read_sheet_inputs(folder):
    calibration = (folder / "sheet_views.json").read_bytes()
    doc = json.loads(calibration)
    whole, details = [], []
    names, registrations, digests = set(), {}, {}
    root = folder.resolve()

    def view(name, image, metadata, low_side=False, pair=None, pair_size=None):
        path = (folder / image).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"{name}: image {image!r} resolves outside the sheet folder")
        if name in names:
            raise ValueError(f"duplicate sheet view {name!r}")
        names.add(name)
        with Image.open(path) as picture:
            size = picture.size
        if pair_size is not None and size != pair_size:
            raise ValueError(f"{pair}: standard and low-side images need the same native dimensions and crop")
        cam = Sight.read({**metadata, "name": name}, size)
        if cam.scale <= 0 or size[0] != size[1] or (cam.distance is not None and cam.distance <= 0):
            raise ValueError(f"{name}: fitviews needs a square, registered orthographic or perspective view")
        result = View(name, path, cam, low_side, pair)
        camera_key = view_key(result)
        if path not in digests:
            digests[path] = file_digest(path)
        first_name, first_camera = registrations.setdefault(digests[path], (name, camera_key))
        if first_camera != camera_key:
            raise ValueError(f"{image}: {first_name!r} and {name!r} give the same photo different cameras; correct the sheet")
        return result

    for entry in doc["views"]:
        if entry.get("reference", True):
            whole.append(view(entry["name"], entry["image"], entry))
    for entry in doc.get("details", []):
        if entry.get("reference", True):
            name = entry["name"]
            standard = view(f"{name} (standard)", entry["standard"], entry["camera"], pair=name)
            side = view(f"{name} (low side)", entry["low_side"], entry["camera"],
                        low_side=True, pair=name, pair_size=standard.camera.size)
            details.append((standard, side))
    if len(whole) < 4:
        raise ValueError("need at least four whole views for fitting and separate comparisons")
    return whole, details, doc.get("lighting"), digests, hashlib.sha256(calibration).hexdigest()


def partition_views(whole, details, *, all_views=False, hold_out=()):
    every = whole + [v for pair in details for v in pair]
    if all_views:
        return every, [], []
    keys = {v.name: view_key(v) for v in every}

    def key(view):
        return keys[view.name]

    # Drop duplicate cameras from the fit if the same camera is reserved.
    if hold_out:
        test = [v for v in every if v.name in hold_out or v.pair in hold_out]
        missing = set(hold_out) - {v.name for v in test} - {v.pair for v in test}
        if missing:
            raise ValueError(f"the sheet has no picture named {', '.join(sorted(missing))}")
        reserve = {key(v) for v in test}
        train = [v for v in every if key(v) not in reserve]
        if len({key(v) for v in train}) < 3:
            raise ValueError("need three distinct fit cameras beside the pictures kept out")
        return train, [], test
    named = [v for v in whole if v.name in HELD_OUT]
    reserve = {key(v) for v in (named or whole[1::3])}
    if details:
        reserve.add(key(details[-1][0]))
    test = [v for v in whole if key(v) in reserve]
    free = [v for v in whole if key(v) not in reserve]
    if len({key(v) for v in free}) < 3 or not test:
        raise ValueError("need three distinct fit and validation cameras and another distinct held-out camera")
    elevated = "raised_045" if any(v.name == "raised_045" for v in free) else "top"
    validation = [v for v in free if v.name in {"diagonal_135", elevated}] if len(free) >= 6 else []
    validation = validation or [free[-1]]
    reserved = reserve | {key(v) for v in validation}
    if details:
        test += list(details[-1])
        reserved |= {key(details[-1][0])}
    train = [v for v in free if key(v) not in reserved]
    train += [v for pair in details[:-1] for v in pair if key(v) not in reserved]
    if len({key(v) for v in train if not v.low_side}) < 2:
        raise ValueError("need at least two distinct training cameras")
    return train, validation, test


@dataclass(frozen=True)
class Light:
    direction: np.ndarray
    side: np.ndarray
    sun: float
    sky: np.ndarray
    diameter: float
    exposure: float
    max_depth: int
    camera_space: bool = True
    detail_direction: np.ndarray | None = None

    def toward(self, view):
        direction = self.direction
        if view.low_side:
            direction = self.side
        elif view.pair is not None and self.detail_direction is not None:
            direction = self.detail_direction
        return direction @ view.frame()[0] if self.camera_space else direction


def read_light(recipe, train):
    """The renderer handles the constant-environment recipe supplied by the sheet."""
    if recipe is None:
        return None
    env, sun = recipe["environment"], recipe["sun"]
    if (recipe["camera_axes"] != ["right", "up", "toward_camera"]
            or env["type"] != "constant" or recipe["display"] != "sRGB"
            or recipe["tone_curve"] not in ("Blender Standard", "Standard")
            or recipe.get("look", "None") != "None" or recipe.get("gamma", 1) != 1):
        raise ValueError("unsupported lighting or colour pipeline in sheet")
    direction = np.array(sun["direction_camera"], float)
    override = recipe.get("low_side_override")
    if override is None and any(v.low_side for v in train):
        if "image_mapping" not in recipe:
            raise ValueError("the sheet needs a low-side sun direction for its detail pairs")
    side = np.array(override["sun_direction_camera"], float) if override else direction
    detail = None
    if "image_mapping" in recipe:
        direction = np.array(sun_for(recipe, "views"))
        if any(v.pair is not None for v in train):
            detail = np.array(sun_for(recipe, "details.standard"))
            side = np.array(sun_for(recipe, "details.low_side"))
    strength = float(sun["strength_watts_per_square_metre"])
    sky = np.array(env["linear_rgb"], float) * float(env["strength"])
    diameter = float(sun["angular_diameter_radians"])
    exposure = 2.0 ** float(recipe["exposure_stops"])
    if (any(x.shape != (3,) for x in (direction, side, sky))
            or not np.allclose(np.linalg.norm([direction, side], axis=1), 1, atol=0.005)
            or not np.all(np.isfinite(sky)) or np.min(sky) < 0
            or not 0 <= diameter < np.pi or not np.isfinite(strength) or strength < 0
            or not 0 < exposure < np.inf):
        raise ValueError("invalid direction, irradiance, angular diameter or exposure in sheet")
    depth = 1 + int(recipe.get("render", {}).get("max_bounces", 2))
    return Light(direction, side, strength, sky, diameter, exposure, min(max(2, depth), 5),
                 detail_direction=detail)


def resize(image, side, interpolation=cv2.INTER_LINEAR):
    return cv2.resize(image, (side, side), interpolation=interpolation)


def as_texture(image, side, fallback, *, srgb=False):
    if image is None:
        return np.broadcast_to(np.float32(fallback), (side, side, len(fallback))).copy()
    levels = np.arange(256, dtype=np.float32) / 255
    if srgb:
        levels = mesh.to_linear(levels)
    return resize(levels[np.asarray(image.convert("RGB"))], side, cv2.INTER_AREA)


def original_map(group, slot, side):
    mat, maps = group.material, group.maps
    pbr = mat.get("pbrMetallicRoughness", {})
    if slot == "base_color":
        return as_texture(maps.get(slot), side, [1, 1, 1], srgb=True) * pbr.get("baseColorFactor", [1]*4)[:3]
    if slot == "orm":
        return as_texture(maps.get(slot), side, [1, 1, 1]) * [1, pbr.get("roughnessFactor", 1), pbr.get("metallicFactor", 1)]
    normal = as_texture(maps.get(slot), side, [.5, .5, 1]) * 2 - 1
    normal[..., :2] *= mat.get("normalTexture", {}).get("scale", 1)
    return mesh.unit(normal)


@dataclass
class Region:
    name: str
    part_name: str
    material: dict
    maps: dict
    indices: list
    wrap: str
    tangents: dict | None = None


def clearcoat(material):
    ext = material.get("extensions", {})
    if ext.keys() - {CLEARCOAT}:
        raise ValueError("fitviews supports core PBR and constant KHR_materials_clearcoat")
    values = ext.get(CLEARCOAT, {})
    if values.keys() - {"clearcoatFactor", "clearcoatRoughnessFactor", "extras"}:
        raise ValueError("fitviews requires constant clearcoat without separate coat maps")
    return float(values.get("clearcoatFactor", 0.)), float(values.get("clearcoatRoughnessFactor", 0.))


def get_regions(model):
    doc = model.doc
    maps = glb_maps.read(model.path)
    groups = {}
    found = {(p.mesh, p.index) for p in model.parts}
    prims = {(i, k) for i, m in enumerate(doc["meshes"]) for k, _ in enumerate(m["primitives"])}
    if found != prims or doc.get("skins") or doc.get("animations"):
        raise ValueError("need a static GLB with triangle meshes in the active scene")
    transforms = world_matrices(doc)
    for i, part in enumerate(model.parts):
        prim = doc["meshes"][part.mesh]["primitives"][part.index]
        mat = doc["materials"][part.material] if part.material is not None else {}
        clearcoat(mat)
        images = maps[part.material] if part.material is not None else {"maps": {}, "unread": {}}
        pbr = mat.get("pbrMetallicRoughness", {})
        if (part.uv is None or part.colour is not None
                or prim.get("targets") or mat.get("alphaMode", "OPAQUE") != "OPAQUE"
                or "emissiveTexture" in mat or any(mat.get("emissiveFactor", ()))
                or images["unread"]):
            raise ValueError(f"{part.name}: need opaque PBR, accessible textures and no vertex colours")
        sampling = set()
        for info in (pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture"), mat.get("normalTexture")):
            if info is None:
                continue
            if info.get("texCoord", 0) or info.get("extensions"):
                raise ValueError(f"{part.name}: bake texture transforms and use TEXCOORD_0")
            index = doc["textures"][info["index"]].get("sampler")
            sampler = doc["samplers"][index] if index is not None else {}
            sampling.add((sampler.get("wrapS", 10497), sampler.get("wrapT", 10497)))
        if (len(sampling) > 1 or any(s != t or s not in WRAP for s, t in sampling)
                or np.min(part.uv) < -.005 or np.max(part.uv) > 1.005):
            raise ValueError(f"{part.name}: use one sampler wrap mode and UVs packed in the unit square")
        key = part.name, part.material
        if key not in groups:
            groups[key] = Region(part.name, part.name, mat, images["maps"], [],
                                 WRAP[next(iter(sampling), (10497,))[0]], {})
        group = groups[key]
        group.indices.append(i)
        tangent = prim["attributes"].get("TANGENT")
        if tangent is not None:
            acc = doc["accessors"][tangent]
            if acc.get("type") != "VEC4" or acc.get("componentType") != 5126 or "sparse" in acc:
                raise ValueError(f"{part.name}: need dense floating point tangent vectors")
            values = glbcheck._read_accessor_array(tangent, doc["accessors"], doc["bufferViews"], [model.blob])
            if values is None or values.shape != (len(part.pos), 4) or not np.all(np.isfinite(values)):
                raise ValueError(f"{part.name}: invalid tangent vectors")
            vectors = mesh.unit(values[:, :3] @ transforms[part.mesh][:3, :3].T)
            signs = values[:, 3] * (-1 if part.mirrored else 1)
            group.tangents[i] = np.column_stack((vectors, signs)).astype(np.float32)
    regions = list(groups.values())
    for group in regions:
        if sum(other.part_name == group.part_name for other in regions) > 1:
            group.name += f" / {group.material.get('name', 'material')} [{group.indices[0]}]"
    return regions


def world_matrices(doc):
    nodes = doc.get("nodes", [])
    roots = doc.get("scenes", [{"nodes": list(range(len(nodes)))}])[doc.get("scene", 0)].get("nodes", [])
    stack = [(i, np.eye(4)) for i in roots]
    matrices = {}
    while stack:
        i, parent = stack.pop()
        node = nodes[i]
        world = parent @ glbcheck._node_local_matrix(node, i, [])
        stack += [(child, world) for child in node.get("children", [])]
        if "mesh" in node:
            if node["mesh"] in matrices:
                raise ValueError("apply mesh instances before fitting their separate surfaces")
            matrices[node["mesh"]] = world
    return matrices


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference_digest(views, hashes=None):
    if hashes is None:
        hashes = {path: file_digest(path) for path in {view.path for view in views}}
    images = sorted((view.name, hashes[view.path]) for view in views)
    return hashlib.sha256(json.dumps(images).encode()).hexdigest()


def uv_copies(uv, wrap):
    """Include the small part of a chart crossing the texture border."""
    yield uv, np.arange(len(uv))
    if wrap == "clamp":
        return
    for offset in np.ndindex(3, 3):
        shift = np.array(offset) - 1
        if not shift.any():
            continue
        mask = np.ones(len(uv), bool)
        for axis, step in enumerate(shift):
            if step:
                mask &= ((uv[..., axis] - (step > 0)) * step > 0).any(1)
        selected = np.flatnonzero(mask)
        if len(selected):
            tiles = uv[selected] - shift
            if wrap == "mirror":
                tiles = np.where(shift != 0, 1 - tiles, tiles)
            yield tiles, selected


def normal_handedness(model, group, size):
    """Mitsuba's frame uses cross(N,T). glTF also applies the UV chart's handedness."""
    output = np.zeros((size, size), np.int8)
    for i in group.indices:
        part = model.parts[i]
        faces = part.tris
        uv = part.uv[faces]
        u, v = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        sign = np.sign(u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1])
        p = part.pos[faces]
        orientation = (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * part.normal[faces[:, 0]]).sum(1)
        sign *= np.where(orientation < 0, -1, 1)
        for tiles, selected in uv_copies(uv, group.wrap):
            face, _, _ = raster.fill(tiles * size, (size, size))
            good = face >= 0
            output[good] = sign[selected[face[good]]]
    if not np.any(output):
        return np.ones((size, size), np.float32)
    nearest = ndimage.distance_transform_edt(output == 0, return_distances=False, return_indices=True)
    return output[tuple(nearest)].astype(np.float32)


def tangent_frame(model, group, size):
    """Map glTF's explicit normal-map axes to the UV frame used by Mitsuba."""
    field = np.zeros((size, size, 3), np.float32)
    known = np.zeros((size, size), bool)
    handedness = normal_handedness(model, group, size)
    for i in group.indices:
        tangent = group.tangents.get(i)
        if tangent is None:
            continue
        part = model.parts[i]
        faces = part.tris
        uv = part.uv[faces]
        u, v = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        determinant = u[:, 0]*v[:, 1] - v[:, 0]*u[:, 1]
        xyz = part.pos[faces]
        du = ((xyz[:, 1]-xyz[:, 0])*v[:, 1, None]
              - (xyz[:, 2]-xyz[:, 0])*u[:, 1, None]) * np.sign(determinant[:, None])
        for tiles, selected in uv_copies(uv, group.wrap):
            face, weights, _ = raster.fill(tiles*size, (size, size))
            good = face >= 0
            tri = selected[face[good]]
            weight = weights[good, :, None]
            n = mesh.unit(np.sum(part.normal[faces[tri]]*weight, axis=1))
            t = du[tri]
            t = mesh.unit(t - np.sum(t*n, axis=1, keepdims=True)*n)
            b = np.cross(n, t)
            authored = np.sum(tangent[faces[tri]]*weight, axis=1)
            angles = mesh.unit(np.stack((np.sum(authored[:, :3]*t, axis=1),
                                         np.sum(authored[:, :3]*b, axis=1)), axis=1))
            field[good] = np.column_stack((angles, np.where(authored[:, 3] < 0, -1., 1.)))
            known |= good
    # Use the implicit frame for any other primitives sharing this material.
    if known.any() and len(group.tangents) == len(group.indices):
        nearest = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
        field = field[tuple(nearest)]
    else:
        field[~known, 0] = 1
        field[~known, 2] = handedness[~known]
    return field, handedness


def convert_normal_frame(normal, basis, *, export=False):
    frame, handedness = basis
    cosine, sine, sign = np.moveaxis(frame, -1, 0)
    x, y, z = np.moveaxis(normal, -1, 0)
    if export:
        y = y*handedness
        return np.stack((cosine*x+sine*y, sign*(cosine*y-sine*x), z), axis=-1)
    return np.stack((cosine*x-sine*sign*y, sine*x+cosine*sign*y, z), axis=-1)


def load_renderer(threads, backend="cuda"):
    global mi, dr
    try:
        import mitsuba as mi
        import drjit as dr

        mi.set_variant(f"{backend}_ad_rgb")
        dr.set_thread_count(threads)
        # Discover a missing renderer runtime before writing fit data.
        dr.eval(mi.Float(0))
    except ModuleNotFoundError as error:
        if error.name not in FIT_RENDERER:
            raise
        raise ValueError(f"Fitting requires {error.name}. Run {fit_install_command()}") from error


def bitmap(values, region):
    return {"type": "bitmap", "data": mi.TensorXf(np.ascontiguousarray(values, dtype=np.float32)),
            "raw": True, "accel": False, "wrap_mode": region.wrap}


def half_bitmap(values, region):
    """A fixed map in half precision. It keeps more steps than the 8-bit picture it comes from."""
    return {"type": "bitmap", "bitmap": mi.Bitmap(np.ascontiguousarray(values, dtype=np.float32)), "format": "fp16",
            "raw": True, "accel": False, "wrap_mode": region.wrap}


def map_sides(model, regions, views, limit, size=None):
    """Largest useful side of each region's colour map when `views` are rendered at `size` or their own pixels.

    Two texels per pixel are enough. A part outside every picture is met in reflections only."""
    frames = []
    for view in views:
        axes, center, half = view.frame()
        frames.append((axes, center, half, (size or view.camera.size[0])/(2000*half),
                       view.camera.distance/1000 if view.camera.distance else 0.))
    sides = []
    for region in regions:
        need = 0.
        for i in region.indices:
            p = model.parts[i]
            x, u = p.pos[p.tris]*1000, p.uv[p.tris]
            area = np.linalg.norm(np.cross(x[:, 1]-x[:, 0], x[:, 2]-x[:, 0]), axis=1)
            e, f = u[:, 1]-u[:, 0], u[:, 2]-u[:, 0]
            flat = np.abs(e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0])
            shares = np.sqrt(flat[area > 0]/area[area > 0])
            if not (shares > 0).any():
                continue
            share = np.average(shares, weights=area[area > 0])
            for axes, center, half, scale, reach in frames:
                seen = (p.pos-center) @ axes.T
                # A near perspective camera shows the part larger than at its aim.
                zoom = 1. if not reach else reach/max(reach-float(seen[:, 2].max()), .1*reach)
                low, high = seen[:, :2].min(0)*zoom, seen[:, :2].max(0)*zoom
                if (low <= half).all() and (high >= -half).all():
                    need = max(need, 2*scale*zoom/share)
        sides.append(int(np.clip(2**math.ceil(math.log2(max(need, 1))), min(256, limit), limit)))
    return sides


def load_description(description):
    # Mitsuba's parallel parser needs a worker in addition to the calling thread.
    return mi.load_dict(description, parallel=dr.thread_count() > 1)


class Renderer:
    def __init__(self, model, regions, light, size, texture_size, *, grey=False, projective=False,
                 base_size=None, neutral_normals=False, probe_coat=False, pigments=None):
        self.size = size
        self.light = light
        bounds = np.concatenate([p.pos for p in model.parts])
        self.reach = 6 * max(np.max(np.abs(bounds)), np.ptp(bounds, axis=0).max(), 0.01)
        # Mitsuba counts camera-visible surfaces as the first vertex.
        integrator = {"type": "prb", "max_depth": light.max_depth}
        if projective:
            integrator = {"type": "prb_projective", "max_depth": light.max_depth,
                          "sppi": 0, "sppp": 0, "guiding": "none"}
        film = {"type": "hdrfilm", "width": size, "height": size,
                "rfilter": {"type": "box"}, "pixel_format": "rgb"}
        scene = {
            "type": "scene", "integrator": integrator,
            "camera": {"type": "orthographic", "near_clip": self.reach * .0001,
                       "far_clip": self.reach * 3, "film": film},
            "pinhole": {"type": "perspective", "near_clip": self.reach * .0001,
                        "far_clip": self.reach * 3, "film": film},
            "sun": {"type": "directional", "angle": math.degrees(light.diameter),
                    "irradiance": {"type": "rgb", "value": [light.sun]*3}},
            "sky": {"type": "constant",
                    "radiance": {"type": "rgb", "value": light.sky.tolist()}},
        }
        self.material_keys = []
        fixed_pigments = {} if pigments is None else pigments
        # Mitsuba's parallel parser waits for worker tasks when Dr.Jit has only one thread.
        for r, region in enumerate(regions):
            if grey:
                material = {"type": "diffuse", "reflectance": .35}
            else:
                normal = (as_texture(None, texture_size, [0, 0, 1]) if neutral_normals
                          else original_map(region, "normal", texture_size))
                if not neutral_normals and "normal" in region.maps:
                    if region.tangents:
                        normal = convert_normal_frame(normal, tangent_frame(model, region, texture_size))
                    else:
                        normal[..., 1] *= normal_handedness(model, region, texture_size)
                orm = original_map(region, "orm", texture_size)
                if base_size is None:
                    pigment = bitmap(original_map(region, "base_color", texture_size), region)
                else:
                    factor = tuple(region.material.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1]*4))
                    # Enlarging a small picture adds nothing but memory. A constant colour needs one texel.
                    source = region.maps.get("base_color")
                    pigment_size = base_size if isinstance(base_size, int) else base_size[r]
                    pigment_size = min(pigment_size, max(source.size)) if source is not None else 1
                    key = id(source), factor, region.wrap, pigment_size
                    if key not in fixed_pigments:
                        # Mitsuba enlarges a one-texel picture, a plain array stays as it is.
                        packed = half_bitmap if pigment_size > 1 else bitmap
                        fixed_pigments[key] = load_description(
                            packed(original_map(region, "base_color", pigment_size), region))
                    pigment = fixed_pigments[key]
                material = {"type": "normalmap", "normalmap": bitmap(normal * .5 + .5, region),
                            "bsdf": {"type": "principled",
                                     "base_color": pigment,
                                     "roughness": bitmap(np.maximum(orm[..., 1:2], .025), region),
                                     "metallic": bitmap(orm[..., 2:3], region) if "orm" in region.maps else float(orm[0, 0, 2])}}
                coat, coat_roughness = clearcoat(region.material)
                if coat or probe_coat:
                    # Match the microfacet width. Mitsuba uses a GTR1 coat, while glTF uses GGX.
                    gloss = fitviews_gloss.gloss_parameter(coat_roughness)
                    material["bsdf"].update(clearcoat=coat, clearcoat_gloss=gloss)
            bsdf = load_description(material)
            if region.material.get("doubleSided"):
                bsdf = load_description({"type": "twosided", "bsdf": bsdf})
            for i in region.indices:
                part = model.parts[i]
                obj = mi.Mesh(f"part{i}", mi.TensorXu(part.tris.astype(np.uint32)),
                              mi.TensorXf(part.pos.astype(np.float32)), mi.TensorXf(part.normal.astype(np.float32)),
                              mi.TensorXf(part.uv.astype(np.float32)))
                obj.set_bsdf(bsdf)
                scene[f"part{i}"] = obj
        self.scene = load_description(scene)
        self.params = mi.traverse(self.scene)
        self.sensors = {sensor.id(): sensor for sensor in self.scene.sensors()}
        self.shapes = {int(shape.id()[4:]): shape for shape in self.scene.shapes()}
        for region in regions:
            prefixes = [f"part{i}.bsdf." for i in region.indices]
            keys = [k for k in self.params.keys() if k.startswith(tuple(prefixes))]
            self.material_keys.append({k.rsplit(".", 2)[-2]: k for k in keys
                                       if k.endswith((".data", ".value"))})
        line = (np.arange(size, dtype=np.float32) + .5) / size
        self.pixels = mi.Point2f(np.stack(np.meshgrid(line, line), 0).reshape(2, -1))

    def pose(self, view, light=None):
        dr.flush_malloc_cache()     # else every earlier picture keeps its share of the card
        light = self.light if light is None else light
        axes, center, width = view.frame()
        tf = mi.ScalarTransform4f
        toward = light.toward(view)
        self.toward = toward
        up = [0, 1, 0] if abs(toward[1]) < .95 else [0, 0, 1]
        updates = {
            "sun.to_world": mi.AffineTransform4f(tf.look_at(origin=[0, 0, 0], target=-toward, up=up)),
            "sun.irradiance.value": mi.Color3f(light.sun),
            "sky.radiance.value": mi.Color3f(light.sky),
        }
        if view.camera.distance:
            self.camera = "pinhole"
            reach = view.camera.distance / 1000
            aim = to_glb(view.camera.at)
            affine = tf.look_at(origin=aim + reach * axes[2], target=aim, up=axes[1])
            offset = .5 - view.camera.pixel / view.camera.size
            updates.update({"pinhole.x_fov": math.degrees(2*math.atan(width / reach)),
                            "pinhole.principal_point_offset_x": float(offset[0]),
                            "pinhole.principal_point_offset_y": float(offset[1]),
                            "pinhole.far_clip": reach + 2*self.reach})
        else:
            self.camera = "camera"
            affine = tf.look_at(origin=center + self.reach * axes[2], target=center, up=axes[1])
            affine = affine @ tf.scale([width, width, 1])
        updates[f"{self.camera}.to_world"] = mi.AffineTransform4f(affine)
        self.params.update(updates)

    def hits(self, *, sample_uv=False, geometry=False):
        ray, _ = self.sensors[self.camera].sample_ray(0, 0, self.pixels, mi.Point2f(0))
        si = self.scene.ray_intersect(ray)
        shape = mi.Int(-1)
        for i, obj in self.shapes.items():
            shape = dr.select(si.shape == obj, i, shape)
        ids = np.asarray(shape).reshape(self.size, self.size)
        if not sample_uv and not geometry:
            return ids
        n = si.sh_frame.n
        half_vector = mi.Vector3f(self.toward) - ray.d
        half = half_vector * dr.rsqrt(dr.maximum(dr.squared_norm(half_vector), 1e-8))
        lit = dr.dot(n, mi.Vector3f(self.toward)) > .18
        shadowed = self.scene.ray_test(si.spawn_ray(mi.Vector3f(self.toward)), si.is_valid() & lit)
        # Separate pigments from pixels near the sun highlight or in cast shadows.
        diffuse = (dr.dot(n, half) < .975) & ~shadowed
        uv = np.asarray(si.uv).T.reshape(self.size, self.size, 2)
        facing = np.asarray(si.wi.z).reshape(self.size, self.size)
        good_light = np.asarray(diffuse).reshape(self.size, self.size)
        if geometry:
            points = np.asarray(si.p).T.reshape(self.size, self.size, 3)
            return ids, uv, facing, good_light, points, np.asarray(shadowed).reshape(ids.shape)
        return ids, uv, facing, good_light

    def render(self, spp, seed=SEED, *, gradient=False):
        sensor = self.sensors[self.camera]
        if gradient:
            return mi.render(self.scene, params=self.params, sensor=sensor, spp=spp, seed=seed)
        with dr.suspend_grad():
            return mi.render(self.scene, sensor=sensor, spp=spp, seed=seed)

    def reflection_slopes(self):
        """Local tangent slope that reflects the recorded light to this camera."""
        ray, _ = self.sensors[self.camera].sample_ray(0,0,self.pixels,mi.Point2f(0))
        hit = self.scene.ray_intersect(ray)
        normal = hit.sh_frame.n
        tangent = hit.dp_du - dr.dot(hit.dp_du,normal)*normal
        tangent *= dr.rsqrt(dr.maximum(dr.squared_norm(tangent),1e-16))
        bitangent = dr.cross(normal,tangent)
        half = mi.Vector3f(self.toward)-ray.d
        denom = dr.dot(half,normal)
        slope = mi.Point2f(dr.dot(half,tangent),dr.dot(half,bitangent))/dr.maximum(denom,1e-5)
        slope = dr.select(hit.is_valid() & (denom > .15),slope,mi.Point2f(0))
        return np.asarray(slope).T.reshape(self.size,self.size,2).copy()

    def denoiser(self):
        if mi.variant().startswith("cuda_"):
            return mi.OptixDenoiser([self.size, self.size], albedo=True, normals=True)
        return None

    def photograph(self, spp, denoiser):
        """Render in bounded batches and denoise on CUDA."""
        with dr.suspend_grad():
            limit = max(1, 5_000_000 // self.size**2)
            primary = sum(self.render(min(limit, spp - i), SEED + i) * (min(limit, spp - i) / spp)
                          for i in range(0, spp, limit))
            if denoiser is None:
                return primary
            ray, _ = self.sensors[self.camera].sample_ray(0, 0, self.pixels, mi.Point2f(0))
            hit = self.scene.ray_intersect(ray)
            features = hit.bsdf().eval_features(hit, hit.is_valid())
            normal = dr.select(hit.is_valid(), features.sh_frame.n, mi.Normal3f(0))
            diffuse = features.diffuse_albedo + features.specular_reflectance
            albedo = mi.TensorXf(dr.ravel(diffuse), shape=(self.size, self.size, 3))
            normals = mi.TensorXf(dr.ravel(normal), shape=(self.size, self.size, 3))
            sensor = self.params[f"{self.camera}.to_world"].inverse()
            return denoiser(primary, albedo=albedo, normals=normals, to_sensor=sensor)


def picture(view, size):
    with Image.open(view.path) as im:
        rgba = np.asarray(eight_bit(im).convert("RGBA"), dtype=np.float32) / 255
    alpha = rgba[..., 3]
    present = np.any(alpha < .5)
    if present:
        # Area-filter premultiplied linear RGB so transparent pixels do not darken edges.
        coverage = resize(alpha, size, cv2.INTER_AREA)
        rgb = resize(mesh.to_linear(rgba[..., :3]) * alpha[..., None], size, cv2.INTER_AREA)
        return rgb / np.maximum(coverage[..., None], 1e-6), coverage
    return resize(mesh.to_linear(rgba[..., :3]), size, cv2.INTER_AREA), None


def estimate_light(model, regions, train):
    """Use the input finish to fit one world-space white sun and a neutral fill."""
    guess = Light(np.array([0, 0, 1.]), np.array([0, 0, 1.]), 1., np.full(3, .6), .2, 1., 3, False)
    renderer = Renderer(model, regions, guess, 96, 128)
    data = []
    for view in [v for v in train if not v.low_side][:5]:
        renderer.pose(view)
        ids = renderer.hits()
        target, alpha = picture(view, renderer.size)
        mask = ids >= 0
        if alpha is not None:
            mask &= alpha > .98
        mask &= target.max(2) < .96
        mask = ndimage.binary_erosion(mask, iterations=2)
        if mask.sum() < 50:
            continue
        renderer.pose(view, replace(guess, sun=0., sky=np.ones(3)))
        fill = np.asarray(renderer.render(24))[mask].mean(1)
        data.append((view, mask, target[mask].mean(1).astype(np.float64), fill))
    if len(data) < 2:
        raise ValueError("need useful opaque overlap in two fit cameras to estimate a light")

    def candidate(direction):
        proposed = replace(guess, direction=direction, side=direction, sky=np.zeros(3))
        columns, reference, counts = [], [], []
        for view, mask, rgb, fill in data:
            renderer.pose(view, proposed)
            direct = np.asarray(renderer.render(12))[mask].mean(1)
            columns.append(np.column_stack((direct, fill)))
            counts.append(len(rgb))
            reference.append(rgb)
        A, b = np.concatenate(columns), np.concatenate(reference)
        weights = np.repeat(1 / np.sqrt(counts), counts)
        A, b = A * weights[:, None], b * weights
        powers, _ = optimize.nnls(A, b)
        residual = A @ powers - b
        per_camera = np.add.reduceat(residual**2, np.r_[0, np.cumsum(counts)[:-1]])
        return float(per_camera.mean()), per_camera, direction, powers

    def direction(azimuth, elevation):
        az, el = np.radians([azimuth, elevation])
        return np.array([np.sin(az)*np.cos(el), np.sin(el), np.cos(az)*np.cos(el)])

    grid = [(a, e) for a in range(0, 360, 60) for e in (-30, 15, 55)]
    trials = [candidate(direction(a, e)) for a, e in grid]
    a, e = grid[min(range(len(trials)), key=lambda i: trials[i][0])]
    trials.extend(candidate(direction(a+da, e+de)) for da in (-20, 0, 20)
                  for de in (-15, 0, 15) if da or de)
    trials.sort(key=lambda item: item[0])
    loss, _, toward, powers = trials[0]
    opposite = next(t for t in trials if t[2] @ toward < math.cos(math.radians(35)))
    margin = (opposite[0] - loss) / max(opposite[0], 1e-9)
    preferred = [min(trials, key=lambda t: t[1][i])[2] for i in range(len(data))]
    spread = float(np.degrees(np.arccos(np.clip(np.stack(preferred) @ toward, -1, 1))).max())
    strong = margin > .15 and spread <= 45 and powers[0] > .1
    report = {"source": "estimated against source finish on fit cameras",
              "confidence": "moderate" if strong else "low", "direction_world": toward.tolist(),
              "sun_irradiance": float(powers[0]), "environment_radiance": float(powers[1]),
              "angular_diameter_radians_assumed": guess.diameter, "direction_margin": round(margin, 4),
              "worst_single_camera_direction_change_deg": round(spread, 1),
              "unresolved": "light power, white balance, exposure and unknown reflectance are coupled"}
    return replace(guess, direction=toward, side=toward, sun=float(powers[0]), sky=np.full(3, powers[1])), report


@dataclass
class Capture:
    view: View
    rgb: np.ndarray
    mask: np.ndarray
    owner: np.ndarray
    pigment_mask: np.ndarray
    finish_weight: np.ndarray
    uv: np.ndarray
    facing: np.ndarray


def training_data(renderer, train, regions, map_size):
    """Count independent camera and light observations in the existing UV charts."""
    captures, directions, illuminated = [], [], {}
    capture_bits = {}
    hits = np.zeros((len(regions), map_size, map_size), np.uint8)
    twins = np.zeros_like(hits)
    for v in train:
        renderer.pose(v)
        ids, uv, facing, diffuse = renderer.hits(sample_uv=True)
        rgb, mask = picture(v, renderer.size)
        inside = ids >= 0
        if mask is not None:
            inside &= mask > .98
        inside = ndimage.binary_erosion(inside, iterations=2)
        pigment = inside & diffuse & (rgb.max(2) < .94) & (rgb.max(2) > .026)
        finish_weight = inside * np.where(diffuse, .57, 1.)
        captures.append(Capture(v, rgb, inside, ids, pigment, finish_weight.astype(np.float32), uv, facing))
        back = v.frame()[0][2]
        pair = next((j for j, direction in enumerate(directions) if back @ direction > math.cos(math.radians(15))), None)
        if pair is None:
            pair = len(directions)
            directions.append(back)
        for j, region in enumerate(regions):
            uv_seen = uv[inside & (facing > .22) & np.isin(ids, region.indices)]
            if region.wrap == "repeat":
                uv_seen %= 1
            elif region.wrap == "mirror":
                uv_seen = 1 - np.abs(uv_seen % 2 - 1)
            x, y = np.clip((uv_seen * map_size).astype(int), 0, map_size - 1).T
            bits = np.zeros(hits[j].shape, bool)
            bits[y, x] = True
            bits = ndimage.maximum_filter(bits, size=max(3, 2 * math.ceil(map_size / renderer.size) + 1))
            if v.pair is not None:
                lit_key = (j, v.pair, v.low_side)
                illuminated[lit_key] = bits
                twins[j] |= bits & illuminated.get((j, v.pair, not v.low_side), False)
            if not v.low_side:
                # A camera direction votes once, even when several crops share it.
                hits[j] += (bits & np.logical_not(capture_bits.get((j, pair), False))).astype(np.uint8)
                capture_bits[j, pair] = bits | capture_bits.get((j, pair), False)
    return captures, hits, twins


def robust_loss(prediction, rgb, mask, exposure):
    target = dr.sqrt(rgb + .003)
    pred = dr.sqrt(dr.maximum(prediction * exposure, 0) + .003)
    residual = dr.select((rgb > .985) & (pred > target), 0, pred - target)
    return dr.sum((dr.sqrt(dr.square(residual) + .025**2) - .025) * mask) / (3 * dr.sum(mask) + 1)


class Finish:
    """Fit material-wide appearance before transferring any spatial detail."""

    def __init__(self, renderer, regions, support, *, trust_light=True, charts=None):
        self.renderer, self.regions, self.support = renderer, regions, support
        self.trust_light = trust_light
        self.optim = dr.opt.Adam(lr=.016, mask_updates=True)
        self.classifications, self.priors = [], []
        self.paint_tints = {}
        self.paint_report = {}
        self.paint_aliases = {}
        self.orm_priors = []
        # The loader shares the source material object across its named parts.
        self.materials = list(dict.fromkeys(id(r.material) for r in regions))
        self.labels = [self.materials.index(id(r.material)) for r in regions]
        self.center = {}
        size = support.shape[1]
        for j, region in enumerate(regions):
            keys, params = renderer.material_keys[j], renderer.params
            base = np.array(params[keys["base_color"]], copy=True)
            rough = params[keys["roughness"]].shape
            orm = original_map(region, "orm", size)
            chart = charts[j] if charts is not None else np.ones((size,size),bool)
            covered = chart & (support[j] > 0)
            owned = orm[chart] if chart.any() else orm.reshape(-1,3)
            pixels = orm[covered] if covered.any() else owned
            label = self.labels[j]
            if label not in self.center:
                roughness, metallic = map(float, np.median(pixels[:, 1:], axis=0))
                if np.median(owned[:,2]) >= .85:
                    metallic = float(np.median(owned[:,2]))
                self.center[label] = (roughness, metallic)
                self.optim[f"gloss{label}"] = mi.Float(0)
                self.optim[f"metal{label}"] = mi.Float(np.clip(metallic, .02, .98))
                self.optim[f"tint{label}"] = mi.TensorXf(np.zeros((1, 1, 3), np.float32))
            self.priors.append((mi.TensorXf(base), rough, isinstance(params[keys["metallic"]], mi.TensorXf)))
            roughness = self.center[label][0]
            textured = "orm" in region.maps and np.ptp(np.percentile(owned[:,1],[5,95])) >= .012
            authored_metal = ("orm" in region.maps and
                              np.count_nonzero(owned[:,2] >= .72) >= max(3,len(owned)*.0008))
            delta = np.clip(orm[...,1:2]-roughness,-.12,.12).astype(np.float32) if textured else None
            metal_map = orm[...,2:3].astype(np.float32) if authored_metal else None
            self.orm_priors.append((delta,metal_map))

    def assign(self, *, pigment=False, material=False):
        updates, penalty = {}, mi.Float(0)
        for j, (base, rough, use_metal_map) in enumerate(self.priors):
            label, keys = self.labels[j], self.renderer.material_keys[j]
            old_rough, old_metal = self.center[label]
            tint = dr.clip(self.optim[f"tint{label}"], -.7, .7)
            gloss = .25 * dr.tanh(self.optim[f"gloss{label}"]) if self.trust_light else mi.Float(0)
            metal = dr.clip(self.optim[f"metal{label}"], .012, .988)
            if self.classifications:
                metal = mi.Float(self.classifications[j]["metallic"])
            updates[keys["base_color"]] = dr.clip(base * dr.exp(tint if pigment else dr.detach(tint)), 0, 1)
            roughness = dr.clip(old_rough + gloss, .025, 1)
            fitted_roughness = roughness if material else dr.detach(roughness)
            detail, authored_metal = self.orm_priors[j]
            field = 0 if detail is None else mi.TensorXf(detail)
            updates[keys["roughness"]] = dr.clip(dr.ones(mi.TensorXf, rough)*fitted_roughness + field,.025,1)
            final_metal = metal if material else dr.detach(metal)
            if authored_metal is not None:
                updates[keys["metallic"]] = mi.TensorXf(authored_metal)
            else:
                updates[keys["metallic"]] = dr.ones(mi.TensorXf, rough) * final_metal if use_metal_map else final_metal
            if pigment:
                penalty += .008 * dr.mean(dr.square(tint.array))
            if material:
                penalty += .045 * dr.square(gloss) + .018 * dr.square(metal - old_metal)
        self.renderer.params.update(updates)
        return penalty / len(self.priors)

    def classify(self, captures):
        supported = []
        for region in self.regions:
            supported.append(sum(int(np.count_nonzero(c.mask & np.isin(c.owner, region.indices)) >= 50)
                                 for c in captures))
        for j, label in enumerate(self.labels):
            prior = self.center[label][1]
            continuous = float(np.asarray(self.optim[f"metal{label}"])[0])
            count = max(supported[k] for k, shared in enumerate(self.labels) if shared == label)
            ambiguous = count < 3 or .25 < continuous < .75 or not self.trust_light
            metal = float((prior if ambiguous else continuous) >= .5)
            if count == 0 or not self.trust_light or ambiguous and .25 < prior < .75:
                metal = prior
            has_metal_map = self.orm_priors[j][1] is not None
            status = "authored conductor regions retained" if has_metal_map else (
                "input prior retained" if ambiguous else "binary class fitted")
            self.classifications.append({"metallic": metal, "starting_metallic": prior,
                                         "metallic_status": status, "metallic_map": has_metal_map,
                                         "training_images_with_visible_region": supported[j]})

    def fit(self, captures, epochs, spp):
        data = [(c.view, mi.TensorXf(c.rgb), mi.TensorXf(c.pigment_mask[..., None].astype(np.float32)),
                 mi.TensorXf(c.finish_weight[..., None])) for c in captures if c.mask.any()]
        if not data:
            raise ValueError("no usable overlap between the fitted cameras and the model")
        rng = np.random.default_rng(SEED)
        for epoch in range(epochs):
            if epoch == max(2, epochs//3):
                self.classify(captures)
            for order, i in enumerate(rng.permutation(len(data))):
                view, target, tint_mask, finish_mask = data[i]
                pigment = not self.trust_light or (epoch + order) % 3 != 0
                self.renderer.pose(view)
                prior = self.assign(pigment=pigment, material=not pigment)
                image = self.renderer.render(spp, SEED + epoch*len(data) + order, gradient=True)
                loss = robust_loss(image, target, tint_mask if pigment else finish_mask, self.renderer.light.exposure)
                dr.backward(loss.array + prior)
                self.optim.step()
            if (epoch + 1) % 4 == 0:
                print(f"Material pass {epoch + 1}/{epochs}", file=sys.stderr, flush=True)
        if not self.classifications:
            self.classify(captures)
        with dr.suspend_grad():
            self.assign()

    def refine_paint(self, model, captures, spp):
        """Fit a bounded tint per observed family once the material finish is fixed."""
        paint = fitviews_paint
        renderer = self.renderer
        side = self.support.shape[1]
        labels, original, notes = {}, {}, {}
        for j, (base, _, _) in enumerate(self.priors):
            source = np.asarray(base)
            classes = paint.families(source)
            chart = chart_mask(model,self.regions[j],side)
            aliases = paint.neighbouring_hues(source,classes,chart)
            classes = aliases[classes]
            if not paint.separated(classes, chart, self.regions[j].name):
                continue
            labels[j] = classes
            self.paint_aliases[j] = aliases
            original[renderer.material_keys[j]["base_color"]] = base
            notes[j] = {int(k): [] for k in np.unique(classes[chart])}
        if not labels:
            return
        renderer.params.update(original)
        denoiser = renderer.denoiser()
        for capture in captures:
            if not capture.pigment_mask.any():
                continue
            renderer.pose(capture.view)
            predicted = np.asarray(renderer.photograph(spp, denoiser)) * renderer.light.exposure
            use = (capture.pigment_mask & (capture.facing > .45)
                   & paint.compatible(predicted, capture.rgb) & (predicted.max(2) > .025))
            residual = np.log(np.maximum(capture.rgb,.018)) - np.log(np.maximum(predicted,.018))
            for j, atlas in labels.items():
                region = self.regions[j]
                y, x = np.nonzero(use & np.isin(capture.owner, region.indices))
                if len(x) < 28:
                    continue
                u, v = paint.texel_ids(capture.uv[y,x], side, region.wrap)
                tag = np.full(use.shape, 255, np.uint8)
                tag[y,x] = atlas[v,u]
                same = ndimage.minimum_filter(tag, size=3) == ndimage.maximum_filter(tag, size=3)
                for index, observations in notes[j].items():
                    pixels = residual[same & (tag == index)]
                    if len(pixels) >= 28:
                        observations.append((capture.view, np.median(pixels,axis=0)))
        for j, classes in notes.items():
            tints, report = {}, {}
            for index, observations in classes.items():
                tint = paint.supported_tint(observations)
                if tint is not None:
                    tints[index] = tint
                report[paint.NAMES[index]] = {"usable_views": len(observations),
                                              "log_tint": None if tint is None else tint.tolist(),
                                              "status": "input pigment retained" if tint is None else "regional tint fitted"}
            self.paint_tints[j] = tints
            self.paint_report[j] = report

    def textures(self, texture_size):
        out = []
        texture_cache = {}
        for j, region in enumerate(self.regions):
            maps = self.renderer.material_keys[j]
            params = self.renderer.params
            tint = np.clip(np.asarray(self.optim[f"tint{self.labels[j]}"]).reshape(3), -.7, .7)
            source = region.maps.get("base_color")
            side = max(texture_size, min(max(source.size), 4096)) if source else texture_size
            # Regions sharing the same unscaled source can also share the fitted texture
            # when their tints are equal.
            factor = tuple(region.material.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1]*4))
            regional = self.paint_tints.get(j)
            key = id(source), factor, (tuple(tint) if regional is None else
                                       (tuple(self.paint_aliases[j]),tuple((i,tuple(v)) for i,v in regional.items())))
            if key not in texture_cache:
                rgb = original_map(region, "base_color", side)
                rgb = rgb * np.exp(tint) if regional is None else fitviews_paint.apply(rgb,regional,self.paint_aliases[j])
                texture_cache[key] = rgb_image(mesh.to_srgb(rgb))
            fitted_rough = np.asarray(params[maps["roughness"]])[...,0]
            detail, metal = self.orm_priors[j]
            rough_base = float(np.median(fitted_rough-(0 if detail is None else detail[...,0])))
            if detail is None and metal is None:
                orm_image = Image.new("RGB", (1, 1), (255, round(rough_base*255), 255))
            else:
                size = min(max(region.maps["orm"].size),2048)
                orm = original_map(region,"orm",size)
                old = self.center[self.labels[j]][0]
                orm[...,1] = rough_base if detail is None else np.clip(rough_base+np.clip(orm[...,1]-old,-.12,.12),.025,1.)
                if metal is None:
                    orm[...,2] = 1.
                orm_image = rgb_image(orm)
            out.append({"base_color": texture_cache[key],
                        "normal": Image.new("RGB", (1, 1), (128, 128, 255)),
                        "orm": orm_image})
        return out


def rgb_image(unit_rgb):
    return Image.fromarray(np.rint(np.clip(unit_rgb, 0, 1) * 255).astype(np.uint8))


def export_normal_patch(model, region, added):
    """Convert fitted directions to the authored frame and overlay their support."""
    mask = added.getchannel("A") if added.mode == "RGBA" else None
    fitted = added.convert("RGB")
    if region.tangents and fitted.width > 1:
        values = np.asarray(fitted).astype(np.float32)/127.5 - 1
        basis = tangent_frame(model, region, fitted.width)
        fitted = rgb_image(convert_normal_frame(values, basis, export=True)*.5+.5)
    if mask is None:
        return fitted
    source = region.maps.get("normal")
    size = fitted.size
    if source is None:
        baseline = Image.new("RGB", size, (128, 128, 255))
    else:
        size = tuple(max(a, b) for a, b in zip(size, source.size))
        baseline = source.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        strength = region.material.get("normalTexture", {}).get("scale", 1.)
        if strength != 1.:
            original = np.asarray(baseline).astype(np.float32)/127.5 - 1
            original[..., :2] *= strength
            baseline = rgb_image(mesh.unit(original)*.5+.5)
    return Image.composite(fitted.resize(size, Image.Resampling.BILINEAR), baseline,
                           mask.resize(size, Image.Resampling.BILINEAR))


def save_model(model, regions, textures, classifications, output):
    doc = deepcopy(model.doc)
    buf = GLBuffer()
    buf.data = bytearray(model.blob)
    buf.views = doc["bufferViews"]
    doc["materials"] = []
    samplers = {}
    texture_refs = {}
    for j, (r, images, report) in enumerate(zip(regions, textures, classifications)):
        material = deepcopy(r.material)
        if images or report:
            material["name"] = r.name
        if "paired_coat" in report:
            material.setdefault("extensions",{})[CLEARCOAT] = report["paired_coat"]
            added = doc.setdefault("extensionsUsed",[])
            if CLEARCOAT not in added:
                added.append(CLEARCOAT)
        doc["materials"].append(material)
        for k in r.indices:
            part = model.parts[k]
            doc["meshes"][part.mesh]["primitives"][part.index]["material"] = j
        occlusion = material.get("occlusionTexture")
        first_texture = len(doc.get("textures", []))
        for slot, image in images.items():
            holder, name = glb_maps.holder(material,slot,create=True)
            info = holder.get(name, {})
            sampler = doc["textures"][info["index"]].get("sampler") if info else None
            private_normal = slot == "normal" and (r.tangents or (image.mode == "RGBA" and "normal" in r.maps))
            key = (slot,id(image),r.wrap,sampler,j if private_normal else None)
            if key not in texture_refs:
                if slot == "normal":
                    image = export_normal_patch(model, r, image)
                glb_maps.put(doc, buf, j, {slot:image})
                texture_refs[key] = holder[name]["index"]
            else:
                holder[name] = {**info, "index": texture_refs[key]}
        if r.wrap != "repeat":
            if r.wrap not in samplers:
                formats = doc.setdefault("samplers", [])
                samplers[r.wrap] = len(formats)
                code = next(k for k, name in WRAP.items() if name == r.wrap)
                formats.append({"wrapS": code, "wrapT": code, "magFilter": 9729, "minFilter": 9987})
            for texture in doc["textures"][first_texture:]:
                texture.setdefault("sampler", samplers[r.wrap])
        if occlusion is None:
            material.pop("occlusionTexture", None)
        else:
            material["occlusionTexture"] = occlusion
        if "normal" in images:
            material["normalTexture"]["scale"] = 1.0
        if "base_color" in images:
            pbr = material["pbrMetallicRoughness"]
            pbr["baseColorFactor"] = [1, 1, 1, pbr.get("baseColorFactor", [1]*4)[3]]
        if "orm" in images:
            material["pbrMetallicRoughness"].update(
                roughnessFactor=1.0, metallicFactor=1.0 if report.get("metallic_map") else report["metallic"])
    glb_maps.compact(doc, buf)
    buf.write(output, doc)
    _, errors, _ = glbcheck.inspect_kept(output, [model.path], allow_open=True)
    if errors:
        raise ValueError("export validation failed: " + "; ".join(errors))


def pin_geometry(parts, whole, renderer, limits):
    """Pin joint triangles and taper motion inside each registered part silhouette."""
    boxes = [(p.pos.min(0), p.pos.max(0)) for p in parts]
    weights = [np.ones(len(p.pos), np.float32) for p in parts]
    for i, p in enumerate(parts):
        tri = p.pos[p.tris]
        low, high = tri.min(1), tri.max(1)
        for j, (minimum, maximum) in enumerate(boxes):
            if i == j:
                continue
            pad = limits[i] + limits[j] + .0007
            possible_joint = ((high >= minimum - pad) & (low <= maximum + pad)).all(1)
            weights[i][p.tris[possible_joint]] = 0
    size = renderer.size
    for view in whole:
        renderer.pose(view)
        owner = renderer.hits()
        for i, p in enumerate(parts):
            mask = owner == i
            if not mask.any():
                continue
            edge = ndimage.binary_dilation(mask) ^ ndimage.binary_erosion(mask)
            distance = ndimage.distance_transform_edt(~edge)
            xy, depth = view.camera.project(from_glb(p.pos))
            uv = xy / view.camera.size
            inside = ((uv >= 0) & (uv < 1)).all(1)
            x, y = np.floor(uv[inside] * size).astype(int).T
            perspective_scale = max(1., float(-depth.min())) if view.camera.distance else 1.
            reach = 1000 * limits[i] * view.camera.scale * size / view.camera.size[0] * perspective_scale
            clearance = np.clip((distance[y, x] - .9 - reach) / max(1.25, 2*reach), 0, 1)
            weights[i][inside] = np.minimum(weights[i][inside], clearance)
    return weights


class Deformation:
    """A coarse displacement grid over a part, shared across any UV splits."""
    def __init__(self, part, weight, limit):
        origin, extent = part.pos.min(0), np.ptp(part.pos, axis=0)
        spatial_pos = part.pos - origin
        _, weld = np.unique(np.rint(spatial_pos / 1e-7).astype(np.int32), axis=0, return_inverse=True)
        count = int(weld.max()) + 1
        vector = np.zeros((count, 3))
        np.add.at(vector, weld, part.normal)
        direction = mesh.unit(vector)[weld]
        # Duplicated positions share an offset. At sharp creases their motion is locked.
        weight = np.where((direction * part.normal).sum(1) < .88, 0, weight)
        pinned = np.ones(count)
        np.minimum.at(pinned, weld, weight)
        self.weight = pinned[weld]
        self.limit = limit
        self.original = part.pos
        self.points = mi.Point3f(part.pos.astype(np.float32).T)
        self.normals = mi.Vector3f(part.normal.astype(np.float32).T)
        self.directions = mi.Vector3f((direction * (self.weight * limit)[:, None]).astype(np.float32).T)
        divisions = np.maximum(np.ceil(extent / max(extent.max(), 1e-6) * 10).astype(int), 1)
        divisions = tuple(divisions + 1)
        grid = spatial_pos / np.maximum(extent, 1e-9) * (np.asarray(divisions) - 1)
        cell = np.minimum(grid.astype(int), np.asarray(divisions) - 2)
        fractions = np.clip(grid - cell, 0, 1)
        self.corners = []
        for corner in np.ndindex(2, 2, 2):
            uvw = (cell + corner).T
            index = np.ravel_multi_index(uvw, divisions)
            mix = np.prod(np.where(corner, fractions, 1 - fractions), axis=1)
            self.corners.append((mi.UInt(index), mi.Float(mix)))
        self.control_count = int(np.prod(divisions))
        cells = np.arange(self.control_count).reshape(divisions)
        self.neighbors = [(mi.UInt(np.take(cells, range(n - 1), axis=axis).ravel()),
                           mi.UInt(np.take(cells, range(1, n), axis=axis).ravel()))
                          for axis, n in enumerate(divisions)]
        # Recompute the normal change across smooth edges, retaining the source shading normals.
        groups = np.column_stack((weld, np.rint(part.normal * 1000).astype(np.int32)))
        _, smooth = np.unique(groups, axis=0, return_inverse=True)
        self.smooth = mi.UInt(smooth)
        self.smooth_count = int(smooth.max()) + 1
        self.faces = [mi.UInt(x) for x in part.tris.T]
        self.face_groups = [mi.UInt(smooth[x]) for x in part.tris.T]
        self.start_normals = self.area_normals(self.points)

    def area_normals(self, points):
        a, b, c = [dr.gather(mi.Point3f, points, corners) for corners in self.faces]
        cross = dr.cross(b - a, c - a)
        components = []
        for channel in cross:
            total = dr.zeros(mi.Float, self.smooth_count)
            for groups in self.face_groups:
                dr.scatter_reduce(dr.ReduceOp.Add, total, channel, groups)
            components.append(total)
        totals = mi.Vector3f(*components)
        unit = totals * dr.rsqrt(dr.maximum(dr.squared_norm(totals), 1e-26))
        return dr.gather(mi.Vector3f, unit, self.smooth)

    def apply(self, controls, strength=1.):
        values = dr.tanh(controls)
        offset = sum(dr.gather(mi.Float, values, i) * mix for i, mix in self.corners)
        points = mi.Point3f(self.points + self.directions * (offset * strength))
        normals = dr.normalize(self.normals + self.area_normals(points) - self.start_normals)
        penalty = .0018 * dr.mean(dr.square(values))
        for a, b in self.neighbors:
            left = dr.gather(mi.Float, values, a)
            right = dr.gather(mi.Float, values, b)
            penalty += .012 * dr.mean(dr.square(left - right))
        return points, normals, penalty


class Pattern:
    """Coarse image gradients let registered markings also constrain position."""
    def __init__(self, size):
        side = size // 2
        self.shape = (side, side, 3)
        pixels = np.arange(side * side, dtype=np.uint32).reshape(side, side)
        self.neighbors = [(mi.UInt(pixels[:, :-1].ravel()), mi.UInt(pixels[:, 1:].ravel())),
                          (mi.UInt(pixels[:-1].ravel()), mi.UInt(pixels[1:].ravel()))]

    def response(self, image):
        low = dr.resample(image, self.shape, filter="box", boundary="nearest")
        rgb = dr.unravel(mi.Vector3f, low.array)
        return dr.sqrt(dr.maximum(dr.dot(rgb, mi.Vector3f(.2126, .7152, .0722)), 0) + .003)

    def guides(self, capture):
        side = self.shape[0]
        inside = resize(np.float32(capture.mask), side, cv2.INTER_AREA) > .98
        owner = resize(capture.owner.astype(np.float32), side, cv2.INTER_NEAREST)
        weights = (inside[:, :-1] & inside[:, 1:] & (owner[:, :-1] == owner[:, 1:]),
                   inside[:-1] & inside[1:] & (owner[:-1] == owner[1:]))
        return self.response(mi.TensorXf(capture.rgb)), [mi.Float(a.astype(np.float32).ravel()) for a in weights]

    def loss(self, image, guide, exposure):
        target, weights = guide
        signal = self.response(image * exposure) - target
        total = mi.Float(0)
        for (left, right), weight in zip(self.neighbors, weights):
            gradient = dr.gather(mi.Float, signal, left) - dr.gather(mi.Float, signal, right)
            total += dr.sum((dr.sqrt(dr.square(gradient) + .018**2) - .018) * weight) / (dr.sum(weight) + 1)
        return total * .5


def shape_candidate(model, regions, light, train, whole, args):
    renderer = Renderer(model, regions, light, args.fit_px, args.map_px, projective=True)
    limits = [min(args.shape_mm / 1000, .006 * np.ptp(p.pos, axis=0).max()) for p in model.parts]
    pinned = pin_geometry(model.parts, whole, renderer, limits)
    shapes = {i: Deformation(part, pinned[i], limits[i]) for i, part in enumerate(model.parts)
              if np.count_nonzero(pinned[i]) > 30}
    if not shapes:
        return None, {"status": "no movable surface outside the protected regions"}
    captures, _, _ = training_data(renderer, train, regions, 64)
    pattern = Pattern(renderer.size)
    data = [(c.view, mi.TensorXf(c.rgb), mi.TensorXf(c.mask[..., None].astype(np.float32)), pattern.guides(c))
            for c in captures if c.mask.any()]
    if not data:
        return None, {"status": "no usable training pixels"}
    opt = dr.opt.Adam(lr=.10)
    for i, shape in shapes.items():
        opt[str(i)] = dr.zeros(mi.Float, shape.control_count)

    def propose(strength=1.):
        change, penalty = {}, mi.Float(0)
        for i, shape in shapes.items():
            points, normals, prior = shape.apply(opt[str(i)], strength)
            change[i] = points, normals
            penalty += prior / len(shapes)
        return change, penalty

    rng = np.random.default_rng(SEED)
    shape_epochs = max(4, (args.epochs * 2) // 3)
    for epoch in range(shape_epochs):
        for order, index in enumerate(rng.permutation(len(data))):
            view, rgb, mask, guide = data[index]
            result, prior = propose()
            updates = {}
            for i, (points, normals) in result.items():
                shape = (len(shapes[i].original), 3)
                updates[f"part{i}.positions"] = mi.TensorXf(dr.ravel(points), shape=shape)
                updates[f"part{i}.normals"] = mi.TensorXf(dr.ravel(normals), shape=shape)
            renderer.params.update(updates)
            renderer.pose(view)
            predicted = renderer.render(args.spp, SEED + epoch*len(data) + order, gradient=True)
            photo_loss = robust_loss(predicted, rgb, mask, light.exposure)
            dr.backward(photo_loss.array + .35 * pattern.loss(predicted, guide, light.exposure) + prior)
            opt.step()
        if (epoch + 1) % 4 == 0:
            print(f"Geometry pass {epoch + 1}/{shape_epochs}", file=sys.stderr, flush=True)
    with dr.suspend_grad():
        results = []
        for strength in (1., .5, .25):
            proposal, _ = propose(strength)
            results.append({i: (np.asarray(p).T.copy(), np.asarray(n).T.copy()) for i, (p, n) in proposal.items()})
    protection = [{"part": part.name, "limit_mm": round(lim*1000, 4),
                   "fixed_vertices": len(weight) - int(np.count_nonzero(weight))}
                  for part, lim, weight in zip(model.parts, limits, pinned)]
    return results, {"status": "candidate fitted", "protection": protection}


def save_shape(model, change, output):
    doc = deepcopy(model.doc)
    matrices = world_matrices(doc)
    buf = GLBuffer()
    buf.data = bytearray(model.blob)
    buf.views = doc["bufferViews"]
    steps = {}
    for i, (positions, normals) in change.items():
        p = model.parts[i]
        a, b = p.pos[p.tris], positions[p.tris]
        original, proposal = (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) for q in (a, b))
        area = np.linalg.norm(original, axis=1)
        if np.any((area > 1e-12) & ((proposal * original).sum(1) < .25 * area**2)):
            return None
        m = matrices[p.mesh]
        inverse = np.linalg.inv(m)
        local = (positions @ inverse[:3, :3].T + inverse[:3, 3]).astype("<f4")
        normals = mesh.unit(normals @ m[:3, :3]).astype("<f4")
        attributes = doc["meshes"][p.mesh]["primitives"][p.index]["attributes"]
        for attr, array in (("POSITION", local), ("NORMAL", normals)):
            attributes[attr] = len(doc["accessors"])
            accessor = {"bufferView": buf.append(array.tobytes(), 34962), "componentType": 5126,
                        "count": len(array), "type": "VEC3"}
            if attr == "POSITION":
                accessor.update(min=array.min(0).tolist(), max=array.max(0).tolist())
            doc["accessors"].append(accessor)
        steps[p.name] = max(steps.get(p.name, 0), round(float(np.linalg.norm(positions-p.pos, axis=1).max())*1000, 4))
    buf.write(output, doc)
    return steps


def display(array, light):
    return mesh.to_srgb(np.asarray(array) * light.exposure)


def error_map(reference, render):
    """CIE76 in standard-display colour, matching the workbench finish check's metric."""
    ref_lab = cv2.cvtColor(reference.astype(np.float32), cv2.COLOR_RGB2Lab)
    got_lab = cv2.cvtColor(render.astype(np.float32), cv2.COLOR_RGB2Lab)
    return np.linalg.norm(ref_lab - got_lab, axis=2)


def scores(owner, reference_mask, delta, regions, core, common_owner):
    # A reference has no part IDs. Attribute the overlap using the fitted mesh.
    mask = owner >= 0

    def mean(area):
        return round(float(delta[area].mean()), 4) if area.any() else None

    region_masks = {r.name: core & np.isin(common_owner, r.indices) for r in regions}
    parts = {}
    for region in regions:
        key = region.part_name
        parts[key] = region_masks[region.name] | parts.get(key, False)

    def summarize(masks):
        return {name: {"mean_delta_e76": mean(area), "compared_pixels": int(area.sum())}
                for name, area in masks.items()}

    return {"mean_delta_e76": mean(core), "compared_pixels": int(core.sum()),
            "outline_union_error_pct": outline_error(mask, reference_mask),
            "parts": summarize(parts), "regions": summarize(region_masks)}


def outline_error(model_mask, reference_mask):
    if reference_mask is None:
        return None
    reference_mask = reference_mask > .5
    union = (model_mask | reference_mask).sum()
    return round(float(100 * (model_mask ^ reference_mask).sum() / union), 4) if union else None


def compared_pixels(first, second, alpha):
    common = (first >= 0) & (second >= 0)
    if alpha is not None:
        common &= alpha >= .98
    interior = ndimage.binary_erosion(common, iterations=1)
    return interior if interior.any() else common


def validation_render(renderer, views, spp):
    denoiser = renderer.denoiser()
    rows = []
    for view in views:
        renderer.pose(view)
        owner = renderer.hits()
        rgb = display(renderer.photograph(spp, denoiser), renderer.light)
        rows.append((owner, rgb))
    return rows


def validation_difference(rows, anchor, references):
    errors = []
    for (owner, rgb), (other, _), (reference, alpha) in zip(rows, anchor, references):
        core = compared_pixels(owner, other, alpha)
        if not np.any(core):
            return None
        errors.append(float(error_map(reference, rgb)[core].mean()))
    return float(np.mean(errors))


def select_shape(args, original, fitted, before, after, regions, light, train, validation, whole, trust_light):
    references = [(mesh.to_srgb(rgb), alpha) for rgb, alpha in (picture(v, before.size) for v in validation)]
    base, surface = [validation_render(r, validation, args.eval_spp) for r in (before, after)]
    base_error = validation_difference(base, surface, references)
    surface_error = validation_difference(surface, base, references)
    result = {"validation_delta_e76_before": base_error, "validation_delta_e76_materials": surface_error}
    if args.shape_mm == 0:
        return {**result, "status": "disabled"}
    if not trust_light:
        return {**result, "status": "skipped; light estimate has low confidence"}
    if any(alpha is None for _, alpha in references):
        return {**result, "status": "requires reference silhouettes"}
    if base_error is None or surface_error is None or base_error - surface_error < max(.06, .005*base_error):
        return {**result, "status": "skipped; materials did not improve independent validation"}
    print("Fitting bounded surface offsets", file=sys.stderr, flush=True)
    training_names = {v.name for v in train}
    pin_views = [v for v in whole if v.name in training_names]
    outline_views = {v.name for v in pin_views} | {v.name for v in validation if v.pair is None}
    proposals, note = shape_candidate(fitted, regions, light, train, pin_views, args)
    result.update(note)
    if proposals is None:
        return result
    choices = []
    with tempfile.TemporaryDirectory(prefix=".shape-", dir=args.out) as temp:
        for scale, change in zip((1., .5, .25), proposals):
            path = Path(temp) / f"shape-{scale}.glb"
            displacement = save_shape(fitted, change, path)
            row = {"strength": scale, "maximum_displacement_mm": displacement}
            choices.append(row)
            if displacement is None or max(displacement.values(), default=0) < .01:
                row["reason"] = "triangle orientation guard or negligible motion"
                continue
            candidate_model = mesh.load(path)
            candidate = Renderer(candidate_model, regions, light, after.size, max(768, args.map_px))
            renders = validation_render(candidate, validation, args.eval_spp)
            del candidate
            anchor = validation_difference(surface, renders, references)
            moved = validation_difference(renders, surface, references)
            row.update(validation_delta_e76=moved, materials_on_same_pixels_delta_e76=anchor)
            if moved is None or anchor - moved < .025:
                row["reason"] = "no independent validation improvement"
                continue
            check = outline_check.check(path, args.sheet / "sheet_views.json", limit=OUTLINE_LIMIT, view_names=outline_views)
            row.update(outline_status=check["status"],
                       worst_outline_union_error_pct=check["worst"]["error_pct"] if check["worst"] else None)
            if check["status"] != "pass":
                row["reason"] = "registered outline or section check did not pass"
                continue
            _, errors, _ = glbcheck.inspect_kept(path, [original.path], allow_open=True)
            if errors:
                row["reason"] = "GLB validation failed: " + "; ".join(errors)
                continue
            os.link(fitted.path, args.out / "material-only.glb")
            os.replace(path, fitted.path)
            result.update(status="accepted", selected=row, candidates=choices)
            return result
    return {**result, "status": "kept material-only fit", "candidates": choices}


def evaluation(before, after, grey, test, regions, spp, output):
    size = before.size
    margin, title = 8, 36
    tile = min(1024, size)
    sheet = Image.new("RGB", (4*tile + 5*margin, (tile+title)*len(test)+title), "#22262a")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    denoiser = before.denoiser()
    for col, label in enumerate(("Reference", "Before", "Proposed fit", "Plain grey")):
        pen.text((margin + col*(tile+margin), 8), label, fill="white", font=font)
    rows = {}
    for i, v in enumerate(test):
        ref, alpha = picture(v, size)
        reference = mesh.to_srgb(ref)
        images, masks, owners, row = [reference], [alpha], [], {}
        for renderer in (before, after, grey):
            renderer.pose(v)
            ids = renderer.hits()
            img = display(renderer.photograph(spp, denoiser), renderer.light)
            images.append(img)
            masks.append(ids >= 0)
            owners.append(ids)
        first, second = owners[:2]
        core = compared_pixels(first, second, alpha)
        common_owner = np.where(first == second, first, -1)
        for name, image, ids in zip(("before", "after"), images[1:3], owners):
            row[name] = scores(ids, alpha, error_map(reference, image), regions, core, common_owner)
            safe = core & (first == second) & one_part(first)
            row[name]["fine_structure"] = fitviews_detail.fine_score(reference, image, safe)
            row[name]["colour_pattern"] = fitviews_detail.pattern_score(reference, image, safe)
        rows[v.name] = row
        y = title + i*(tile+title)
        pen.text((margin, y), v.name, fill="white", font=font)
        # The comparison uses the full image. Magnify sparse top/bottom views on the sheet.
        yy, xx = np.nonzero(np.logical_or.reduce([m > .5 for m in masks if m is not None]))
        crop = (0, 0, size, size)
        if len(xx):
            span = min(size, max(int(.55 * size), int(1.12 * max(np.ptp(xx), np.ptp(yy)))))
            left = int(np.clip((xx.min() + xx.max() - span) // 2, 0, size-span))
            top = int(np.clip((yy.min() + yy.max() - span) // 2, 0, size-span))
            crop = (left, top, left + span, top + span)
        for col, (image, mask) in enumerate(zip(images, masks)):
            thumb = rgb_image(image).crop(crop).resize((tile, tile), Image.Resampling.LANCZOS)
            matte = rgb_image(mask).crop(crop).resize((tile, tile), Image.Resampling.LANCZOS) if mask is not None else None
            sheet.paste(thumb, (margin + col*(tile+margin), y+24), matte.convert("L") if matte is not None else None)
    sheet.save(output / "held-out.png")
    return rows


def one_part(owner):
    """Pixels whose neighbours show the same part."""
    same = np.ones(owner.shape, bool)
    for axis in (0, 1):
        same &= ndimage.minimum_filter(owner, size=3, axes=(axis,)) == ndimage.maximum_filter(owner, size=3, axes=(axis,))
    return same


def compare_earlier(earlier, fitted, test, light, args):
    """Score an earlier model and the new fit on the same pixels of the pictures kept out of the fit."""
    looks = []
    for path in (earlier, fitted):
        model = mesh.load(path)
        regions = get_regions(model)
        renderer = Renderer(model, regions, light, args.eval_px, 512,
                            base_size=map_sides(model, regions, test, args.detail_px, args.eval_px))
        looks.append(validation_render(renderer, test, args.eval_spp))
        del renderer
    rows = {}
    for view, old, new in zip(test, *looks):
        reference, alpha = picture(view, args.eval_px)
        reference = mesh.to_srgb(reference)
        core = compared_pixels(old[0], new[0], alpha)
        safe = core & one_part(old[0]) & one_part(new[0])
        rows[view.name] = {name: {
            "mean_delta_e76": round(float(error_map(reference, image)[core].mean()), 4) if core.any() else None,
            "fine_structure": fitviews_detail.fine_score(reference, image, safe),
            "colour_pattern": fitviews_detail.pattern_score(reference, image, safe)}
            for name, (_, image) in (("earlier", old), ("fit", new))}
    seen = None
    report = earlier.with_name("report.json")
    if report.is_file():
        told = json.loads(report.read_text())
        if told.get("output_glb_sha256") == file_digest(earlier) and "training" in told:
            used = set(told["training"]) | set(told.get("validation", ()))
            seen = [v.name for v in test if v.name in used]
    return {"model": str(earlier), "glb_sha256": file_digest(earlier), "fitted_to_these_pictures": seen,
            "pictures": rows, **{name: {"mean_delta_e76": average(rows, name), "fine_structure": average_detail(rows, name),
                                        "colour_pattern": average_pattern(rows, name)} for name in ("earlier", "fit")},
            "fit_is_worse_in": worse(rows)}


def worse(rows):
    """Measures in which the fit falls behind the earlier model, per picture and in words."""
    found = []
    for picture_name, row in rows.items():
        old, new = row["earlier"], row["fit"]
        if None not in (old["mean_delta_e76"], new["mean_delta_e76"]) and new["mean_delta_e76"] > old["mean_delta_e76"]+.1:
            found.append(f"{picture_name}: colour error {old['mean_delta_e76']:.1f} to {new['mean_delta_e76']:.1f}")
        for kind, key, words in (("fine_structure", "registered_contrast", "fine contrast"),
                                 ("colour_pattern", "placed_colour", "colour marks in place")):
            if old[kind] and new[kind] and min(new[kind][key], 100) < min(old[kind][key], 100)-2:
                found.append(f"{picture_name}: {words} {old[kind][key]:.0f} to {new[kind][key]:.0f} %")
    return found


def average(rows, key):
    selected = [row[key]["mean_delta_e76"] for row in rows.values() if row[key]["mean_delta_e76"] is not None]
    return round(float(np.mean(selected)), 4) if selected else None


def average_detail(rows, key, kind="fine_structure", names=("band_error", "relative_energy", "registered_contrast")):
    values = [row[key][kind] for row in rows.values() if row[key].get(kind)]
    return {name: round(float(np.mean([v[name] for v in values])), 3) for name in names} if values else None


def average_pattern(rows, key):
    return average_detail(rows, key, "colour_pattern", ("placed_colour", "colour_spread"))


def finish_gate(scores, *, rows=None, recorded_light=True):
    if rows is not None:
        unchecked = [name for name, row in rows.items()
                     if any(row[key]["mean_delta_e76"] is None for key in ("before", "after"))]
        if unchecked:
            return {"accepted": False, "reason": ("no usable appearance comparison in " + ", ".join(unchecked)
                    + "; check foreground masks and camera registration before refitting")}
    source, fit = (scores or {}).get("before"), (scores or {}).get("after")
    if source is None or fit is None or not np.isfinite([source, fit]).all():
        return {"accepted": False, "reason": "held-out views supplied no usable appearance score"}
    if fit > source:
        return {"accepted": False, "reason": "candidate raised mean held-out CIE76; original GLB retained"}
    kept = {"accepted": True, "reason": "candidate did not raise mean held-out CIE76"}
    if not recorded_light:
        return kept     # an estimated light is too uncertain to refuse a fit over single marks
    for name, row in (rows or {}).items():
        old, new = row["before"], row["after"]
        if new["mean_delta_e76"] > old["mean_delta_e76"] + .1:
            return {"accepted": False, "reason": f"candidate raised colour error in {name}; original GLB retained"}
        for measure in ("colour_pattern", "fine_structure"):
            if lost(old.get(measure), new.get(measure)) > 5:
                return {"accepted": False, "reason": f"candidate lost {measure.replace('_', ' ')} in {name}; original GLB retained"}
    # A lower mean error can still come from one flat colour. Marks must stay in their place.
    for measure, words in (("colour_pattern", "colour marks"), ("fine_structure", "fine contrast")):
        losses = [lost(row["before"].get(measure), row["after"].get(measure)) for row in (rows or {}).values()
                  if row["before"].get(measure) and row["after"].get(measure)]
        if losses and np.mean(losses) > 5:
            return {"accepted": False, "reason": f"candidate lost {words} in the reserved pictures; original GLB retained"}
    return kept


def lost(old, new):
    """Points of contrast in the right place that the fit lacks beside the earlier finish.

    Contrast above the reference is no gain, so both stop at 100. Where the fine bands come closer to the picture by more
    points than their contrast sinks, the earlier contrast was mostly wrong and nothing is lost."""
    if not old or not new:
        return 0.
    field = "placed_colour" if "placed_colour" in old else "registered_contrast"
    loss = min(old[field], 100)-min(new[field], 100)
    return 0. if old.get("band_error", 0.)-new.get("band_error", 0.) > loss else loss


def choose_finish(proposals):
    """The finish to deliver: the surface fit, else the better of it and the plain fit per material, else the input.

    `proposals` holds the held-out rows per finish. A surface fit that the input beats in some measure can still be better
    than the plain fit, which only has to lower the mean error. So a refused fit never costs more than its own gain."""
    def means(rows):
        return {key: average(rows, key) for key in ("before", "after")}

    surface, materials = (proposals.get(name) for name in ("surface", "materials"))
    if surface is None:
        gate = finish_gate(means(materials or {}), rows=materials, recorded_light=False)
        return {**gate, "finish": "materials" if gate["accepted"] else "input"}
    first = finish_gate(means(surface), rows=surface)
    if first["accepted"]:
        return {**first, "finish": "surface"}
    if materials is None or not finish_gate(means(materials), rows=materials, recorded_light=False)["accepted"]:
        return {**first, "finish": "input"}
    both = {name: {"before": materials[name]["after"], "after": row["after"]} for name, row in surface.items()}
    second = finish_gate(means(both), rows=both)
    refused = first["reason"].removesuffix("; original GLB retained")
    if second["accepted"]:
        return {"accepted": True, "finish": "surface", "reason": f"{refused}, but it beats the plain fit per material"}
    return {"accepted": True, "finish": "materials", "reason": f"surface fit refused: {refused}; the plain fit per material did "
            "not raise mean held-out CIE76"}


def fitting_settings(args):
    return {key:getattr(args,key) for key in ("fit_px","eval_px","map_px","detail_px","epochs","spp","eval_spp","threads","shape_mm")} | {
        "backend":getattr(args,"backend","cuda")}


def load_qualification(path, settings, implementation, source_hash, sheet_hash, images_hash):
    report = json.loads(path.read_text())
    checks = {
        "fitting_settings":settings,
        "implementation_sha256":implementation,
        "input_glb_sha256":source_hash,
        "sheet_calibration_sha256":sheet_hash,
        "sheet_reference_images_sha256":images_hash,
    }
    rows = report.get("held_out",{})
    overlap = set(rows) & (set(report.get("training",())) | set(report.get("validation",())))
    reserved = report.get("fit_scope") in ("reserved cameras", "named pictures reserved")
    if not rows or not reserved or overlap or any(report.get(key) != value for key,value in checks.items()):
        raise ValueError("qualification must come from the same input, sheet and frozen settings with reserved cameras")
    judged = report.get("judged_finish") or (
        "surface" if report.get("lighting",{}).get("source") == "sheet_views.json" else "materials")
    gate = choose_finish({**{name:other["held_out"] for name,other in report.get("other_proposals",{}).items()}, judged:rows})
    return {**gate, "qualification_report_sha256":file_digest(path),
            "qualification_output_glb_sha256":report["output_glb_sha256"],
            "qualification_mean_delta_e76":report["mean_delta_e76"]}


class NativePhotos:
    """Matched native-resolution training captures and a bounded paired-light derivative."""
    def __init__(self, model, regions, light, base_size):
        self.model, self.regions, self.light, self.base_size = model, regions, light, base_size
        self.renderers, self.denoisers, self.pigments = {}, {}, {}
        self.metallic = [original_map(region,"orm",256)[...,2].astype(np.float32) for region in regions]

    def __call__(self, size):
        if size not in self.renderers:
            self.renderers[size] = Renderer(self.model, self.regions, self.light, size, 128,
                                            base_size=self.base_size, neutral_normals=True,
                                            pigments=self.pigments)     # one copy for all sizes
            self.denoisers[size] = self.renderers[size].denoiser()
        return self.renderers[size]

    def slope(self, first, second, delta, evidence):
        renderer = self(512)
        maps = [keys["normalmap"] for keys in renderer.material_keys]
        derivative = []
        for normal in ([0.,0.,1.], [fitviews_detail.TILT,0.,1.], [0.,fitviews_detail.TILT,1.]):
            data = mi.TensorXf(np.broadcast_to(np.asarray(normal,np.float32)*.5+.5,(2,2,3)).copy())
            renderer.params.update(dict.fromkeys(maps,data))
            frames = []
            for v in (first,second):
                renderer.pose(v)
                frames.append(fitviews_detail.log_luma(np.asarray(renderer.render(10)) * self.light.exposure))
            derivative.append(fitviews_detail.blur(frames[0]-frames[1],1.6))
        dx,dy = ((resize(a-derivative[0],delta.shape[0])/fitviews_detail.TILT).astype(np.float32)
                 for a in derivative[1:])
        norm = dx*dx + dy*dy
        slope = np.stack((dx,dy),-1) * (delta/(norm+.18))[...,None]
        limit = fitviews_detail.RELIEF_LIMIT
        slope = np.clip(slope,-limit,limit) * evidence[...,None]
        return slope.astype(np.float32)

    def glints(self, first, second, masks, gains):
        n = masks[0].shape[0]
        renderer = self(n)
        result = np.zeros((n,n,2),np.float32)
        supported = np.zeros((n,n),bool)
        for view,mask,gain in zip((first,second),masks,gains):
            if not mask.any():
                continue
            renderer.pose(view)
            owner,uv,_,_ = renderer.hits(sample_uv=True)
            coat = np.zeros(mask.shape,bool)
            for region,metal in zip(self.regions,self.metallic):
                if np.min(metal) > .20:
                    continue
                covered = mask & np.isin(owner,region.indices)
                u,v = fitviews_paint.texel_ids(uv[covered],metal.shape[0],region.wrap)
                coat[covered] = metal[v,u] <= .20
            slopes = renderer.reflection_slopes()
            magnitude = np.linalg.norm(slopes,axis=2)
            eligible = coat & (magnitude > .016) & (magnitude < fitviews_detail.GLINT_LIMIT)
            result[eligible] = slopes[eligible]*gain[eligible,None]
            supported |= eligible
        return result,supported


def diagnosis(model, before, regions, light, test, args, output, variants, classifications):
    """Run held-out leave-one-stage-out comparisons on development objects."""
    differences = {}
    denoiser = before.denoiser()
    refs = []
    for v in test:
        before.pose(v)
        ids = before.hits()
        rgb, alpha = picture(v,args.eval_px)
        refs.append((mesh.to_srgb(rgb),alpha,ids))
    for name,textures in variants.items():
        path = output / "variant.glb"
        save_model(model,regions,textures,classifications,path)
        variant = mesh.load(path)
        rr = Renderer(variant,get_regions(variant),light,args.eval_px,512,base_size=args.detail_px)
        rows = {}
        for view,(ref,alpha,source_ids) in zip(test,refs):
            rr.pose(view)
            ids = rr.hits()
            rendered = display(rr.photograph(args.eval_spp,denoiser),light)
            core = compared_pixels(source_ids,ids,alpha) & (source_ids==ids)
            for axis in (0,1):
                core &= ndimage.minimum_filter(source_ids,size=3,axes=(axis,)) == ndimage.maximum_filter(source_ids,size=3,axes=(axis,))
            rows[view.name] = {"model":{"fine_structure":fitviews_detail.fine_score(ref,rendered,core)}}
        differences[name] = average_detail(rows,"model")
        del rr
        dr.flush_malloc_cache()
    return differences


def fit_materials(args, model, regions, light, train, trust_light, output_model, ablations):
    """One finish per material with fine marks on top, for photographs without a recorded light."""
    detail_px = args.detail_px
    renderer = Renderer(model, regions, light, args.fit_px, args.map_px, neutral_normals=True)
    data, support, twins = training_data(renderer, train, regions, args.map_px)
    charts = [chart_mask(model,r,args.map_px) for r in regions]
    fit = Finish(renderer, regions, support, trust_light=trust_light,charts=charts)
    fit.fit(data, args.epochs, args.spp)
    fit.refine_paint(model,data,args.spp)
    textures = fit.textures(args.map_px)
    paint_parts = set(fit.paint_tints)
    classifications = fit.classifications
    materials = {}
    for j, region in enumerate(regions):
        covered = support[j] > 0
        repeated = (support[j] >= 2) | (covered & twins[j].astype(bool))
        count = max(1, np.count_nonzero(covered))
        roughness = np.asarray(fit.renderer.params[fit.renderer.material_keys[j]["roughness"]])[..., 0]
        chart = charts[j]
        chart_pixels = int(np.count_nonzero(chart))
        materials[region.name] = {**fit.classifications[j],
                                  "approx_uv_chart_pixels": chart_pixels,
                                  "approx_uv_coverage_percent": round(100 * int((covered & chart).sum()) / chart_pixels, 2)
                                  if chart_pixels else None,
                                  "observed_texels_including_padding": int(covered.sum()),
                                  "multi_condition_percent_of_observed": round(100 * int(repeated.sum())/count, 2),
                                  "roughness_p10_p50_p90_observed": np.percentile(roughness[covered], [10, 50, 90]).tolist() if covered.any() else None,
                                  "roughness_status": "fitted material baseline with bounded authored variation" if fit.trust_light
                                  else "input material prior retained under uncertain lighting"}
        if region.tangents:
            materials[region.name]["normal_frame"] = "source tangents retained and converted at atlas samples"
        if j in fit.paint_report:
            materials[region.name]["pigment_regions"] = fit.paint_report[j]
        if CLEARCOAT in region.material.get("extensions", {}):
            materials[region.name]["clearcoat"] = {
                "source": region.material["extensions"][CLEARCOAT],
                "status": "source factors retained; rendered using the Mitsuba secondary specular lobe",
            }
    del fit, renderer, data
    dr.flush_malloc_cache()
    with tempfile.TemporaryDirectory(prefix=".detail-",dir=args.out) as directory:
        temp = Path(directory)
        coarse = temp / "material.glb"
        save_model(model, regions, textures, classifications, coarse)
        materials_only = mesh.load(coarse)
        paired_gloss = {}
        if trust_light and any(v.low_side for v in train):
            regions_coarse = get_regions(materials_only)
            gloss_renderer = Renderer(materials_only,regions_coarse,light,fitviews_gloss.SIZE,128,
                                      base_size=detail_px,neutral_normals=True,probe_coat=True)
            paired_gloss = fitviews_gloss.fit(gloss_renderer,regions_coarse,train,textures,
                                              classifications,picture,clearcoat,mi)
            del gloss_renderer
            dr.flush_malloc_cache()
            if any(v["status"]=="paired response selected" for v in paired_gloss.values()):
                save_model(model,regions,textures,classifications,coarse)
                materials_only = mesh.load(coarse)
                print("Matched paired-light gloss",file=sys.stderr,flush=True)
        cameras = NativePhotos(materials_only,get_regions(materials_only),light,detail_px)
        observations = fitviews_detail.capture(train,cameras,picture,
                                               pair_relief=cameras.slope if trust_light else None,
                                               pair_glints=cameras.glints if trust_light else None,
                                               light=light,spp=10)
        del cameras
        dr.flush_malloc_cache()
        print("Joining aligned native detail",file=sys.stderr,flush=True)
        variants, transfer = fitviews_detail.transfer(model,regions,textures,observations,detail_px,uv_copies,
                                                        ablations=ablations,paint_parts=paint_parts)
        del observations
        save_model(model,regions,variants["full"],classifications,output_model)
    return {"variants": variants, "textures": textures, "classifications": classifications,
            "report": {"materials": materials, "paired_gloss": paired_gloss, "detail_transfer": transfer}}


def require_surface(backend, *, preflight=False):
    try:
        # Inspect the package before card binding. Import it only in the actual fit.
        available = find_spec("torch") if preflight else fitviews_surface.load_torch()
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        missing = error
    else:
        if available is not None:
            return
        missing = None
    command = fit_install_command(torch_backend=backend)
    raise ValueError(f"Surface fitting requires torch. Run {command}") from missing


def fit_surface(args, model, regions, light, train, output_model):
    """Pigment, roughness and metalness per surface point, for pictures with a recorded light."""
    require_surface(getattr(args, "backend", "cuda"))

    def say(text):
        print(text, file=sys.stderr, flush=True)

    device = "cuda" if mi.variant().startswith("cuda_") else "cpu"
    shots, scale = fitviews_surface.observe(model, regions, light, train, picture, Renderer, mi, device)
    say("Measured the light in every camera")
    found, surface = fitviews_surface.recover(model, regions, shots, scale, uv_copies, largest=args.detail_px, say=say)
    del shots
    fitviews_surface.release()
    dr.flush_malloc_cache()
    textures, classifications = [], []
    for j, region in enumerate(regions):
        maps = found.get(j, {})
        textures.append(maps)
        classifications.append({"metallic": 1., "metallic_map": True} if maps else {})
    save_model(model, regions, textures, classifications, output_model)
    surface["directions"] = "no light pair in the fit"
    pairs = [v for v in train if v.pair is not None]
    if pairs:
        plain = mesh.load(output_model)
        own = get_regions(plain)
        cameras = NativePhotos(plain, own, light, map_sides(plain, own, pairs, args.detail_px))
        photos = fitviews_detail.capture(pairs, cameras, picture, pair_relief=cameras.slope,
                                         pair_glints=cameras.glints, light=light, spp=10)
        del cameras
        normals = fitviews_detail.directions(model, regions, photos, min(args.detail_px, 2048), uv_copies)
        surface["directions"] = "no relief or moving glint found"
        if normals:
            tried = output_model.with_name("directions.glb")
            save_model(model, regions, [dict(maps, **({"normal": normals[j]} if j in normals else {}))
                                        for j, maps in enumerate(textures)], classifications, tried)
            errors = [pair_error(path, pairs, light, args) for path in (output_model, tried)]
            better = errors[1] < errors[0]
            surface["directions"] = {"parts": [regions[j].name for j in normals], "kept": better,
                                     "close_up_error_before_after": [round(e, 4) for e in errors]}
            if better:
                os.replace(tried, output_model)
                for j, normal in normals.items():
                    textures[j]["normal"] = normal
            else:
                tried.unlink()
        say("Compared surface directions under both lights")
    return {"variants": {"full": textures}, "textures": textures, "classifications": classifications,
            "report": {"materials": surface["parts"], "surface": surface}}


def pair_error(path, pairs, light, args):
    """Mean colour error of the close-ups in both lights."""
    model = mesh.load(path)
    regions = get_regions(model)
    renderer = Renderer(model, regions, light, 512, 1024, base_size=map_sides(model, regions, pairs, 2048, 512))
    references = [(mesh.to_srgb(rgb), alpha) for rgb, alpha in (picture(v, 512) for v in pairs)]
    rows = validation_render(renderer, pairs, args.eval_spp)
    return validation_difference(rows, rows, references)


def measures(rows):
    """Means over the reserved pictures, before and after the fit."""
    means = {"mean_delta_e76": average, "fine_structure": average_detail, "colour_pattern": average_pattern}
    return {name: {key: mean(rows, key) for key in ("before", "after")} if rows else None for name, mean in means.items()}


def propose(kind, args, source, source_regions, light, trust_light, views):
    """Fit one finish into its own folder and measure it in the pictures kept out."""
    train, validation, test, whole = views
    folder = args.out / "proposals" / kind
    folder.mkdir(parents=True)
    args = argparse.Namespace(**{**vars(args), "out": folder})
    output_model = folder / "model.glb"
    model, regions, layouts = source, source_regions, None
    if kind == "surface":
        if not args.shape_mm:
            # Without a shape fit nothing is chosen on the validation pictures, so they join the finish.
            train, validation = train+validation, []
        with_layout, layouts = fitviews_unwrap.improve(model, regions, folder / "layout.glb", threads=args.threads)
        if with_layout:
            model = mesh.load(with_layout)
            regions = get_regions(model)
            print("Improved the texture layout of some parts", file=sys.stderr, flush=True)
        made = fit_surface(args, model, regions, light, train, output_model)
    else:
        made = fit_materials(args, model, regions, light, train, trust_light, output_model, getattr(args,"diagnostics",False))
    geometry, rows, diagnosis_results = {"status":"input geometry retained"}, {}, None
    if test:
        # A shape fit also looks through the validation cameras.
        judged = test+(validation if args.shape_mm else [])
        original = Renderer(source, source_regions, light, args.eval_px, 512,
                            base_size=map_sides(source, source_regions, judged, args.detail_px, args.eval_px))
        fitted_model = mesh.load(output_model)
        fitted_regions = get_regions(fitted_model)
        sides = map_sides(fitted_model, fitted_regions, judged, args.detail_px, args.eval_px)
        fitted = Renderer(fitted_model,fitted_regions,light,args.eval_px,512,base_size=sides)
        if args.shape_mm:
            geometry = select_shape(args,source,fitted_model,original,fitted,fitted_regions,light,train,validation,
                                    whole,trust_light)
            if geometry["status"]=="accepted":
                del fitted
                fitted_model = mesh.load(output_model)
                fitted = Renderer(fitted_model,fitted_regions,light,args.eval_px,512,base_size=sides)
        grey = Renderer(fitted_model,fitted_regions,light,args.eval_px,0,grey=True)
        rows = evaluation(original,fitted,grey,test,regions,args.eval_spp,folder)
        del fitted, grey
        if getattr(args,"diagnostics",False):
            variants = made["variants"]
            variants.pop("full")
            variants["global_fit"] = made["textures"]
            with tempfile.TemporaryDirectory(prefix=".detail-",dir=folder) as temp:
                diagnosis_results = diagnosis(model,original,regions,light,test,args,Path(temp),variants,made["classifications"])
    (folder / "layout.glb").unlink(missing_ok=True)
    return {"folder": folder, "glb_sha256": file_digest(output_model), "held_out": rows,
            "report": {**made["report"], "geometry": geometry, "texture_layout": layouts,
                       "diagnostic_fine_structure": diagnosis_results,
                       "training": [v.name for v in train], "validation": [v.name for v in validation],
                       "native_capture_px": {v.name:int(v.camera.size[0]) for v in train}}}


@dataclass
class FitInputs:
    settings: dict
    implementation: dict
    source_hash: str
    sheet_hash: str
    images_hash: str
    all_views: list[View]
    views: tuple[list[View], list[View], list[View], list[View]]
    recipe: dict | None
    light: Light | None
    first: str
    decision: dict | None
    earlier: Path | None


def prepare_fit(args):
    delivery = getattr(args,"all_views",False)
    args.detail_px = getattr(args,"detail_px",3072)
    source_hash = file_digest(args.model)
    whole, details, recipe, digests, sheet_hash = read_sheet_inputs(args.sheet)
    all_views = whole + [view for pair in details for view in pair]
    images_hash = reference_digest(all_views, digests)
    settings = fitting_settings(args)
    implementation = {Path(p).name:file_digest(Path(p))
                      for p in (__file__,fitviews_detail.__file__,fitviews_gloss.__file__,fitviews_paint.__file__,
                                fitviews_surface.__file__,fitviews_unwrap.__file__)}
    decision = None
    if delivery:
        proof = getattr(args,"qualification",None)
        if proof is None or getattr(args,"diagnostics",False) or args.shape_mm:
            raise ValueError("all-view finish requires --qualification and fixed geometry, without diagnostics")
        decision = load_qualification(proof,settings,implementation,source_hash,sheet_hash,images_hash)
    earlier = getattr(args,"earlier",None)
    if earlier and (delivery or not earlier.is_file()):
        raise ValueError("--earlier needs an existing GLB and pictures kept out of the fit")
    train, validation, test = ((all_views, [], []) if delivery else
                               partition_views(whole, details, hold_out=getattr(args,"hold_out",None) or ()))
    light = read_light(recipe, train + validation + test)
    if light is None and delivery and any(v.low_side for v in train):
        raise ValueError("all-view finish with paired close-ups requires their calibrated lighting recipe")
    first = "surface" if recipe is not None else "materials"
    if delivery and decision["accepted"]:
        first = decision["finish"]
    if first == "surface":
        require_surface(settings["backend"], preflight=True)
    return FitInputs(settings, implementation, source_hash, sheet_hash, images_hash, all_views,
                     (train, validation, test, whole), recipe, light, first, decision, earlier)


def run(args, *, prepared=None):
    start = time.monotonic()
    fit = prepare_fit(args) if prepared is None else prepared
    delivery = getattr(args,"all_views",False)
    settings, decision, first, light, earlier = fit.settings, fit.decision, fit.first, fit.light, fit.earlier
    train, validation, test, whole = fit.views
    if first == "surface":
        require_surface(settings["backend"])
    model = mesh.load(args.model)
    regions = get_regions(model)
    load_renderer(args.threads, settings["backend"])
    if light is None:
        train = [v for v in train if not v.low_side]
        light, light_report = estimate_light(model, regions, train)
    else:
        light_report = {"source": "sheet_views.json", "confidence": "specified", "recipe": fit.recipe,
                        "renderer": "Mitsuba principled and PRB; Cycles shading, denoising and per-lobe bounce limits may differ"}
    args.out.mkdir(parents=True, exist_ok=False)
    views = train, validation, test, whole
    trust_light = light_report["confidence"] != "low"
    proposals = {first: propose(first, args, model, regions, light, trust_light, views)}
    if decision is None:
        decision = choose_finish({first: proposals[first]["held_out"]})
        if first == "surface" and not decision["accepted"]:
            print(decision["reason"]+". Trying one finish per material", file=sys.stderr, flush=True)
            proposals["materials"] = propose("materials", args, model, regions, light, trust_light, views)
            decision = choose_finish({name: made["held_out"] for name, made in proposals.items()})
    judged = decision["finish"] if decision["accepted"] else first
    fitted = proposals.pop(judged)
    output_model = args.out / "model.glb"
    if decision["accepted"]:
        for path in fitted["folder"].iterdir():
            os.replace(path, args.out / path.name)
        fitted["folder"].rmdir()
    else:
        shutil.copyfile(args.model, output_model)
        fitted["report"]["geometry"] = {"status": "input geometry and finish retained"}
    if not any((args.out / "proposals").iterdir()):
        (args.out / "proposals").rmdir()
    rows = fitted["held_out"]
    comparison = None
    if earlier:
        comparison = compare_earlier(earlier, output_model, test, light, args)
        for line in comparison["fit_is_worse_in"]:
            print("Worse than the earlier model in "+line, file=sys.stderr, flush=True)
    key = "after" if decision["accepted"] else "before"
    delivered = {"finish": decision["finish"], **({name: values[key] for name, values in measures(rows).items()} if rows else {})}
    if file_digest(args.sheet / "sheet_views.json") != fit.sheet_hash or reference_digest(fit.all_views) != fit.images_hash:
        raise ValueError("the sheet calibration or reference images changed during fitting")
    notes = args.sheet / "reference.txt"
    report = {"metric": "CIE76 Lab on common interior foreground, equal weight per held-out image" if rows else None,
              "fit_scope": "all reference views" if delivery else "named pictures reserved" if getattr(args,"hold_out",None) else "reserved cameras",
              "proof": ("No held-out proof for this export. All reference cameras and calibrated lights participated "
                        "in fitting its proposal; independent cameras are required to measure the delivery."
                        if delivery else "Held-out scores compare the source with the proposed fit before the retention gate."),
              "fitting_settings":settings, "implementation_sha256":fit.implementation, "finish_gate":decision,
              "model": str(args.model), "sheet": str(args.sheet), "lighting": light_report,
              "input_glb_sha256":fit.source_hash, "output_glb_sha256":file_digest(output_model),
              "candidate_glb_sha256":fitted["glb_sha256"], "delivered": delivered, "judged_finish": judged,
              "other_proposals": {name: {"glb_sha256": made["glb_sha256"], "held_out": made["held_out"], **measures(made["held_out"])}
                                  for name, made in proposals.items()},
              "sheet_calibration_sha256":fit.sheet_hash,
              "sheet_reference_images_sha256":fit.images_hash,
              "reference_notes": notes.read_text().strip() if notes.is_file() else None,
              "renderer_versions": {"mitsuba": mi.__version__, "drjit": dr.__version__, "variant": mi.variant(),
                                    "denoising": "OptiX" if settings["backend"] == "cuda" else "none"},
              "seed": SEED, "fit_px": args.fit_px, "map_px": args.map_px, "eval_px": args.eval_px,
              "fit_spp": args.spp, "evaluation_spp": args.eval_spp, "epochs": args.epochs,
              "held_out": rows, **measures(rows),
              "fine_structure_metric": ("Two registered Lab detail bands. Band error is RMS error normalized by reference RMS. "
                                        "Relative energy is the RMS contrast ratio. Registered contrast is the projection "
                                        "onto reference detail. Values are percentages; 0 error and 100 matched contrast are ideal."),
              "colour_pattern_metric": ("Lab chroma around its mean, blurred by two pixels. Placed colour is the share of the "
                                        "reference variation found at the same place, colour spread the ratio of variation."),
              "detail_px": args.detail_px, "earlier_model": comparison, **fitted["report"],
              "elapsed_seconds": round(time.monotonic() - start, 2)}
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"mean_delta_e76":report["mean_delta_e76"],"fine_structure":report["fine_structure"],
                      "colour_pattern":report["colour_pattern"],
                      "finish_gate":decision, "delivered":delivered, **({"worse_than_earlier":comparison["fit_is_worse_in"]} if comparison else {})}),
          flush=True)


def chart_mask(model, region, size):
    chart = np.zeros((size, size), bool)
    for i in region.indices:
        p = model.parts[i]
        for tiles, _ in uv_copies(p.uv[p.tris], region.wrap):
            chart |= raster.silhouette(tiles * size, (size, size))
    return chart


def run_on_card(args, *, reserve=False):
    if getattr(args, "backend", "cuda") == "llvm":
        if reserve:
            raise ValueError("--broker requires the CUDA backend")
        return run(args)

    prepared = prepare_fit(args)
    from gpu_cards import bind

    bind(launching=True)
    if not reserve:
        return run(args, prepared=prepared)

    from broker import CALLER_PRIORITY
    from broker_runner import gpu
    from gpu_admission import physical_sample

    with gpu({"kind": "direct", "step": "fitviews"}, CALLER_PRIORITY, physical_sample):
        return run(args, prepared=prepared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fit-px", type=int, default=320)
    parser.add_argument("--eval-px", type=int, default=1024)
    parser.add_argument("--map-px", type=int, default=256, help="working texture size for the global finish fit")
    parser.add_argument("--detail-px", type=int, default=4096, help="largest baked texture side")
    parser.add_argument("--hold-out", action="append", metavar="PICTURE",
                        help="keep this view or close-up out of the fit and measure there; repeat for more")
    parser.add_argument("--earlier", type=Path, metavar="GLB",
                        help="compare the fit with this earlier model in the pictures kept out and report where it is worse")
    parser.add_argument("--diagnostics", action="store_true", help="compare size, alignment, averaging and fit-only controls")
    parser.add_argument("--all-views", action="store_true", help="fit delivery using every calibrated reference view")
    parser.add_argument("--qualification", type=Path, help="reserved-camera report from the same source and settings")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--spp", type=int, default=16)
    parser.add_argument("--eval-spp", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--broker", action="store_true", help="take an exclusive GPU broker lease for the fit")
    parser.add_argument("--backend", choices=("cuda", "llvm"), default="cuda",
                        help="Mitsuba renderer backend, CUDA GPU or LLVM CPU")
    parser.add_argument("--shape-mm", type=float, default=0.,
                        help="maximum geometry displacement in mm, further limited per part (0 disables)")
    args = parser.parse_args()
    if (not 64 <= args.fit_px <= 512 or not 64 <= args.eval_px <= 1024
            or not 64 <= args.map_px <= 1024 or args.map_px % 4 or not 512 <= args.detail_px <= 4096
            or not 3 <= args.epochs or not 1 <= args.spp <= 32
            or not 1 <= args.eval_spp <= 64 or not 1 <= args.threads <= 8 or not 0 <= args.shape_mm <= 3):
        parser.error("fit/evaluation/map size or sample, epoch and thread count outside supported bounds")
    try:
        run_on_card(args, reserve=args.broker)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        parser.exit(1, f"fitviews: {error}\n")


if __name__ == "__main__":
    main()
