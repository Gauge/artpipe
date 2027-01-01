"""ComfyUI TRELLIS.2, glTF scene cards, and orthographic Blender sprite bakes."""
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
from dataclasses import dataclass, field, replace

import capacity
import model_profiles as profiles
import mesh_views
from paths import contained, runtime_home

ROOT = Path(__file__).resolve().parents[2]


def trellis(job, image, surface=None, paint=None):
    """Decode the raw shape, or texture a checked GLB using the same seed and coordinate frame.

    `paint` is another cutout with alpha of the same framing that gives the colours."""
    from PIL import Image
    resolution = int(job.get("resolution", 512))
    mode = job.get("material", "pbr")
    matte = job.get("matte", "auto")
    seed = int(job.get("seed", 42))
    size = int(job.get("texture_size", 1024))
    if resolution not in (512, 1024) or mode not in ("pbr", "vertex", "clay"):
        raise ValueError("mesh needs resolution 512 or 1024 and material pbr, vertex or clay")
    if matte not in ("alpha", "birefnet", "auto"):
        raise ValueError("matte must be auto, alpha or birefnet")
    views = mesh_views.pictures(job)
    if len(views) > 1:
        matte = "alpha"
    elif str(image).startswith("@"):
        # The auto branch depends on a future asset. Recheck the actual graph before submission.
        if matte == "auto":
            matte = "alpha"
    else:
        with Image.open(image) as im:
            extrema = im.convert("RGBA").getchannel("A").getextrema()
        if not extrema[1]:
            raise ValueError("mesh input is fully transparent")
        if matte == "auto":
            matte = "alpha" if extrema[0] < 128 else "birefnet"
        if matte == "alpha" and extrema[0] == 255:
            raise ValueError("mesh matte alpha needs a transparent background")
    graph = {}

    def node(kind, **inputs):
        key = str(len(graph) + 1)
        graph[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]

    def port(link, index):
        return [link[0], index]

    def sample(model, cond, latent, offset, cfg, steps, scheduler="normal"):
        return node("KSampler", model=model, positive=cond, negative=port(cond, 1),
                    latent_image=latent, seed=(seed+offset) % (2**64), steps=steps,
                    cfg=cfg, sampler_name="euler", scheduler=scheduler, denoise=1.0)

    load = profiles.loader(job, node)
    if len(views) > 1:
        clip = load("vision")
        inputs = {name: node("LoadImage", image=str(path)) for name, path in views.items()}
        cond = node("Pixal3DMultiViewConditioning", fov=20., clip_vision_model=clip, **inputs)
    else:
        rgb = node("LoadImage", image=str(image))
        if matte == "alpha":
            mask = node("InvertMask", mask=port(rgb, 1))
        else:
            import cutout

            mask = cutout.comfy_mask(node, rgb)
        crop = node("ImageCropToMask", images=rgb, masks=mask, width=1024, height=1024,
                    pad_factor=1.0, grow_mask=0, background="#000000")
        clip = load("vision")
        cond = node("Trellis2Conditioning", image=crop, clip_vision_model=clip)
    original = cond
    model = load("denoiser")
    vae = load("vae")
    structure = node("CFGOverride", model=model, cfg=1., start_percent=0.667, end_percent=1.)
    structure = node("RescaleCFG", model=structure, multiplier=0.7)
    structure = node("ModelSamplingSD3", model=structure, shift=5.)
    coarse = sample(structure, cond, node("EmptyTrellis2LatentStructure", batch_size=job.get("batch_size", 1)), 14, 7.5, 12)
    vox = node("VaeDecodeStructureTrellis2", samples=coarse, vae=vae, resolution="32")
    shape = node("CFGOverride", model=model, cfg=1., start_percent=0.769, end_percent=1.)
    shape = node("RescaleCFG", model=shape, multiplier=0.5)
    cond = node("Trellis2ShapeStage", positive=cond, negative=port(cond, 1), voxel=vox)
    latent = sample(shape, cond, port(cond, 2), 0, 7.5, 20)
    if resolution == 1024:
        cond = node("Trellis2UpsampleStage", positive=cond, negative=port(cond, 1),
                    shape_latent=latent, vae=vae, target_resolution=1024)
        latent = sample(shape, cond, port(cond, 2), 0, 7.5, 12, "simple")
    dense = node("VaeDecodeShapeTrellis", samples=latent, vae=vae)
    if surface is None:
        node("SaveGLB", mesh=dense, filename_prefix="artpipe/mesh")
        return graph
    loaded = node("Load3DAdvanced", model_file=str(surface), viewport_state={}, width=1, height=1)
    low = node("Get3DComponents", model_3d=loaded)
    out = node("MeshSmoothNormals", mesh=low, crease_angle=180.)
    if mode != "clay":
        look = original if len(views) > 1 else cond
        if len(views) <= 1 and paint is not None and Path(paint) != Path(image):
            sharp = node("LoadImage", image=str(paint))
            sharp = node("ImageCropToMask", images=sharp, masks=node("InvertMask", mask=port(sharp, 1)), width=1024,
                         height=1024, pad_factor=1.0, grow_mask=0, background="#000000")
            look = node("Trellis2Conditioning", image=sharp, clip_vision_model=clip)
        color = node("Trellis2TextureStage", positive=look, negative=port(look, 1), shape_latent=latent)
        latent = sample(model, color, port(color, 2), 1, 1., 12)
        tex_vae = load("texture_vae")
        tex = node("VaeDecodeTextureTrellis", samples=latent, vae=tex_vae, shape_subdivides=port(dense, 1))
        if mode == "vertex":
            out = node("PaintMesh", mesh=out, voxel_colors=tex)
        else:
            uv = node("UnwrapMesh", mesh=out, segmenter="pec", resolution=size,
                      padding=4, weld_distance=1e-7)
            baked = node("BakeTextureFromVoxel", mesh=uv, voxel_colors=tex,
                         reference_mesh=dense, texture_size=size)
            out = node("ApplyTextureToMesh", mesh=uv, base_color=baked, metallic=port(baked, 1),
                       roughness=port(baked, 2))
    out = node("MeshSmoothNormals", mesh=out, crease_angle=180.)
    node("SaveGLB", mesh=out, filename_prefix="artpipe/mesh")
    return graph


def glb_info(path):
    with path.open("rb") as f:
        magic, version, total, length, kind = struct.unpack("<4sIII4s", f.read(20))
        if magic != b"glTF" or version != 2 or kind != b"JSON" or total != path.stat().st_size:
            raise ValueError("Invalid glTF binary")
        return json.loads(f.read(length))


def plain_surface(doc):
    """Give parts without a material a non-metal one. A glTF viewer draws them as bare metal, nearly black, otherwise.
    Returns whether the document changed."""
    bare = [p for mesh in doc.get("meshes", []) for p in mesh["primitives"] if "material" not in p]
    if bare:
        materials = doc.setdefault("materials", [])
        materials.append({"name": "Surface", "pbrMetallicRoughness": {"metallicFactor": 0}})
        for primitive in bare:
            primitive["material"] = len(materials) - 1
    return bool(bare)


def plain_surface_file(path):
    """`plain_surface` for a finished GLB."""
    doc = glb_info(path)
    if plain_surface(doc):
        raw = path.read_bytes()
        rest = raw[20 + struct.unpack_from("<I", raw, 12)[0]:]
        header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
        header += b" " * (-len(header) % 4)
        path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 20 + len(header) + len(rest), len(header), b"JSON")
                         + header + rest)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


class GLBuffer:
    """One aligned binary buffer for self-contained glTF scenes."""
    def __init__(self):
        self.data = bytearray()
        self.views = []

    def append(self, data, target=None):
        self.data.extend(bytes(-len(self.data) % 4))
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(data)}
        if target:
            view["target"] = target
        self.views.append(view)
        self.data.extend(data)
        return len(self.views) - 1

    def write(self, out, model):
        doc = dict(model, bufferViews=self.views, buffers=[{"byteLength": len(self.data)}])
        header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
        header += b" " * (-len(header) % 4)
        padding = bytes(-len(self.data) % 4)
        size = len(self.data) + len(padding)
        with out.open("wb") as f:
            f.write(struct.pack("<4sIII4s", b"glTF", 2, 28+len(header)+size, len(header), b"JSON"))
            f.write(header)
            f.write(struct.pack("<I4s", size, b"BIN\0"))
            f.write(self.data)
            f.write(padding)
        glb_info(out)


@dataclass
class Surface:
    name: str
    image: Path
    # Indexed triangles (positions, UVs, indices), or a shared unit card.
    geometry: tuple | None = None
    translation: tuple = (0, 0, 0)
    scale: tuple = (1, 1, 1)


def card_layout(job, source, *, eye=None):
    """Size each card to its frustum at the chosen distance from the eye."""
    from PIL import Image
    spacing = float(job.get("spacing", 0.4))
    height = float(job.get("height", 9.0))
    crop = float(job.get("crop", 1.0))
    if not source or min(spacing, height) <= 0 or not 0 < crop <= 1:
        raise ValueError("Need image layers, positive spacing and height, and crop in (0, 1]")
    with Image.open(source[0]) as first:
        w, h = first.size
    aspect = w / h
    parts, layers = [], []
    depths = list(
        map(float, job.get("depths", [(len(source) - 1 - i) * spacing for i in range(len(source))]))
    )
    if len(depths) != len(source) or depths[-1] != 0 or depths != sorted(depths, reverse=True):
        raise ValueError("depths must match layers, back to front, non-increasing, ending at zero")
    if eye is None:
        eye = height
        # Equal-depth transparent cards need deterministic draw order.
        for k in range(len(depths) - 2, -1, -1):
            depths[k] = max(depths[k], depths[k + 1] + height * 0.0004)
    far = eye + depths[0]
    camera = dict(
        yfov=2 * math.atan(crop * height / (2 * eye)), aspectRatio=aspect, znear=eye * 0.1, zfar=far + height
    )
    for i, path in enumerate(source):
        with Image.open(path) as im:
            if im.format != "PNG" or im.size != (w, h):
                raise ValueError(f"Layer {path} needs PNG at {w}x{h}. Keep registration and empty margins.")
        name = f"{i + 1:02} {path.stem}"
        z = -depths[i]
        scale = height * (eye - z) / eye
        parts.append(Surface(name, path, translation=(0, 0, z), scale=(scale * aspect, scale, 1)))
        layers.append(
            {
                "name": name,
                "depth": z,
                "x_scale": scale * aspect,
                "y_scale": scale,
                "relative_motion": eye / (eye - z),
                "order": i,
            }
        )
    return parts, {
        "layers": layers,
        "source_pixels": [w, h],
        "viewport_pixels": [round(w * crop), round(h * crop)],
        "camera": camera,
        "camera_translation": [0, 0, eye],
        "pan_limit_xy": [height * aspect * (1 - crop) / 2, height * (1 - crop) / 2],
    }


def scene_cards(job, dest, resolve):
    parts, scene = card_layout(job, [resolve(s) for s in job["layers"]])
    return write_scene(dest, parts, scene)


def write_scene(dest, parts, scene, *, lit=False):
    """Embed the camera, textured surfaces and shared PNGs in a glTF 2.0 scene."""
    from PIL import Image
    buffer = GLBuffer()
    append = buffer.append

    accessors = []

    def geometry(data):
        # +Y up, +Z toward camera. Plain cards need only the standard library.
        base = len(accessors)
        if data is None:
            pos = struct.pack("<12f", -0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0)
            uv = struct.pack("<8f", 0, 1, 1, 1, 1, 0, 0, 0)
            idx = struct.pack("<6H", 0, 1, 2, 2, 3, 0)
            normals = struct.pack("<12f", *([0.0, 0.0, 1.0] * 4))
            lo, hi, count, size = [-0.5, -0.5, 0], [0.5, 0.5, 0], 4, 6
        else:
            import numpy as np

            xyz, coords, faces = data
            xyz = np.asarray(xyz, dtype="<f4").reshape(-1, 3)
            faces = np.asarray(faces, dtype="<u4").reshape(-1, 3)
            a, b, c = xyz[faces].transpose(1, 0, 2)
            normal = np.zeros_like(xyz)
            np.add.at(normal, faces, np.cross(b - a, c - a)[:, None, :])
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            if not np.isfinite(normal).all():
                raise ValueError("Invalid mesh normals, check depth and dimensions")
            pos, uv = xyz.tobytes(), np.asarray(coords, dtype="<f4").tobytes()
            idx, normals = faces.tobytes(), normal.tobytes()
            lo, hi, count, size = xyz.min(0).tolist(), xyz.max(0).tolist(), len(xyz), faces.size
        accessors.extend(
            [
                {
                    "bufferView": append(pos, 34962),
                    "componentType": 5126,
                    "count": count,
                    "type": "VEC3",
                    "min": lo,
                    "max": hi,
                },
                {"bufferView": append(uv, 34962), "componentType": 5126, "count": count, "type": "VEC2"},
                {
                    "bufferView": append(idx, 34963),
                    "componentType": 5123 if data is None else 5125,
                    "count": size,
                    "type": "SCALAR",
                },
                {"bufferView": append(normals, 34962), "componentType": 5126, "count": count, "type": "VEC3"},
            ]
        )
        return base

    nodes, materials, images, textures, meshes = [], [], [], [], []
    bindings = {}
    quad = None
    for i, part in enumerate(parts):
        name, path = part.name, part.image
        if part.geometry is None and quad is None:
            quad = geometry(None)
        base = quad if part.geometry is None else geometry(part.geometry)
        if path not in bindings:
            with Image.open(path) as im:
                transparent = im.convert("RGBA").getchannel("A").getextrema()[0] < 255
            index = bindings[path] = len(images)
            images.append({"bufferView": append(path.read_bytes()), "mimeType": "image/png", "name": name})
            textures.append({"sampler": 0, "source": index})
            material = {
                "name": name,
                "doubleSided": True,
                "alphaMode": "BLEND" if transparent else "OPAQUE",
                "pbrMetallicRoughness": {"baseColorTexture": {"index": index}, "metallicFactor": 0},
            }
            if not lit:
                material["extensions"] = {"KHR_materials_unlit": {}}
            materials.append(material)
        prim = {
            "attributes": {"POSITION": base, "TEXCOORD_0": base + 1, "NORMAL": base + 3},
            "indices": base + 2,
            "material": bindings[path],
        }
        meshes.append({"name": name, "primitives": [prim]})
        nodes.append({"name": name, "mesh": i, "translation": part.translation, "scale": part.scale})
    nodes.append({"name": "Art camera", "camera": 0, "translation": scene["camera_translation"]})
    model = {
        "asset": {"version": "2.0", "generator": "artpipe/spatial"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "textures": textures,
        "images": images,
        "materials": materials,
        "samplers": [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}],
        "cameras": [{"type": "perspective", "perspective": scene["camera"]}],
        "accessors": accessors,
    }
    if not lit:
        model["extensionsUsed"] = ["KHR_materials_unlit"]
    out = dest / "scene.glb"
    buffer.write(out, model)
    write_json(dest / "scene.json", scene)
    return out


def blender_reason(log):
    """What the script in Blender raised last, in one line."""
    found = re.findall(r"^[\w.]+(?:Error|Exception|Interrupt): (.+)$", log.read_text(encoding="utf-8", errors="replace"), re.M)
    return found[-1].removeprefix("Error: ").rstrip(". ") if found else "Blender process failed"


def run_blender(dest, script, *additional_jobs):
    base = contained(runtime_home, "data/artpipe/blender")
    variables = {"TMPDIR":"tmp", "TEMP":"tmp","TMP":"tmp","XDG_CACHE_HOME":"cache",
                 "XDG_CONFIG_HOME":"config","XDG_DATA_HOME":"data",
                 "BLENDER_USER_CONFIG":"config","BLENDER_USER_SCRIPTS":"scripts",
                 "BLENDER_USER_EXTENSIONS":"extensions", "PYTHONPYCACHEPREFIX":"cache/pycache"}
    env = {key:str(base/value) for key,value in variables.items()}
    for directory in env.values():
        Path(directory).mkdir(exist_ok=True, parents=True)
    env["OCIO"] = str(Path(__file__).with_name("sprite.ocio"))
    cmd = capacity.blender_command(env=env, root=ROOT)
    if len(cmd) > 1 and runtime_home != ROOT:
        cmd.insert(-1, f"--filesystem={runtime_home}")
    cmd += ["-b","--factory-startup","--disable-autoexec","--python-exit-code","1",
            "--python",str(Path(__file__).parent / script),"--",str(dest), *map(str, additional_jobs)]
    with (dest/"blender.log").open("w") as f:
        proc = subprocess.run(cmd, env={**os.environ,**env}, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"{blender_reason(dest/'blender.log')}. See {dest/'blender.log'}")


def _load_deprecated_lathe_shape(shape):
    path = Path(__file__).resolve().parents[2] / "workflows/artpipe" / f"lathe-{shape}.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    return doc["steps"][0]


def lathe(job, dest):
    from capabilities.lathe.plan import DEPRECATED, DEPRECATED_SHAPES, validate

    validate(job)
    payload = dict(job)
    warnings = []
    shape = payload.pop("shape", None)
    if shape is not None:
        warnings.append(f"shape={shape!r}: {DEPRECATED['shape']}")
        if shape in DEPRECATED_SHAPES:
            example = _load_deprecated_lathe_shape(shape)
            payload["parts"] = example["parts"]
            # Planning fills neutral role colours before this point. Values
            # still at the manifest default came from planning, not the job,
            # so the example's own colours and dimensions apply.
            import registry
            defaults = registry.PLUGINS["lathe"]["options"]
            for key in ("body", "metal", "glow", "height", "sides"):
                if key in example and payload.get(key, defaults[key]["default"]) == defaults[key]["default"]:
                    payload[key] = example[key]
            if "materials" in example:
                payload["materials"] = {**example["materials"], **(payload.get("materials") or {})}
    write_json(dest / "lathe.json", payload)
    run_blender(dest, "lathe_scene.py")
    path = dest / "prop.glb"
    data = glb_info(path)
    triangles = sum(data["accessors"][p["indices"]]["count"] // 3 for m in data["meshes"] for p in m["primitives"])
    report = {"triangles": triangles, "parts": len(data["meshes"]),
              "materials": [m["name"] for m in data["materials"]]}
    if warnings:
        report["warnings"] = warnings
    write_json(dest / "mesh.json", report)
    return path


def prepare_meshprep(job, dest, source):
    from contract import MESHPREP_DEFAULTS
    from glbcheck import inspect_glb

    # @step references only become inspectable at execution time.
    info = inspect_glb(source, check_quality=False)["action_readiness"]
    if info["animation_count"] or info["skin_count"] or info["morph_target_primitives"]:
        raise ValueError("meshprep needs a static prop. Export a copy without animations, skins or morph targets")
    for key in ("low", "cage"):
        if key in job:
            data = glb_info(Path(job[key]))
            if data.get("animations") or data.get("skins") or any(
                    p.get("targets") for mesh in data["meshes"] for p in mesh["primitives"]):
                raise ValueError(f"{key} must be a static mesh")
            if any("uri" in item and not item["uri"].startswith("data:")
                   for kind in ("images", "buffers") for item in data.get(kind, [])):
                raise ValueError(f"{key} needs embedded resources")
    opts = {**MESHPREP_DEFAULTS, "seed": 42, **job, "input": str(source), "threads": capacity.threads(12)}
    write_json(dest/"meshprep.json", opts)
    return opts


def input_faults(source):
    """What is wrong with a mesh before the bake, and apart from that what the bake can mostly repair itself.

    Raises for a file that cannot give a right prop.
    """
    from glbcheck import _inspect
    report, errors = _inspect(source, check_quality=False, deep=True)
    errors = [e for e in errors if ".NORMAL contains NaN" not in e]   # the bake computes those anew
    if errors:
        raise ValueError("Input: " + " ".join(errors))
    said = [f"Input: {w}" for w in report["warnings"] if not w.startswith("Detected ") and "`meshfix`" not in w]
    torn = [f"Input: {w}" for w in report["warnings"] if "`meshfix`" in w]
    materials = glb_info(source).get("materials", [])
    lost = sorted({name[14:] for m in materials for name in m.get("extensions", {})
                   if name.startswith("KHR_materials_") and name[14:] not in ("unlit", "emissive_strength", "ior", "specular")})
    if any(m.get("alphaMode", "OPAQUE") != "OPAQUE" for m in materials):
        lost.append("transparency")
    if lost:
        said.append(f"The prop is one opaque material, so it loses this of the input: {', '.join(lost)}.")
    return said, torn


def meshprep(job, dest, source):
    opts = prepare_meshprep(job, dest, source)
    faults, torn = input_faults(source)
    try:
        run_blender(dest, "meshprep_scene.py")
        path = check_meshprep(dest, opts)
        off = json.loads((dest / "projection.json").read_text()).get("shape_error", 0) / opts["height"]
        if off > .0015:
            faults += torn or [f"{opts['max_triangles']} triangles are few for this shape, so details are missing. Raise max_triangles."]
    except Exception as e:
        if faults + torn:
            raise RuntimeError(f"{e} {' '.join(faults + torn)}") from e
        raise
    write_json(dest / "mesh.json", {"warnings": faults})
    return path


def check_meshprep(dest, opts):
    from glbcheck import inspect_glb
    from mesh_quality import QualityError
    from projection import inspect_projection
    from PIL import Image

    path = dest/"prop.glb"
    report = inspect_glb(path, max_triangles=opts["max_triangles"])
    write_json(dest/"glbcheck.json", report)
    geo = report["geometry"]
    if not {"NORMAL", "TEXCOORD_0"} <= set(geo["attributes"]):
        raise ValueError("Missing normals or UVs in baked GLB")
    if any(geo["topology"][k] for k in ("open_edges", "nonmanifold_edges", "degenerate_triangles")):
        raise ValueError("Invalid baked topology. See glbcheck.json")
    bounds = report["bounds"]
    centered = all(abs(bounds["min"][i] + bounds["max"][i]) < .001 for i in (0, 2))
    if "low" not in opts and (not centered or abs(bounds["min"][1]) > .001
            or abs(bounds["size"][1] - opts["height"]) > opts["height"] * .01):
        raise ValueError("Unexpected height or pivot in baked GLB")
    images = report["images"]["items"]
    mat = glb_info(path)["materials"][0]
    if (len(images) != 3 + ("emissiveTexture" in mat)
            or any(item["size"] != [opts["texture_size"]] * 2 for item in images)):
        raise ValueError("Expected the embedded textures at the requested size")
    pbr = mat.get("pbrMetallicRoughness", {})
    if ("baseColorTexture" not in pbr or "normalTexture" not in mat or "occlusionTexture" not in mat
            or pbr.get("metallicRoughnessTexture", {}).get("index") != mat["occlusionTexture"]["index"]):
        raise ValueError("Expected embedded base color, tangent normal and packed ORM textures")
    audit = json.loads((dest / "projection.json").read_text())
    from contract import PROJECTION_LIMITS
    audit["limits"] = {k: opts[k] for k in PROJECTION_LIMITS if opts.get(k) is not None}
    audit["embedded"] = inspect_projection(path, limits=audit["limits"])
    audit["codes"] = sorted(set(audit["raw"]["codes"] + audit["embedded"]["codes"]))
    audit["ok"] = not audit["codes"]
    write_json(dest / "projection.json", audit)
    if not audit["ok"]:
        raise QualityError(audit["codes"], "Bad bake. See projection.json and rear.png")
    with Image.open(dest / "rear.png") as rear:
        if not rear.getbbox():
            raise ValueError("PROJECTION_REAR_EMPTY: empty rear render")
    return path


def bake(job, dest, source):
    data = glb_info(source)
    if any("uri" in item and not item["uri"].startswith("data:")
           for kind in ("images", "buffers") for item in data.get(kind, [])):
        raise ValueError("Provide a self-contained GLB with embedded resources")
    if job.get("kind") == "dirsprite":
        import dirsprite
        return dirsprite.render(job, dest, source, data, run_blender)
    if job.get("kind") == "impostor":
        import impostor
        return impostor.bake(job, dest, source)
    raise ValueError("Expected dirsprite or impostor")


def _maybe_glbpack(job, path, dest):
    if "glbpack" not in job:
        return
    import webformats
    mode = job["glbpack"]
    packed = path.with_name(path.stem + ".packed.glb")
    summary, _ = webformats.encode_glbpack(
        path,
        packed,
        compression="meshopt" if mode == "meshopt" else "none",
    )
    webformats.write_json(dest / "glbpack.json", summary)


PLATE_TRIES = 3          # shapes decoded at most while a base plate or backdrop comes out with the subject
SEED_STEP = 100_003      # far enough that a retry does not repeat the seed of another batch member


@dataclass
class Subject:
    """What the shape model gets to see, and the outline a finished mesh is compared with."""
    path: Path
    mask: object = None
    notes: dict = field(default_factory=dict)
    stricter: object = None      # makes the picture for a retry: ground taken out harder, hatching softened to tone


def _subject(job, dest, source, render):
    """Cut an opaque picture out first, so the picture for the shape model can be seen and repaired."""
    import numpy as np
    from PIL import Image, ImageOps
    import mesh_subject
    with Image.open(source) as image:
        rgba = np.asarray(ImageOps.exif_transpose(image).convert("RGBA"))
    own = rgba[..., 3]
    matte = job.get("matte", "auto")
    if not own.max():
        raise ValueError("mesh input is fully transparent")
    brought = matte == "alpha" or (matte == "auto" and own.min() < 128)
    if brought:
        alpha = own / 255.0
    else:
        cut = render(mesh_subject.graph(job, source)).rename(dest / "cutout.png")
        with Image.open(cut) as image:
            alpha = np.asarray(image.convert("RGBA").getchannel("A")) / 255.0

    def write(strict, name):
        clean, notes = (alpha, {}) if brought else mesh_subject.clean(rgba[..., :3], alpha, strict=strict)
        if not (clean > 0.5).any():
            raise ValueError("No subject found in the mesh input. Cut it out first and give the transparent PNG.")
        share = mesh_subject.write(dest / name, rgba[..., :3], clean, soften=strict)
        return Subject(dest / name, clean > 0.5, {"share_of_input": share, **notes})

    first = Subject(source, own > 127) if brought else write(False, "subject.png")
    first.notes = {"cutout": "own alpha" if brought else "model", **first.notes}
    first.stricter = lambda: write(True, "subject-2.png")
    return first


def _wait_for_finishing(job, dest):
    import shlex
    import sys
    import time
    import comfy_server
    import host_info
    import job_fit

    # Full import of a 77 MiB decode peaked at 3.58 GiB.
    small = (dest / "decoded.glb").stat().st_size <= 96 * 1024**2
    need = 4608 if small else job_fit.mesh_finishing_mib(job)
    deadline = time.monotonic() + 600
    announced, asked = False, float("-inf")
    while (free := host_info._physical_ram_mib(available=True)) is not None and free < need:
        if not announced:
            print(f"Waiting for {need} MiB of main RAM for mesh finishing ({free} MiB free).",
                  file=sys.stderr, flush=True)
            announced = True
        # The card's ticket is back by now. Often the short memory is only what our own idle ComfyUI still caches.
        now = time.monotonic()
        if now - asked >= 5:
            asked = now
            if (not comfy_server.holder(comfy_server.ROOT / "data/artpipe/render.lock")
                    and comfy_server.releasable_ram_mib() >= need - free):
                comfy_server.unload_own()
        remaining = deadline - now
        if remaining <= 0:
            warning = f"Mesh finishing waited ten minutes for {need} MiB of main RAM, {free} MiB free."
            if job.get("allow_open") and not job.get("remesh"):
                manifest = next((p / "manifest.json" for p in dest.parents if (p / "manifest.json").is_file()),
                                dest.parent / "manifest.json")
                cmd = shlex.join(["./art", "recover", str(manifest), "--save", "retry-mesh"])
                raise ValueError(f"{warning} Kept decoded.glb. Free memory, then run {cmd}")
            return f"MESH_RAM: {warning} Proceeding below the estimated budget."
        time.sleep(min(2, remaining))


def _shape(job, dest, source, render, subject):
    """Decode and reduce, again while the mesh brings a plate the cutout does not explain. Keeps the best."""
    import shutil
    import mesh_plate
    from mesh_quality import QualityError
    names = ("decoded.glb", "surface.json", "stages.json", "surface.glb", "blender.log")
    rows, picture = [], source
    limit = PLATE_TRIES if subject and subject.mask is not None else 1
    for n in range(limit):
        one = dict(job, seed=(int(job.get("seed", 42)) + n * SEED_STEP) % 2**64)
        render(trellis(one, picture)).rename(dest / "decoded.glb")
        write_json(dest / "surface.json", one)
        warning = _wait_for_finishing(one, dest)
        run_blender(dest, "mesh_scene.py")
        stages = json.loads((dest / "stages.json").read_text())
        row = {"seed": one["seed"], "picture": Path(picture).name}
        if warning:
            row["warning"] = warning
        if (dest / "surface.glb").exists():
            row["plate"] = (mesh_plate.inspect(dest / "surface.glb", subject.mask)
                            if subject and subject.mask is not None else None)
        else:
            row["codes"] = stages[-1]["codes"]
        rows.append((row, one, picture))
        plate = row.get("plate")
        if "plate" in row and not (plate and plate["found"] and not plate["explained"]):
            break
        if n + 1 == limit:
            break
        if subject.stricter and n == 0:
            better = subject.stricter()
            subject.notes["second_picture"] = {"softened": True, **better.notes}
            picture = better.path
        (dest / "tries" / str(n + 1)).mkdir(parents=True, exist_ok=True)
        for name in names:
            if (dest / name).exists():
                (dest / name).rename(dest / "tries" / str(n + 1) / name)

    def rank(index):
        plate = rows[index][0].get("plate", False)
        if plate is False:       # no sound surface
            return 9.0
        if not plate or not plate["found"] or plate["explained"]:
            return 0.0
        if plate.get("sheet"):
            return 3.0  # Full sheets have no outline pair. Prefer any measured base.
        return 1 + plate["outline_without"] - plate["outline_with"]

    kept = min(range(len(rows)), key=rank)
    if rank(kept) == 9.0:
        write_json(dest / "mesh.json", {**stages[-1], "stages": stages, "tries": [r[0] for r in rows]})
        raise QualityError(stages[-1]["codes"], f"No sound mesh in {len(rows)} tries. See mesh.json")
    if kept != len(rows) - 1:
        last = dest / "tries" / str(len(rows))
        last.mkdir(parents=True, exist_ok=True)
        for name in names:
            if (dest / name).exists():
                (dest / name).rename(last / name)
            if (kept_file := dest / "tries" / str(kept + 1) / name).exists():
                shutil.copyfile(kept_file, dest / name)
    row, one, picture = rows[kept]
    said = [r["warning"] for r, _, _ in rows if r.get("warning")]
    extra = {"warnings": said} if said else {}
    if subject:
        if rank(kept) > 0:
            said.append(f"MESH_BASE_PLATE: a flat plate that the picture does not show is still there after {len(rows)} tries. "
                        "Give a transparent cutout without shadow, or remove the plate in the mesh.")
        extra = {"subject": subject.notes, "kept_try": kept + 1, "tries": [r[0] for r in rows], "warnings": said}
    return one, picture, extra


def mesh_warnings(dest):
    file = dest / "mesh.json"
    return json.loads(file.read_text()).get("warnings", []) if file.is_file() else []


def spatial(job: dict, dest: Path, resolve, render) -> Path:
    if job["kind"] == "tile3d":
        from tile3d import tile3d
        return tile3d(job, dest, resolve, render)
    if job["kind"] == "parallax":
        out = scene_cards(job, dest, resolve)
        _maybe_glbpack(job, out, dest)
        return out
    if job["kind"] == "diorama":
        from diorama import diorama
        return diorama(job, dest, resolve, render)
    if job["kind"] == "lathe":
        return lathe(job,dest)
    if job["kind"] == "mesh" and "front" in job:
        views = mesh_views.pictures(job)
        if len(views) > 1:
            job = dict(job, **mesh_views.prepare({n: resolve(p) for n, p in views.items()}, dest))
        source = Path(job["front"]) if len(views) > 1 else resolve(job["front"])
    else:
        source = resolve(job["input"])
    if job["kind"] in ("meshprep", "dirsprite"):
        job = {**job, **{k: str(resolve(job[k])) for k in ("low", "cage", "decal", "hdri", "silhouette") if k in job}}
    if job["kind"] in ("rig", "retarget"):
        import rigging
        return rigging.execute(job, dest, source, resolve)
    if job["kind"] == "meshprep":
        out = meshprep(job, dest, source)
        _maybe_glbpack(job, out, dest)
        return out
    if job["kind"] in ("dirsprite", "impostor"):
        return bake(job, dest, source)
    if job["kind"] != "mesh":
        raise ValueError("Unknown spatial job")
    from contract import batch_dirs
    size = job.get("batch_size", 1)
    from capabilities.mesh import run as mesh_runner
    if mesh_runner.selected(job):
        for index, folder in enumerate(batch_dirs(dest, size)):
            folder.mkdir(parents=True, exist_ok=True)
            one = dict(job, batch_size=1, seed=(job.get("seed", 42) + index) % 2**64)
            path = mesh_runner.run(one, folder, source, priority=getattr(render, "priority", 0))
            _maybe_glbpack(job, path, folder)
        return dest / "pass-01.glb"
    subject = _subject(job, dest, source, render)
    if "front" in job and len(mesh_views.pictures(job)) > 1:
        # A retry may change seed, but may not recrop or soften one view in isolation.
        subject.stricter = None
    if size == 1:
        path = _reconstruct(job, dest, subject.path, render, subject)
        _maybe_glbpack(job, path, dest)
        return path
    # Each conditioned surface needs its own matching texture latent. Keep the
    # two passes on the same seed, and retain the public batch member paths.
    for index, folder in enumerate(batch_dirs(dest, size)):
        folder.mkdir(parents=True, exist_ok=True)
        one = dict(job, batch_size=1, seed=(job.get("seed", 42) + index) % 2**64)
        result = _reconstruct(one, folder, subject.path, render, replace(subject, notes=dict(subject.notes)))
        if index == 0:
            first = result
        else:
            result.rename(folder / first.name)
        _maybe_glbpack(job, folder / first.name, folder)
    return first


def _reconstruct(job, dest, source, render, subject=None):
    # Keep the raw decoder output. Never send a damaged reducer result to UV
    # packing, or silently substitute the raw mesh for a rejected material pass.
    sharp = source
    job, source, extra = _shape(job, dest, source, render, subject)
    if subject and subject.mask is not None and subject.mask.any():
        import mesh_plate
        pos, faces = mesh_plate.load(dest / "surface.glb")
        extra["outline"] = mesh_plate.front_outline(pos, faces, subject.mask)
        if len(mesh_views.pictures(job)) > 1:
            extra["view_iou"] = mesh_views.scores(job, pos, faces, extra["outline"]["front_iou"])
    return check_surface(job, dest, extra, lambda surface: render(trellis(job, source, surface, sharp)))


def check_surface(job, dest, extra, paint):
    """Apply the same clay and material gates to live and collected surfaces."""
    from glbcheck import _inspect
    from mesh_quality import QualityError, face_target, quality_codes
    stages = json.loads((dest/"stages.json").read_text())
    surface = dest/"surface.glb"

    selected = max(i for i, stage in enumerate(stages) if stage["ok"])
    allow_open = job.get("allow_open", False)
    target = face_target(job)
    chosen = stages[selected]

    def warn(text):
        if text not in extra.setdefault("warnings", []):    # a collected mesh brings the ones it was saved with
            extra["warnings"].append(text)

    if patch := stages[0].get("top_patch"):
        extra["top_patch"] = patch
        if patch["flat"]:
            warn("MESH_FLAT_TOP: the top of the head is cut flat, try another seed.")
    if "repair_cells" in chosen:
        extra.update({k: chosen[k] for k in ("repair_cells", "removed_flakes", "volume_256", "volume")})
        if warning := chosen.get("warning"):
            warn(warning)
    rejected = stages[-1].get("codes", [])

    def checkpoint(path, name):
        report, errors = _inspect(path, allow_open=allow_open)
        geo = report["geometry"]
        codes = quality_codes(geo["topology"], geo["triangles"], allow_open, strict=True)
        if name == "pbr" and (not report["images"]["items"] or "TEXCOORD_0" not in geo["attributes"]):
            codes.append("MESH_TEXTURE_MISSING")
        if name == "vertex" and "COLOR_0" not in geo["attributes"]:
            codes.append("MESH_COLOR_MISSING")
        if geo["triangles"] != stages[selected]["triangles"]:
            codes.append("MESH_FACE_LOSS")
        stages.append({"stage": name, "triangles": geo["triangles"], "topology": geo["topology"],
                       "codes": codes, "ok": not (codes or errors)})
        metrics = {"vertices": geo["vertices"], "triangles": geo["triangles"],
                   "images": len(report["images"]["items"]), "materials": len(glb_info(path).get("materials", [])),
                   "attributes": [geo["attributes"]], "topology": [geo["topology"]], "selected_stage": selected,
                   "target_triangles": target, "target_met": geo["triangles"] <= target,
                   "target_miss_codes": (rejected or codes) if geo["triangles"] > target else [],
                   "stages": stages, "ok": not (codes or errors), "codes": codes, "errors": errors, **extra}
        write_json(dest/"mesh.json", metrics)
        if not metrics["ok"]:
            raise QualityError(codes, "Invalid mesh. See mesh.json")

    material = job.get("material", "pbr")
    path = surface
    checkpoint(path, "clay")
    if material != "clay":
        path = paint(surface)
        checkpoint(path, material)
    return path.rename(dest/"pass-01.glb")
