"""Cycles G-buffer outputs. All channels come from the same render as the beauty PNG."""
import struct
import numpy as np


def material_aovs(meshes, names):
    """Tap the glTF importer's material inputs, including texture and vertex-color links."""
    import bpy
    materials = set()
    for obj in meshes:
        if not obj.material_slots:
            mat = bpy.data.materials.new("Default")
            mat.use_nodes = True
            obj.data.materials.append(mat)
        materials.update(slot.material for slot in obj.material_slots if slot.material)
    for mat in materials:
        tree = mat.node_tree
        shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        unlit = next((n for n in tree.nodes if n.type == "EMISSION"), None)
        if not shader and not unlit:
            raise ValueError(f"Unsupported glTF material {mat.name}")

        def transfer(src, dst):
            if src.is_linked:
                tree.links.new(src.links[0].from_socket, dst)
            else:
                dst.default_value = src.default_value

        for name in names:
            aov = tree.nodes.new("ShaderNodeOutputAOV")
            if hasattr(aov, "aov_name"):
                aov.aov_name = name
            else:
                aov.name = name
            target = aov.inputs["Color"]
            if name == "albedo":
                transfer(shader.inputs["Base Color"] if shader else unlit.inputs["Color"], target)
            elif name == "orm":
                rgb = tree.nodes.new("ShaderNodeCombineColor")
                if shader:
                    transfer(shader.inputs["Roughness"], rgb.inputs[1])
                    transfer(shader.inputs["Metallic"], rgb.inputs[2])
                else:
                    rgb.inputs[1].default_value = 1
                tree.links.new(rgb.outputs[0], target)
            elif name == "tangent":
                # glTF tangent normal texture is already encoded XYZ. Missing maps are flat.
                node = next((n for n in tree.nodes if n.type == "NORMAL_MAP" and n.space == "TANGENT"), None)
                if node:
                    transfer(node.inputs["Color"], target)
                else:
                    target.default_value = (.5, .5, 1, 1)


def setup_passes(job, meshes, info, center, half_height, span):
    import bpy
    requested = set(job["passes"]) - {"color"}
    scene, layer = bpy.context.scene, bpy.context.view_layer
    if job["normal_space"] == "tangent" and "normal" in requested:
        requested = requested - {"normal"} | {"tangent"}
    if "orm" in requested:
        requested.add("ao")
    if "id" in requested:
        info["objects"] = {}
        for i, o in enumerate(sorted(meshes, key=lambda obj: obj.name), 1):
            o.pass_index = i
            info["objects"][i] = o.name
    if "shadow" in requested:
        bpy.ops.mesh.primitive_plane_add(size=40 * span, location=center)
        shadow = bpy.context.object
        shadow.location.z = center[2] - half_height - span * .0001
        shadow.is_shadow_catcher = True
        layer.cycles.use_pass_shadow_catcher = True
    aovs = sorted(requested & {"albedo", "orm", "tangent"})
    if aovs:
        for name in aovs:
            layer.aovs.add().name = name
        material_aovs(meshes, aovs)

    layer.use_pass_normal = "normal" in requested
    layer.use_pass_z = "depth" in requested
    layer.use_pass_object_index = "id" in requested
    layer.use_pass_emit = "emissive" in requested
    layer.use_pass_ambient_occlusion = "ao" in requested
    layer.update_render_passes()
    # One lossless interleaved file for all channels. Avoid a compositor graph, re-renders
    # and a separate EXR on disk for every pass at every frame.
    settings = scene.render.image_settings
    if hasattr(settings, "media_type"):
        settings.media_type = "MULTI_LAYER_IMAGE"
    settings.file_format = "OPEN_EXR_MULTILAYER"
    settings.color_depth = "32"
    settings.exr_codec = "NONE"
    if hasattr(settings, "use_exr_interleave"):
        settings.use_exr_interleave = True


# Blender 5 renamed these render passes. Setup pins 4.5.
LEGACY = {"AO": "Ambient Occlusion", "Emit": "Emission", "IndexOB": "Object Index"}


def read_passes(path, size):
    """Read only our own single-part, uncompressed, full-frame float32 scanlines."""
    raw = path.read_bytes()
    width, height = size
    if raw[:4] != b"\x76\x2f\x31\x01" or raw[5] & 0x1a:
        raise ValueError("Expected a single-part scanline EXR from Blender")
    i, attrs = 8, {}
    while raw[i]:
        key = raw[i:raw.index(0, i)]
        i = raw.index(0, i + len(key) + 1) + 1
        n = struct.unpack_from("<I", raw, i)[0]
        attrs[key] = raw[i + 4:i + 4 + n]
        i += 4 + n
    if attrs[b"compression"] != b"\0" or struct.unpack("<4i", attrs[b"dataWindow"]) != (0, 0, width-1, height-1):
        raise ValueError("Unexpected Cycles frame size or EXR compression")
    channels, names, pos = attrs[b"channels"], [], 0
    while channels[pos]:
        end = channels.index(0, pos)
        layer, _, component = channels[pos:end].decode().split(".", 1)[1].rpartition(".")
        names.append(LEGACY.get(layer, layer) + "." + component)
        if struct.unpack_from("<i4xii", channels, end+1) != (2, 1, 1):
            raise ValueError("Expected full resolution float EXR channels")
        pos = end + 17
    offsets = np.frombuffer(raw, dtype="<u8", count=height, offset=i+1)
    length = width * len(names)
    # OpenEXR's offset table indexes rows even when they were written out of order.
    rows = np.frombuffer(raw, dtype="<f4", offset=i+1+8*height).reshape(height, length+2)
    order = (offsets - (i+1+8*height)) // rows.strides[0]
    pixels = rows[order, 2:].reshape(height, len(names), width)
    return {name: pixels[:, n, :] for n, name in enumerate(names)}


def unit(data):
    length = np.linalg.norm(data, axis=-1, keepdims=True)
    result = np.divide(data, length, where=length > 1.e-7, out=np.zeros_like(data))
    result[length[:, :, 0] <= 1.e-7] = (0, 0, 1)
    return result


def srgb(linear):
    return np.where(linear <= .0031308, 12.92*linear, 1.055*np.maximum(linear, 0)**(1/2.4) - .055)


def decode(job, path, rotation, camera):
    data = read_passes(path, job["size"])

    def rgb(key, components="RGB"):
        return np.stack([data[key + "." + c] for c in components], axis=2)

    alpha = data["Combined.A"][:, :, None]
    coverage = np.maximum(alpha, 1.e-7)
    # Cycles can leave tiny residual alpha which rounds to zero in the final PNG.
    mask = np.rint(alpha[:, :, 0] * 255) > 0
    result = {}
    for name in job["passes"]:
        kind = "tangent" if name == "normal" and job["normal_space"] == "tangent" else name
        if kind == "color":
            value = np.concatenate((srgb(rgb("Combined") / coverage), alpha), axis=2)
        elif kind == "normal":
            value = rgb("Normal", "XYZ")
            value = unit(value)
            if job["normal_space"] == "camera":
                value = value @ np.asarray(rotation)
            value = value * .5 + .5
        elif kind == "tangent":
            value = unit(rgb("tangent") / coverage * 2 - 1) * .5 + .5
        elif kind == "depth":
            near, far = camera["depth_range"]
            z = (data["Depth.Z"] - near) / max(far - near, 1.e-8)
            value = np.rint(z.clip(0, 1) * 65535).astype(np.uint16)
        elif kind == "ao":
            value = rgb("Ambient Occlusion") / coverage
        elif kind == "orm":
            value = rgb("orm") / coverage
            value[:, :, 0] = data["Ambient Occlusion.R"] / coverage[:, :, 0]
        elif kind in ("albedo", "emissive"):
            value = srgb(rgb("Emission" if kind == "emissive" else "albedo") / coverage)
        elif kind == "id":
            ids = data["Object Index.X"].astype(np.uint16)
            value = np.stack((ids & 255, ids >> 8, np.zeros_like(ids)), axis=2).astype(np.uint8)
        elif kind == "shadow":
            black = np.zeros((*mask.shape, 4), dtype=np.float32)
            black[:, :, 3] = 1 - rgb("Shadow Catcher").mean(axis=2)
            value = black
        if kind not in ("depth", "id"):
            value = np.rint(value.clip(0, 1) * 255).astype(np.uint8)
        if kind != "shadow":
            value[~mask] = 0
        result[name] = value
    return result
