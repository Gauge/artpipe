"""Read standalone PNG/JSON layer stacks into cropped working buffers."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


@dataclass
class Layer:
    name: str
    role: str
    pivot: tuple[float, float]
    parent: str | None
    origin: tuple[int, int]
    image: Image.Image
    blend: str = "normal"
    opacity: float = 1
    depth: float = 0.5
    normal: np.ndarray | None = None
    height: np.ndarray | None = None
    shading: Image.Image | None = None
    highlight: Image.Image | None = None
    completion_mask: Image.Image | None = None
    caster: str | None = None
    completed: int = 0
    pivot_source: str = ""
    group: tuple[str, ...] = ()
    motion: str | None = None


@dataclass
class Stack:
    size: tuple[int, int]
    layers: list[Layer]
    source: Image.Image | None = None
    composite: Image.Image | None = None
    light: dict = field(default_factory=dict)
    ambient: tuple = (0.35, 0.35, 0.35)
    linear_passes: bool = False
    flatlit: bool = False
    notes: list[str] = field(default_factory=list)
    artist_key: bool = False
    credit: str = ""
    title: str | None = None
    light_fit: dict = field(default_factory=dict)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def semantic(name):
    return set(re.findall(r"[a-z]+", name.lower()))


def file_ref(entry, key):
    value = entry.get(key) or entry.get("files", {}).get(key)
    if isinstance(value, dict):
        value = value.get("file") or value.get("path")
    return value


def image_file(path):
    with Image.open(path) as image:
        return image.copy()


def alpha_image(image):
    if image.mode == "RGBA" and image.getchannel("A").getextrema() != (255, 255):
        return image.getchannel("A")
    return image.convert("L")


def canvas_image(path, size, offset, mode="RGBA"):
    image = image_file(path).convert(mode)
    if image.size == size:
        return image
    canvas = Image.new(mode, size)
    canvas.paste(image, offset)
    return canvas


def resize(image, size, method=Image.Resampling.LANCZOS):
    return image if image.size == size else image.resize(size, method)


def stand_in_normal(image):
    gray = np.asarray(image.convert("L").filter(ImageFilter.GaussianBlur(2)), dtype=np.float32) / 255
    alpha = np.asarray(image.getchannel("A").filter(ImageFilter.GaussianBlur(2)), dtype=np.float32) / 255
    relief = gray * alpha * 1.4 + alpha * 4
    dy = np.diff(relief, axis=0, append=relief[-1:])
    dx = np.diff(relief, axis=1, append=relief[:, -1:])
    normal = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    return normal / np.linalg.norm(normal, axis=-1, keepdims=True)


def add_coarse_parents(layers, notes):
    """Coarse parts exports can contain pivots with no hierarchy at all."""
    body = next((layer.name for layer in layers if layer.role == "figure"), None)
    anchors = {}
    for layer in layers:
        words = semantic(layer.name)
        if words & {"head", "face"}:
            anchors["head"] = layer.name
        if "arm" in words:
            for side in words & {"left", "right", "l", "r"}:
                anchors[side] = layer.name
    inferred = 0
    for layer in layers:
        if layer.parent or layer.role not in {"part", "character_part"}:
            continue
        words = semantic(layer.name)
        parent = body
        if "hair" in words:
            parent = anchors.get("head", body)
        if "hand" in words:
            parent = next((anchors[side] for side in sorted(words) if side in anchors and side != "head"), body)
        if parent and parent != layer.name:
            layer.parent = parent
            inferred += 1
    if inferred:
        notes.append(f"Inferred {inferred} parent links for the coarse parts. Exported pivot positions were retained.")


def load_stack(root, max_size=640):
    root = Path(root)
    flat = read_json(root / "flatlit.json") if (root / "flatlit.json").is_file() else None
    if flat is not None and flat.get("schema") != "artpipe.flatlit/1":
        raise ValueError(f"Unsupported flatlit schema {flat.get('schema')!r}")
    parts_path = next((root / path for path in ("parts.json", "parts_export/parts.json")
                       if (root / path).is_file()), None)
    parts = read_json(parts_path) if parts_path else {}
    layerset = read_json(root / "layerset.json") if (root / "layerset.json").is_file() else {}
    parts_by_name = {part["name"]: part for part in parts.get("parts", [])}
    plates = layerset.get("layers", [])
    plates_by_name = {plate["name"]: plate for plate in plates}
    entries = flat["layers"] if flat else plates or parts.get("parts", [])
    if not entries:
        raise ValueError(f"No layers in {root}")
    if not flat:
        entries = sorted(entries, key=lambda entry: entry.get("draw_order", entry.get("z", 0)))

    def reference(key, fallback):
        path = root / (file_ref(flat or {}, key) or fallback)
        return image_file(path).convert("RGBA") if path.is_file() else None

    source = reference("source", "source.png")
    composite = reference("composite", "composite.png")
    if composite is None and not flat and (root / "recomposite.png").is_file():
        composite = reference("composite", "recomposite.png")
    canvas = (flat or {}).get("canvas") or layerset.get("canvas") or parts.get("canvas")
    if isinstance(canvas, dict):
        full_size = (canvas["width"], canvas["height"])
    elif canvas:
        full_size = tuple(canvas)
    elif source or composite:
        full_size = (source or composite).size
    else:
        full_size = (layerset["width"], layerset["height"])
    scale = min(1, max_size / max(full_size)) if max_size else 1
    size = tuple(max(1, round(dimension * scale)) for dimension in full_size)
    sx, sy = (a / b for a, b in zip(size, full_size))
    lighting = (flat or {}).get("light") or (flat or {}).get("lighting", {})
    light = (flat or {}).get("key_light") or lighting.get("key") or lighting.get("key_light") or {}
    ambient = (flat or {}).get("ambient_color") or (flat or {}).get("ambient_colour") or lighting.get("ambient")
    if isinstance(ambient, dict):
        ambient = ambient.get("color") or ambient.get("colour")
    conventions = (flat or {}).get("conventions", {})
    stack = Stack(size, [], resize(source, size) if source else None,
                  resize(composite, size) if composite else None,
                  light, ambient or (0.35, 0.35, 0.35),
                  conventions.get("pass_arithmetic") == "linear" if isinstance(conventions, dict) else False,
                  flat is not None, light_fit=lighting.get("fit", {}))

    def legacy_paths(name, meta):
        completed = sorted((root / "completed").glob("*.png"))
        original = sorted((root / "layers").glob("*.png"))
        def find(paths):
            return next((path for path in paths if re.sub(r"^\d+_", "", path.stem) == name), None)
        ref = file_ref(meta, "image") or file_ref(meta, "file") or file_ref(meta, "path")
        if not ref and name in parts_by_name:
            ref = file_ref(parts_by_name[name], "image")
        original_path = find(original)
        completed_path = find(completed)
        candidates = [completed_path, root / ref if ref else None,
                      parts_path.parent / ref if parts_path and ref else None, original_path]
        return next((path for path in candidates if path and path.is_file()), None), original_path if completed_path else None

    def load_layer(entry, rank, count, is_shadow=False):
        name = entry.get("name") or Path(file_ref(entry, "file") or file_ref(entry, "image")).stem
        meta = {**plates_by_name.get(name, {}), **parts_by_name.get(name, {}), **entry}
        if not meta.get("visible", True):
            return
        role = "shadow" if is_shadow else meta.get("role", "element")
        pivot = meta.get("pivot") or meta.get("pivot_hint") or {}
        bbox = meta.get("bbox") or (0, 0, *full_size)
        if isinstance(bbox, dict):
            bbox = (bbox["x"], bbox["y"], bbox["x"] + bbox["width"], bbox["y"] + bbox["height"])
        x, y = meta.get("x", bbox[0]), meta.get("y", bbox[1])
        width = meta.get("width", bbox[2] - bbox[0])
        height = meta.get("height", bbox[3] - bbox[1])
        if isinstance(pivot, (list, tuple)):
            pivot = dict(zip(("x", "y"), pivot))
        parent = pivot.get("parent", meta.get("parent"))
        original = None
        if is_shadow:
            ref = file_ref(entry, "file") or file_ref(entry, "image") or file_ref(entry, "path")
            path = root / ref
        elif flat:
            path = root / (file_ref(entry, "albedo") or f"{name}.albedo.png")
            ref = file_ref(entry, "original")
            original = root / ref if ref else None
        else:
            path, original = legacy_paths(name, meta)
        if not path:
            raise ValueError(f"No image for layer {name!r}")
        rgba = canvas_image(path, full_size, (x, y))
        if flat and not is_shadow:
            mask = alpha_image(image_file(root / (file_ref(entry, "mask") or f"{name}.mask.png")))
            if mask.size != full_size:
                raise ValueError(f"{name} mask has size {mask.size}, expected {full_size}")
            disagreement = np.mean(np.abs(np.asarray(mask, dtype=np.int16) - np.asarray(rgba.getchannel("A"))))
            if disagreement > 1:
                stack.notes.append(f"{name} mask and albedo alpha disagree by {disagreement:.1f}/255 on average.")
            rgba.putalpha(mask)
        working = resize(rgba, size)
        bounds = working.getbbox()
        if not bounds:
            stack.notes.append(f"Empty layer {name}.")
            return
        working = working.crop(bounds)
        depth = (rank + 1) / (count + 1)
        group = meta.get("group") or ()
        blend = "multiply" if is_shadow else meta.get("blend") or ("multiply" if role == "shadow" else "normal")
        if isinstance(blend, dict):
            blend = blend.get("albedo", "normal")
        layer = Layer(name, role, (pivot.get("x", x + width / 2) * sx, pivot.get("y", y + height / 2) * sy),
                      parent, bounds[:2], working, blend, float(meta.get("opacity", 1)), depth, caster=entry.get("caster"),
                      completed=int(meta.get("completed_pixels", 0)), pivot_source=pivot.get("source", "centre"),
                      group=(group,) if isinstance(group, str) else tuple(group))
        completion_ref = file_ref(meta, "completed")
        if completion_ref and (root / completion_ref).is_file():
            mask = canvas_image(root / completion_ref, full_size, (x, y), "L")
            layer.completion_mask = resize(mask, size).crop(bounds)
        elif original:
            original_image = canvas_image(original, full_size, (x, y))
            # Compare before resizing so antialiasing does not spread the changed region.
            original_rgb = np.asarray(original_image.convert("RGB"), dtype=np.int16)
            completed_rgb = np.asarray(rgba.convert("RGB"), dtype=np.int16)
            changed_rgb = np.max(np.abs(completed_rgb - original_rgb), axis=-1) > 8
            added_alpha = np.asarray(rgba.getchannel("A"), dtype=np.int16) > np.asarray(original_image.getchannel("A"))
            changed = Image.fromarray((changed_rgb | added_alpha).astype(np.uint8) * 255)
            layer.completion_mask = resize(changed, size).crop(bounds)
        if flat and not is_shadow:
            def read_pass(key):
                image = image_file(root / (file_ref(entry, key) or f"{name}.{key}.png"))
                if image.size != full_size:
                    raise ValueError(f"{name} {key} has size {image.size}, expected {full_size}")
                return image

            layer.shading = resize(read_pass("shading").convert("RGB"), size).crop(bounds)
            layer.highlight = resize(read_pass("highlight").convert("RGB"), size).crop(bounds)
            normal = np.asarray(resize(read_pass("normal").convert("RGB"), size).crop(bounds), dtype=np.float32)
            normal = normal / 127.5 - 1
            layer.normal = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
            depth_image = read_pass("depth")
            if depth_image.mode not in {"I;16", "I;16L", "I;16B", "I"}:
                raise ValueError(f"{name} depth must be a 16-bit grayscale PNG")
            depth_image = Image.fromarray(np.asarray(depth_image, dtype=np.float32) / 65535)
            layer.height = np.asarray(resize(depth_image, size, Image.Resampling.BILINEAR).crop(bounds))
            layer.depth = float(np.average(layer.height, weights=np.asarray(working.getchannel("A"))))
        elif role != "shadow":
            layer.normal = stand_in_normal(working)
        stack.layers.append(layer)

    for rank, entry in enumerate(entries):
        load_layer(entry, rank, len(entries))
    if flat:
        z_by_name = {row["name"]: row.get("z", row.get("draw_order", index)) for index, row in enumerate(entries)}
        for entry in flat.get("shadows", []):
            existing = len(stack.layers)
            load_layer(entry, 0, len(entries), is_shadow=True)
            if len(stack.layers) > existing:
                shadow = stack.layers.pop()
                index = next((i for i, layer in enumerate(stack.layers) if layer.name == shadow.caster), len(stack.layers))
                if "draw_order" in entry:
                    index = max(0, min(len(stack.layers), int(entry["draw_order"])))
                elif "z" in entry:
                    index = next((i for i, layer in enumerate(stack.layers)
                                  if z_by_name[layer.name] >= entry["z"]), len(stack.layers))
                z_by_name[shadow.name] = entry.get("z", index)
                stack.layers.insert(index, shadow)
    else:
        stack.notes.append("Legacy RGB retains source lighting. Luminance and edge normals are stand-ins.")
    if not any(layer.parent for layer in stack.layers):
        add_coarse_parents(stack.layers, stack.notes)
    names = [layer.name for layer in stack.layers]
    if len(names) != len(set(names)):
        raise ValueError("Layer names must be unique")
    return stack
