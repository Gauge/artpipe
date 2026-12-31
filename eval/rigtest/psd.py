"""Read flattened RGB paint layers from a version-1 PSD without an art application."""

from dataclasses import dataclass
import struct

import numpy as np
from PIL import Image, ImageChops

from stack import Layer, Stack, read_json, resize, semantic, stand_in_normal


BLENDS = {b"norm": "normal", b"mul ": "multiply", b"lddg": "add", b"scrn": "screen"}


@dataclass
class LayerRecord:
    name: str
    box: tuple
    channels: list
    blend: str
    opacity: float
    visible: bool


def read(fp, count):
    payload = fp.read(count)
    if len(payload) != count:
        raise ValueError("Truncated PSD")
    return payload


def unpack(fp, fmt):
    layout = struct.Struct(">" + fmt)
    return layout.unpack(read(fp, layout.size))


def read_planes(fp, size, channel_count, keep):
    compression, = unpack(fp, "H")
    if compression == 0:
        spans = [size[0] * size[1]] * channel_count
    elif compression == 1:
        rows = np.frombuffer(read(fp, size[1] * channel_count * 2), dtype=">u2")
        spans = rows.reshape(channel_count, size[1]).sum(axis=1)
    else:
        raise ValueError(f"Unsupported PSD compression {compression}; use Raw or PackBits")
    planes = []
    for index, count in enumerate(spans):
        if index >= keep:
            fp.seek(int(count), 1)
            continue
        data = read(fp, int(count))
        codec = "raw" if compression == 0 else "packbits"
        planes.append(Image.frombytes("L", size, data, codec, "L"))
    return planes


def layer_record(fp):
    top, left, bottom, right, count = unpack(fp, "iiiiH")
    channels = [unpack(fp, "hI") for _ in range(count)]
    signature, blend, opacity, clipping, flags, _ = unpack(fp, "4s4sBBBB")
    extra_size, = unpack(fp, "I")
    end = fp.tell() + extra_size
    mask_size, = unpack(fp, "I")
    fp.seek(mask_size, 1)
    ranges_size, = unpack(fp, "I")
    fp.seek(ranges_size, 1)
    name_size, = unpack(fp, "B")
    name = read(fp, name_size).decode("latin-1")
    fp.seek((-(name_size + 1)) % 4, 1)
    while fp.tell() + 12 <= end:
        tag, key, length = unpack(fp, "4s4sI")
        data_start = fp.tell()
        if tag == b"8BIM" and key == b"luni" and length >= 4:
            characters, = unpack(fp, "I")
            if characters * 2 > length - 4:
                raise ValueError(f"Invalid Unicode layer name in {name!r}")
            name = read(fp, characters * 2).decode("utf-16-be").rstrip("\0")
        if key in {b"lsct", b"lsdk"}:
            raise ValueError("PSD groups need a flattened paint-layer export")
        fp.seek(data_start + length + length % 2)
    if fp.tell() > end:
        raise ValueError(f"Invalid PSD metadata length for {name!r}")
    fp.seek(end)
    if signature != b"8BIM" or blend not in BLENDS or mask_size or clipping or ranges_size:
        raise ValueError(f"Unsupported PSD blend, mask, or clipping on {name!r}")
    return LayerRecord(name, (left, top, right, bottom), channels, BLENDS[blend], opacity / 255, not flags & 2)


def layer_pixels(fp, layer):
    left, top, right, bottom = layer.box
    size = (right - left, bottom - top)
    planes = {}
    for channel, length in layer.channels:
        start = fp.tell()
        if layer.visible and min(size) > 0 and channel in {-1, 0, 1, 2}:
            planes[channel], = read_planes(fp, size, 1, 1)
            if fp.tell() > start + length:
                raise ValueError(f"Invalid PSD channel length in {layer.name!r}")
        fp.seek(start + length)
    if not layer.visible or min(size) <= 0:
        return None
    if not {0, 1, 2} <= planes.keys():
        raise ValueError(f"Missing RGB channels in PSD layer {layer.name!r}")
    alpha = planes.get(-1) or Image.new("L", size, 255)
    return Image.merge("RGBA", (planes[0], planes[1], planes[2], alpha))


def mark_artist_overlaps(stack):
    coverage = Image.new("L", stack.size)
    for layer in reversed(stack.layers):
        if layer.role == "effect" or layer.blend != "normal":
            continue
        x, y = layer.origin
        box = (x, y, x + layer.image.width, y + layer.image.height)
        upper = coverage.crop(box)
        # The renderer applies the leaf alpha when it counts current visibility.
        layer.completion_mask = upper.point(lambda value: 255 if value >= 192 else 0)
        alpha = layer.image.getchannel("A").point(lambda value: round(value * layer.opacity))
        coverage.paste(ImageChops.lighter(upper, alpha), (x, y))


def load_psd(path, max_size, binding_path=None):
    spec = read_json(binding_path) if binding_path else {}
    bindings = spec.get("layers", {})
    with path.open("rb") as fp:
        magic, version, channels, height, width, bits, color_mode = unpack(fp, "4sH6xHIIHH")
        if (magic, version, bits, color_mode) != (b"8BPS", 1, 8, 3) or channels < 3:
            raise ValueError("Expected a version-1 RGB 8-bit PSD")
        for _ in range(2):
            block_size, = unpack(fp, "I")
            fp.seek(block_size, 1)
        mask_section, = unpack(fp, "I")
        merged_offset = fp.tell() + mask_section
        layer_size, layer_count = unpack(fp, "Ih")
        if not layer_size or not layer_count:
            raise ValueError("PSD contains no paint layers")
        records = [layer_record(fp) for _ in range(abs(layer_count))]
        fit = min(1, max_size / max(width, height)) if max_size else 1
        size = (max(1, round(width * fit)), max(1, round(height * fit)))
        sx, sy = size[0] / width, size[1] / height
        stack = Stack(size, [], artist_key=bool(spec.get("artist_key")), title=spec.get("title", path.stem))
        for index, record in enumerate(records):
            rgba = layer_pixels(fp, record)
            if rgba is None:
                continue
            left, top, right, bottom = record.box
            x, y = round(left * sx), round(top * sy)
            rgba = resize(rgba, (max(1, round(right * sx) - x), max(1, round(bottom * sy) - y)))
            box = rgba.getbbox()
            if not box:
                continue
            rgba = rgba.crop(box)
            binding = bindings.get(record.name, {})
            pivot = binding.get("pivot") or ((left + right) / 2, (top + bottom) / 2)
            words = semantic(record.name)
            role = binding.get("role") or ("effect" if words & {"shadow", "light", "ligth"} else "part")
            stack.layers.append(Layer(
                record.name, role, (pivot[0] * sx, pivot[1] * sy), binding.get("parent"),
                (x + box[0], y + box[1]), rgba, record.blend, record.opacity, (index + 1) / (len(records) + 1),
                stand_in_normal(rgba) if role != "effect" else None,
                pivot_source="authored rig hint" if "pivot" in binding else "centre",
                motion=binding.get("motion"),
            ))
        fp.seek(merged_offset)
        has_alpha = layer_count < 0 and channels >= 4
        source_planes = read_planes(fp, (width, height), channels, 4 if has_alpha else 3)
        stack.source = resize(Image.merge("RGBA" if has_alpha else "RGB", source_planes).convert("RGBA"), size)

    if spec.get("order") == "front to back":
        stack.layers.reverse()
        for layer in stack.layers:
            layer.depth = 1 - layer.depth
    names = {layer.name for layer in stack.layers}
    if len(names) != len(stack.layers) or set(bindings) - names:
        raise ValueError("Duplicate PSD names or bindings that do not reference a visible paint layer")
    if stack.artist_key:
        mark_artist_overlaps(stack)
        notice = path.with_name("NOTICE.md")
        stack.credit = notice.read_text(encoding="utf-8").strip() if notice.is_file() else ""
        stack.notes.append("Completion tint marks artist-drawn pixels overlapped by another paint layer at rest.")
    stack.notes.append("The PSD provides paint layers. The rig supplies joint hints and stand-in normals.")
    return stack
