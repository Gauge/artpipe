"""Pure-Python Photoshop PSD (version 1) writer and reader for layered RGBA art.

Writes what the PSD imports of 2D rigging tools accept (Live2D directly, Spine through its PSD scripts): RGB, 8 bits per channel, an embedded sRGB profile, one
raster per layer with a transparency channel, folders as section dividers, Normal/Multiply/Linear Dodge
blends, no layer masks, no clipping. Layer channels use PackBits (RLE) or raw rows, stored R, G, B then
transparency, each an even number of bytes (some readers assume both); the merged image is the composite. Names are stored as a Pascal string (ASCII fallback) and as Unicode (`luni`).

`read` parses the files this module writes and ordinary layered PSDs with RGB 8-bit raster layers:
it returns the canvas, the flat layer list with group paths, and the merged image.
"""

from __future__ import annotations

from pathlib import Path
import struct

BLEND_KEYS = {"normal": b"norm", "multiply": b"mul ", "add": b"lddg", "screen": b"scrn"}
BLEND_NAMES = {v: k for k, v in BLEND_KEYS.items()}
SECTION_END = "</Layer group>"


# -- PackBits ------------------------------------------------------------------------------------
def packbits_row(row) -> bytes:
    """PackBits-encode one row of bytes (runs of 3 or more repeat, the rest literal, chunks of 128)."""
    import numpy as np

    a = np.asarray(row, dtype=np.uint8).ravel()
    n = a.size
    if n == 0:
        return b""
    starts = np.flatnonzero(np.r_[True, a[1:] != a[:-1]])
    lengths = np.diff(np.r_[starts, n])
    out = bytearray()
    data = a.tobytes()
    lit_start = None
    for s, length in zip(starts.tolist(), lengths.tolist()):
        if length >= 3:
            if lit_start is not None:
                _literal(out, data, lit_start, s)
                lit_start = None
            value = data[s]
            while length > 0:
                take = min(length, 128)
                if take == 1:
                    out += bytes((0, value))
                else:
                    out += bytes((257 - take, value))
                length -= take
        elif lit_start is None:
            lit_start = s
    if lit_start is not None:
        _literal(out, data, lit_start, n)
    return bytes(out)


def _literal(out: bytearray, data: bytes, start: int, stop: int):
    while start < stop:
        take = min(stop - start, 128)
        out.append(take - 1)
        out += data[start:start + take]
        start += take


def unpackbits(data: bytes, size: int) -> bytes:
    """Decode PackBits into exactly `size` bytes."""
    out = bytearray()
    i, n = 0, len(data)
    while len(out) < size and i < n:
        h = data[i]
        i += 1
        if h < 128:
            out += data[i:i + h + 1]
            i += h + 1
        elif h > 128:
            out += bytes((data[i],)) * (257 - h)
            i += 1
    if len(out) != size:
        raise ValueError(f"PackBits row decodes to {len(out)} bytes, expected {size}")
    return bytes(out)


def _literal_row(row, chunks: int) -> bytes:
    """Encode a row as `chunks` literal runs (valid for ceil(w/128) <= chunks <= w)."""
    data = bytes(row)
    w = len(data)
    sizes = [w // chunks + (1 if i < w % chunks else 0) for i in range(chunks)]
    out, pos = bytearray(), 0
    for size in sizes:
        out.append(size - 1)
        out += data[pos:pos + size]
        pos += size
    return bytes(out)


def _even_rows(plane, rows: list) -> list:
    """Keep the encoded channel an even number of bytes.

    Some readers (Pillow) skip a pad byte after a channel that ends on an odd file offset. Re-encoding
    the last row as literals with one more or one fewer run fixes the parity without any no-op byte.
    A one-pixel-wide channel always encodes to two bytes per row, so it is already even.
    """
    if sum(len(r) for r in rows) % 2 == 0 or plane.shape[1] < 2:
        return rows
    w = plane.shape[1]
    lo = -(-w // 128)
    tail = sum(len(r) for r in rows[:-1])
    for chunks in range(lo, w + 1):
        if (tail + w + chunks) % 2 == 0:
            return rows[:-1] + [_literal_row(plane[-1], chunks)]
    raise AssertionError("no even PackBits encoding found")


def _encode_channel(plane, compression: str) -> bytes:
    """Channel image data with its compression code; plane is (h, w) uint8. Always an even length."""
    h = plane.shape[0]
    if plane.size == 0:
        return struct.pack(">H", 0)
    if compression == "raw" and plane.size % 2 == 0:
        return struct.pack(">H", 0) + plane.tobytes()
    rows = _even_rows(plane, [packbits_row(plane[y]) for y in range(h)])
    return struct.pack(">H", 1) + struct.pack(f">{h}H", *[len(r) for r in rows]) + b"".join(rows)


# -- writer --------------------------------------------------------------------------------------
def _pascal(name: str, pad: int) -> bytes:
    raw = name.encode("ascii", "replace")[:255]
    body = bytes((len(raw),)) + raw
    return body + b"\0" * (-len(body) % pad)


def _block(key: bytes, data: bytes) -> bytes:
    data = data + b"\0" * (-len(data) % 2)
    return b"8BIM" + key + struct.pack(">I", len(data)) + data


def _luni(name: str) -> bytes:
    enc = name.encode("utf-16-be")
    return _block(b"luni", struct.pack(">I", len(enc) // 2) + enc)


def _record(name, bounds, channels, blend, opacity, hidden, extra_blocks, layer_id):
    top, left, bottom, right = bounds
    out = struct.pack(">4i", top, left, bottom, right)
    out += struct.pack(">H", len(channels))
    for cid, blob in channels:
        out += struct.pack(">hI", cid, len(blob))
    flags = 0x08 | (0x02 if hidden else 0)
    out += b"8BIM" + BLEND_KEYS[blend] + struct.pack(">BBBB", int(round(opacity * 255)), 0, flags, 0)
    extra = struct.pack(">I", 0)                      # no layer mask
    extra += struct.pack(">I", 0)                     # no blending ranges
    extra += _pascal(name, 4)
    extra += _luni(name) + _block(b"lyid", struct.pack(">I", layer_id)) + b"".join(extra_blocks)
    return out + struct.pack(">I", len(extra)) + extra


def _srgb_icc() -> bytes:
    from PIL import ImageCms

    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def write(path, width, height, layers, merged, *, compression="rle", icc=True) -> Path:
    """Write a PSD.

    layers: back-to-front list of dicts {name, rgba (H, W, 4) uint8 full canvas, group (tuple of folder
    names, outermost first), blend, opacity, visible}. merged: (H, W, 4) or (H, W, 3) uint8 composite.
    Layers are stored cropped to their alpha bounds, which keeps them aligned on import.
    """
    import numpy as np

    if compression not in ("rle", "raw"):
        raise ValueError("compression must be rle or raw")
    width, height = int(width), int(height)
    if not (1 <= width <= 30000 and 1 <= height <= 30000):
        raise ValueError("PSD canvas must be 1..30000 px per side")
    records, data = [], []
    open_groups: list[str] = []
    next_id = [1]

    def new_id():
        next_id[0] += 1
        return next_id[0] - 1

    def folder_marker(name, kind):
        # Folder records carry four empty channels so readers that expect RGBA find them.
        chans = [(cid, struct.pack(">H", 0)) for cid in (0, 1, 2, -1)]
        block = _block(b"lsct", struct.pack(">I", kind) + (b"8BIM" + b"pass" if kind != 3 else b""))
        records.append(_record(name, (0, 0, 0, 0), chans, "normal", 1.0, False, [block], new_id()))
        data.append(b"".join(blob for _, blob in chans))

    # PSD stores records bottom-up; a folder opens with an end marker and closes with its header above.
    def close_to(depth):
        while len(open_groups) > depth:
            folder_marker(open_groups.pop(), 1)

    for layer in layers:
        rgba = np.asarray(layer["rgba"], dtype=np.uint8)
        if rgba.shape != (height, width, 4):
            raise ValueError(f"layer {layer['name']!r} must be full canvas {(height, width, 4)}")
        group = list(layer.get("group") or ())
        common = 0
        while common < min(len(group), len(open_groups)) and group[common] == open_groups[common]:
            common += 1
        close_to(common)
        for g in group[common:]:
            folder_marker(SECTION_END, 3)
            open_groups.append(g)
        ys, xs = np.nonzero(rgba[:, :, 3])
        if len(xs):
            top, left, bottom, right = int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1
        else:
            top = left = bottom = right = 0
        crop = rgba[top:bottom, left:right]
        chans = [(cid, _encode_channel(np.ascontiguousarray(crop[:, :, ch]), compression))
                 for cid, ch in ((0, 0), (1, 1), (2, 2), (-1, 3))]
        blend = layer.get("blend", "normal")
        if blend not in BLEND_KEYS:
            raise ValueError(f"blend {blend!r} has no PSD key")
        records.append(_record(layer["name"], (top, left, bottom, right), chans, blend,
                               float(layer.get("opacity", 1.0)), not layer.get("visible", True), [], new_id()))
        data.append(b"".join(blob for _, blob in chans))
    close_to(0)

    layer_info = struct.pack(">h", -len(records)) + b"".join(records) + b"".join(data)
    layer_info += b"\0" * (-len(layer_info) % 4)
    lm = struct.pack(">I", len(layer_info)) + layer_info + struct.pack(">I", 0)

    resources = b""
    if icc:
        profile = _srgb_icc()
        resources += b"8BIM" + struct.pack(">H", 1039) + b"\0\0" + struct.pack(">I", len(profile)) + profile
        resources += b"\0" * (len(profile) % 2)

    merged = np.asarray(merged, dtype=np.uint8)
    if merged.ndim == 3 and merged.shape[2] == 3:
        merged = np.dstack([merged, np.full(merged.shape[:2], 255, np.uint8)])
    if merged.shape != (height, width, 4):
        raise ValueError("merged image must match the canvas")
    planes = [np.ascontiguousarray(merged[:, :, c]) for c in range(4)]
    if compression == "raw":
        image = struct.pack(">H", 0) + b"".join(p.tobytes() for p in planes)
    else:
        rows = [packbits_row(p[y]) for p in planes for y in range(height)]
        image = struct.pack(">H", 1) + struct.pack(f">{len(rows)}H", *[len(r) for r in rows]) + b"".join(rows)

    header = b"8BPS" + struct.pack(">H6sHIIHH", 1, b"\0" * 6, 4, height, width, 8, 3)
    blob = (header + struct.pack(">I", 0) + struct.pack(">I", len(resources)) + resources
            + struct.pack(">I", len(lm)) + lm + image)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return path


def write_layerset(layerset, path, *, compression="rle", icc=True, rest_layers=None) -> Path:
    """Export an `artpipe.layerset/1` LayerSet as a PSD in its draw order."""
    composite = layerset.composite()
    layerset = layerset.one_rest_layer() if rest_layers is None else rest_layers
    folders = layerset.folders()
    layers = [{"name": layerset.export_label(layer), "rgba": layer.rgba, "group": folders[layer.name], "blend": layer.blend,
               "opacity": layer.opacity, "visible": layer.visible} for layer in layerset.ordered()]
    return write(path, layerset.width, layerset.height, layers, composite,
                 compression=compression, icc=icc)


# -- reader --------------------------------------------------------------------------------------
class _Buf:
    def __init__(self, data: bytes, pos: int = 0):
        self.data, self.pos = data, pos

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise ValueError("PSD is truncated")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt: str):
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(size))


def _decode_channel(buf: _Buf, length: int, h: int, w: int):
    import numpy as np

    end = buf.pos + length
    (comp,) = buf.unpack(">H")
    if h == 0 or w == 0:
        buf.pos = end
        return np.zeros((h, w), np.uint8)
    if comp == 0:
        plane = np.frombuffer(buf.take(h * w), np.uint8).reshape(h, w)
    elif comp == 1:
        counts = buf.unpack(f">{h}H")
        rows = [unpackbits(buf.take(c), w) for c in counts]
        plane = np.frombuffer(b"".join(rows), np.uint8).reshape(h, w)
    else:
        raise ValueError(f"unsupported PSD channel compression {comp}")
    buf.pos = end
    return plane


def read(path) -> dict:
    """Parse a PSD: {width, height, icc, layers: [{name, group, bounds, rgba, blend, opacity, visible}], merged}.

    Layer rgba is full canvas. Layers are listed back to front, folders resolved into `group` paths.
    """
    import numpy as np

    data = Path(path).read_bytes()
    buf = _Buf(data)
    sig, version, _, channels, height, width, depth, mode = buf.unpack(">4sH6sHIIHH")
    if sig != b"8BPS" or version != 1:
        raise ValueError("not a version-1 PSD")
    if depth != 8 or mode != 3:
        raise ValueError(f"only 8-bit RGB PSDs are supported (depth {depth}, mode {mode})")
    (cm_len,) = buf.unpack(">I")
    buf.take(cm_len)
    (res_len,) = buf.unpack(">I")
    res_end = buf.pos + res_len
    icc = None
    while buf.pos + 12 <= res_end:
        if buf.take(4) != b"8BIM":
            break
        (rid,) = buf.unpack(">H")
        (nlen,) = buf.unpack(">B")
        buf.take(nlen + ((nlen + 1) % 2))
        (size,) = buf.unpack(">I")
        payload = buf.take(size)
        buf.take(size % 2)
        if rid == 1039:
            icc = payload
    buf.pos = res_end
    (lm_len,) = buf.unpack(">I")
    lm_end = buf.pos + lm_len
    layers = []
    if lm_len:
        (li_len,) = buf.unpack(">I")
        li_end = buf.pos + li_len
        if li_len:
            (count,) = buf.unpack(">h")
            count = abs(count)
            recs = []
            for _ in range(count):
                top, left, bottom, right = buf.unpack(">4i")
                (nch,) = buf.unpack(">H")
                chans = [buf.unpack(">hI") for _ in range(nch)]
                sig2, key, opacity, clip, flags, _ = buf.unpack(">4s4sBBBB")
                if sig2 != b"8BIM":
                    raise ValueError("bad blend mode signature")
                (extra_len,) = buf.unpack(">I")
                extra_end = buf.pos + extra_len
                (mask_len,) = buf.unpack(">I")
                buf.take(mask_len)
                (ranges_len,) = buf.unpack(">I")
                buf.take(ranges_len)
                (plen,) = buf.unpack(">B")
                name = buf.take(plen).decode("latin-1")
                buf.take(-(plen + 1) % 4)
                section = None
                while buf.pos + 12 <= extra_end:
                    bsig = buf.take(4)
                    if bsig not in (b"8BIM", b"8B64"):
                        break
                    bkey = buf.take(4)
                    (blen,) = buf.unpack(">I")
                    payload = buf.take(blen)
                    if bkey == b"luni":
                        (nchars,) = struct.unpack(">I", payload[:4])
                        name = payload[4:4 + 2 * nchars].decode("utf-16-be")
                    elif bkey in (b"lsct", b"lsdk"):
                        (section,) = struct.unpack(">I", payload[:4])
                buf.pos = extra_end
                recs.append(dict(name=name, bounds=(top, left, bottom, right), chans=chans,
                                 blend=BLEND_NAMES.get(key, key.decode("latin-1")), opacity=opacity / 255.0,
                                 clipping=clip, visible=not (flags & 0x02), section=section))
            for rec in recs:
                top, left, bottom, right = rec["bounds"]
                h, w = max(0, bottom - top), max(0, right - left)
                planes = {}
                for cid, length in rec["chans"]:
                    planes[cid] = _decode_channel(buf, length, h, w)
                rec["planes"] = planes
            buf.pos = li_end
            stack: list[str] = []
            for rec in recs:
                if rec["section"] == 3:
                    stack.append(None)          # placeholder until the folder header names it
                    continue
                if rec["section"] in (1, 2):
                    # Header closes the innermost open folder; earlier layers learn its name.
                    depth = len(stack)
                    for row in layers:
                        if len(row["_open"]) >= depth and row["_open"][depth - 1] is None:
                            row["_open"][depth - 1] = rec["name"]
                    stack.pop()
                    continue
                top, left, bottom, right = rec["bounds"]
                rgba = np.zeros((height, width, 4), np.uint8)
                p = rec["planes"]
                t, l = max(top, 0), max(left, 0)
                b, r = min(bottom, height), min(right, width)
                if b > t and r > l:
                    sl = (slice(t - top, b - top), slice(l - left, r - left))
                    for ch, cid in enumerate((0, 1, 2)):
                        if cid in p:
                            rgba[t:b, l:r, ch] = p[cid][sl]
                    rgba[t:b, l:r, 3] = p[-1][sl] if -1 in p else 255
                layers.append(dict(name=rec["name"], bounds=rec["bounds"], rgba=rgba, blend=rec["blend"],
                                   opacity=rec["opacity"], visible=rec["visible"], clipping=rec["clipping"],
                                   _open=list(stack)))
            for row in layers:
                row["group"] = tuple(g for g in row.pop("_open") if g is not None)
    buf.pos = lm_end
    (comp,) = buf.unpack(">H")
    if comp == 0:
        flat = np.frombuffer(buf.take(channels * height * width), np.uint8).reshape(channels, height, width)
    elif comp == 1:
        counts = buf.unpack(f">{channels * height}H")
        rows = [unpackbits(buf.take(c), width) for c in counts]
        flat = np.frombuffer(b"".join(rows), np.uint8).reshape(channels, height, width)
    else:
        raise ValueError(f"unsupported merged compression {comp}")
    merged = np.moveaxis(flat, 0, -1)
    return {"width": width, "height": height, "channels": channels, "icc": icc, "layers": layers,
            "merged": np.ascontiguousarray(merged)}
