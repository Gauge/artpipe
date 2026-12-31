"""CPU tangent-space normal map derivation from height or luminance heuristic PNGs."""

import json
import math
from pathlib import Path


FIELDS = "input depth form strength convention kernel invert tileable preview quantize ktx2 image_formats"
REQUIRED = "input"

CONVENTIONS = ("opengl", "directx")
KERNELS = ("scharr", "sobel")
_ALLOWED_KEYS = frozenset(FIELDS.split()) | {"id", "kind", "seed"}


def _parse(job):
    if not isinstance(job, dict):
        raise ValueError("normalmap job must be a mapping")
    extras = sorted(set(job) - _ALLOWED_KEYS)
    if extras:
        raise ValueError(f"unsupported normalmap keys: {extras}")

    strength = job.get("strength", 2.0)
    if (
        isinstance(strength, bool)
        or not isinstance(strength, (int, float))
        or not math.isfinite(strength)
        or strength < 0
    ):
        raise ValueError("strength must be a finite number >= 0")

    form = job.get("form", 1.0)
    if isinstance(form, bool) or not isinstance(form, (int, float)) or not 0 <= form <= 4:
        raise ValueError("form must be a number from 0 to 4")

    convention = job.get("convention", "opengl")
    if not isinstance(convention, str) or convention not in CONVENTIONS:
        raise ValueError("convention must be 'opengl' or 'directx'")

    kernel = job.get("kernel", "scharr")
    if not isinstance(kernel, str) or kernel not in KERNELS:
        raise ValueError("kernel must be 'scharr' or 'sobel'")

    invert = job.get("invert", False)
    if not isinstance(invert, bool):
        raise ValueError("invert must be a boolean")

    tileable = job.get("tileable", True)
    if not isinstance(tileable, bool):
        raise ValueError("tileable must be a boolean")

    preview = job.get("preview", True)
    if not isinstance(preview, bool):
        raise ValueError("preview must be a boolean")

    steps = job.get("quantize", 0)
    if type(steps) is not int or not 0 <= steps <= 127:
        raise ValueError("quantize must be an integer in 0..127")
    if "ktx2" in job or "image_formats" in job:
        import webformats
        webformats.validate_delivery_options(job)

    return {
        "strength": float(strength),
        "form": float(form),
        "convention": convention,
        "kernel": kernel,
        "invert": invert,
        "tileable": tileable,
        "preview": preview,
        "quantize": steps,
    }


def validate(job):
    """Lightweight preflight parameter check; paths/references are checked by core."""
    _parse(job)


def luminance(rgb):
    """Rec.709 weights for normalized RGB arrays, independent of alpha."""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def load_height(path):
    """Load an image into a float64 height field in [0, 1].

    Grayscale and 16-bit PNGs are read directly as linear height values.
    Color RGB/RGBA/palette images fall back to a Rec.709 luminance heuristic,
    which is not a physical PBR height reconstruction.
    """
    import numpy as np
    from PIL import Image
    with Image.open(path) as img:
        mode = img.mode
        w, h = img.size
        if min(w, h) < 3:
            raise ValueError("height image must be at least 3x3 pixels")

        if mode == "L":
            arr = np.asarray(img, dtype=np.float64) / 255.0
            height_source = "grayscale"
        elif mode == "LA":
            arr = np.asarray(img.getchannel("L"), dtype=np.float64) / 255.0
            height_source = "grayscale"
        elif mode == "1":
            arr = np.asarray(img.convert("L"), dtype=np.float64) / 255.0
            height_source = "grayscale"
        elif mode.startswith("I;16"):
            arr = np.asarray(img, dtype=np.float64) / 65535.0
            height_source = "grayscale"
        elif mode == "I":
            raw = np.asarray(img, dtype=np.float64)
            if raw.min() < 0.0 or raw.max() > 65535.0:
                raise ValueError("integer height image values must lie in [0, 65535]")
            arr = raw / 65535.0
            height_source = "grayscale"
        elif mode == "F":
            raw = np.asarray(img, dtype=np.float64)
            if not np.all(np.isfinite(raw)):
                raise ValueError("float height image contains non-finite values")
            arr = np.clip(raw, 0.0, 1.0)
            height_source = "grayscale"
        else:
            rgb = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
            arr = luminance(rgb)
            height_source = "luminance_heuristic"

    return np.clip(arr, 0.0, 1.0), mode, height_source


def silhouette(path):
    """The subject of a colour picture as 0..1 coverage: its alpha, or what differs from a plain ground.

    None when the picture is filled to the edge, such as a texture."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as img:
        clear = "A" in img.getbands() or "transparency" in img.info
        if not clear and img.mode not in ("RGB", "P"):
            return None  # grayscale is height already
        rgba = np.asarray(img.convert("RGBA"), dtype=np.float32)
    if clear and rgba[..., 3].min() < 128:
        cover = rgba[..., 3] / 255
    else:
        rgb = rgba[..., :3]
        rim = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        ground = np.median(rim, axis=0)
        if (np.abs(rim - ground).max(axis=1) > 16).mean() > .1:
            return None
        cover = (np.abs(rgb - ground).max(axis=2) > 24).astype(np.float32)
    return cover if .005 < (cover > .5).mean() < .97 else None


def _resized(values, size):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.fromarray(np.asarray(values, dtype=np.float32), mode="F").resize(
        size, Image.Resampling.BICUBIC), dtype=np.float64)


def inflate_u(mask, side=192, *, border_zero=False):
    """Exact Poisson potential u inside mask (laplace(u) = -1, u = 0 at silhouette edge); h = 2*sqrt(u)."""
    import cv2, numpy as np
    from scipy import ndimage, sparse
    from scipy.sparse.linalg import spsolve

    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    out = np.zeros((h, w), dtype=np.float64)
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return out
    y0, y1, x0, x1 = max(int(ys.min()) - 2, 0), min(int(ys.max()) + 3, h), max(int(xs.min()) - 2, 0), min(int(xs.max()) + 3, w)
    crop = mask[y0:y1, x0:x1]
    ch, cw = crop.shape
    s = min(1.0, side / max(ch, cw))
    sh, sw = max(3, round(ch * s)), max(3, round(cw * s))
    small = cv2.resize(crop.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA if sw * sh < cw * ch else cv2.INTER_LINEAR) > 0.5
    n = int(small.sum())
    if n < 4:
        return out
    index = np.full((sh, sw), -1)
    index[small] = np.arange(n)
    yy, xx = np.nonzero(small)
    diag, rows, cols = np.zeros(n), [], []
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        ny, nx = yy + dy, xx + dx
        inside = (ny >= 0) & (ny < sh) & (nx >= 0) & (nx < sw)
        diag += 1.0 if border_zero else ~(((ny < 0) & (y0 == 0)) | ((ny >= sh) & (y1 == h)) | ((nx < 0) & (x0 == 0)) | ((nx >= sw) & (x1 == w)))
        near = np.where(inside, index[np.clip(ny, 0, sh - 1), np.clip(nx, 0, sw - 1)], -1)
        rows.append(np.nonzero(near >= 0)[0])
        cols.append(near[near >= 0])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    system = sparse.csc_matrix((np.full(len(rows), -1.0), (rows, cols)), (n, n)) + sparse.diags(diag + 1e-5, format="csc")
    u = np.zeros((sh, sw), dtype=np.float64)
    u[small] = np.maximum(spsolve(system, np.ones(n)), 0.0)
    u = np.maximum(ndimage.gaussian_filter(cv2.resize(u, (cw, ch), interpolation=cv2.INTER_CUBIC) / (s * s), 0.75 / s), 0.0)
    out[y0:y1, x0:x1] = np.where(crop, u, 0.0)
    return out


def rounded(cover, side=192):
    """Height in pixels of a soft body inside the outline via canonical `inflate_u`. A disc becomes a half ball."""
    import numpy as np

    return 2.0 * np.sqrt(inflate_u(np.asarray(cover) > 0.5, side=side, border_zero=True))


def unstepped(depth, inside):
    """Depth without the terraces of its stored grey steps, carried on past the outline.

    Smoothing moves no value by more than one step. The rim itself already mixes with the ground, so it is
    filled from the inside too."""
    import numpy as np
    h, w = depth.shape
    core = inside
    for _ in range(max(2, round(max(h, w) / 256))):
        pad = np.pad(core, 1, mode="edge")
        core = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:] & core
    if not core.any():
        core = inside
    levels = np.unique(depth[core])
    step = np.diff(levels).min() if len(levels) > 1 else 0
    share = core.astype(np.float64)
    out = np.where(core, depth, np.median(depth[core]))
    for k in (64, 32, 16, 8, 4, 2):  # blur over the subject only, wide to narrow
        shrink = max(1, max(h, w) / 1024 * k)
        size = (max(3, round(w / shrink)), max(3, round(h / shrink)))
        weight = _resized(_resized(share, size), (w, h))
        wide = _resized(_resized(out * share, size), (w, h)) / np.maximum(weight, .1)
        out = np.where(core, wide.clip(depth - step, depth + step), np.where(weight > .1, wide, out))
    return out


def form_slopes(cover, depth=None):
    """Slopes of the body inside the outline, from depth too when there is one (bright is near)."""
    import numpy as np
    inside = cover > .5
    whole = inside.all()  # depth of a full scene has no outline to round
    body = np.zeros(cover.shape) if whole else rounded(cover)
    if depth is not None:
        depth = unstepped(depth, inside)
        low, high = np.percentile(depth[inside], (2, 98))
        if high - low > 1e-6:
            relief = ((depth - low) / (high - low)).clip(0, 1)
            body = body * .5 + relief * (max(body.shape) * .15 if whole else body.max())
    # Smooth away grid and 8-bit steps.
    radius = max(1, round(max(body.shape) / 160))
    values = body
    kernel = np.hanning(2 * radius + 3)[1:-1]
    kernel /= kernel.sum()
    for axis in (0, 1):
        padded = np.pad(values, [(radius, radius) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
        values = sum(k * np.take(padded, np.arange(body.shape[axis]) + i, axis) for i, k in enumerate(kernel))
    dx, dy = gradients(values, tileable=False)
    steep = np.maximum(1, np.hypot(dx, dy) / 2)  # the rim turns away, but never edge on
    return dx / steep * inside, dy / steep * inside


def gradients(height, kernel="scharr", tileable=True):
    """Compute normalized 3x3 horizontal (+col) and vertical (+row) height slopes."""
    import numpy as np
    h = np.asarray(height, dtype=np.float64)
    if h.ndim != 2 or min(h.shape) < 3:
        raise ValueError("height field must be a 2D array of at least 3x3")
    if not np.all(np.isfinite(h)):
        raise ValueError("height field must contain only finite values")
    if kernel == "scharr":
        w_corner, w_side, denom = 3.0, 10.0, 32.0
    elif kernel == "sobel":
        w_corner, w_side, denom = 1.0, 2.0, 8.0
    else:
        raise ValueError("kernel must be 'scharr' or 'sobel'")
    if not isinstance(tileable, bool):
        raise ValueError("tileable must be a boolean")

    pad = np.pad(h, 1, mode="wrap" if tileable else "edge")
    tl, tc, tr = pad[:-2, :-2], pad[:-2, 1:-1], pad[:-2, 2:]
    ml, mr = pad[1:-1, :-2], pad[1:-1, 2:]
    bl, bc, br = pad[2:, :-2], pad[2:, 1:-1], pad[2:, 2:]

    dx = (w_corner * (tr - tl + br - bl) + w_side * (mr - ml)) / denom
    dy = (w_corner * (bl - tl + br - tr) + w_side * (bc - tc)) / denom
    return dx, dy


def height_to_normals(
    height,
    strength=2.0,
    convention="opengl",
    kernel="scharr",
    invert=False,
    tileable=True,
):
    """Convert a 2D height field in [0, 1] into unit tangent-space normals (H, W, 3).

    Convention:
      - 'opengl':  +X right, +Y up,   +Z out (glTF 2.0, Blender, Godot, Unity)
      - 'directx': +X right, +Y down, +Z out (DirectX, Unreal Engine)
    """
    import numpy as np
    cfg = _parse(
        {
            "strength": strength,
            "convention": convention,
            "kernel": kernel,
            "invert": invert,
            "tileable": tileable,
        }
    )
    h = np.asarray(height, dtype=np.float64)
    if cfg["invert"]:
        h = 1.0 - h
    dx, dy = gradients(h, kernel=cfg["kernel"], tileable=cfg["tileable"])
    return slopes_to_normals(dx, dy, cfg["strength"], cfg["convention"])


def slopes_to_normals(dx, dy, s, convention):
    """Unit normals from height slopes toward +col and +row, multiplied by s."""
    import numpy as np
    if s == 0.0:
        out = np.zeros((*dx.shape, 3), dtype=np.float64)
        out[:, :, 2] = 1.0
        return out

    # Moving up on the image decreases row index, so dH/dy_up = -dH/drow.
    # For OpenGL (+Y up): ny = -dH/dy_up = +dH/drow.
    # For DirectX (+Y down): ny = -dH/drow.
    y_sign = 1.0 if convention == "opengl" else -1.0

    if s <= 1.0:
        vx = -dx * s
        vy = y_sign * dy * s
        inv_norm = 1.0 / np.hypot(np.hypot(vx, vy), 1.0)
        nx = vx * inv_norm
        ny = vy * inv_norm
        nz = inv_norm
    else:
        inv_s = 1.0 / s
        vx = -dx
        vy = y_sign * dy
        norm = np.hypot(np.hypot(vx, vy), inv_s)
        zero = norm == 0.0
        safe = np.where(zero, 1.0, norm)
        nx = np.where(zero, 0.0, vx / safe)
        ny = np.where(zero, 0.0, vy / safe)
        nz = np.where(zero, 1.0, inv_s / safe)

    return np.stack((nx, ny, nz), axis=-1)


def quantize_normals(normals, steps):
    """Snap each component to a signed grid and return unit facet normals."""
    import numpy as np
    if not steps:
        return normals
    snapped = np.rint(normals * steps)
    # Every unit vector has a component larger than 0.5 in magnitude.
    return snapped / np.linalg.norm(snapped, axis=-1, keepdims=True)


def encode_normals(normals):
    """Quantize unit tangent-space normals in [-1, 1] to 8-bit RGB [0, 255]."""
    import numpy as np
    arr = np.asarray(normals, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("normals must have shape (H, W, 3)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("normals must be finite")
    scaled = np.clip(arr * 0.5 + 0.5, 0.0, 1.0) * 255.0
    return np.floor(scaled + 0.5).astype(np.uint8)


def normalmap(job, dest, resolve, render):
    """Derive a tangent-space normal PNG from an input height (or luminance) PNG."""
    import numpy as np
    from PIL import Image
    del render
    cfg = _parse(job)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    src_path = resolve(job["input"])
    height, source_mode, height_source = load_height(src_path)
    dx, dy = gradients(1.0 - height if cfg["invert"] else height, cfg["kernel"], cfg["tileable"])
    # An asked-for repeat means a surface, not a subject on a plain ground.
    cover = None if not cfg["form"] or job.get("tileable") else silhouette(src_path)
    depth = None
    if "depth" in job:
        depth = load_height(resolve(job["depth"]))[0]
        if depth.shape != height.shape:
            raise ValueError("depth must have the size of input")
        if cover is None:
            cover = np.ones(height.shape)
    form = "none"
    if cover is not None and cfg["form"]:
        form = "depth" if (cover > .5).all() else "silhouette" if depth is None else "silhouette and depth"
        inside = np.pad(cover > .5, 1)
        for axis in (0, 1):  # the step to the ground is no relief of the subject
            inside &= np.roll(inside, 1, axis) & np.roll(inside, -1, axis)
        inside = inside[1:-1, 1:-1]
        body_x, body_y = form_slopes(cover, depth)
        # The default strength of 2 gives the body its own roundness.
        dx, dy = dx * inside + body_x * cfg["form"] / 2, dy * inside + body_y * cfg["form"] / 2
    normals = slopes_to_normals(dx, dy, cfg["strength"], cfg["convention"])
    rgb = encode_normals(quantize_normals(normals, cfg["quantize"]))
    out_path = dest / "normal.png"
    img = Image.fromarray(rgb, mode="RGB")
    img.save(out_path)
    if "ktx2" in job or "image_formats" in job:
        import webformats
        webformats.emit_image_companions(job, out_path, color_space="linear", normal_mode=True)

    if cfg["preview"] and cfg["tileable"]:
        thumb = img.copy()
        thumb.thumbnail((512, 512), Image.Resampling.LANCZOS)
        Image.fromarray(np.tile(np.asarray(thumb), (2, 2, 1)), mode="RGB").save(
            dest / "repeat-check.png"
        )

    h, w = height.shape
    meta = {
        "image": out_path.name,
        "size": {"w": int(w), "h": int(h)},
        "source_mode": source_mode,
        "height_source": height_source,
        "physical_pbr": False,
        "space": "tangent",
        "convention": cfg["convention"],
        "y_axis": "+Y up" if cfg["convention"] == "opengl" else "+Y down",
        "form": form,
        "strength": cfg["strength"],
        "kernel": cfg["kernel"],
        "quantize": cfg["quantize"],
        "invert": cfg["invert"],
        "tileable": cfg["tileable"],
        "note": (
            "Derived from RGB luminance as a visual relief heuristic, not physical PBR."
            if height_source == "luminance_heuristic"
            else "Derived from grayscale height values via finite-difference slopes."
        ),
    }
    (dest / "normalmap.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    return out_path
