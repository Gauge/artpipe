"""Extract, cut out and register a clip as a straight-alpha PNG sequence."""

import json
import math
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import capacity
import depth_map
import film_colour
import soft_matte


FIELDS = "input fps start end max_frames alpha gamma threshold key tolerance key_holes anchor padding loop loop_threshold"
FIELDS += " corrections correction_frames edge_radius spill clean_haze"
REQUIRED = "input"
VIDEO_FORMATS = {".mp4": "mov", ".webm": "matroska"}
DEFAULT_MAX_FRAMES = 240
ADDITIVE = ("luma", "max")
ALPHA_MODES = (*ADDITIVE, "key", "matte")
ANCHOR_DEFAULT = "centroid for additive luma/max; fixed for key/matte on equal-size frames, otherwise bottom-center"
SCHEMA = "artpipe.frames.v1"


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _playback(job):
    fps = job.get("fps", 24)
    if not _number(fps) or not 0 < fps <= 1000:
        raise ValueError("fps must be in (0,1000]")
    if "loop" in job and type(job["loop"]) is not bool:
        raise ValueError("loop must be boolean")


def validate(job):
    """Keep planning independent of FFmpeg, NumPy, Pillow and ComfyUI."""
    soft_matte.validate(job)
    _playback(job)
    start = job.get("start", 0)
    if not _number(start) or start < 0:
        raise ValueError("start must be nonnegative seconds")
    if "end" in job and (not _number(job["end"]) or job["end"] <= start):
        raise ValueError("end must be in seconds after start")
    for key, minimum in (("max_frames", 1), ("padding", 0)):
        if key in job and (type(job[key]) is not int or job[key] < minimum):
            raise ValueError(f"{key} must be an integer >= {minimum}")
    mode = job.get("alpha", "luma")
    if mode not in ALPHA_MODES:
        raise ValueError("alpha must be one of " + ", ".join(ALPHA_MODES))
    if mode not in ADDITIVE and "threshold" in job:
        raise ValueError("threshold requires luma or max")
    if mode != "luma" and "gamma" in job:
        raise ValueError("gamma requires luma")
    if mode != "key" and ("key" in job or "tolerance" in job):
        raise ValueError("key and tolerance require alpha=key")
    if mode != "key" and "key_holes" in job:
        raise ValueError("key_holes requires alpha=key")
    if "key_holes" in job and type(job["key_holes"]) is not bool:
        raise ValueError("key_holes must be boolean")
    if "clean_haze" in job:
        if type(job["clean_haze"]) is not bool:
            raise ValueError("clean_haze must be boolean")
        if mode != "matte":
            raise ValueError("clean_haze requires alpha=matte")
    if "gamma" in job and (not _number(job["gamma"]) or job["gamma"] <= 0):
        raise ValueError("gamma must be positive")
    if "key" in job and (not isinstance(job["key"], str) or not re.fullmatch("#[0-9a-fA-F]{6}", job["key"])):
        raise ValueError("key must be a #rrggbb color")
    for key in ("threshold", "tolerance", "loop_threshold"):
        if key in job and (not _number(job[key]) or not 0 <= job[key] <= 1):
            raise ValueError(f"{key} must be in 0..1")
    if "anchor" in job and job["anchor"] not in ("bottom-center", "centroid", "fixed"):
        raise ValueError("anchor must be bottom-center, centroid or fixed")


def png_sequence(directory):
    """Use the same frame order and containment checks for atlas and vid2sheet."""
    def natural(path):
        return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", path.name)]

    paths = sorted((p for p in directory.iterdir() if p.suffix.lower() == ".png" and p.is_file()), key=natural)
    root = directory.resolve()
    if any(not p.resolve().is_relative_to(root) for p in paths):
        raise ValueError("a frame points outside the selected directory")
    return paths


def directory_playback(directory, count):
    """Read only playback fields carried inside a registered PNG directory."""
    path = directory / "playback.json"
    if path.is_symlink():
        raise ValueError("Expected local playback.json")
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or set(data) - {"fps", "loop", "blend", "pivot", "pixels_per_unit", "sockets"}:
        raise ValueError("Invalid playback.json fields")
    _playback(data)
    if "pixels_per_unit" in data and (not _number(data["pixels_per_unit"]) or data["pixels_per_unit"] <= 0):
        raise ValueError("Expected positive pixels_per_unit")
    if "sockets" in data:
        from capabilities.animmeta import plan
        if not isinstance(data["sockets"], dict):
            raise ValueError("Expected socket tracks")
        plan.validate({"sockets": data["sockets"]})
        if any(len(track) != count for track in data["sockets"].values()):
            raise ValueError("Expected one socket sample per frame")
    return data


def is_sequence(path):
    """Whether the file is a frames.json that Artpipe wrote. Other programs use the name too."""
    try:
        info = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return isinstance(info, dict) and info.get("schema") == SCHEMA


def read_sequence(source, *, image_header=None):
    """Only inherit playback defaults from a validated frames.json and its sibling PNGs."""
    info = json.loads(source.read_text(encoding="utf-8-sig"))
    if not isinstance(info, dict) or info.get("schema") != SCHEMA:
        raise ValueError("atlas input needs a PNG directory or vid2sheet frames.json")
    size, anchor = info.get("size"), info.get("anchor")
    if not isinstance(size, list) or len(size) != 2 or not all(type(n) is int and n > 0 for n in size):
        raise ValueError("invalid frames.json size")
    if not isinstance(anchor, list) or len(anchor) != 2 or not all(
        type(n) is int and 0 <= n <= side for n, side in zip(anchor, size)
    ):
        raise ValueError("invalid frames.json anchor")
    defaults = {"fps": info.get("fps"), "loop": info.get("loop")}
    _playback(defaults)
    if info.get("blend") not in ("normal", "additive-src-alpha"):
        raise ValueError("invalid frames.json blend")
    defaults.update(blend=info["blend"], pivot=[n / side for n, side in zip(anchor, size)])
    folder = source.parent / "frames"
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("frames.json requires a sibling frames directory")
    paths = png_sequence(folder)
    if not paths or type(info.get("count")) is not int or len(paths) != info["count"]:
        raise ValueError("frames.json count does not match frames directory")
    if image_header is None:
        from PIL import Image
    for i, path in enumerate(paths):
        if path.is_symlink() or path.name != f"{i:04d}.png":
            raise ValueError("expected consecutive numbered PNGs in frames directory")
        if image_header is not None:
            if image_header(path) != tuple(size):
                raise ValueError(f"{path.name} must be a PNG matching frames.json size")
            continue
        with Image.open(path) as frame:
            if frame.format != "PNG" or frame.mode != "RGBA" or frame.size != tuple(size):
                raise ValueError(f"{path.name} must be an RGBA PNG matching frames.json size")
    return defaults, paths


def _extract(source, temp, job, fps):
    start = job.get("start", 0)
    limit = job.get("max_frames", DEFAULT_MAX_FRAMES)
    if source.is_dir():
        paths = png_sequence(source)
        # Keep decimal frame boundaries exact before taking the ceiling.
        rate = Fraction(str(fps))
        first = math.ceil(Fraction(str(start)) * rate)
        stop = first + limit
        if "end" in job:
            stop = min(stop, math.ceil(Fraction(str(job["end"])) * rate))
        return paths[first:stop]

    fmt = VIDEO_FORMATS.get(source.suffix.lower())
    if not fmt:
        raise ValueError("expected MP4, WebM or a PNG directory")
    threads = str(capacity.threads(4))
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file",
        "-threads", threads, "-filter_threads", threads, "-f", fmt,
        "-ss", f"{start:.9f}", "-i", str(source), "-map", "0:v:0",
    ]
    if "end" in job:
        cmd += ["-t", f"{job['end'] - start:.9f}"]
    cmd += [
        "-vf", f"fps={fps}:start_time=0", *film_colour.READ, "-frames:v", str(limit), "-threads", threads,
        "-start_number", "0", str(temp / "%08d.png"),
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode:
        raise ValueError("ffmpeg extraction failed: " + proc.stderr.decode(errors="replace").strip()[-1000:])
    return sorted(temp.glob("*.png"))


def _dilate(mask, radius):
    import numpy as np
    from scipy import ndimage as ndi

    return ndi.binary_dilation(mask, np.ones((3, 3), bool), iterations=radius) if radius > 0 else mask.copy()


def _grow(colors, known, steps):
    """Carry known colours outwards up to `steps` pixels using nearest known pixel."""
    import numpy as np
    from scipy import ndimage as ndi

    if not known.any() or known.all() or steps <= 0:
        return np.where(known[..., None], colors, 0.0), known.copy()
    dist, (iy, ix) = ndi.distance_transform_edt(~known, return_indices=True)
    reached = known | (dist <= steps)
    out = np.where(reached[..., None], colors[iy, ix], 0.0)
    return out, reached


def _borrow_hue(rgb, edge, clean, keyed):
    """Edge pixels tinted towards the key take the hue of the subject beside them and keep their brightness.

    Video stores colour at half the resolution, so ground colour bleeds into the rim (green turns it yellow).
    """
    import numpy as np
    from checks import scale

    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)

    def excess(c):
        return c[..., keyed].mean(axis=-1) - c[..., ~keyed].mean(axis=-1)

    near, known = _grow(rgb, clean, scale.px(14, rgb.shape, floor=8))
    tint = np.clip((excess(rgb) - excess(near) - 0.02) / 0.06, 0.0, 1.0) * (edge & known)
    borrowed = near + ((rgb - near) @ weights)[..., None]
    return rgb + tint[..., None] * (np.clip(borrowed, 0.0, 1.0) - rgb)


def _chroma_key(image, key_rgb, tolerance, key_holes=False):
    """Extract straight-alpha RGBA, removing only border-connected key colour by default.

    `key_holes=True` explicitly also removes enclosed regions matching the key colour.
    """
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ndi
    from checks import scale
    from checks.figure import _border_flood

    k_vec = np.asarray(key_rgb, dtype=np.float32) / 255.0
    rgba = np.asarray(image, dtype=np.float32)
    rgb = rgba[:, :, :3] / 255.0
    src_a = rgba[:, :, 3] / 255.0

    dist = np.abs(rgb - k_vec).max(axis=2)
    hard = dist <= tolerance
    transparent = src_a == 0
    seed = hard | transparent
    connected = seed if key_holes else _border_flood(seed)
    bg = seed if key_holes else ((connected & hard) | transparent)
    protected = np.zeros(bg.shape, bool) if key_holes else (hard & ~connected & ~transparent)
    k_min, k_max = float(k_vec.min()), float(k_vec.max())
    k_span = k_max - k_min
    if not bg.any() or bg.all() or k_span < 0.2:
        ramp = np.clip((dist - tolerance) / max(0.06, 0.5 * tolerance), 0.0, 1.0)
        edge = (~bg) & _dilate(bg, scale.px(2, rgb.shape, floor=2)) & ~protected
        alpha = np.where(bg, 0.0, np.where(protected, 1.0, np.where(edge, ramp, 1.0))) * src_a
        a3 = np.maximum(alpha[..., None], 1.0 / 255.0)
        out_rgb = np.where(edge[..., None], np.clip((rgb - (1.0 - alpha[..., None]) * k_vec) / a3, 0.0, 1.0), rgb)
        out_rgb[alpha <= (0.5 / 255.0)] = 0.0
        out_u8 = np.rint(np.clip(np.dstack([out_rgb, alpha]), 0.0, 1.0) * 255.0).astype(np.uint8)
        out_u8[out_u8[:, :, 3] == 0] = 0
        return Image.fromarray(out_u8)

    u = (k_vec - k_min) / k_span
    norm_rgb = (rgb - k_min) / k_span
    c_key = norm_rgb[:, :, np.flatnonzero(u > 0.5)].min(axis=2)
    c_nonkey = norm_rgb[:, :, np.flatnonzero(u <= 0.5)].max(axis=2)
    spill = np.clip(c_key - c_nonkey, 0.0, 1.0)

    # Catch YUV-darkened key pockets and translucent fringes only when they connect to the border.
    # A different, darker green is clothing rather than a shaded key pocket: its colour distance
    # from the key exceeds its key-channel excess. Keep those pixels out of the flood seed.
    pocket = (~(hard | transparent)) & ((spill > 0.35) | ((spill > 0.20) & (c_nonkey < 0.18)))
    key_shade = dist <= spill + 0.02  # Allow a little codec colour error.
    seed = hard | transparent | (pocket if key_holes else (pocket & key_shade))
    connected = seed if key_holes else _border_flood(seed)
    bg = (hard | transparent) if key_holes else ((connected & hard) | transparent)
    radius = scale.px(12, rgb.shape, floor=5)
    spill_reach = connected & ~transparent
    for _ in range(radius):
        spill_reach |= _dilate(spill_reach, 1) & pocket
    # Measure a spill-only geodesic reach as well as the hue-only reach. Green
    # pixels beyond a non-spill outline are interior clothing, not fringe.
    fringe_reach = connected & ~transparent
    for _ in range(radius):
        fringe_reach |= _dilate(fringe_reach, 1) & (spill > 0)
    interior_green = (spill > 0) & ~fringe_reach & ~transparent
    interior = np.zeros(bg.shape, bool)
    if not key_holes and interior_green.any():
        # Grow from interior green through non-spill pixels to protect the closed
        # outline and everything behind it, not just the green pixels themselves.
        unreachable = ~fringe_reach & ~transparent
        labels, _ = ndi.label(unreachable & ((spill <= 0) | interior_green),
                              structure=np.ones((3, 3), bool))
        interior_labels = np.unique(labels[interior_green])
        interior_labels = interior_labels[interior_labels > 0]
        interior = np.isin(labels, interior_labels)
    protected = np.zeros(bg.shape, bool) if key_holes else (
        ((hard & ~connected) | (pocket & ~spill_reach) | interior) & ~transparent
    )
    key_pocket = pocket & key_shade & spill_reach

    # Keep the established clean-colour neighbourhood for hue borrowing, but exclude
    # protected interiors and outlines from both edge masks.
    all_seed = hard | transparent | pocket
    all_connected = all_seed if key_holes else _border_flood(all_seed)
    all_bg = (hard | transparent) if key_holes else ((all_connected & hard) | transparent)
    all_protected = np.zeros(bg.shape, bool) if key_holes else ((((hard | pocket) & ~all_connected) | interior) & ~transparent)
    all_key_pocket = pocket & all_connected
    reach = connected & ~transparent
    coloured = np.ptp(rgb, axis=2) > 0.02
    passable = (spill > 0) | coloured
    for _ in range(radius):
        reach |= _dilate(reach, 1) & passable
    edge = (~bg) & ((reach & (dist <= tolerance + 0.06)) | key_pocket) & ~protected
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    disc = xx * xx + yy * yy <= radius * radius
    hue_band = (~all_bg) & ((ndi.binary_dilation(all_connected | all_key_pocket, disc) | all_key_pocket) & (reach | key_pocket)) & ~all_protected
    hue_edge = (~bg) & (reach | key_pocket) & ~protected & hue_band

    eff_spill = np.clip(spill / max(1.0 - 0.5 * tolerance, 0.25), 0.0, 1.0)
    tol_ramp = np.clip((dist - tolerance) / max(0.06, 0.5 * tolerance), 0.0, 1.0)
    alpha_edge = np.minimum(1.0 - eff_spill, np.where(dist < tolerance + 0.06, tol_ramp, 1.0))
    alpha = np.where(bg, 0.0, np.where(protected, 1.0, np.where(edge, alpha_edge, 1.0)))
    alpha = np.where(edge & (alpha < (8.0 / 255.0)), 0.0, alpha)

    out_rgb = rgb.copy()
    active_edge = edge & (alpha > (0.5 / 255.0))
    hue_active = hue_edge & (alpha > (0.5 / 255.0))
    if hue_active.any():
        # Vlahos screen unmix keeps F_key == F_nonkey on neutral edges (zero green rim, zero magenta shift).
        a_unmix = np.maximum(1.0 - spill, 1.0 / 255.0)[..., None]
        unmixed = np.clip((rgb - spill[..., None] * k_vec) / a_unmix, 0.0, 1.0)
        out_rgb[active_edge] = unmixed[active_edge]
        clean = ~all_bg & ~hue_band & (src_a > 0)
        out_rgb = _borrow_hue(out_rgb, hue_active, clean, u > 0.5)

    final_alpha = alpha * src_a
    out_rgb[final_alpha <= (0.5 / 255.0)] = 0.0
    out_u8 = np.rint(np.clip(np.dstack([out_rgb, final_alpha]), 0.0, 1.0) * 255.0).astype(np.uint8)
    out_u8[out_u8[:, :, 3] == 0] = 0
    return Image.fromarray(out_u8)


def _rim(path):
    """The opaque pixels along the picture's edge as rows of RGB, 0 to 1."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as source:
        a = np.asarray(depth_map.eight_bit(source).convert("RGBA"), dtype=np.float32) / 255.0
    n = max(1, round(0.02 * min(a.shape[:2])))
    rim = np.concatenate([part.reshape(-1, 4) for part in (a[:n], a[-n:], a[n:-n, :n], a[n:-n, -n:])])
    return rim[rim[:, 3] > 0.99, :3]


def _backing(paths, job):
    """The key colour of each frame. Compressed and generated clips seldom hold the exact green: it is read from the edge.

    A colour the caller names is kept unless the clip's backing is a near shade of it. Without one backing colour along
    the edge the named colour (or #00ff00) stands."""
    import numpy as np
    from PIL import ImageColor

    named = np.array(ImageColor.getrgb(job.get("key", "#00ff00")), dtype=np.float32) / 255.0
    rims = [_rim(path) for path in paths[::max(1, len(paths) // 8)]]
    rims = [rim for rim in rims if len(rim)]
    if not rims:
        return lambda path: named * 255.0
    rows = np.concatenate(rims)
    shade = np.median(rows, axis=0)
    near = lambda rows: np.abs(rows - shade).max(axis=1) <= 0.15  # noqa: E731
    away = float(np.abs(shade - named).max())
    if near(rows).mean() < 0.6 or "key" in job and not 0.04 < away <= 0.4 or away <= 0.04:
        return lambda path: named * 255.0

    def colour(path):
        rim = _rim(path)
        rim = rim[near(rim)]
        return (np.median(rim, axis=0) if len(rim) else shade) * 255.0
    return colour


def _without_dust(image, source, key_rgb, tolerance):
    """Drop small faint islands whose source colours stay in the key transition band."""
    import cv2
    import numpy as np
    from PIL import Image

    a = np.array(image)
    count, label, stats, _ = cv2.connectedComponentsWithStats((a[..., 3] > 0).astype(np.uint8), connectivity=8)
    peak = np.zeros(count, np.uint8)
    np.maximum.at(peak, label.ravel(), a[..., 3].ravel())
    small = stats[:, cv2.CC_STAT_AREA] <= max(12, 0.001 * label.size)
    dust = small & (peak < 128)
    dust[0] = False
    candidates = dust[label]
    original = np.asarray(source)[candidates]
    distance = np.abs(original[:, :3].astype(np.float32) - key_rgb).max(axis=1) / 255
    transition = tolerance + max(0.06, 0.5 * tolerance)
    detail = (distance > transition) | (original[:, 3] < 255)
    dust[label[candidates][detail]] = False
    a[dust[label]] = 0
    return Image.fromarray(a)


def _leftovers(paths, cuts):
    """Clear bits of the figure's old outline that the video codec left standing on the backing. Returns the pixels cleared
    per frame and the frames with a like speck that was only there once, which may be real and stays.

    Such a bit is small and never solid, appears where the figure was one frame before as a faded rest of its colour there,
    and then keeps its very pixels while the figure moves on. A spark, a drop, dust or a thrown thing moves, changes, is
    solid or has a colour of its own."""
    import cv2
    import numpy as np
    from PIL import Image

    def load(i):
        with Image.open(cuts[i]) as cut, Image.open(paths[i]) as source:
            alpha = np.asarray(cut.getchannel("A"))
            rgb = np.asarray(depth_map.eight_bit(source).convert("RGB"), dtype=np.int16)
        count, label, stats, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), connectivity=8)
        figure = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax()) if count > 1 else 0
        small = max(16, 0.0002 * alpha.size)
        bits = []
        for k in np.flatnonzero(stats[:, cv2.CC_STAT_AREA] <= small):
            if k in (0, figure):
                continue
            x, y, w, h = stats[k, :4]
            rows, columns = np.nonzero(label[y:y + h, x:x + w] == k)
            at = (rows + y, columns + x)
            bits.append({"at": at, "faint": int(alpha[at].max()) < 230})
        return {"rgb": rgb, "figure": label == figure if figure else np.zeros(alpha.shape, bool), "bits": bits}

    def faded(now, last, bit):
        """Is the colour of the bit, seen from the backing around it, that of the last frame, only weaker?"""
        rows, columns = bit["at"]
        near = np.s_[max(rows.min() - 4, 0):rows.max() + 5, max(columns.min() - 4, 0):columns.max() + 5]
        taken = now["figure"][near].astype(np.uint8)
        for other in now["bits"]:
            y, x = other["at"][0] - near[0].start, other["at"][1] - near[1].start
            inside = (y >= 0) & (x >= 0) & (y < taken.shape[0]) & (x < taken.shape[1])
            taken[y[inside], x[inside]] = 1
        free = cv2.dilate(taken, np.ones((3, 3), np.uint8)) == 0
        if not free.any():
            return False
        backing = np.median(now["rgb"][near][free], axis=0)
        rest, old = (frame["rgb"][bit["at"]].mean(axis=0) - backing for frame in (now, last))
        part = rest @ old / max(old @ old, 1)
        return 0 < part < 1 and np.linalg.norm(rest - part * old) <= max(10, 0.15 * np.linalg.norm(rest))

    chains, last, open_chains = [], None, []
    for i in range(len(cuts)):
        now = load(i)
        if last is None or last["rgb"].shape != now["rgb"].shape:
            last, open_chains = now, []
            continue
        moved = int(np.count_nonzero(last["figure"] != now["figure"]))
        going = []
        for bit in now["bits"]:
            place = set(zip(*bit["at"]))
            change = np.abs(now["rgb"][bit["at"]] - last["rgb"][bit["at"]]).max(axis=1)
            chain = None
            if change.mean() <= 6 and change.max() <= 12:
                chain = next((c for c in open_chains if 4 * len(place & c["place"]) >= 3 * max(len(place), len(c["place"]))), None)
            elif last["figure"][bit["at"]].mean() >= 0.75:
                chain = {"bits": [], "faint": True, "moved": 0, "faded": faded(now, last, bit)}
                chains.append(chain)
            if chain:
                if chain["bits"]:
                    chain["moved"] += moved
                chain["bits"].append((i, bit["at"]))
                chain["faint"] &= bit["faint"]
                chain["place"] = place
                going.append(chain)
        last, open_chains = now, going

    cleared, unsure = {}, set()
    for chain in chains:
        if not (chain["faint"] and chain["faded"]):
            continue
        if len(chain["bits"]) > 1 and chain["moved"] >= max(16, 2 * len(chain["place"])):
            for i, at in chain["bits"]:
                cleared.setdefault(i, []).append(at)
        else:
            unsure.update(i for i, _ in chain["bits"])
    for i, places in cleared.items():
        with Image.open(cuts[i]) as cut:
            pixels = np.array(cut)
        for at in places:
            pixels[at] = 0
        Image.fromarray(pixels).save(cuts[i])
    return {i: sum(len(at[0]) for at in places) for i, places in sorted(cleared.items())}, sorted(unsure)


def _clean_clip(cuts):
    """Clear the loose haze of the model's cutouts at one height for the whole clip. {"ceiling", "cleared": {frame: pixels}}."""
    import cutout
    import numpy as np
    from PIL import Image

    def pixels(path):
        with Image.open(path) as cut:
            return np.array(cut)

    ceiling, cleared = cutout.haze_ceiling(pixels(path)[..., 3] for path in cuts), {}
    for i, path in enumerate(cuts):
        rgba = pixels(path)
        clean = cutout.clean_rgba_haze(rgba, ceiling=ceiling)
        if gone := cutout.haze_cleared(rgba[..., 3], clean[..., 3]):
            cleared[i] = gone
            Image.fromarray(clean).save(path, compress_level=1)
    return {"ceiling": ceiling, "cleared": cleared}


def _rgba(path, mode, job, render, backing=None):
    import numpy as np
    from PIL import Image, ImageColor

    if mode == "matte":
        from visual import Graph, matte
        graph = Graph()
        path = render(graph.save(matte(graph, graph.load(path))))
    with Image.open(path) as source:
        if mode == "matte" and "A" not in source.getbands():
            raise ValueError("cutout returned no alpha channel")
        image = depth_map.eight_bit(source).convert("RGBA")
    if mode == "matte":
        return image
    if mode == "key":
        key = backing(path) if backing else ImageColor.getrgb(job.get("key", "#00ff00"))
        tolerance = job.get("tolerance", 0.15)
        out = _chroma_key(image, key, tolerance, key_holes=job.get("key_holes", False))
        return _without_dust(out, image, key, tolerance) if backing else out

    # Peak coverage is the smallest alpha that can represent every channel
    # without clipping. Preserve any independent transparency on a source PNG.
    pixels = np.array(image, dtype=np.float32)
    rgb = pixels[:, :, :3]
    if mode == "max":
        signal = rgb.max(axis=2) / 255
    else:
        signal = (rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)) / 255
    coverage = np.where(signal > job.get("threshold", 0.03), signal ** job.get("gamma", 1), 0)
    rgb /= np.maximum(coverage[:, :, None], 1e-8)
    pixels[:, :, 3] *= coverage
    pixels = np.rint(pixels.clip(0, 255)).astype(np.uint8)
    pixels[pixels[:, :, 3] == 0] = 0
    return Image.fromarray(pixels)


def _duplicate(first, last, threshold):
    """Compare visible content before alignment so translation still counts."""
    import numpy as np
    if first.size != last.size:
        return False
    a = np.asarray(first.convert("RGBa"), dtype=np.int16)
    b = np.asarray(last.convert("RGBa"))
    visible = np.count_nonzero(a[:, :, 3] | b[:, :, 3])
    return np.abs(a - b).sum() <= threshold * 255 * 4 * visible


def _default_anchor(job, paths, mode):
    """Resolve an omitted anchor from the extracted frames before registration."""
    if "anchor" in job:
        return job["anchor"]
    if mode in ADDITIVE:
        return "centroid"
    from PIL import Image

    with Image.open(paths[0]) as first:
        size = first.size
    for path in paths[1:]:
        with Image.open(path) as frame:
            if frame.size != size:
                return "bottom-center"
    return "fixed"


def _anchor(crop, mode):
    if mode == "bottom-center":
        return crop.width // 2, crop.height
    import numpy as np
    alpha = np.asarray(crop.getchannel("A"))
    # Coordinates are measured from the top-left edge, through pixel centers.
    def center(weights):
        return round(float(np.average(np.arange(len(weights)) + 0.5, weights=weights)))
    return center(alpha.sum(axis=0)), center(alpha.sum(axis=1))


def vid2sheet(job, dest, resolve, render):
    from PIL import Image
    validate(job)
    source = resolve(job["input"])
    fps = job.get("fps", 24)
    mode = job.get("alpha", "luma")
    loop = job.get("loop", False)
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        temp = Path(scratch)
        paths = _extract(source, temp, job, fps)
        if not paths:
            raise ValueError("no frames in selected interval")
        anchor = _default_anchor(job, paths, mode)
        # Spool cropped frames to disk. Only the first and current images need
        # to be in memory while we measure the four extents around the anchor.
        pieces = []
        extents = [0, 0, 0, 0]
        fixed = None
        matte = None
        if soft_matte.enabled(job):
            with Image.open(paths[0]) as source:
                matte = soft_matte.Matte(job, paths, source.size, resolve, temp)
        backing = _backing(paths, job) if mode == "key" else None
        cuts, specks = [], None
        if mode == "key" and len(paths) > 2:
            for i, path in enumerate(paths):
                cuts.append(temp / f"cut-{i}.png")
                _rgba(path, mode, job, render, backing).save(cuts[i], compress_level=1)
            specks = _leftovers(paths, cuts)
        haze = None
        if mode == "matte" and job.get("clean_haze", True):
            for i, path in enumerate(paths):
                cuts.append(temp / f"cut-{i}.png")
                _rgba(path, mode, job, render).save(cuts[i], compress_level=1)
            haze = _clean_clip(cuts)
        for i, path in enumerate(paths):
            if cuts:
                with Image.open(cuts[i]) as cut:
                    image = cut.copy()
            else:
                image = _rgba(path, mode, job, render, backing)
            if matte:
                with Image.open(path) as source:
                    image = matte.apply(i, source, image.getchannel("A"), additive=mode in ADDITIVE)
            if anchor == "fixed":
                if i == 0:
                    source_size = image.size
                elif image.size != source_size:
                    raise ValueError("fixed anchor requires equal-size frames")
            if loop and len(paths) > 1:
                if i == 0:
                    first = image
                elif i == len(paths) - 1 and _duplicate(first, image, job.get("loop_threshold", 0.01)):
                    break
            bbox = image.getchannel("A").getbbox()
            if bbox is None:
                pieces.append(None)  # Preserve blank beats in a fade.
                continue
            crop = image.crop(bbox)
            if anchor == "fixed":
                # Moving limbs change the visible bounds, even with stationary feet.
                if fixed is None:
                    fixed = ((bbox[0] + bbox[2]) // 2, bbox[3])
                x, y = fixed[0] - bbox[0], fixed[1] - bbox[1]
            else:
                x, y = _anchor(crop, anchor)
            extents = list(map(max, extents, (x, y, crop.width - x, crop.height - y)))
            tile = temp / f"crop-{i}.png"
            crop.save(tile)
            pieces.append((tile, x, y))
        if not any(pieces):
            raise ValueError("all frames are transparent after alpha extraction")
        left, top, right, bottom = (n + job.get("padding", 2) for n in extents)
        size = (left + right, top + bottom)
        if size[0] * size[1] > 16384 ** 2:
            raise ValueError("padded frame is too large")
        folder = dest / "frames"
        folder.mkdir()
        for i, piece in enumerate(pieces):
            frame = Image.new("RGBA", size)
            if piece is not None:
                tile, x, y = piece
                with Image.open(tile) as crop:
                    frame.paste(crop, (left - x, top - y))
            frame.save(folder / f"{i:04d}.png")
            if matte:
                soft_matte.preview(dest, frame, i)
        if matte:
            matte.rows = matte.rows[:len(pieces)]
            soft_matte.report(dest, {"clip": matte})

    target = write_sequence(dest, len(pieces), fps, size, [left, top], anchor, loop,
                            "additive-src-alpha" if mode in ADDITIVE else "normal")
    if haze and any(i < len(pieces) for i in haze["cleared"]):
        import cutout

        counts = {str(i): n for i, n in haze["cleared"].items() if i < len(pieces)}
        data = json.loads(target.read_text(encoding="utf-8"))
        data["haze"] = {"ceiling": haze["ceiling"], "cleared": counts}
        data["warnings"] = cutout.haze_note(sum(counts.values()))
        target.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    if specks and any(specks):
        cleared, unsure = specks
        data = json.loads(target.read_text(encoding="utf-8"))
        data["specks"] = {"cleared": {str(i): n for i, n in cleared.items() if i < len(pieces)},
                          "unsure": [i for i in unsure if i < len(pieces)]}
        if data["specks"]["unsure"]:
            names = ", ".join(f"{i:04d}.png" for i in data["specks"]["unsure"])
            data["warnings"] = [f"Check loose specks in {names}. They may be part of the animation, so they were kept."]
        target.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    return target


def write_sequence(dest, count, fps, size, anchor, anchor_mode, loop, blend):
    """Shared playback and registration metadata for numbered straight-RGBA PNGs."""
    data = {
        "schema": SCHEMA, "count": count, "fps": fps, "size": size,
        "anchor": anchor, "anchor_mode": anchor_mode, "loop": loop, "blend": blend,
    }
    target = dest / "frames.json"
    target.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    return target
