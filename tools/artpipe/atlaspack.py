"""Pure-Python MaxRects sprite/UI atlas packer with trim, extrusion, rotation and multi-page output."""

import json
import math
from pathlib import Path

import vid2sheet


DEFAULTS = {
    "trim": True,
    "trim_alpha": 0,
    "extrude": 1,
    "padding": 2,
    "max_size": [2048, 2048],
    "power_of_two": False,
    "allow_rotation": False,
    "pivot": [0.5, 0.5],
    "fps": 24,
    "loop": True,
    "blend": "normal",
    "preview": True,
}
FIELDS = (
    "input frames frame_names trim trim_alpha extrude padding max_size power_of_two "
    "allow_rotation pivot fps durations_ms loop blend preview texturepacker ktx2 image_formats"
)
REQUIRED = ""
BLENDS = ("normal", "additive-src-alpha", "additive", "premultiplied", "multiply", "screen")
MAX_SIDE = 16384
_ALLOWED_KEYS = frozenset(FIELDS.split()) | {"id", "kind", "seed"}


def _is_int(value) -> bool:
    return type(value) is int


def _is_num(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_pow2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _parse_max_size(value) -> tuple[int, int]:
    if _is_int(value):
        w, h = value, value
    elif isinstance(value, list) and len(value) == 2 and all(_is_int(v) for v in value):
        w, h = value[0], value[1]
    else:
        raise ValueError("max_size must be an integer or [width, height] pair")
    if not (1 <= w <= MAX_SIDE and 1 <= h <= MAX_SIDE) or w * h > MAX_SIDE**2:
        raise ValueError(f"max_size dimensions must be integers in 1..{MAX_SIDE}")
    return w, h


def _parse_options(job: dict) -> dict:
    if not isinstance(job, dict):
        raise ValueError("atlaspack job must be an object")
    extras = sorted(set(job) - _ALLOWED_KEYS)
    if extras:
        raise ValueError(f"unsupported atlaspack keys: {extras}")
    if {"texturepacker", "ktx2", "image_formats"} & job.keys():
        import webformats
        webformats.validate_delivery_options(job)

    trim = job.get("trim", DEFAULTS["trim"])
    if type(trim) is not bool:
        raise ValueError("trim must be boolean")

    trim_alpha = job.get("trim_alpha", DEFAULTS["trim_alpha"])
    if not _is_int(trim_alpha) or not 0 <= trim_alpha <= 254:
        raise ValueError("trim_alpha must be an integer in 0..254")

    extrude = job.get("extrude", DEFAULTS["extrude"])
    if not _is_int(extrude) or extrude < 0:
        raise ValueError("extrude must be a nonnegative integer")

    padding = job.get("padding", DEFAULTS["padding"])
    if not _is_int(padding) or padding < 0:
        raise ValueError("padding must be a nonnegative integer")

    power_of_two = job.get("power_of_two", DEFAULTS["power_of_two"])
    if type(power_of_two) is not bool:
        raise ValueError("power_of_two must be boolean")

    allow_rotation = job.get("allow_rotation", DEFAULTS["allow_rotation"])
    if type(allow_rotation) is not bool:
        raise ValueError("allow_rotation must be boolean")

    max_w, max_h = _parse_max_size(job.get("max_size", DEFAULTS["max_size"]))
    if power_of_two and not (_is_pow2(max_w) and _is_pow2(max_h)):
        raise ValueError("max_size dimensions must be powers of two when power_of_two is true")
    min_dim = 1 + 2 * extrude + 2 * padding
    if max_w < min_dim or max_h < min_dim:
        raise ValueError(
            f"max_size {max_w}x{max_h} is too small for extrude={extrude} and padding={padding} "
            f"(minimum {min_dim}x{min_dim})"
        )

    fps = job.get("fps", DEFAULTS["fps"])
    if not _is_num(fps) or not 0 < float(fps) <= 1000:
        raise ValueError("fps must be in (0, 1000]")
    fps = float(fps)

    pivot = job.get("pivot", DEFAULTS["pivot"])
    if not isinstance(pivot, list) or len(pivot) != 2 or not all(_is_num(v) and 0 <= float(v) <= 1 for v in pivot):
        raise ValueError("pivot must be a normalized [x, y] pair in 0..1")
    px, py = float(pivot[0]), float(pivot[1])

    loop = job.get("loop", DEFAULTS["loop"])
    if type(loop) is not bool:
        raise ValueError("loop must be boolean")

    preview = job.get("preview", DEFAULTS["preview"])
    if type(preview) is not bool:
        raise ValueError("preview must be boolean")

    blend = job.get("blend", DEFAULTS["blend"])
    if type(blend) is not str or blend not in BLENDS:
        raise ValueError(f"choose blend from {list(BLENDS)}")

    durations = job.get("durations_ms")
    if durations is not None:
        if not isinstance(durations, list) or not durations or not all(_is_int(n) and n > 0 for n in durations):
            raise ValueError("durations_ms needs positive integers")
        if "frames" in job and isinstance(job["frames"], list) and len(durations) != len(job["frames"]):
            raise ValueError("expected one duration per frame")

    frame_names = job.get("frame_names")
    if frame_names is not None:
        if not isinstance(frame_names, list) or not frame_names or any(not isinstance(v, str) or not v.strip() for v in frame_names):
            raise ValueError("frame_names must be a nonempty list of strings")
        if len(set(v.strip() for v in frame_names)) != len(frame_names):
            raise ValueError("frame_names must be unique")
        if "frames" in job and isinstance(job["frames"], list) and len(frame_names) != len(job["frames"]):
            raise ValueError("expected one frame_name per frame")

    return {
        "trim": trim,
        "trim_alpha": trim_alpha,
        "extrude": extrude,
        "padding": padding,
        "max_size": (max_w, max_h),
        "power_of_two": power_of_two,
        "allow_rotation": allow_rotation,
        "pivot": (px, py),
        "fps": fps,
        "durations_ms": durations,
        "loop": loop,
        "blend": blend,
        "preview": preview,
    }


def validate(job: dict) -> None:
    """Offline stdlib-only preflight validation for atlaspack step settings."""
    _parse_options(job)


class MaxRectsBin:
    """Deterministic MaxRects 2D bin packer using Best Short Side Fit (BSSF)."""

    def __init__(self, width: int, height: int, *, allow_rotation: bool = False):
        if width < 1 or height < 1:
            raise ValueError("bin dimensions must be positive")
        self.width = width
        self.height = height
        self.allow_rotation = allow_rotation
        self.free_rects: list[tuple[int, int, int, int]] = [(0, 0, width, height)]
        self.placed: list[tuple[int, int, int, int, bool]] = []

    def insert(self, w: int, h: int) -> tuple[int, int, int, int, bool] | None:
        """Insert a rectangle (w, h); returns (x, y, placed_w, placed_h, rotated) or None."""
        best_score = None
        best_rect = None
        for fx, fy, fw, fh in self.free_rects:
            if w <= fw and h <= fh:
                leftover_h = fw - w
                leftover_v = fh - h
                short_side = leftover_h if leftover_h < leftover_v else leftover_v
                long_side = leftover_v if leftover_h < leftover_v else leftover_h
                score = (short_side, long_side, fy, fx, 0)
                if best_score is None or score < best_score:
                    best_score = score
                    best_rect = (fx, fy, w, h, False)
            if self.allow_rotation and w != h and h <= fw and w <= fh:
                leftover_h = fw - h
                leftover_v = fh - w
                short_side = leftover_h if leftover_h < leftover_v else leftover_v
                long_side = leftover_v if leftover_h < leftover_v else leftover_h
                score = (short_side, long_side, fy, fx, 1)
                if best_score is None or score < best_score:
                    best_score = score
                    best_rect = (fx, fy, h, w, True)
        if best_rect is None:
            return None
        self._place(best_rect)
        return best_rect

    def _place(self, rect: tuple[int, int, int, int, bool]) -> None:
        px, py, pw, ph, _ = rect
        pr = px + pw
        pb = py + ph
        next_free: list[tuple[int, int, int, int]] = []
        for fx, fy, fw, fh in self.free_rects:
            fr = fx + fw
            fb = fy + fh
            if px >= fr or pr <= fx or py >= fb or pb <= fy:
                next_free.append((fx, fy, fw, fh))
                continue
            if px > fx:
                next_free.append((fx, fy, px - fx, fh))
            if pr < fr:
                next_free.append((pr, fy, fr - pr, fh))
            if py > fy:
                next_free.append((fx, fy, fw, py - fy))
            if pb < fb:
                next_free.append((fx, pb, fw, fb - pb))
        self.free_rects = _prune_free_rects(next_free)
        self.placed.append(rect)


def _prune_free_rects(rects: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Remove any free rectangle fully contained within another, deterministically."""
    if len(rects) <= 1:
        return rects
    # Sort descending by area, then deterministically by coordinates so any
    # containing rect always appears before the rect it contains.
    ordered = sorted(set(rects), key=lambda r: (-(r[2] * r[3]), r[1], r[0], -r[2], -r[3]))
    kept: list[tuple[int, int, int, int]] = []
    for ax, ay, aw, ah in ordered:
        ar = ax + aw
        ab = ay + ah
        contained = False
        for bx, by, bw, bh in kept:
            if bx <= ax and by <= ay and bx + bw >= ar and by + bh >= ab:
                contained = True
                break
        if not contained:
            kept.append((ax, ay, aw, ah))
    # Canonical order for deterministic traversal.
    kept.sort(key=lambda r: (r[1], r[0], r[2], r[3]))
    return kept


def _pack_single_page(
    items: list[dict],
    page_w: int,
    page_h: int,
    *,
    extrude: int,
    padding: int,
    allow_rotation: bool,
) -> list[dict] | None:
    """Attempt to pack all given items into one page of size (page_w, page_h)."""
    inner_w = page_w - padding
    inner_h = page_h - padding
    if inner_w < 1 or inner_h < 1:
        return None
    bin_packer = MaxRectsBin(inner_w, inner_h, allow_rotation=allow_rotation)
    placements = []
    overhead = 2 * extrude + padding
    for item in items:
        slot_w = item["tw"] + overhead
        slot_h = item["th"] + overhead
        res = bin_packer.insert(slot_w, slot_h)
        if res is None:
            return None
        bx, by, placed_slot_w, placed_slot_h, rotated = res
        pw = placed_slot_w - overhead
        ph = placed_slot_h - overhead
        placements.append(
            {
                "index": item["index"],
                "ex": bx + padding,
                "ey": by + padding,
                "fx": bx + padding + extrude,
                "fy": by + padding + extrude,
                "fw": pw,
                "fh": ph,
                "rotated": rotated,
            }
        )
    return placements


def _tight_bounds(placements: list[dict], *, extrude: int, padding: int) -> tuple[int, int]:
    max_x = max(p["fx"] + p["fw"] + extrude + padding for p in placements)
    max_y = max(p["fy"] + p["fh"] + extrude + padding for p in placements)
    return max_x, max_y


def _shrink_page(
    items: list[dict],
    initial_placements: list[dict],
    max_w: int,
    max_h: int,
    *,
    extrude: int,
    padding: int,
    power_of_two: bool,
    allow_rotation: bool,
) -> tuple[int, int, list[dict]]:
    """Find a tight deterministic page size (free or power-of-two) for a page's items."""
    overhead = 2 * extrude + padding
    total_slot_area = sum((it["tw"] + overhead) * (it["th"] + overhead) for it in items)

    if allow_rotation:
        min_req_w = max(min(it["tw"], it["th"]) + 2 * extrude + 2 * padding for it in items)
        min_req_h = min_req_w
    else:
        min_req_w = max(it["tw"] + 2 * extrude + 2 * padding for it in items)
        min_req_h = max(it["th"] + 2 * extrude + 2 * padding for it in items)

    if power_of_two:
        widths = []
        w = 1
        while w <= max_w:
            if w >= min_req_w:
                widths.append(w)
            w <<= 1
        heights = []
        h = 1
        while h <= max_h:
            if h >= min_req_h:
                heights.append(h)
            h <<= 1
        candidates = [
            (cw, ch)
            for cw in widths
            for ch in heights
            if (cw - padding) * (ch - padding) >= total_slot_area
        ]
        candidates.sort(key=lambda s: (s[0] * s[1], max(s[0], s[1]), abs(s[0] - s[1]), s[0], s[1]))
        for cw, ch in candidates:
            attempt = _pack_single_page(
                items, cw, ch, extrude=extrude, padding=padding, allow_rotation=allow_rotation
            )
            if attempt is not None:
                return cw, ch, attempt
        # Fallback: round initial tight bounds up to POT (guaranteed <= max_size).
        used_w, used_h = _tight_bounds(initial_placements, extrude=extrude, padding=padding)
        return _next_pow2(used_w), _next_pow2(used_h), initial_placements

    # Free size: start from initial tight bounds and test a deterministic set of
    # target widths around sqrt(area) to avoid skinny aspect ratios.
    best_w, best_h = _tight_bounds(initial_placements, extrude=extrude, padding=padding)
    best_placements = initial_placements
    best_key = (best_w * best_h, max(best_w, best_h), best_w, best_h)

    sqrt_side = math.sqrt(total_slot_area)
    candidate_widths = {min_req_w, best_w}
    for mult in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        cw = int(math.ceil(sqrt_side * mult)) + padding
        if min_req_w <= cw <= max_w:
            candidate_widths.add(cw)
    pot_near = _next_pow2(int(math.ceil(sqrt_side)) + padding)
    for cw in (pot_near // 2, pot_near):
        if min_req_w <= cw <= max_w:
            candidate_widths.add(cw)

    for cw in sorted(candidate_widths):
        attempt = _pack_single_page(
            items, cw, max_h, extrude=extrude, padding=padding, allow_rotation=allow_rotation
        )
        if attempt is None:
            continue
        used_w, used_h = _tight_bounds(attempt, extrude=extrude, padding=padding)
        key = (used_w * used_h, max(used_w, used_h), used_w, used_h)
        if key < best_key:
            best_key = key
            best_w, best_h = used_w, used_h
            best_placements = attempt

    return best_w, best_h, best_placements


def pack_rects(
    items: list[dict],
    *,
    max_size: tuple[int, int] = (2048, 2048),
    extrude: int = 1,
    padding: int = 2,
    power_of_two: bool = False,
    allow_rotation: bool = False,
) -> list[dict]:
    """Pack items into one or more pages using MaxRects.

    Each item must have keys: index, filename, tw, th.
    Returns a list of pages: [{"page": int, "w": int, "h": int, "placements": [...]}].
    """
    max_w, max_h = max_size
    if not items:
        raise ValueError("no frames to pack")
    if power_of_two and not (_is_pow2(max_w) and _is_pow2(max_h)):
        raise ValueError("max_size dimensions must be powers of two when power_of_two is true")

    # Reject any oversized single frame with a clear, actionable error before packing.
    margin = 2 * extrude + 2 * padding
    for item in items:
        tw, th = item["tw"], item["th"]
        req_w, req_h = tw + margin, th + margin
        fits_normal = req_w <= max_w and req_h <= max_h
        fits_rotated = allow_rotation and req_h <= max_w and req_w <= max_h
        if not (fits_normal or fits_rotated):
            name = item.get("filename", f"frame {item['index']}")
            raise ValueError(
                f"frame {name!r} (index {item['index']}, trimmed {tw}x{th}, "
                f"needs {req_w}x{req_h} with extrude={extrude} and padding={padding}) "
                f"exceeds max_size {max_w}x{max_h}"
                + (" even with rotation" if allow_rotation else "")
            )

    # Sort deterministically: longest side descending, area descending, then dims and original index.
    ordered = sorted(
        items,
        key=lambda it: (-max(it["tw"], it["th"]), -(it["tw"] * it["th"]), -it["th"], -it["tw"], it["index"]),
    )

    inner_max_w = max_w - padding
    inner_max_h = max_h - padding
    overhead = 2 * extrude + padding

    # Partition across pages (First-Fit across open MaxRects pages).
    open_bins: list[MaxRectsBin] = []
    page_items: list[list[dict]] = []
    page_placements: list[list[dict]] = []

    for item in ordered:
        slot_w = item["tw"] + overhead
        slot_h = item["th"] + overhead
        placed_page = None
        placed_res = None
        for page_idx, bin_packer in enumerate(open_bins):
            res = bin_packer.insert(slot_w, slot_h)
            if res is not None:
                placed_page = page_idx
                placed_res = res
                break
        if placed_res is None:
            new_bin = MaxRectsBin(inner_max_w, inner_max_h, allow_rotation=allow_rotation)
            placed_res = new_bin.insert(slot_w, slot_h)
            if placed_res is None:  # pragma: no cover - guarded by pre-check above
                raise ValueError(f"frame {item.get('filename', item['index'])} failed to fit in empty page")
            placed_page = len(open_bins)
            open_bins.append(new_bin)
            page_items.append([])
            page_placements.append([])

        bx, by, placed_slot_w, placed_slot_h, rotated = placed_res
        pw = placed_slot_w - overhead
        ph = placed_slot_h - overhead
        page_items[placed_page].append(item)
        page_placements[placed_page].append(
            {
                "index": item["index"],
                "ex": bx + padding,
                "ey": by + padding,
                "fx": bx + padding + extrude,
                "fy": by + padding + extrude,
                "fw": pw,
                "fh": ph,
                "rotated": rotated,
            }
        )

    pages = []
    for page_idx, (its, initial) in enumerate(zip(page_items, page_placements)):
        pw, ph, placements = _shrink_page(
            its,
            initial,
            max_w,
            max_h,
            extrude=extrude,
            padding=padding,
            power_of_two=power_of_two,
            allow_rotation=allow_rotation,
        )
        pages.append({"page": page_idx, "w": pw, "h": ph, "placements": placements})
    return pages


def _json(path: Path, obj: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _page_filenames(count: int) -> list[str]:
    if count == 1:
        return ["atlas.png"]
    width = max(2, len(str(count - 1)))
    return [f"atlas-{i:0{width}d}.png" for i in range(count)]


def _load_paths(job: dict, resolve):
    if "frames" in job:
        if not isinstance(job["frames"], list):
            raise ValueError("frames must be a list of image paths")
        paths = [Path(resolve(path)) for path in job["frames"]]
        return job, paths
    source = Path(resolve(job["input"]))
    if source.is_dir():
        paths = vid2sheet.png_sequence(source)
        return {**vid2sheet.directory_playback(source, len(paths)), **job}, paths
    defaults, seq_paths = vid2sheet.read_sequence(source)
    merged = {**defaults, **job}
    paths = [Path(resolve(p)) for p in seq_paths]
    return merged, paths


def atlaspack(job: dict, dest: Path, resolve, render) -> Path:
    """Pack frames into one or more trimmed, extruded, padded atlas PNG pages + atlas.json."""
    import numpy as np
    from PIL import Image
    import sprites

    dest_dir = Path(dest)
    merged_job, paths = _load_paths(job, resolve)
    if not paths:
        raise ValueError("no frames to pack")
    playback = {k: merged_job[k] for k in ("pixels_per_unit", "sockets") if k in merged_job}
    opts = _parse_options({k: v for k, v in merged_job.items() if k not in playback})

    n = len(paths)
    fps = opts["fps"]
    durations = opts["durations_ms"]
    if durations is None:
        durations = [round((i + 1) * 1000 / fps) - round(i * 1000 / fps) for i in range(n)]
    elif len(durations) != n:
        raise ValueError("supply one duration in ms per frame")

    trim = opts["trim"]
    trim_alpha = opts["trim_alpha"]
    extrude = opts["extrude"]
    padding = opts["padding"]
    max_w, max_h = opts["max_size"]
    power_of_two = opts["power_of_two"]
    allow_rotation = opts["allow_rotation"]
    px, py = opts["pivot"]

    frame_names = sprites.unique_frame_names([p.name for p in paths], explicit=merged_job.get("frame_names"))
    items = []
    thumbs = []
    for i, path in enumerate(paths):
        src = sprites._read(path)
        src_w, src_h = src.size
        if trim:
            alpha = np.asarray(src)[:, :, 3]
            mask = alpha > trim_alpha
            if mask.any():
                ys, xs = np.nonzero(mask)
                ox, oy = int(xs.min()), int(ys.min())
                rx, ry = int(xs.max()) + 1, int(ys.max()) + 1
                tw, th = rx - ox, ry - oy
                cropped = src.crop((ox, oy, rx, ry))
                is_trimmed = ox != 0 or oy != 0 or tw != src_w or th != src_h
                del ys, xs
            else:
                ox, oy = 0, 0
                tw, th = 1, 1
                cropped = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
                is_trimmed = src_w != 1 or src_h != 1
            del alpha, mask
        else:
            ox, oy = 0, 0
            tw, th = src_w, src_h
            cropped = src
            is_trimmed = False

        items.append(
            {
                "index": i,
                "filename": frame_names[i],
                "src_w": src_w,
                "src_h": src_h,
                "ox": ox,
                "oy": oy,
                "tw": tw,
                "th": th,
                "trimmed": is_trimmed,
                "cropped": cropped,
            }
        )
        del src

    if opts["preview"]:
        canvas_w = max(item["src_w"] for item in items)
        canvas_h = max(item["src_h"] for item in items)
        for item in items:
            dx = round((canvas_w - item["src_w"]) * px)
            dy = round((canvas_h - item["src_h"]) * py)
            cell = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
            cell.paste(item["cropped"], (dx + item["ox"], dy + item["oy"]))
            cell.thumbnail((384, 384), Image.Resampling.LANCZOS)
            thumbs.append(cell)

    packed_pages = pack_rects(
        items,
        max_size=(max_w, max_h),
        extrude=extrude,
        padding=padding,
        power_of_two=power_of_two,
        allow_rotation=allow_rotation,
    )

    page_names = _page_filenames(len(packed_pages))
    meta_pages = []
    frame_entries: list[dict | None] = [None] * n

    for page_info, img_name in zip(packed_pages, page_names):
        page_idx = page_info["page"]
        pw, ph = page_info["w"], page_info["h"]
        sheet = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        for placement in page_info["placements"]:
            item = items[placement["index"]]
            sprite = item["cropped"]
            if placement["rotated"]:
                sprite = sprite.transpose(Image.Transpose.ROTATE_270)
            if extrude > 0:
                tile = np.pad(
                    np.asarray(sprite),
                    ((extrude, extrude), (extrude, extrude), (0, 0)),
                    mode="edge",
                )
                sheet.paste(Image.fromarray(tile), (placement["ex"], placement["ey"]))
                del tile
            else:
                sheet.paste(sprite, (placement["fx"], placement["fy"]))
            item["cropped"] = None
            del sprite

            frame_entries[item["index"]] = {
                "filename": item["filename"],
                "page": page_idx,
                "frame": {
                    "x": placement["fx"],
                    "y": placement["fy"],
                    "w": placement["fw"],
                    "h": placement["fh"],
                },
                "spriteSourceSize": {
                    "x": item["ox"],
                    "y": item["oy"],
                    "w": item["tw"],
                    "h": item["th"],
                },
                "sourceSize": {"w": item["src_w"], "h": item["src_h"]},
                "sourceOffset": {"x": item["ox"], "y": item["oy"]},
                "pivot": {"x": px, "y": py},
                "duration": durations[item["index"]],
                "rotated": placement["rotated"],
                "trimmed": item["trimmed"],
            }
        sheet.save(dest_dir / img_name, format="PNG")
        meta_pages.append({"page": page_idx, "image": img_name, "size": {"w": pw, "h": ph}})

    meta = {
        "packer": "maxrects",
        "image": meta_pages[0]["image"],
        "format": "RGBA8888",
        "size": meta_pages[0]["size"],
        "pages": meta_pages,
        "origin": "top-left",
        "alpha": "straight",
        "blend": opts["blend"],
        "padding": padding,
        "extrude": extrude,
        "trim": trim,
        "trim_alpha": trim_alpha,
        "power_of_two": power_of_two,
        "allow_rotation": allow_rotation,
        "rotation": "cw90",
        "max_size": {"w": max_w, "h": max_h},
        "fps": fps,
        "loop": opts["loop"],
        "durationUnit": "ms",
    }
    meta.update(playback)
    atlas_doc = {"frames": frame_entries, "meta": meta}
    atlas_json = dest_dir / "atlas.json"
    _json(atlas_json, atlas_doc)
    if {"texturepacker", "ktx2", "image_formats"} & job.keys():
        import webformats
        if "texturepacker" in job:
            webformats.write_texturepacker(
                atlas_doc,
                dest_dir,
                primary_name="atlas.tp.json",
                array_name="atlas.tp-array.json",
                layout=job["texturepacker"],
                clip_name=job.get("id"),
            )
        if "ktx2" in job or "image_formats" in job:
            for img_name in page_names:
                webformats.emit_image_companions(job, dest_dir / img_name, color_space="srgb")

    if thumbs:
        thumbs[0].save(
            dest_dir / "preview.webp",
            save_all=True,
            append_images=thumbs[1:],
            duration=durations,
            loop=0 if opts["loop"] else 1,
            lossless=True,
            method=2,
        )

    return atlas_json
