"""Read registered sprite frames without resampling or modifying the animation."""

from collections import Counter
from dataclasses import dataclass
import json
import math

import flipbook
import vid2sheet


THRESHOLDS = {
    "alpha_threshold": 128, "ground_band_px": 2, "max_slide_px": 2,
    "max_pivot_jitter_px": 3, "min_iou": 0.4, "max_seam_delta": 0.2, "max_pop": 1.0,
    "max_flow_jump_px": 3, "timing_tolerance_ms": 1,
}
SPATIAL_THRESHOLDS = ("ground_band_px", "max_slide_px", "max_pivot_jitter_px", "max_flow_jump_px")
DEFAULTS = {"directions": 1, "padding": 0, "check_contacts": True, **THRESHOLDS}


def scaled_thresholds(size, job=None):
    """Scale unset spatial tolerances from REF_SIDE=1024; caller overrides stay exact."""
    from checks import scale

    job = job or {}
    out = {}
    tiny = max(size) <= 48
    for key in SPATIAL_THRESHOLDS:
        # DIS cannot resolve one-pixel velocity changes reliably on native tiny
        # sprites. Keep the reference motion tolerances there unless asked for.
        floor = THRESHOLDS[key] if tiny and key in ("max_pivot_jitter_px", "max_flow_jump_px") else 1
        out[key] = job[key] if key in job else scale.px(THRESHOLDS[key], (size[1], size[0]), floor=floor)
    return out
REQUIRED = "input"
FIELDS = "input columns contact_masks fps durations_ms loop pivots " + " ".join(DEFAULTS)
IMAGES = ("silhouettes.png", "flow.png", "contacts.png")


def finding_severity(code, options, rendered_contacts):
    """Distinguish measurements of a declared constraint from guesses about intent."""
    if code in {"missing_part", "scale_drift", "edge_touch", "possible_background_in_hole",
                "local_color_flicker", "repeated_frame"}:
        return "note"
    asked = options["asked"]
    if code == "loop_flow_jump" and "max_flow_jump_px" not in asked:
        return "note"
    if code == "foot_slide" and not rendered_contacts and "max_slide_px" not in asked:
        return "note"
    return "error"


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(job):
    for key in ("input", "contact_masks"):
        if key in job and (not isinstance(job[key], str) or not job[key].strip()):
            raise ValueError(f"{key} must be a nonempty path")
    for key in ("loop", "check_contacts"):
        if key in job and type(job[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if "contact_masks" in job and not job.get("check_contacts", True):
        raise ValueError("contact_masks requires check_contacts")
    for key in ("columns", "directions", "ground_band_px", "alpha_threshold", "padding"):
        minimum = 0 if key == "padding" else 1
        if key in job and (type(job[key]) is not int or job[key] < minimum):
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if job.get("alpha_threshold", 128) > 255:
        raise ValueError("alpha_threshold must be in 1..255")
    for key in THRESHOLDS:
        if key in job and (not _number(job[key]) or job[key] < 0):
            raise ValueError(f"{key} must be finite and nonnegative")
    for key in ("min_iou", "max_seam_delta", "max_pop"):
        if job.get(key, 0) > 1:
            raise ValueError(f"{key} must be in 0..1")
    if "fps" in job and (not _number(job["fps"]) or not 0 < job["fps"] <= 1000):
        raise ValueError("fps must be in (0,1000]")
    if "durations_ms" in job:
        values = job["durations_ms"]
        if not isinstance(values, list) or not values or not all(_number(v) and v > 0 for v in values):
            raise ValueError("durations_ms needs positive milliseconds per frame")
    if "pivots" in job:
        pairs = job["pivots"]
        if not isinstance(pairs, list) or not pairs or not all(
            isinstance(p, list) and len(p) == 2 and all(_number(v) and 0 <= v <= 1 for v in p)
            for p in pairs
        ):
            raise ValueError("pivots needs normalized [x,y] pairs from the top left")


@dataclass
class Source:
    size: tuple
    paths: list
    boxes: list
    fps: float | None = None
    loop: bool = True
    durations: list | None = None
    pivots: list | None = None
    frame_count: int | None = None
    image_source: object = None

    @property
    def count(self):
        if self.frame_count is not None:
            return self.frame_count
        return len(self.boxes or self.paths)

    def images(self):
        from PIL import Image
        if self.image_source is not None:
            yield from self.image_source()
            return
        if self.boxes:
            with Image.open(self.paths[0]) as sheet:
                for box in self.boxes:
                    yield sheet.crop(box)
        else:
            for path in self.paths:
                with Image.open(path) as frame:
                    yield frame.copy()


def _png_size(path, header):
    size = header(path)
    if not size or path.suffix.lower() != ".png":
        raise ValueError(f"expected a PNG: {path.name}")
    if math.prod(size) > 8192**2:
        raise ValueError("PNG exceeds 64 megapixels, split the clip")
    return size


def _sequence(paths, resolve, header, **playback):
    files = [resolve(p) for p in paths]
    sizes = {_png_size(p, header) for p in files}
    if len(sizes) != 1:
        raise ValueError("expected a nonempty sequence of equally sized PNGs")
    return Source(sizes.pop(), files, [], **playback)


def _atlas(path, doc, resolve, header):
    # Convert once, then use flipbook's canonical page/frame geometry.
    info = flipbook.convert(doc)
    _, decoded = flipbook.decode_sheet(info)
    sizes = {tuple(frame["source_size"]) for frame in decoded}
    if len(sizes) != 1:
        raise ValueError("animqa needs equal frame sizes")
    size = sizes.pop()
    import webformats

    def check_page(page_path, expected):
        actual = _png_size(page_path, header)
        if tuple(actual) != expected:
            raise ValueError(f"atlas PNG dimensions {actual} do not match declared {expected}")

    # Planning uses headers only; runtime decoding verifies the complete PNGs.
    webformats.reconstruct_atlas_frames(path, info, resolve, verify=check_page)

    def images():
        return webformats.reconstruct_atlas_frames(path, info, resolve)

    return Source(size, [path], [], doc["meta"].get("fps"), info["loop"],
                  info["timeline"]["durations_ms"], [frame["pivot"] for frame in decoded],
                  frame_count=len(decoded), image_source=images)


def _check_budget(size, count):
    # Account for the padded DIS patch even on sub-tile sprites. Check before
    # materializing the sheet layout, which can have many one-pixel cells.
    if math.prod(max(32, n) for n in size) * count > 8192**2:
        raise ValueError("QA exceeds 64 megapixels at the DIS patch size, split the clip")


def read_source(path, job, resolve, header):
    """Preflight layout with only stdlib headers. Record every dependency at run time."""
    directions = job.get("directions", 1)
    if path.is_file() and path.suffix.lower() == ".png":
        if "columns" not in job:
            raise ValueError("PNG sheets need columns (frames per direction)")
        columns, pad = job["columns"], job.get("padding", 0)
        width, height = _png_size(path, header)
        cw, ch = width // columns, height // directions
        if width % columns or height % directions or min(cw, ch) <= 2 * pad:
            raise ValueError("PNG sheet must divide evenly into positive, padded cells")
        _check_budget((cw - 2*pad, ch - 2*pad), columns * directions)
        boxes = [(x+pad, y+pad, x+cw-pad, y+ch-pad)
                 for y in range(0, height, ch) for x in range(0, width, cw)]
        source = Source((cw - 2*pad, ch - 2*pad), [path], boxes)
    elif "columns" in job or job.get("padding"):
        raise ValueError("columns and padding apply only to PNG sheets")
    elif path.is_dir():
        source = _sequence(vid2sheet.png_sequence(path), resolve, header)
    elif path.suffix.lower() == ".json":
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(doc, dict) and doc.get("schema") == vid2sheet.SCHEMA:
            playback, paths = vid2sheet.read_sequence(path, image_header=header)
            source = _sequence(paths, resolve, header, fps=playback["fps"], loop=playback["loop"],
                               pivots=[playback["pivot"]] * len(paths))
        else:
            source = _atlas(path, doc, resolve, header)
    else:
        raise ValueError("animqa needs a PNG directory, PNG sheet, frames.json or atlas.json")
    n, extra = divmod(source.count, directions)
    if extra or n < 2:
        raise ValueError("expected equal directions with at least two frames each")
    _check_budget(source.size, source.count)
    for key in ("pivots", "durations_ms"):
        if key in job and len(job[key]) not in (n, source.count):
            raise ValueError(f"{key} needs one value per frame, shared or direction-major")
    return source


def read_masks(path, source, resolve, header):
    if path.is_dir():
        masks = _sequence(vid2sheet.png_sequence(path), resolve, header)
        if source and (masks.count != source.count or masks.size != source.size):
            raise ValueError("contact_masks must match frame count and dimensions")
        return masks
    size = _png_size(path, header)
    if source is None:  # The input is a slot or a prior step during planning.
        return None
    if not source.boxes or size != header(source.paths[0]):
        raise ValueError("contact_masks needs a matching PNG sheet or a PNG directory")
    return Source(source.size, [path], source.boxes)


def _tiny_loop_note(source, report, dest):
    """Write an exact-scale last/first preview for the direction with the largest wrap change."""
    from collections import deque
    from itertools import islice

    from PIL import Image

    index, direction = max(enumerate(report["directions"]), key=lambda item: item[1]["seam"]["delta"])
    seam = direction["seam"]
    count = report["frames_per_direction"]
    frames = islice(source.images(), index * count, (index + 1) * count)
    first = next(frames)
    last = deque(frames, maxlen=1)[0]
    width, height = (side * 8 for side in source.size)
    preview = Image.new("RGBA", (2 * width, height))
    for i, image in enumerate((last, first)):
        preview.paste(image.convert("RGBA").resize((width, height), Image.Resampling.NEAREST), (i * width, 0))
    name = "loop-preview-800.png"
    preview.save(dest / name)
    report["images"].append(name)
    report["review_state"] = "needs review"
    report["warnings"].append(
        "A jump of a single leg or a missing step can go undetected at this size "
        f"(largest last-to-first change {seam['delta']:.2%} versus the usual frame-to-frame change "
        f"{seam['median_delta']:.2%} in direction {index + 1}), so inspect {name} at 800% (last frame at left)."
    )


def animqa(job, dest, resolve, render):
    import animqa_metrics
    from contract import _image_header

    validate(job)
    options = {**DEFAULTS, **job, "asked": sorted(set(job) & set(THRESHOLDS))}
    source = read_source(resolve(job["input"]), options, resolve, _image_header)
    options.update(scaled_thresholds(source.size, job))
    masks = None
    if "contact_masks" in job:
        masks = read_masks(resolve(job["contact_masks"]), source, resolve, _image_header)
    report, sheets = animqa_metrics.analyze(source, masks, options)
    for finding in report["issues"]:
        finding["severity"] = finding_severity(finding["code"], options, masks is not None)
    errors = [finding for finding in report["issues"] if finding["severity"] == "error"]
    counts = Counter(item["code"] for item in report["issues"])
    report.update(schema="artpipe.animqa.v1", ok=not errors, integrity_ok=True,
                  warnings=[f"{code} ({n})" for code, n in sorted(counts.items())],
                  thresholds={key: options[key] for key in THRESHOLDS}, images=list(IMAGES))
    for image, name in zip(sheets, IMAGES):
        image.save(dest / name)
    if report["loop"] and max(source.size) <= 48:
        if not errors:
            report["ok"] = None
        _tiny_loop_note(source, report, dest)
    target = dest / "qa.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target
