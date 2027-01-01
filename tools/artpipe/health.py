"""Per-result health. Import no codecs or numerical packages during planning."""
import json
import math
from pathlib import Path
import re
import time

import depth_map


FIELDS = {
    "image": ("width", "height", "alpha_coverage", "halo", "edge_coverage", "clipped_rgb", "uniform_ratio", "stddev"),
    "animation": ("frames", "jitter_px", "pivot_drift_px", "loop_seam", "palette_count", "trim_ratio"),
    "audio": ("peak", "true_peak_dbtp", "integrated_lufs", "clipped_samples", "silence_ratio",
              "dc_offset", "boundary_jump", "seconds"),
    "video": ("seconds", "fps", "black_frames", "frozen_frames", "flicker"),
    "mesh": ("triangles", "open_edges", "nonmanifold_edges", "components", "scale", "uv_coverage",
             "materials", "draw_calls", "texture_sizes", "max_texture_side"),
    "text": ("length", "language"),
    "other": (),
}
OPTIONAL = ("true_peak_dbtp", "integrated_lufs", "black_frames", "frozen_frames", "flicker",
            "jitter_px", "loop_seam", "palette_count")
METRICS = set().union(*FIELDS.values())
SUMMARY = {"image": ("width", "height", "alpha_coverage", "uniform_ratio"),
           "animation": ("frames", "pivot_drift_px", "jitter_px", "loop_seam"),
           "audio": ("peak", "clipped_samples", "silence_ratio", "integrated_lufs"),
           "video": ("seconds", "fps", "black_frames", "frozen_frames", "flicker"),
           "mesh": ("triangles", "open_edges", "nonmanifold_edges", "components"),
           "text": FIELDS["text"]}


def validate(options):
    if not isinstance(options, dict) or options.keys() - {"measure", "limits"}:
        raise ValueError("health expects an object with measure and/or limits")
    names = options.get("measure", [])
    if not isinstance(names, list) or any(not isinstance(k, str) or k not in METRICS for k in names):
        raise ValueError("health.measure expects a list of metric names")
    limits = options.get("limits", {})
    if not isinstance(limits, dict):
        raise ValueError("health.limits expects an object")
    for key, rule in limits.items():
        if key not in METRICS or not isinstance(rule, dict) or not rule:
            raise ValueError(f"Invalid health limit for {key}")
        if key in ("language", "texture_sizes"):
            kind = {"language": str, "texture_sizes": list}[key]
            if set(rule) != {"eq"} or type(rule["eq"]) is not kind:
                raise ValueError(f"health.limits.{key} expects eq with a {kind.__name__}")
            if kind is list and any(not isinstance(s, list) or len(s) != 2 or
                                    any(type(x) is not int or x <= 0 for x in s) for s in rule["eq"]):
                raise ValueError("health.limits.texture_sizes expects [width, height] pairs")
        elif (rule.keys() - {"min", "max", "eq"} or
              any(type(x) not in (int, float) or not math.isfinite(x) for x in rule.values()) or
              rule.get("min", -math.inf) > rule.get("max", math.inf) or
              ("eq" in rule and len(rule) > 1)):
            raise ValueError(f"health.limits.{key} expects finite ordered min/max or eq")


def media_type(path, step):
    name, ext = path.name, path.suffix.lower()
    if name in ("atlas.json", "frames.json", "animexport.json", "flipbook.json",
                "dircheck.json", "frames") or step.get("kind") in ("pixelanim", "animqa"):
        return "animation"
    if name == "atlas.png" and path.with_suffix(".json").is_file():
        return "animation"
    if ext in (".png", ".jpg", ".jpeg", ".webp", ".avif", ".ktx2", ".exr", ".ora", ".svg"):
        return "image"
    if ext == ".wav" or name in ("audioqa.json", "wavcheck.json", "audiopack.json"):
        return "audio"
    if ext == ".glb" or name == "glbcheck.json":
        return "mesh"
    if ext in (".mp4", ".webm"):
        return "video"
    if ext in (".txt", ".vtt", ".srt", ".ttml") or name in ("alignment.json", "bank.json"):
        return "text"
    return "other"


def record(path, step, *, analysis=None, image=None, size=None, pcm=None, input_path=None):
    """Reuse structural decodes. A failed probe never changes the decode verdict."""
    start = time.perf_counter()
    options = step.get("health", {})
    requested = set(options.get("measure", ())) | options.get("limits", {}).keys()
    media = media_type(path, step)
    values = dict.fromkeys(FIELDS[media])
    result = {"media": media, "metrics": values}
    problem = None
    try:
        if media == "image":
            if path.suffix.lower() == ".ora":
                import zipfile
                from PIL import Image
                with zipfile.ZipFile(path) as archive, archive.open("mergedimage.png") as raw, Image.open(raw) as merged:
                    image = merged.convert("RGBA")
            if size:
                values["width"], values["height"] = size
            if image is not None:
                from qacheck import image_metrics
                values["width"], values["height"] = image.size
                data, _, _ = image_metrics(depth_map.eight_bit(image).convert("RGBA"), {"alpha_threshold": 0, "uniform": True})
                values.update((k, data[k]) for k in values if k in data)
        elif media == "mesh":
            from qacheck import glb_metrics
            geo = analysis["geometry"]
            topo = glb_metrics(analysis)
            sides = (analysis["bounds"] or {}).get("size", [])
            sizes = [i["size"] for i in analysis["images"]["items"]]
            values.update((k, topo[k]) for k in ("triangles", "open_edges", "nonmanifold_edges"))
            values.update(components=geo["topology"]["components"] if topo["open_edges"] is not None else None,
                          scale=max(sides, default=None), uv_coverage=geo.get("uv_coverage"),
                          materials=analysis["materials"]["count"], draw_calls=geo.get("draw_calls"),
                          texture_sizes=sizes if all(sizes) else None,
                          max_texture_side=max((max(s) for s in sizes), default=0) if all(sizes) else None)
        elif media == "audio":
            import wavcheck
            data = analysis.get("technical") or analysis.get("qa") or analysis
            if pcm is not None:
                data = {**data, **wavcheck.pcm_health(pcm, data["bits"])}
            values.update((k, data[k]) for k in values if k in data)
            values["silence_ratio"] = data.get("zero_ratio")
            if loop := analysis.get("loop") or data.get("loop"):
                values["boundary_jump"] = loop["boundary_jump"]
            if path.suffix.lower() == ".wav" and requested.intersection(("integrated_lufs", "true_peak_dbtp")):
                values.update(wavcheck.levels(path, data["sample_rate"]))
        elif media == "text":
            from health_media import text_metrics
            text_metrics(path, step, analysis, values, input_path)
        elif media == "video":
            from health_media import video_metrics
            video_metrics(path, values, requested)
        elif media == "animation":
            from health_media import animation_metrics
            animation_metrics(path, analysis, image, values, requested, input_path)
        else:
            result["reason"] = "No media probe for this primary"
    except Exception as exc:
        problem = f"{type(exc).__name__}: {exc}"[:200]
    missing = {}
    for key, value in values.items():
        try:
            json.dumps(value, allow_nan=False)
        except (ValueError, TypeError):
            values[key] = None
        if values[key] is None:
            if key in OPTIONAL and key not in requested:
                missing[key] = "not requested"
            elif (media == "animation" and type(values["frames"]) is int
                  and key in ("jitter_px", "loop_seam") and values["frames"] < (3 if key == "jitter_px" else 2)):
                missing[key] = "too few frames"
            else:
                missing[key] = problem or "unavailable"
    if missing:
        result["unavailable"] = missing
    result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 3)
    return result


SAME = "Nothing changed: this picture equals {} in every pixel. Correct this step and run it again."


def same_picture(source, path):
    """Whether a finished picture shows exactly what its source shows."""
    comparison = picture_change(source, path)
    return comparison is not None and comparison.get("changed_pixels") == 0


def picture_change(source, path, *, color=None):
    """Compare decoded single-frame raster pixels. Bounds are half-open."""
    if source is None:
        return None
    source, path = Path(source), Path(path)
    if not {source.suffix.lower(), path.suffix.lower()} <= {".png", ".jpg", ".jpeg", ".webp"} or not source.is_file():
        return None
    from PIL import Image, ImageChops, ImageColor

    target = ImageColor.getrgb(color) if isinstance(color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", color) else None

    with Image.open(source) as before, Image.open(path) as after:
        if max(getattr(before, "n_frames", 1), getattr(after, "n_frames", 1)) > 1:
            return None
        if before.size != after.size:
            return {"source_size": list(before.size), "output_size": list(after.size)}
        width, height = after.size
        before, after = depth_map.eight_bit(before), depth_map.eight_bit(after)
        count, matching, boxes = 0, 0, []
        for top in range(0, height, 256):
            region = (0, top, width, min(top + 256, height))
            observed = after.crop(region).convert("RGBA")
            diff = ImageChops.difference(before.crop(region).convert("RGBA"), observed)
            red, green, blue, alpha = diff.split()
            changed = ImageChops.lighter(ImageChops.lighter(red, green), ImageChops.lighter(blue, alpha))
            if box := changed.getbbox():
                boxes.append((box[0], top + box[1], box[2], top + box[3]))
                count += changed.width * changed.height - changed.histogram()[0]
                if target:
                    rgb = ImageChops.difference(observed.convert("RGB"), Image.new("RGB", observed.size, target))
                    r, g, b = rgb.split()
                    matches = ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda level: 0 if level else 255)
                    visible = ImageChops.darker(observed.getchannel("A"), changed)
                    matching += visible.width * visible.height - ImageChops.darker(visible, matches).histogram()[0]
        result = {"changed_pixels": count, "pixels": width * height}
        if boxes:
            result["bounds"] = [min(box[0] for box in boxes), min(box[1] for box in boxes),
                                max(box[2] for box in boxes), max(box[3] for box in boxes)]
        if target:
            result["color_match"] = {"color": color, "changed_pixels": matching}
        return result


def measured(result, kind):
    """One factual summary for a reviewer. It does not grade the result."""
    comparison = result.get("comparison") or {}
    data = result.get("health") or {}
    values = data.get("metrics") or {}
    lines = []
    if "changed_pixels" in comparison:
        count = comparison["changed_pixels"]
        if count:
            box = ", ".join(map(str, comparison["bounds"]))
            lines.append(f"{count / comparison['pixels']:.2%} of pixels changed in [{box}]")
        else:
            lines.append("No pixels changed")
    elif "source_size" in comparison:
        shapes = ["×".join(map(str, comparison[key])) for key in ("source_size", "output_size")]
        lines.append(f"Size changed from {shapes[0]} to {shapes[1]}")
    if kind == "cutout":
        alpha_shape = result.get("alpha_shape") or {}
        if "holes" in alpha_shape:
            lines.append(f"{alpha_shape['holes']} enclosed transparent regions")
        if touches := alpha_shape.get("touches_border"):
            lines.append("Foreground touches " + ", ".join(touches))
        if (alpha := values.get("alpha_coverage")) is not None:
            lines.append(f"{alpha:.1%} foreground coverage")
        if not alpha_shape and (edge := values.get("edge_coverage")) is not None:
            lines.append(f"{edge:.1%} foreground at the canvas edge")
    elif data.get("media") == "audio":
        if (silent := values.get("silence_ratio")) is not None:
            lines.append(f"{silent:.1%} silent samples")
        if (clipped := values.get("clipped_samples")) is not None:
            lines.append(f"{clipped} clipped samples")
    if not lines and values.get("width") and values.get("height"):
        lines.append(f"{values['width']}×{values['height']} px")
    if not lines and values.get("seconds") is not None:
        lines.append(f"{values['seconds']:.2f} s")
    if match := comparison.get("color_match"):
        lines.append(f"{match['changed_pixels']} changed pixels exactly match {match['color']}")
    return ". ".join(lines) + "." if lines else None


def brief(rows):
    summary = {}
    for row in rows:
        health = (row.get("result") or {}).get("health")
        if health:
            media = health["media"]
            values = health["metrics"]
            summary[row["id"]] = {"media": media, "ms": health["elapsed_ms"], **{
                k: round(values[k], 5) if type(values[k]) is float else values[k]
                for k in SUMMARY.get(media, ()) if values.get(k) is not None}}
    return summary
