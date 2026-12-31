"""Runtime execution for the CPU vectorise building block."""

import json
from pathlib import Path

import vectorise


def run(step, dest, resolve, render):
    del render
    dest = Path(dest)
    src = Path(resolve(step["input"]))

    vectorise.vectorise_image(
        src,
        dest,
        mode=step.get("mode", "layered"),
        colors=step.get("colors"),
        palette=step.get("palette"),
        space=step.get("space", "oklab"),
        smoothing=step.get("smoothing"),
        corner_threshold=step.get("corner_threshold"),
        min_area=step.get("min_area"),
        layering=step.get("layering", "stacked"),
        curve_mode=step.get("curve_mode", "spline"),
        subpixel=step.get("subpixel"),
        input_source=step.get("input_source", "auto"),
        threshold=step.get("threshold", 128),
        adaptive=step.get("adaptive", False),
        adaptive_window=step.get("adaptive_window", 31),
        defringe=step.get("defringe", True),
        defringe_aa=step.get("defringe_aa", True),
        denoise=step.get("denoise", 0),
        fill_color=step.get("fill_color"),
        paper=step.get("paper"),
        path_precision=step.get("path_precision", 2),
        preview_sizes=step.get("preview_sizes") or [32, 64, 128, 256],
        contours=step.get("contours"),
        svg_name="out.svg",
        meta_name="vector.json",
        write_previews=True,
        seed=int(step.get("seed", 0) or 0),
    )

    svg_path = dest / "out.svg"
    if step.get("optical_sizes") is not None:
        from PIL import Image
        import optical

        meta_size = vectorise.inspect_svg(svg_path)["viewBox"].split()
        w, h = int(float(meta_size[2])), int(float(meta_size[3]))
        native_rgba = vectorise.rasterise_svg(svg_path, w, h, crisp_edges=(step.get("curve_mode") == "pixel"))
        optical.export(step, Image.fromarray(native_rgba, mode="RGBA"), dest, resolve)

    return svg_path


def warnings(step, dest):
    facts = json.loads((Path(dest) / "vector.json").read_text(encoding="utf-8")).get("input_facts", {})
    if "between_tones" not in facts:
        return []
    taken, lost = ("bright", "dark") if step.get("input_source") == "luma_inv" else ("dark", "bright")
    return [f"This picture has no transparency, so the silhouette is only what is {taken} in it. {lost.capitalize()} parts of the thing "
            "are missing. For its whole outline cut it out first (./art route cutout) and give that."]


def measure(step, path):
    return vectorise.measure_vector_outputs(step, Path(path))
