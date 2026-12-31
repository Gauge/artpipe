"""Backward-compatible trace plugin backed by the unified vectorise building block."""

import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageOps

import vectorise
from depth_map import eight_bit


def find_vtracer():
    return vectorise.find_vtracer()


def _detail_scale(rgba, mode):
    """How much to enlarge before tracing. VTracer places corners on whole pixels, so a shape a few pixels wide
    needs more of them; a picture whose drawn part is already large is traced as it is."""
    box = rgba.getchannel("A").getbbox()
    if mode == "pixel" or box is None:
        return 1
    return max(1, min(4, 1024 // max(box[2] - box[0], box[3] - box[1]), 4096 // max(rgba.size)))


def _solid(rgba, scale):
    """The picture with a hard outline at half cover, enlarged `scale` times.

    VTracer draws every pixel that is not fully clear as solid. Soft edge pixels would become extra shapes in
    stray colours around the picture, so they take the colour of the solid pixels next to them, or go."""
    from upscale import bleed

    alpha = np.asarray(rgba.getchannel("A"))
    if alpha.min() == 255:
        solid = rgba
    else:
        sure = next((alpha >= least for least in (250, 128) if (alpha >= least).any()), alpha > 0)
        rgb = bleed(np.dstack((np.asarray(rgba)[..., :3], np.where(sure, 255, 0).astype(np.uint8))))
        solid = Image.fromarray(np.dstack((rgb, alpha)))
    if scale > 1:
        size = (rgba.width * scale, rgba.height * scale)
        # Smoothly enlarged colours would run into each other and lose the inner shapes; only the outline is smooth.
        colour, cover = solid.convert("RGB"), solid.getchannel("A")
        solid = colour.resize(size, Image.Resampling.NEAREST).convert("RGBA")
        solid.putalpha(cover.resize(size, Image.Resampling.BICUBIC))
    cover = np.asarray(solid.getchannel("A"))
    half = 128 if cover.max() >= 128 else max(1, int(cover.max()) // 2)
    shown = (cover >= half)[..., None]
    return Image.fromarray(np.where(shown, np.dstack((np.asarray(solid)[..., :3], np.full_like(cover, 255))), 0).astype(np.uint8))


def _prepare_input(src_path, tmp_dir, clustering, input_mode, threshold, mode="pixel"):
    """(prepared picture, source, its mode, whether it has transparency); the prepared one may be larger."""
    with Image.open(src_path) as opened:
        orig_mode = opened.mode
        rgba = eight_bit(ImageOps.exif_transpose(opened)).convert("RGBA")
    w, h = rgba.size
    arr = np.asarray(rgba, dtype=np.uint8)
    has_transparency = bool(np.any(arr[..., 3] < 250))

    prep_path = Path(tmp_dir) / "prepared.png"
    if input_mode == "alpha_mask":
        fg = arr[..., 3] >= threshold
        if not np.any(fg):
            raise ValueError("alpha_mask produced an empty foreground at the given threshold")
        bw = np.where(fg, 0, 255).astype(np.uint8)
        Image.fromarray(bw, mode="L").convert("RGB").save(prep_path)
    elif input_mode == "luma_white" or (clustering == "bw" and has_transparency):
        white = Image.new("RGBA", (w, h), (255, 255, 255, 255))
        flat = Image.alpha_composite(white, rgba).convert("RGB")
        flat.save(prep_path)
    elif clustering == "bw":
        rgba.save(prep_path)
    else:
        if not arr[..., 3].any():
            raise ValueError("No visible foreground to trace")
        _solid(rgba, _detail_scale(rgba, mode)).save(prep_path)
    return prep_path, rgba, orig_mode, has_transparency


def _fidelity_metrics(source_rgba, rendered_rgba):
    a = np.asarray(source_rgba, dtype=np.float32)
    b = np.asarray(rendered_rgba, dtype=np.float32)
    ma = a[..., 3] >= 128
    mb = b[..., 3] >= 128
    union = int(np.sum(ma | mb))
    inter = int(np.sum(ma & mb))
    iou = round(inter / union, 4) if union > 0 else 1.0
    if union > 0:
        diff = a[ma | mb, :3] - b[ma | mb, :3]
        rmse = round(float(np.sqrt(np.mean(diff * diff))) / 255.0, 4)
    else:
        rmse = 0.0
    return {"silhouette_iou": iou, "rgb_rmse": rmse}


def run(step, dest, resolve, render):
    del render
    dest = Path(dest)
    src = Path(resolve(step["input"]))
    svg_path = dest / "vector.svg"
    previews_dir = dest / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=dest) as tmp_dir:
        contour_stats, detail = None, 1
        if "contours" in step:
            from .contours import build

            source_rgba, contour_stats = build(
                step,
                src,
                dest,
                Path(tmp_dir),
                lambda s_in, p_out, rw, rh: vectorise.rasterise_svg(s_in, rw, rh, out_png=p_out),
            )
            w, h = source_rgba.size
            orig_mode, has_alpha = "silhouette", True
            tool = {"name": "manifold3d", "version": "3.2.1"}
        else:
            if src.suffix.lower() == ".json":
                raise ValueError("polygon input requires contours")
            vtracer_bin = find_vtracer()
            tool = {"name": "vtracer", "version": vectorise.vtracer_version(vtracer_bin)}
            prep_path, source_rgba, orig_mode, has_alpha = _prepare_input(
                src, tmp_dir, step["clustering"], step["input_mode"], step["threshold"], step["mode"]
            )
            w, h = source_rgba.size
            with Image.open(prep_path) as prepared:
                detail = prepared.width // w

            cmd = [
                vtracer_bin,
                "--input", str(prep_path),
                "--output", str(svg_path),
                "--clustering", step["clustering"],
                "--hierarchical", step["hierarchical"],
                "--mode", step["mode"],
                "--filter-speckle", str(min(128, step["filter_speckle"] * detail)),
                "--color-precision", str(step["color_precision"]),
                "--gradient-step", str(step["gradient_step"]),
                "--path-precision", str(step["path_precision"]),
                "--optimize", str(step["optimize"]),
            ]
            if step["clustering"] == "bw":
                cmd.extend(["--threshold", str(step["threshold"])])
            if step.get("simplify") is not None:
                cmd.extend(["--simplify", str(step["simplify"] * detail)])
            if step.get("max_colors") is not None:
                cmd.extend(["--max-colors", str(step["max_colors"])])

            res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if res.returncode != 0 or not svg_path.is_file():
                raise RuntimeError(f"vtracer failed: {(res.stderr or res.stdout).strip()[:400]}")

        enlarged = {}
        if detail > 1:
            enlarged = {"coord_scale": detail, "path_precision": step["path_precision"]}
            if step["mode"] == "spline":  # half a source pixel turns the enlarged pixel steps back into curves
                enlarged["fit_tolerance"] = .5
        svg_stats = vectorise.normalize_svg(
            svg_path,
            w,
            h,
            fill_color=step.get("fill_color"),
            canonical_hex_lower=False,
            **enlarged,
        )

        rendered_items = []
        preview_rows = []
        native_rgba = None
        crisp = step.get("mode") == "pixel"
        for box in step["preview_sizes"]:
            tw, th = vectorise.scaled_dims(w, h, box)
            out_png = previews_dir / f"scale-{box}.png"
            arr = vectorise.rasterise_svg(svg_path, tw, th, out_png=out_png, crisp_edges=crisp)
            if (tw, th) == (w, h):
                native_rgba = arr
            rendered_items.append({"box": box, "path": out_png, "rgba": arr, "size": [tw, th]})
            preview_rows.append({"target_box": box, "file": f"previews/scale-{box}.png", "size": [tw, th]})

        if native_rgba is None:
            native_rgba = vectorise.rasterise_svg(svg_path, w, h, crisp_edges=crisp)

        if "optical_sizes" in step:
            import optical

            optical.export(step, Image.fromarray(native_rgba, mode="RGBA"), dest, resolve)

        fidelity = _fidelity_metrics(source_rgba, native_rgba)
        sheet = vectorise.build_preview_sheet(np.asarray(source_rgba, dtype=np.uint8), rendered_items)
        sheet.save(dest / "preview.png")

    meta = {
        "schema": "artpipe.trace.v1",
        "tool": tool,
        **({"contours": contour_stats} if contour_stats else {}),
        "source": {
            "file": src.name,
            "size": {"w": w, "h": h},
            "mode": orig_mode,
            "has_transparency": has_alpha,
        },
        "settings": {
            "clustering": step["clustering"],
            "hierarchical": step["hierarchical"],
            "mode": step["mode"],
            "input_mode": step["input_mode"],
            "filter_speckle": step["filter_speckle"],
            **({"detail_scale": detail} if detail > 1 else {}),
            "color_precision": step["color_precision"],
            "gradient_step": step["gradient_step"],
            "simplify": step.get("simplify"),
            "path_precision": step["path_precision"],
            "max_colors": step.get("max_colors"),
            "optimize": step["optimize"],
            "threshold": step["threshold"],
            "fill_color": step.get("fill_color"),
        },
        "svg": svg_stats,
        "fidelity": fidelity,
        "previews": preview_rows,
    }
    (dest / "trace.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return svg_path


def measure(step, path):
    return vectorise.measure_vector_outputs(step, Path(path))
