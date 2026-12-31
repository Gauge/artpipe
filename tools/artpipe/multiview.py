"""Plan a joint MV-Adapter pass and expose its views as plain PNGs, sheet.png, views.json and frames.json."""

import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import design_views
import model_profiles as profiles
import vid2sheet
from paths import code_root, package_path, runtime_home, runtime_path


DEFAULTS = dict(views=4, elevation=0, resolution=768, strength=1.0, steps=30,
                cfg=3.0, prompt="", negative="", offload="model", unload_idle=True,
                normalize=False, consistency=False, tries=3, seed=42)
FIELDS = "input angles names base only recolor " + " ".join(DEFAULTS)
REQUIRED = "input"
REFERENCE_SHARE = 0.7    # longest side of the subject in the reference, share of the square
SHRINK = 0.85            # the reference gets this much smaller after a view that touches the frame
SEED_STEP = 100_003      # far enough that a retry does not repeat another variant's seed
LOCK = code_root / "workflows/artpipe/multiview.lock.json"


def angles(job):
    """Preserve the requested order, with zero at the reference and no duplicate endpoint."""
    if "angles" in job:
        return [a % 360 for a in job["angles"]]
    count = job.get("views", DEFAULTS["views"])
    return [360 * i / count for i in range(count)]


def view_names(job) -> list[str]:
    if "names" in job:
        return list(job["names"])
    seen: set[str] = set()
    return [design_views.angle_name(a, i, seen) for i, a in enumerate(angles(job))]


def emits_views_sheet(job) -> bool:
    return bool(
        job.get("normalize")
        or job.get("consistency")
        or "names" in job
        or "base" in job
        or "only" in job
        or "recolor" in job
    )


def validate(job):
    def number(n):
        return type(n) in (int, float) and math.isfinite(n)

    for key in ("prompt", "negative"):
        if not isinstance(job.get(key, ""), str):
            raise ValueError(f"{key} must be text")
    for key, lo, hi in (("views", 2, 16), ("resolution", 256, 1024), ("steps", 1, 1000)):
        n = job.get(key, DEFAULTS[key])
        if type(n) is not int or not lo <= n <= hi:
            raise ValueError(f"{key} must be an integer in {lo}..{hi}")
    if type(job.get("tries", 1)) is not int or not 1 <= job.get("tries", 1) <= 3:
        raise ValueError("tries must be an integer in 1..3")
    if job.get("resolution", DEFAULTS["resolution"]) % 64:
        raise ValueError("resolution must be a multiple of 64")
    if "angles" in job:
        values = job["angles"]
        if not isinstance(values, list) or not 2 <= len(values) <= 16 or not all(map(number, values)):
            raise ValueError("angles needs 2..16 azimuths in degrees")
        if len(set(angles(job))) != len(values):
            raise ValueError("angles must be distinct modulo 360")
        if "views" in job and job["views"] != len(values):
            raise ValueError("views must match the length of angles")
    order = angles(job)
    if "names" in job:
        names = job["names"]
        if not isinstance(names, list) or len(names) != len(order):
            raise ValueError("names must match the number of views")
        seen: set[str] = set()
        for vname in names:
            if (not isinstance(vname, str)
                    or not design_views.VIEW_NAME_RE.fullmatch(vname)
                    or vname in design_views.RESERVED_VIEW_NAMES
                    or vname in seen):
                raise ValueError(f"invalid or duplicate view name {vname!r}")
            seen.add(vname)
    for key, lo, hi in (("elevation", -89, 89), ("strength", 0, 2), ("cfg", 1, 30)):
        n = job.get(key, DEFAULTS[key])
        if not number(n) or not lo <= n <= hi:
            raise ValueError(f"{key} must be in {lo}..{hi}")
    if job.get("offload", DEFAULTS["offload"]) not in ("model", "block"):
        raise ValueError("offload must be model or block (configure offload explicitly; auto selection is disabled)")
    for bkey in ("unload_idle", "normalize"):
        if type(job.get(bkey, False)) is not bool:
            raise ValueError(f"{bkey} must be a boolean")
    if "consistency" in job:
        design_views.parse_consistency(job["consistency"])
    if "base" in job and (not isinstance(job["base"], str) or not job["base"].strip()):
        raise ValueError("base must be a views.json or frames.json path")
    if "only" in job:
        if "base" not in job:
            raise ValueError("only requires base")
        if "recolor" in job:
            raise ValueError("use either only or recolor with base, not both")
        only = job["only"]
        resolved_names = view_names(job)
        if not isinstance(only, list) or not (1 <= len(only) <= len(order)):
            raise ValueError("only needs a nonempty subset of view names or indices")
        for item in only:
            if type(item) is int:
                if not 0 <= item < len(order):
                    raise ValueError(f"only index {item} out of range")
            elif not isinstance(item, str) or item not in resolved_names:
                raise ValueError(f"only view {item!r} not in {resolved_names}")
    if "recolor" in job:
        if "base" not in job:
            raise ValueError("recolor requires base")
        design_views.validate_recolor_list(job["recolor"])
    if "base" in job and "only" not in job and "recolor" not in job:
        raise ValueError("base requires only (to regenerate selected views) or recolor")


def interpreter(package):
    return package / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def weights():
    from model_records import lock_rows
    return lock_rows("workflows/artpipe/multiview.lock.json")


def missing(package):
    files = (interpreter(package), package / "source/mvadapter/pipelines/pipeline_mvadapter_i2mv_sdxl.py")
    problems = [str(path) for path in files if not path.is_file()]
    venv = package / ".venv"
    sites = [venv / "Lib/site-packages", *venv.glob("lib/python*/site-packages")]
    for name in ("torch", "diffusers", "transformers", "accelerate", "einops", "safetensors",
                 "PIL", "numpy", "huggingface_hub", "tokenizers"):
        if not any((site / name / "__init__.py").is_file() for site in sites):
            problems.append("packages/mvadapter: " + name)
    return problems


def _generate(options, source, dest):
    package = package_path(runtime_home, "mvadapter")
    if missing(package):
        raise RuntimeError("Install MV-Adapter first, see docs/artpipe/workflows/images.md#multiview")
    for row in weights():
        file = runtime_path(row["path"])
        if not file.is_file() or file.stat().st_size != row["bytes"]:
            raise RuntimeError("Missing or changed MV-Adapter file: " + row["path"])
    command = [str(interpreter(package)), "-I", "-B", str(Path(__file__).with_name("mvadapter_worker.py"))]
    checkpoint = profiles.files({"kind": "multiview", "model": options["model"]})["checkpoint"]
    request = dict(options=options, reference=str(source), dest=str(dest),
                   package=str(package), models=str(runtime_path("models/mvadapter")),
                   checkpoint=str(runtime_path(Path("comfyui/models/checkpoints") / checkpoint)))
    from step_measure import environment

    priority = options.get("queue_priority")
    queue = {} if priority is None else {"ARTPIPE_GPU_PRIORITY": str(priority)}
    log = dest / "worker.log"
    with log.open("w") as errors:
        start = time.monotonic()
        result = subprocess.run(command, input=json.dumps(request), text=True, stdout=subprocess.PIPE,
                                stderr=errors, env=environment(dict(os.environ, HF_HUB_OFFLINE="1",
                                                                    TRANSFORMERS_OFFLINE="1", **queue)))
    if result.returncode:
        detail = log.read_text(errors="replace").strip()[-600:]
        raise RuntimeError(f"MV-Adapter failed ({result.returncode}), see {log}. {detail}")
    return {**json.loads(result.stdout), "wall_seconds": round(time.monotonic() - start, 3)}


def _frames(folder, count, side):
    """The views of one try as arrays, refused when the worker wrote something else."""
    import numpy as np
    from PIL import Image

    paths = vid2sheet.png_sequence(folder / "frames")
    if len(paths) != count:
        raise ValueError("MV-Adapter returned the wrong number of views")
    views = []
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            if (path.name != f"{i:04d}.png" or image.size != (side, side)
                    or image.mode != "RGBA" or image.format != "PNG"):
                raise ValueError(f"Invalid view {path.name}")
            if all(lo == hi for lo, hi in image.getextrema()[:3]):
                raise ValueError(f"Empty or uniform view {path.name}")
            views.append(np.asarray(image))
    return views


def _draw(job, options, ref_path, dest, priority=None):
    """Draw until no view is cut off or broken. Leaves the best try in dest/frames, the others in tries/N."""
    import numpy as np
    from PIL import Image

    import mvadapter_worker
    import view_check

    names = view_names(job)
    # Views taken over from `base` are not redrawn, so their old defects must not cost a try.
    wanted = {names[i] if type(i) is int else i for i in job.get("only", names)}
    side, share, rows, stopped = options["resolution"], REFERENCE_SHARE, [], []
    source = np.asarray(mvadapter_worker.reference_image(ref_path, side).convert("RGBA"))
    for n in range(job.get("tries", DEFAULTS["tries"])):
        folder = dest if n == 0 else dest / "tries" / str(n + 1)
        folder.mkdir(parents=True, exist_ok=True)
        seed = (options["seed"] + n * SEED_STEP) % 2**63
        try:
            stats = _generate({**options, "seed": seed, "reference_share": share, "queue_priority": priority}, ref_path, folder)
        except RuntimeError as error:
            if not rows:
                raise
            stopped = [f"Try {n + 1} stopped, an earlier one was kept: {str(error)[:200]}"]
            break
        views = _frames(folder, len(names), side)
        found = view_check.inspect(source, *zip(*[(v, name) for v, name in zip(views, names) if name in wanted]))
        rows.append(dict(seed=seed, reference_share=share, **found, metrics=stats))
        if found["ok"]:
            break
        if found["cut_off"]:
            share = round(share * SHRINK, 3)
    kept = min(range(len(rows)), key=lambda i: view_check.score(rows[i]))
    if kept:
        (dest / "tries/1").mkdir()
        (dest / "frames").rename(dest / "tries/1/frames")
        (dest / "tries" / str(kept + 1) / "frames").rename(dest / "frames")
    best = rows[kept]
    options["seed"] = best["seed"]
    return best["metrics"], {"kept_try": kept + 1, "ok": best["ok"], "warnings": view_check.warnings(best, len(rows)) + stopped,
                             "tries": rows}


def warnings(dest):
    file = dest / "frames.json"
    return json.loads(file.read_text()).get("check", {}).get("warnings", []) if file.is_file() else []


def multiview(job, dest, resolve, render):
    import numpy as np
    from PIL import Image

    validate(job)
    if "recolor" in job:
        _, record = design_views.recolor_viewset(job, dest, resolve, write_frames=True)
        w, h = record["scale"]["canvas"]
        order = [v["yaw"] for v in record["views"]]
        options = {key: job.get(key, value) for key, value in DEFAULTS.items()}
        options.update(angles=order, views=len(order), resolution=w)
        data = dict(
            schema=vid2sheet.SCHEMA, count=len(order), size=[w, h],
            anchor=[w // 2, record["scale"]["ground_y_px"]], blend="normal", fps=24, loop=False,
            angles=order, elevation=record["camera"]["elevation_deg"], generation=options,
            metrics={"mode": "cpu_recolor"}, views_record="views.json",
            consistency=record["consistency"],
            multiview_lock=hashlib.sha256(LOCK.read_bytes()).hexdigest(),
        )
        target = dest / "frames.json"
        target.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
        return target

    order = angles(job)
    options = {key: job.get(key, value) for key, value in DEFAULTS.items()}
    options.update(angles=order, views=len(order), model=profiles.model_id(job))
    side = options["resolution"]
    ref_path = resolve(job["input"])
    stats, checked = _draw(job, options, ref_path, dest, getattr(render, "priority", None))
    paths = vid2sheet.png_sequence(dest / "frames")

    extra_fields = {}
    if emits_views_sheet(job):
        names = view_names(job)
        with Image.open(ref_path) as ref_im:
            ref_rgba = np.asarray(ref_im.convert("RGBA"), dtype=np.uint8)
        ref_has_alpha = int(ref_rgba[:, :, 3].min()) < 250 and bool((ref_rgba[:, :, 3] >= 128).any())

        scale = {
            "canvas": [side, side],
            "figure_height_px": int(round(side * 0.86)),
            "ground_y_px": int(round(side * 0.95)),
            "center_x_px": side // 2,
            "figure_height_ratio": 0.86,
            "pixels_per_unit": round(side * 0.86 / 2.0, 2),
        }
        camera = {
            "projection": "orthographic",
            "up": "+Y",
            "forward": "+Z",
            "orbit": "ccw",
            "yaw_90_side": "left",
            "elevation_deg": float(options["elevation"]),
            "ortho_scale": 2.0,
        }

        base_dir = None
        base_by_name: dict[str, dict] = {}
        selected_names = set(names)
        if "base" in job:
            base_dir, base_doc = design_views.load_base_record(resolve(job["base"]))
            scale = dict(base_doc["scale"])
            base_by_name = {v["name"]: v for v in base_doc["views"]}
            selected_names = {
                names[item] if type(item) is int else item
                for item in job["only"]
            }

        do_norm = bool(job.get("normalize", False))
        out_views = []
        sheet_items = []
        cons_entries = []

        for idx, (ang, vname, seq_path) in enumerate(zip(order, names, paths)):
            named_leaf = f"{vname}.png"
            named_file = dest / named_leaf
            if vname not in selected_names and vname in base_by_name:
                src_meta = base_by_name[vname]
                src_png = base_dir / src_meta["file"]
                shutil.copyfile(src_png, named_file)
                shutil.copyfile(src_png, seq_path)
                with Image.open(named_file) as im:
                    arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
                _, fg_mask, _ = design_views.extract_foreground(arr)
                f_info = design_views.silhouette_info(fg_mask)
                out_views.append({
                    **src_meta,
                    "file": named_leaf,
                    "sha256": design_views._sha256(named_file),
                    "inherited": True,
                })
                sheet_items.append((vname, arr))
                r_info = {**f_info, "height_px": src_meta.get("raw_silhouette_height_px", f_info["height_px"])}
                cons_entries.append({
                    "name": vname, "rgba": arr, "normalized": src_meta.get("normalized", do_norm),
                    "yaw": float(ang), "raw_info": r_info, "final_info": f_info,
                })
                continue

            with Image.open(seq_path) as im:
                raw_rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            if do_norm:
                final_rgba, raw_info, final_info = design_views.normalize_figure(
                    raw_rgba,
                    (side, side),
                    figure_height_px=scale["figure_height_px"],
                    ground_y_px=scale["ground_y_px"],
                    center_x_px=scale["center_x_px"],
                    cutout_opaque=True,
                )
                Image.fromarray(final_rgba, mode="RGBA").save(named_file, format="PNG")
                shutil.copyfile(named_file, seq_path)
            else:
                shutil.copyfile(seq_path, named_file)
                final_rgba = raw_rgba
                _, fg_mask, _ = design_views.extract_foreground(raw_rgba)
                raw_info = final_info = design_views.silhouette_info(fg_mask)

            out_views.append({
                "name": vname,
                "file": named_leaf,
                "yaw": float(ang),
                "pitch": float(options["elevation"]),
                "size": [side, side],
                "normalized": do_norm,
                "bbox": final_info["bbox"],
                "pivot": [round(final_info["axis_x"], 2), round(final_info["ground_y"], 2)],
                "silhouette_height_px": int(final_info["height_px"]),
                "raw_silhouette_height_px": int(raw_info["height_px"]),
                "seed": options["seed"],
                "sha256": design_views._sha256(named_file),
                "inherited": False,
            })
            sheet_items.append((vname, final_rgba))
            cons_entries.append({
                "name": vname, "rgba": final_rgba, "normalized": do_norm or True,
                "yaw": float(ang), "raw_info": raw_info, "final_info": final_info,
            })

        design_views.assemble_sheet(
            sheet_items,
            dest / "sheet.png",
            ground_y_px=scale["ground_y_px"] if do_norm else None,
            figure_height_px=scale["figure_height_px"] if do_norm else None,
        )
        check_cons, cons_cfg = design_views.parse_consistency(job.get("consistency", False))
        consistency = design_views.evaluate_consistency(
            cons_entries,
            reference_rgba=ref_rgba,
            reference_name=ref_path.name,
            enable_embeddings=check_cons,
            thresholds=cons_cfg,
        )
        views_doc = {
            "schema": design_views.SCHEMA,
            "reference": out_views[0]["file"],
            "sheet": "sheet.png",
            "camera": camera,
            "scale": scale,
            "views": out_views,
            "consistency": consistency,
        }
        (dest / "views.json").write_text(json.dumps(views_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        extra_fields = {"views_record": "views.json", "consistency": consistency}

    anchor = ([side // 2, int(round(side * 0.95))] if job.get("normalize") else [side // 2, side // 2])
    data = dict(schema=vid2sheet.SCHEMA, count=len(order), size=[side, side],
                anchor=anchor, blend="normal", fps=24, loop=False,
                angles=order, elevation=options["elevation"], generation=options, metrics=stats,
                check=checked, **extra_fields,
                multiview_lock=hashlib.sha256(LOCK.read_bytes()).hexdigest())
    target = dest / "frames.json"
    target.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    return target
