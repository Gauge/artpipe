"""Proof of identical SVG and contour output between legacy main trace and migrated trace on vectorise."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

import registry
from capabilities.trace import run as migrated_trace_run


def _load_git_module(git_ref: str, rel_path: str, mod_name: str, package: str | None = None):
    src = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{git_ref}:{rel_path}"], text=True)
    mod = types.ModuleType(mod_name)
    mod.__file__ = f"<{git_ref}:{rel_path}>"
    if package is not None:
        mod.__package__ = package
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def _make_fixtures(folder: Path) -> dict[str, Path]:
    # 1. Multi-colour icon with transparency and hole
    icon = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    d = ImageDraw.Draw(icon)
    d.polygon([(48, 8), (88, 36), (72, 86), (24, 86), (8, 36)], fill=(220, 68, 52, 255))
    d.ellipse([28, 30, 68, 70], fill=(246, 212, 68, 255))
    d.ellipse([40, 42, 56, 58], fill=(0, 0, 0, 0))
    p_icon = folder / "icon.png"
    icon.save(p_icon)

    # 2. Dark lettering / marks on opaque white
    luma = Image.new("RGB", (128, 64), (255, 255, 255))
    dl = ImageDraw.Draw(luma)
    dl.rectangle([12, 12, 52, 52], fill=(20, 22, 28))
    dl.rectangle([22, 22, 42, 42], fill=(255, 255, 255))
    dl.ellipse([68, 12, 112, 52], fill=(20, 22, 28))
    dl.ellipse([80, 24, 100, 40], fill=(255, 255, 255))
    p_luma = folder / "luma.png"
    luma.save(p_luma)

    # 3. Pixel sprite
    pix = np.zeros((24, 24, 4), dtype=np.uint8)
    pix[4:20, 6:18] = [44, 128, 216, 255]
    pix[7:10, 8:11] = [250, 244, 210, 255]
    pix[7:10, 13:16] = [250, 244, 210, 255]
    pix[14:18, 9:15] = [212, 64, 72, 255]
    p_pix = folder / "pixel.png"
    Image.fromarray(pix, mode="RGBA").save(p_pix)

    # 4. Polygon JSON for Manifold contours
    poly_doc = {
        "size": [64, 64],
        "paths": [
            [[8, 8], [56, 8], [56, 56], [8, 56]],
            [[22, 22], [22, 42], [42, 42], [42, 22]],
        ],
    }
    p_poly = folder / "poly.json"
    p_poly.write_text(json.dumps(poly_doc), encoding="utf-8")

    return {"icon": p_icon, "luma": p_luma, "pixel": p_pix, "poly": p_poly}


def run_equivalence_proof(git_ref: str = "main") -> dict:
    legacy_pkg = types.ModuleType("_legacy_trace_pkg")
    legacy_pkg.__path__ = []
    sys.modules["_legacy_trace_pkg"] = legacy_pkg
    legacy_contours = _load_git_module(
        git_ref,
        "tools/artpipe/capabilities/trace/contours.py",
        "_legacy_trace_pkg.contours",
        package="_legacy_trace_pkg",
    )
    sys.modules["_legacy_trace_pkg.contours"] = legacy_contours
    legacy_run = _load_git_module(
        git_ref,
        "tools/artpipe/capabilities/trace/run.py",
        "_legacy_trace_pkg.run",
        package="_legacy_trace_pkg",
    )

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        fx = _make_fixtures(base)

        cases = [
            ("cc_spline_stacked", {"input": fx["icon"], "clustering": "color-cluster", "hierarchical": "stacked", "mode": "spline"}),
            ("cc_spline_cutout", {"input": fx["icon"], "clustering": "color-cluster", "hierarchical": "cutout", "mode": "spline"}),
            ("cc_polygon_stacked", {"input": fx["icon"], "clustering": "color-cluster", "hierarchical": "stacked", "mode": "polygon"}),
            ("cc_pixel_stacked", {"input": fx["pixel"], "clustering": "color-cluster", "hierarchical": "stacked", "mode": "pixel", "filter_speckle": 0}),
            ("cc_pixel_cutout", {"input": fx["pixel"], "clustering": "color-cluster", "hierarchical": "cutout", "mode": "pixel", "filter_speckle": 0}),
            ("cc_simplify_1", {"input": fx["icon"], "clustering": "color-cluster", "mode": "spline", "simplify": 1.0}),
            ("cc_max_colors_2", {"input": fx["icon"], "clustering": "color-cluster", "mode": "spline", "max_colors": 2}),
            ("cc_opt_0", {"input": fx["icon"], "clustering": "color-cluster", "mode": "spline", "optimize": 0}),
            ("cc_opt_1", {"input": fx["icon"], "clustering": "color-cluster", "mode": "spline", "optimize": 1}),
            ("watershed_spline", {"input": fx["icon"], "clustering": "watershed", "mode": "spline"}),
            ("bw_alpha_mask", {"input": fx["icon"], "clustering": "bw", "input_mode": "alpha_mask", "fill_color": "#112233"}),
            ("bw_rgba_trans", {"input": fx["icon"], "clustering": "bw", "input_mode": "rgba", "threshold": 140}),
            ("bw_luma_white", {"input": fx["luma"], "clustering": "bw", "input_mode": "luma_white", "fill_color": "#223344"}),
            ("bw_polygon", {"input": fx["luma"], "clustering": "bw", "input_mode": "luma_white", "mode": "polygon"}),
            ("bw_pixel", {"input": fx["pixel"], "clustering": "bw", "input_mode": "alpha_mask", "mode": "pixel", "filter_speckle": 0}),
            ("cc_luma_rgba", {"input": fx["luma"], "clustering": "color-cluster", "mode": "spline", "path_precision": 3}),
            ("contour_icon_raw", {"input": fx["icon"], "contours": {"offset_px": 0}}),
            ("contour_icon_off2", {"input": fx["icon"], "contours": {"offset_px": 2.0}}),
            ("contour_icon_mm", {"input": fx["icon"], "contours": {"offset_mm": 0.4, "dpi": 300}, "fill_color": "#1a2b3c"}),
            ("contour_icon_stroke", {"input": fx["icon"], "contours": {"stroke_px": 3.0}}),
            ("contour_luma_evenodd", {"input": fx["luma"], "contours": {"offset_px": 1.0, "fill_rule": "evenodd"}}),
            ("contour_luma_simp", {"input": fx["luma"], "simplify": 0.5, "contours": {"offset_px": 0}}),
            ("contour_poly_nonzero", {"input": fx["poly"], "contours": {"offset_px": 1.5, "fill_rule": "nonzero"}}),
            ("contour_poly_stroke", {"input": fx["poly"], "contours": {"stroke_px": 2.0, "fill_rule": "evenodd"}}),
        ]

        svg_identical = 0
        contours_identical = 0
        contours_total = 0
        meta_identical = 0
        legacy_ms = 0.0
        migrated_ms = 0.0
        preview_ious: list[float] = []
        mismatches: list[str] = []

        for name, raw_opts in cases:
            in_path = Path(raw_opts["input"])
            step = registry.normalize({
                "kind": "trace",
                "input": in_path.name,
                "preview_sizes": [32, 64],
                **{k: v for k, v in raw_opts.items() if k != "input"},
            })
            d_old = base / f"old_{name}"
            d_new = base / f"new_{name}"
            d_old.mkdir()
            d_new.mkdir()

            resolve_fn = lambda _p, p=in_path: p

            t0 = time.perf_counter()
            legacy_run.run(step, d_old, resolve_fn, None)
            legacy_ms += (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            migrated_trace_run.run(step, d_new, resolve_fn, None)
            migrated_ms += (time.perf_counter() - t1) * 1000.0

            old_svg = (d_old / "vector.svg").read_bytes()
            new_svg = (d_new / "vector.svg").read_bytes()
            if old_svg == new_svg:
                svg_identical += 1
            else:
                mismatches.append(f"{name}: vector.svg differs ({hashlib.sha256(old_svg).hexdigest()[:10]} vs {hashlib.sha256(new_svg).hexdigest()[:10]})")

            if "contours" in step:
                contours_total += 1
                if (d_old / "contours.json").read_bytes() == (d_new / "contours.json").read_bytes():
                    contours_identical += 1
                else:
                    mismatches.append(f"{name}: contours.json differs")

            m_old = json.loads((d_old / "trace.json").read_text(encoding="utf-8"))
            m_new = json.loads((d_new / "trace.json").read_text(encoding="utf-8"))
            keys_ok = all(m_old.get(k) == m_new.get(k) for k in ("schema", "tool", "contours", "source", "settings", "svg", "previews"))
            if keys_ok:
                meta_identical += 1
            else:
                mismatches.append(f"{name}: trace.json structural fields differ")

            # Compare scale-64 preview silhouette between legacy magick and pinned resvg_py
            with Image.open(d_old / "previews/scale-64.png") as io_im, Image.open(d_new / "previews/scale-64.png") as in_im:
                a_old = np.asarray(io_im.convert("RGBA"))[..., 3] >= 128
                a_new = np.asarray(in_im.convert("RGBA"))[..., 3] >= 128
                u = int(np.sum(a_old | a_new))
                preview_ious.append(float(np.sum(a_old & a_new)) / u if u > 0 else 1.0)

        return {
            "total_cases": len(cases),
            "svg_byte_identical": svg_identical,
            "contours_total": contours_total,
            "contours_byte_identical": contours_identical,
            "trace_json_identical": meta_identical,
            "preview_scale64_min_iou": round(float(min(preview_ious)), 4),
            "preview_scale64_mean_iou": round(float(np.mean(preview_ious)), 4),
            "legacy_total_ms": round(legacy_ms, 1),
            "migrated_total_ms": round(migrated_ms, 1),
            "speedup_x": round(legacy_ms / max(migrated_ms, 1e-3), 2),
            "mismatches": mismatches,
        }


if __name__ == "__main__":
    import os
    assert os.environ.get("ARTPIPE_HOME"), "set ARTPIPE_HOME to the project data root"
    report = run_equivalence_proof("main")
    print(json.dumps(report, indent=2))
    if report["mismatches"]:
        raise SystemExit(1)
