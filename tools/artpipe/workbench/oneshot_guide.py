"""Build a plain measurement guide (outer sizes, axis cross-sections, round hints,
confidence 0..1) from a chosen one-shot mesh and its inter-seed agreement map."""
import json
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from workbench.oneshot_common import load_mesh, normalized, sizes_in_metres


def build_guide(glb_path: Path, out_json: Path, agreement_npz: Path | None = None,
                sizes_mm: list[float] | None = None, stations: int = 11, tau_pct: float = 2.0) -> dict:
    """Extract outer dimensions and axis cross-sections with calibrated confidence 0..1."""
    if Path(out_json).resolve() == Path(glb_path).resolve():
        raise ValueError("guide output must be separate from the source mesh")
    m = load_mesh(Path(glb_path))
    unit, centre, extent = normalized(m.vertices)
    samples, _ = trimesh.sample.sample_surface(
        trimesh.Trimesh(vertices=unit, faces=m.faces, process=False), 12000, seed=42)
    v = samples * extent + centre
    lo, hi = m.bounds
    ext = hi - lo

    u_scale = 1.0
    supplied_mm = None
    warnings: list[str] = []
    supplied = sizes_in_metres(sizes_mm)
    if supplied is not None:
        tgt = supplied * 1000
        cur_mm = ext * 1000.0
        # Always scale uniformly by the longest axis so an unseen curve/offset
        # in the depth axis never inflates shaft or wall thickness.
        u_scale = float(np.max(tgt) / np.max(cur_mm))
        scaled_mm = cur_mm * u_scale
        supplied_mm = [round(float(x), 1) for x in tgt]
        axis_names = ["x_width", "y_height", "z_depth"]
        for i, name in enumerate(axis_names):
            rel = float(tgt[i] / scaled_mm[i]) if scaled_mm[i] > 0 else float("inf")
            if rel > 1.25 or rel < 0.78:
                warnings.append(
                    f"{name}: supplied {tgt[i]:.1f} mm vs uniform-mesh {scaled_mm[i]:.1f} mm "
                    f"(ratio {rel:.2f}); likely unseen bend, depth compression, or offset part — do not stretch thickness."
                )

    elif Path(glb_path).suffix.lower() not in (".glb", ".gltf"):
        warnings.append("Source coordinates were interpreted as metres. Supply sizes in mm for a unitless export.")
    origin = np.array([centre[0], lo[1], centre[2]])
    v_mm = (v - origin) * (1000 * u_scale)
    lo_m, hi_m = (lo - origin) * (1000 * u_scale), (hi - origin) * (1000 * u_scale)
    ext_mm = ext * (1000 * u_scale)

    v_conf = np.full(len(v_mm), 0.5, dtype=np.float64)
    v_front = np.full(len(v_mm), True, dtype=bool)
    conf_basis = "mesh_only_uncalibrated"
    if agreement_npz is not None:
        with np.load(agreement_npz) as ag:
            pts_o = ag["points_orig"].astype(np.float64)
            dis = ag["med_disagree_pct"].astype(np.float64)
            fr = ag["facing_cam"].astype(bool)
        if (pts_o.shape != (len(dis), 3) or dis.shape != fr.shape or not len(dis)
            or not np.isfinite(pts_o).all() or not np.isfinite(dis).all()):
            raise ValueError("invalid agreement map arrays")
        _, idx = cKDTree(pts_o).query(v, workers=1)
        v_front = fr[idx]
        v_conf = np.clip(np.exp(-dis[idx] / max(tau_pct, 0.1)) * np.where(v_front, 1.0, 0.85), 0.05, 0.98)
        conf_basis = "multi_seed_agreement_and_facing"

    axes = ["x_width", "y_height", "z_depth"]

    def slices(axis_idx: int):
        a_lo, a_hi = float(lo_m[axis_idx]), float(hi_m[axis_idx])
        other = [i for i in range(3) if i != axis_idx]
        hb = 0.045 * max(a_hi - a_lo, 1e-3)
        rows = []
        for frac in np.linspace(0.05, 0.95, max(3, int(stations))):
            pos = a_lo + frac * (a_hi - a_lo)
            sel = np.abs(v_mm[:, axis_idx] - pos) <= hb
            if sel.sum() < 8:
                continue
            pts_s, cs, fs = v_mm[sel], v_conf[sel], v_front[sel]
            s0 = float(pts_s[:, other[0]].max() - pts_s[:, other[0]].min())
            s1 = float(pts_s[:, other[1]].max() - pts_s[:, other[1]].min())
            m0 = float(0.5 * (pts_s[:, other[0]].min() + pts_s[:, other[0]].max()))
            m1 = float(0.5 * (pts_s[:, other[1]].min() + pts_s[:, other[1]].max()))
            rads = np.hypot(pts_s[:, other[0]] - m0, pts_s[:, other[1]] - m1)
            rm = float(np.median(rads))
            c_rms = float(np.sqrt(np.mean((rads - rm) ** 2)) / max(rm, 1e-3))
            rows.append({
                "fraction": round(float(frac), 2),
                "at_mm": round(pos, 1),
                f"{axes[other[0]]}_mm": round(s0, 1),
                f"{axes[other[1]]}_mm": round(s1, 1),
                f"{axes[other[0]]}_center_mm": round(m0, 1),
                f"{axes[other[1]]}_center_mm": round(m1, 1),
                "round_hint": bool(c_rms < 0.08 and min(s0, s1) / max(s0, s1, 1e-3) > 0.88),
                "seen_frac": round(float(fs.mean()), 2),
                "confidence": round(float(np.median(cs)), 2),
            })
        return rows

    guide = {
        "schema": "artpipe.oneshot_guide/1",
        "frame": "glTF_axes_mm (X=width, Y=height_up_from_0, Z=depth)",
        "source_mesh": str(glb_path),
        "confidence_basis": conf_basis,
        "caveat": "High agreement flags stability across seeds, not immunity to shared single-view depth bias.",
        "outer_size_mm": {
            "x_width": round(float(ext_mm[0]), 1),
            "y_height": round(float(ext_mm[1]), 1),
            "z_depth": round(float(ext_mm[2]), 1),
            "confidence": round(float(np.median(v_conf)), 2),
        },
        "supplied_outer_size_mm": supplied_mm,
        "warnings": warnings,
        "aspect_ratios": {
            "depth_over_width": round(float(ext_mm[2] / max(ext_mm[0], 1e-3)), 3),
            "depth_over_height": round(float(ext_mm[2] / max(ext_mm[1], 1e-3)), 3),
            "width_over_height": round(float(ext_mm[0] / max(ext_mm[1], 1e-3)), 3),
        },
        "primary_axis": axes[int(np.argmax(ext_mm))],
        "sections_along_height_y": slices(1),
        "sections_along_width_x": slices(0),
        "sections_along_depth_z": slices(2),
    }
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(guide, indent=2))
    return guide
