"""Fine relief from vector outlines, traced repeating motifs or analytic rules into real closed shape and a normal map.

One job, usable alone, files in and files out:
  python tools/artpipe/workbench/relief.py MODEL SPEC.json --out OUTDIR [--views views.json]

In:
  - A finished GLB model with unwrapped parts (colour, normal and ORM maps embedded or plain)
  - Its embedded colour map and/or sheet pictures with cameras (views.json)
  - A marked area on a named part, kind (text | ornament | motif | thread | knurling),
    polarity (raised | sunk | both) and an explicit depth_mm in millimetres (never guessed from shading)

Out (in OUTDIR):
  - master.glb   : closed, clean mesh with the relief as real 3D geometry + de-shaded colour
  - light.glb    : original light mesh + tangent-space normal map baked ONLY from master.glb's shape + de-shaded colour
  - color.png    : updated de-shaded base-colour map
  - normal.png   : updated tangent-space normal map (OpenGL +Y, unchanged outside displaced relief)
  - height.png   : preview of the signed relief heightfield on the atlas
  - report.json  : colour-vs-shape verdict, traced motif clarity & per-copy sheet offsets, triangle counts before/after,
                   watertight open_edges check, and de-shading stats
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import xml.etree.ElementTree as ET

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.filters import sato
from skimage.morphology import skeletonize

WORKBENCH = Path(__file__).resolve().parent
ARTPIPE = WORKBENCH.parent
for _p in (ARTPIPE, WORKBENCH, WORKBENCH / "inside"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from capabilities.retexture import mesh as retex_mesh
from capabilities.retexture import raster
from depth_map import eight_bit
import glb_maps
import glbcheck
from host_info import _physical_ram_mib
from paths import runtime_path
import spatial
from workbench.sight import Sight, from_glb, to_glb
from workbench_jobs import RELIEF_TEXT_PACKAGE, read_json, relief_features, relief_kind, relief_text_install_command

DEFAULT_FONTS = (
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/google-noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
)


def _find_font(font_path=None):
    if font_path:
        p = Path(font_path)
        if p.is_file():
            return str(p)
        raise ValueError(f"Font file not found: {font_path}")
    for cand in DEFAULT_FONTS:
        if Path(cand).is_file():
            return cand
    import matplotlib.font_manager as fm
    return fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold"))


def _unit(v):
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _luma(rgb_lin):
    return 0.2126 * rgb_lin[..., 0] + 0.7152 * rgb_lin[..., 1] + 0.0722 * rgb_lin[..., 2]


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _edge_profile(sdf_mm, bevel_mm, profile="bevel"):
    """Map signed distance inside a closed vector outline (mm, >0 inside) to a clean [0, 1] relief height."""
    t = np.clip(sdf_mm / max(bevel_mm, 1e-4), 0.0, 1.0)
    if profile == "round":
        return np.sqrt(np.maximum(0.0, 1.0 - (1.0 - t) ** 2))
    if profile == "step":
        return _smoothstep(0.0, 0.35, t)
    return t * t * (3.0 - 2.0 * t)


def _glare_mask(rgb_patch, valid_mask):
    """Identify burnt-out specular highlight areas; these are NEVER used as evidence of shape or motif tracing."""
    rgb_u8 = np.clip(np.rint(rgb_patch), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    lin = retex_mesh.to_linear(np.clip(rgb_patch / 255.0, 0.0, 1.0))
    luma = _luma(lin).astype(np.float32)
    med_luma = float(np.median(luma[valid_mask])) if valid_mask.any() else 0.5
    raw = (L >= 88.0) | (rgb_u8.max(-1) >= 240) | (luma > max(med_luma * 1.42, 0.68))
    if raw.any():
        raw = cv2.dilate(raw.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return raw


# ---------------------------------------------------------------------------
# 1. Surface Frames & Marked Area Masks (all coordinates in workbench Z-up mm)
# ---------------------------------------------------------------------------

def _axis_vec(a):
    if isinstance(a, str):
        s = a.strip().upper()
        sign = -1.0 if s.startswith("-") else 1.0
        ch = s.lstrip("+-")
        return sign * {"X": np.array([1.0, 0.0, 0.0]),
                       "Y": np.array([0.0, 1.0, 0.0]),
                       "Z": np.array([0.0, 0.0, 1.0])}[ch]
    return _unit(np.asarray(a, np.float64))


@dataclass
class SurfaceFrame:
    """Maps 3D points (mm, Z-up) <-> 2D local relief coordinates (u_s, v_s) in mm + soft window mask [0, 1]."""
    kind: str  # "planar", "cylindrical", "polar"
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    normal_hint: np.ndarray | None
    normal_min_dot: float
    origin: np.ndarray | None = None
    u_axis: np.ndarray | None = None
    v_axis: np.ndarray | None = None
    n_axis: np.ndarray | None = None
    width_mm: float = 10.0
    height_mm: float = 10.0
    depth_tol_mm: float = 12.0
    axis: np.ndarray | None = None
    rad_u: np.ndarray | None = None
    rad_v: np.ndarray | None = None
    center: np.ndarray | None = None
    z_range: tuple[float, float] = (0.0, 1.0)
    r_range: tuple[float, float] = (0.0, 1e6)
    theta_range: tuple[float, float] | None = None
    radius_ref: float = 10.0
    feather_mm: float = 0.6

    def to_local(self, pts_mm):
        pts = np.asarray(pts_mm, np.float64)
        if self.kind == "planar":
            d = pts - self.origin[None, :]
            return d @ self.u_axis, d @ self.v_axis, d @ self.n_axis
        if self.kind == "cylindrical":
            d = pts - self.center[None, :]
            s = d @ self.axis
            rx = d @ self.rad_u
            ry = d @ self.rad_v
            theta = np.arctan2(ry, rx)
            r = np.hypot(rx, ry)
            return theta * self.radius_ref, s, r - self.radius_ref
        d = pts - self.center[None, :]
        return d @ self.rad_u, d @ self.rad_v, d @ self.axis

    def from_local(self, u_mm, v_mm, offset_mm=0.0):
        u = np.asarray(u_mm, np.float64)
        v = np.asarray(v_mm, np.float64)
        off = np.asarray(offset_mm, np.float64)
        if self.kind == "planar":
            return (self.origin[None, :]
                    + u[..., None] * self.u_axis[None, :]
                    + v[..., None] * self.v_axis[None, :]
                    + off[..., None] * self.n_axis[None, :])
        if self.kind == "cylindrical":
            theta = u / max(self.radius_ref, 1e-6)
            r = self.radius_ref + off
            return (self.center[None, :]
                    + v[..., None] * self.axis[None, :]
                    + (r * np.cos(theta))[..., None] * self.rad_u[None, :]
                    + (r * np.sin(theta))[..., None] * self.rad_v[None, :])
        return (self.center[None, :]
                + u[..., None] * self.rad_u[None, :]
                + v[..., None] * self.rad_v[None, :]
                + off[..., None] * self.axis[None, :])

    def window(self, pts_mm, normals_mm=None):
        pts = np.asarray(pts_mm, np.float64)
        f = max(self.feather_mm, 1e-4)
        if self.kind == "planar":
            u, v, off = self.to_local(pts)
            hw, hh = self.width_mm * 0.5, self.height_mm * 0.5
            w = (_smoothstep(0.0, f, hw - np.abs(u))
                 * _smoothstep(0.0, f, hh - np.abs(v))
                 * _smoothstep(0.0, max(f, 0.5), self.depth_tol_mm - np.abs(off)))
        elif self.kind == "cylindrical":
            d = pts - self.center[None, :]
            s = d @ self.axis
            rx, ry = d @ self.rad_u, d @ self.rad_v
            r = np.hypot(rx, ry)
            theta = np.arctan2(ry, rx)
            z0, z1 = self.z_range
            r0, r1 = self.r_range
            w = (_smoothstep(0.0, f, s - z0) * _smoothstep(0.0, f, z1 - s)
                 * _smoothstep(0.0, f, r - r0) * _smoothstep(0.0, f, r1 - r))
            if self.theta_range is not None:
                t0, t1 = self.theta_range
                mid, half = 0.5 * (t0 + t1), 0.5 * (t1 - t0)
                ang = np.abs((theta - mid + np.pi) % (2.0 * np.pi) - np.pi)
                w = w * _smoothstep(0.0, f / max(self.radius_ref, 1.0), half - ang)
        else:
            d = pts - self.center[None, :]
            rx, ry, s = d @ self.rad_u, d @ self.rad_v, d @ self.axis
            r = np.hypot(rx, ry)
            z0, z1 = self.z_range
            r0, r1 = self.r_range
            w = (_smoothstep(0.0, f, r - r0) * _smoothstep(0.0, f, r1 - r)
                 * _smoothstep(0.0, max(f, 0.5), s - z0) * _smoothstep(0.0, max(f, 0.5), z1 - s))
        if normals_mm is not None and self.normal_hint is not None:
            nd = np.asarray(normals_mm, np.float64) @ self.normal_hint
            w = w * _smoothstep(self.normal_min_dot - 0.12, self.normal_min_dot + 0.08, nd)
        return w.astype(np.float64)

    def local_bounds(self):
        if self.kind == "planar":
            return (-self.width_mm * 0.5, self.width_mm * 0.5, -self.height_mm * 0.5, self.height_mm * 0.5)
        if self.kind == "cylindrical":
            if self.theta_range is not None:
                u0, u1 = self.theta_range[0] * self.radius_ref, self.theta_range[1] * self.radius_ref
            else:
                u0, u1 = -math.pi * self.radius_ref, math.pi * self.radius_ref
            return (u0, u1, self.z_range[0], self.z_range[1])
        r1 = self.r_range[1]
        return (-r1, r1, -r1, r1)


def _basis_for_axis(axis):
    a = _unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = _unit(np.cross(ref, a))
    v = _unit(np.cross(a, u))
    return u, v


def build_frame(area, part_pts_mm, part_normals_mm, part_uv=None, views=None, views_dir=None):
    """Construct a SurfaceFrame from a planar, cylindrical, polar/ring, UV, or image-box area spec."""
    atype = area.get("type", "planar").lower()
    feather = float(area.get("feather_mm", 0.6))

    if atype == "uv":
        u0, v0, u1, v1 = [float(x) for x in area["box"]]
        if part_uv is None:
            raise ValueError("Area type 'uv' requires UV coordinates on the part")
        sel = (part_uv[:, 0] >= u0) & (part_uv[:, 0] <= u1) & (part_uv[:, 1] >= v0) & (part_uv[:, 1] <= v1)
        if sel.sum() < 3:
            raise ValueError("UV box selects fewer than 3 vertices on this part")
        pts = part_pts_mm[sel]
        nrm = _unit(part_normals_mm[sel].mean(0))
        origin = pts.mean(0)
        centered = pts - origin[None, :]
        centered -= (centered @ nrm)[:, None] * nrm[None, :]
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        u_ax = _unit(vt[0])
        v_ax = _unit(np.cross(nrm, u_ax))
        u_ax = _unit(np.cross(v_ax, nrm))
        pu, pv = centered @ u_ax, centered @ v_ax
        w, h = max(float(np.ptp(pu)), 2.0), max(float(np.ptp(pv)), 2.0)
        origin = origin + 0.5 * (pu.min() + pu.max()) * u_ax + 0.5 * (pv.min() + pv.max()) * v_ax
        pad = max(2.0, float(area.get("depth_tol_mm", 8.0)))
        return SurfaceFrame(
            kind="planar", bbox_min=pts.min(0) - pad, bbox_max=pts.max(0) + pad,
            normal_hint=nrm, normal_min_dot=float(area.get("normal_min_dot", 0.45)),
            origin=origin, u_axis=u_ax, v_axis=v_ax, n_axis=nrm,
            width_mm=w, height_mm=h, depth_tol_mm=pad, feather_mm=feather,
        )

    if atype == "image":
        if not views:
            raise ValueError("Area type 'image' requires views.json")
        vname = area["view"]
        entry = next((v for v in views["views"] if v["name"] == vname and v.get("reference", True)), None)
        if entry is None:
            raise ValueError(f"View {vname!r} is unavailable as a registered reference in views.json")
        x0, y0, x1, y1 = [float(x) for x in area["box"]]
        size = None
        if views_dir is not None and entry.get("image"):
            with Image.open(Path(views_dir) / entry["image"]) as image:
                size = image.size
        if size is None and entry.get("size") is None:
            size = views.get("size")
        cam = Sight.read(entry, size)
        xy, _ = cam.project(part_pts_mm)
        facing = (part_normals_mm @ cam.back) > 0.35
        sel = facing & (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        if sel.sum() < 3:
            raise ValueError(f"Image box in {vname!r} selects fewer than 3 front-facing vertices")
        pts = part_pts_mm[sel]
        origin = pts.mean(0)
        nrm, u_ax, v_ax = _unit(cam.back), _unit(cam.right), _unit(cam.up)
        pu, pv = (pts - origin) @ u_ax, (pts - origin) @ v_ax
        w = max((x1 - x0) / max(cam.scale, 1e-6), float(np.ptp(pu)), 2.0)
        h = max((y1 - y0) / max(cam.scale, 1e-6), float(np.ptp(pv)), 2.0)
        origin = origin + 0.5 * (pu.min() + pu.max()) * u_ax + 0.5 * (pv.min() + pv.max()) * v_ax
        pad = float(area.get("depth_tol_mm", 10.0))
        return SurfaceFrame(
            kind="planar", bbox_min=pts.min(0) - pad, bbox_max=pts.max(0) + pad,
            normal_hint=nrm, normal_min_dot=float(area.get("normal_min_dot", 0.35)),
            origin=origin, u_axis=u_ax, v_axis=v_ax, n_axis=nrm,
            width_mm=w, height_mm=h, depth_tol_mm=pad, feather_mm=feather,
        )

    if atype in ("planar", "box"):
        if "center" in area and "size" in area:
            origin = np.asarray(area["center"], np.float64)
            w, h = float(area["size"][0]), float(area["size"][1])
            n_ax = _axis_vec(area["normal"])
            if "u_axis" in area:
                u_ax = _unit(np.asarray(area["u_axis"], np.float64))
                v_ax = _unit(np.cross(n_ax, u_ax))
                u_ax = _unit(np.cross(v_ax, n_ax))
            elif "up" in area:
                v_ax = _axis_vec(area["up"])
                u_ax = _unit(np.cross(v_ax, n_ax))
                v_ax = _unit(np.cross(n_ax, u_ax))
            else:
                u_ax, v_ax = _basis_for_axis(n_ax)
            dtol = float(area.get("depth_tol_mm", 8.0))
        else:
            bmin, bmax = np.asarray(area["min"], np.float64), np.asarray(area["max"], np.float64)
            origin = 0.5 * (bmin + bmax)
            n_ax = _axis_vec(area["normal"])
            if "u_axis" in area:
                u_ax = _unit(np.asarray(area["u_axis"], np.float64))
                v_ax = _unit(np.cross(n_ax, u_ax))
                u_ax = _unit(np.cross(v_ax, n_ax))
            elif "up" in area:
                v_ax = _axis_vec(area["up"])
                u_ax = _unit(np.cross(v_ax, n_ax))
                v_ax = _unit(np.cross(n_ax, u_ax))
            else:
                u_ax, v_ax = _basis_for_axis(n_ax)
            ext = bmax - bmin
            w, h = float(np.abs(u_ax) @ ext), float(np.abs(v_ax) @ ext)
            dtol = max(2.0, 0.5 * float(np.abs(n_ax) @ ext))
        corners = np.array([
            origin + su * 0.5 * w * u_ax + sv * 0.5 * h * v_ax + sn * dtol * n_ax
            for su in (-1, 1) for sv in (-1, 1) for sn in (-1, 1)
        ])
        return SurfaceFrame(
            kind="planar", bbox_min=corners.min(0) - 1.5, bbox_max=corners.max(0) + 1.5,
            normal_hint=n_ax, normal_min_dot=float(area.get("normal_min_dot", 0.45)),
            origin=origin, u_axis=u_ax, v_axis=v_ax, n_axis=n_ax,
            width_mm=w, height_mm=h, depth_tol_mm=dtol, feather_mm=feather,
        )

    if atype == "cylindrical":
        axis = _axis_vec(area.get("axis", "Z"))
        c_raw = np.asarray(area.get("center", [0.0, 0.0, 0.0]), np.float64)
        center = np.array([c_raw[0], c_raw[1], 0.0]) if len(c_raw) == 2 else c_raw
        center = center - (center @ axis) * axis
        rad_u, rad_v = _basis_for_axis(axis)
        if abs(axis[2]) > 0.99:
            rad_u = np.array([1.0, 0.0, 0.0])
            rad_v = np.array([0.0, 1.0 if axis[2] > 0 else -1.0, 0.0])
        z0, z1 = float(area["z"][0]), float(area["z"][1])
        r0, r1 = [float(x) for x in area.get("r", [0.0, 1e5])]
        tr = area.get("theta_deg")
        theta_range = None if tr is None else (math.radians(float(tr[0])), math.radians(float(tr[1])))
        d = part_pts_mm - center[None, :]
        s, r = d @ axis, np.hypot(d @ rad_u, d @ rad_v)
        sel = (s >= z0 - 1.0) & (s <= z1 + 1.0) & (r >= r0) & (r <= r1)
        r_ref = float(area.get("radius_ref", np.median(r[sel]) if sel.any() else (0.5 * (r0 + r1) if r1 < 1e4 else 15.0)))
        rmax = float(r[sel].max() + 3.0) if sel.any() else min(r1, r_ref + 10.0)
        bmin = center + z0 * axis - rmax * (np.abs(rad_u) + np.abs(rad_v)) - 1.5
        bmax = center + z1 * axis + rmax * (np.abs(rad_u) + np.abs(rad_v)) + 1.5
        nh = _axis_vec(area["normal"]) if "normal" in area else None
        return SurfaceFrame(
            kind="cylindrical", bbox_min=np.minimum(bmin, bmax), bbox_max=np.maximum(bmin, bmax),
            normal_hint=nh, normal_min_dot=float(area.get("normal_min_dot", 0.25)),
            axis=axis, rad_u=rad_u, rad_v=rad_v, center=center,
            z_range=(z0, z1), r_range=(r0, r1), theta_range=theta_range,
            radius_ref=r_ref, feather_mm=feather,
        )

    if atype in ("polar", "ring", "disk"):
        axis = _axis_vec(area.get("axis", "Z"))
        c_raw = np.asarray(area.get("center", [0.0, 0.0, 0.0]), np.float64)
        center = np.array([c_raw[0], c_raw[1], 0.0]) if len(c_raw) == 2 else c_raw
        center = center - (center @ axis) * axis
        rad_u = np.array([1.0, 0.0, 0.0]) if abs(axis[2]) > 0.99 else _basis_for_axis(axis)[0]
        rad_v = _unit(np.cross(axis, rad_u))
        r0, r1 = float(area["r"][0]), float(area["r"][1])
        z0, z1 = [float(x) for x in area.get("z", [-1e5, 1e5])]
        d = part_pts_mm - center[None, :]
        s, r = d @ axis, np.hypot(d @ rad_u, d @ rad_v)
        sel = (r >= r0) & (r <= r1) & (s >= z0) & (s <= z1)
        if z0 < -1e4 and sel.any():
            z0, z1 = float(s[sel].min() - 4.0), float(s[sel].max() + 4.0)
        bmin = center + z0 * axis - (r1 + 1.5) * (np.abs(rad_u) + np.abs(rad_v)) - 1.5
        bmax = center + z1 * axis + (r1 + 1.5) * (np.abs(rad_u) + np.abs(rad_v)) + 1.5
        nh = _axis_vec(area["normal"]) if "normal" in area else axis
        return SurfaceFrame(
            kind="polar", bbox_min=np.minimum(bmin, bmax), bbox_max=np.maximum(bmin, bmax),
            normal_hint=nh, normal_min_dot=float(area.get("normal_min_dot", 0.35)),
            axis=axis, rad_u=rad_u, rad_v=rad_v, center=center,
            z_range=(z0, z1), r_range=(r0, r1), radius_ref=0.5 * (r0 + r1), feather_mm=feather,
        )

    raise ValueError(f"Unsupported area type: {atype!r}")


# ---------------------------------------------------------------------------
# 2. Image Sampling onto Local Relief Grid (from Colour Map or Sheet Views)
# ---------------------------------------------------------------------------

def _flatten_detail_entry(ent, base_dir):
    """Normalize a whole view or a named detail pair with a shared camera."""
    e = dict(ent)
    if isinstance(e.get("camera"), dict):
        cam = dict(e["camera"])
        cam["name"] = e.get("name", cam.get("name", "detail"))
        cam["image"] = e.get("standard") or e.get("image") or e.get("file") or e.get("low_side")
        cam["detail"] = True
        cam["reference"] = e.get("reference", True)
        if e.get("low_side"):
            cam["low_side"] = e["low_side"]
        e = cam
    e.setdefault("_dir", str(base_dir))
    return e


def _normalize_view_entries(spec_val, base_dir):
    """Load view camera entries from a views.json path (including `details`), a single view dict, or a list of view dicts."""
    if spec_val is None:
        return []
    out = []
    if isinstance(spec_val, (str, Path)):
        p = Path(spec_val)
        if not p.is_absolute() and not p.is_file():
            p = Path(base_dir) / p
        if not p.is_file():
            raise ValueError(f"Missing detail/view file: {p}")
        doc = json.loads(p.read_text())
        vdir = p.parent
        if isinstance(doc, dict) and ("views" in doc or "details" in doc):
            for ent in doc.get("views", []):
                out.append(_flatten_detail_entry(ent, vdir))
            for ent in doc.get("details", []):
                out.append(_flatten_detail_entry(ent, vdir))
        elif isinstance(doc, dict):
            out.append(_flatten_detail_entry(doc, vdir))
        else:
            for ent in doc:
                out.append(_flatten_detail_entry(ent, vdir))
    elif isinstance(spec_val, dict):
        if "views" in spec_val or "details" in spec_val:
            for ent in spec_val.get("views", []):
                out.append(_flatten_detail_entry(ent, base_dir))
            for ent in spec_val.get("details", []):
                out.append(_flatten_detail_entry(ent, base_dir))
        else:
            out.append(_flatten_detail_entry(spec_val, base_dir))
    elif isinstance(spec_val, (list, tuple)):
        for item in spec_val:
            out.extend(_normalize_view_entries(item, base_dir))
    return out


class _PhotoVisibility:
    """Check exact registered rays against all active scene triangles in screen tiles."""

    def __init__(self, cam, scene_triangles):
        self.size = np.asarray(cam.size)
        self.distance = cam.distance
        self.tile = np.maximum(8, np.ceil(self.size / 32)).astype(int)
        self.columns = int(np.ceil(self.size[0] / self.tile[0]))
        self.rows = {}
        if cam.distance and np.max((scene_triangles - cam.at) @ cam.back) >= cam.distance:
            scene_triangles = scene_triangles[:0]
        # Surface grids contain float32 barycentric coordinates. Compare within
        # their rounding error in millimetres, including for perspective views.
        radius = np.abs(scene_triangles - cam.at).max(initial=0.)
        self.depth_slack = max(1e-7, 4 * np.finfo(np.float32).eps * radius)
        xy, depth = cam.project(scene_triangles)
        self.lower, self.upper = xy.min(axis=1), xy.max(axis=1)
        self.origin, b, c = xy.transpose(1, 0, 2)
        self.u, self.v = b - self.origin, c - self.origin
        self.det = self.u[:, 0]*self.v[:, 1] - self.u[:, 1]*self.v[:, 0]
        self.depth = depth

    def clear(self, xy, depth):
        verified = np.zeros(len(xy), bool)
        inside = np.flatnonzero(np.isfinite(depth) & ((xy >= 0) & (xy < self.size)).all(axis=1))
        col, row = (xy[inside] // self.tile).astype(int).T
        key = row*self.columns + col
        order = np.argsort(key, kind="stable")
        keys, offsets = np.unique(key[order], return_index=True)
        for k, positions in zip(keys, np.split(order, offsets[1:])):
            y, x = divmod(k, self.columns)
            if y not in self.rows:
                self.rows[y] = np.flatnonzero((self.lower[:, 1] <= (y+1)*self.tile[1])
                                             & (self.upper[:, 1] >= y*self.tile[1]) & (abs(self.det) > 1e-12))
            peers = self.rows[y]
            peers = peers[(self.lower[peers, 0] <= (x+1)*self.tile[0]) & (self.upper[peers, 0] >= x*self.tile[0])]
            if not len(peers):
                continue
            selected = inside[positions]
            for start in range(0, len(selected), 256):
                ids = selected[start:start+256]
                nearest = np.full(len(ids), np.inf)
                for j in range(0, len(peers), 512):
                    faces = peers[j:j+512]
                    px, py = (xy[ids, None] - self.origin[faces]).transpose(2, 0, 1)
                    u = (px*self.v[faces, 1] - py*self.v[faces, 0]) / self.det[faces]
                    v = (py*self.u[faces, 0] - px*self.u[faces, 1]) / self.det[faces]
                    hit = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
                    a, b, c = self.depth[faces].T
                    nearest = np.minimum(nearest, np.where(hit, a + u*(b-a) + v*(c-a), np.inf).min(1))
                found = np.isfinite(nearest)
                observed, first = depth[ids[found]], nearest[found]
                if self.distance:
                    observed, first = -self.distance / observed, -self.distance / first
                verified[ids[found]] = np.abs(observed - first) <= self.depth_slack
        return verified


def _load_views_list(entries, default_dir, *, scene_triangles=None):
    """Open images and Sight cameras for a list of view entries (deduplicated by image path + camera)."""
    loaded = []
    seen = set()
    for entry in entries:
        if not entry.get("reference", True):
            continue
        img_name = entry.get("image") or entry.get("file")
        if not img_name:
            continue
        vdir = Path(entry.get("_dir", default_dir))
        img_path = Path(img_name)
        if not img_path.is_absolute():
            img_path = vdir / img_path
        if not img_path.is_file():
            continue
        key = (str(img_path.resolve()), round(float(entry.get("scale", 0.0)), 3),
               round(float(entry.get("yaw", 0.0)), 3), round(float(entry.get("pitch", 0.0)), 3))
        if key in seen:
            continue
        seen.add(key)
        with Image.open(img_path) as source:
            arr = np.asarray(eight_bit(source).convert("RGBA"), np.float32)
            vw, vh = source.size
        cam = Sight.read(entry, (vw, vh))
        loaded.append({
            "name": entry.get("name", img_path.stem),
            "entry": entry,
            "path": img_path,
            "arr": arr,
            "cam": cam,
            "scale": float(cam.scale),
            "is_detail": bool(entry.get("detail", False) or str(entry.get("name", "")).lower().startswith(("detail", "close"))),
            "visibility": None if scene_triangles is None else _PhotoVisibility(cam, scene_triangles),
        })
    return loaded


def _sample_cell_from_views(pts_3d, nrm_3d, loaded_views, *, prefer_detail=True):
    """Sample a single motif cell (H, W, 3) directly from the sharpest glare-free view (preferring detail pictures!).

    Returns (rgb_cell, valid_cell, glare_cell, native_px_per_mm, view_name, glare_share) or None.
    """
    if not loaded_views:
        return None
    gh, gw = pts_3d.shape[:2]
    p_flat = pts_3d.reshape(-1, 3)
    best = None
    best_rank = -1.0
    for lv in loaded_views:
        cam = lv["cam"]
        arr = lv["arr"]
        cos_t = np.einsum("hwc,c->hw", nrm_3d, cam.back)
        if float(cos_t.mean()) < 0.30:
            continue
        proj_xy, depth = cam.project(p_flat)
        mx = (proj_xy[:, 0].reshape(gh, gw) - .5).astype(np.float32)
        my = (proj_xy[:, 1].reshape(gh, gw) - .5).astype(np.float32)
        in_img = (mx >= 1.0) & (mx <= arr.shape[1] - 2.0) & (my >= 1.0) & (my <= arr.shape[0] - 2.0)
        if float(in_img.mean()) < 0.80:
            continue
        sampled = cv2.remap(arr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        valid = in_img & (sampled[..., 3] > 180.0) & (cos_t > 0.25)
        visibility = lv.get("visibility")
        if visibility is not None and valid.any():
            keep = np.flatnonzero(valid)
            valid.flat[keep] = visibility.clear(proj_xy[keep], depth[keep])
        v_share = float(valid.mean())
        if v_share < 0.80:
            continue
        rgb = sampled[..., :3]
        glare = _glare_mask(rgb, valid)
        g_share = float((valid & glare).sum() / max(int(valid.sum()), 1))
        eff_scale = float(cam.scale) * max(float(cos_t[valid].mean()), 0.35)
        detail_boost = 1.25 if (prefer_detail and lv["is_detail"]) else 1.0
        glare_pen = 1.0 if g_share <= 0.06 else max(0.05, 1.0 - g_share * 4.0)
        rank = eff_scale * detail_boost * glare_pen * v_share
        if rank > best_rank:
            best_rank = rank
            best = (rgb, valid, glare, eff_scale, lv["name"], g_share)
    return best


def _observed_surface(points, loaded_views):
    """A point needs foreground and a first-surface hit in at least one registered picture."""
    seen = np.zeros(len(points), bool)
    for lv in loaded_views:
        visibility = lv["visibility"]
        if visibility is None or seen.all():
            continue
        candidates = np.flatnonzero(~seen)
        xy, depth = lv["cam"].project(points[candidates])
        inside = np.flatnonzero(((xy >= 0) & (xy < lv["cam"].size)).all(1))
        x, y = np.floor(xy[inside]).astype(int).T
        inside = inside[lv["arr"][y, x, 3] > 180]
        seen[candidates[inside]] = visibility.clear(xy[inside], depth[inside])
    return seen


def _sample_patch_from_views(frame, part_pts_mm, part_tris, part_normals_mm, views_doc, views_dir, grid_w, grid_h,
                             view_override=None, extra_views=None, *, scene_triangles=None):
    """Sample RGB (0..255 float32), valid mask, per-view samples, chosen views, max scale, loaded views and surface grids."""
    u0, u1, v0, v1 = frame.local_bounds()
    us = np.linspace(u0, u1, grid_w, dtype=np.float64)
    vs = np.linspace(v1, v0, grid_h, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)

    bmin, bmax = frame.bbox_min - 4.0, frame.bbox_max + 4.0
    tri_pts = part_pts_mm[part_tris]
    in_box = (
        (tri_pts[..., 0].max(1) >= bmin[0]) & (tri_pts[..., 0].min(1) <= bmax[0])
        & (tri_pts[..., 1].max(1) >= bmin[1]) & (tri_pts[..., 1].min(1) <= bmax[1])
        & (tri_pts[..., 2].max(1) >= bmin[2]) & (tri_pts[..., 2].min(1) <= bmax[2])
    )
    active_tris = part_tris[in_box] if in_box.any() else part_tris
    tp, tn = part_pts_mm[active_tris], part_normals_mm[active_tris]
    if frame.normal_hint is not None:
        face_n = _unit(np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0]))
        keep = (face_n @ frame.normal_hint) > max(frame.normal_min_dot - 0.25, 0.05)
        if keep.any():
            tp, tn = tp[keep], tn[keep]

    fu, fv, foff = frame.to_local(tp.reshape(-1, 3))
    tu, tv, toff = fu.reshape(-1, 3), fv.reshape(-1, 3), foff.reshape(-1, 3)

    if frame.kind == "cylindrical" and frame.theta_range is None:
        span_u = u1 - u0
        wrap = (tu.max(1) - tu.min(1)) > 0.5 * span_u
        if wrap.any():
            tu = np.vstack([tu[~wrap], np.where(tu[wrap] < 0, tu[wrap] + span_u, tu[wrap]), np.where(tu[wrap] > 0, tu[wrap] - span_u, tu[wrap])])
            tv = np.vstack([tv[~wrap], tv[wrap], tv[wrap]])
            toff = np.vstack([toff[~wrap], toff[wrap], toff[wrap]])
            tp = np.vstack([tp[~wrap], tp[wrap], tp[wrap]])
            tn = np.vstack([tn[~wrap], tn[wrap], tn[wrap]])

    px = (tu - u0) / max(u1 - u0, 1e-9) * (grid_w - 1)
    py = (v1 - tv) / max(v1 - v0, 1e-9) * (grid_h - 1)
    face_id, bary, _, _ = raster.fill(np.stack([px, py], axis=-1), (grid_w, grid_h), -toff)
    hit = face_id >= 0
    surf_p = np.zeros((grid_h, grid_w, 3), np.float64)
    surf_n = np.zeros((grid_h, grid_w, 3), np.float64)
    if hit.any():
        f_idx = face_id[hit]
        b = bary[hit][..., None]
        surf_p[hit] = (tp[f_idx] * b).sum(1)
        surf_n[hit] = _unit((tn[f_idx] * b).sum(1))
    if not hit.all():
        miss = ~hit
        surf_p[miss] = frame.from_local(uu[miss], vv[miss], 0.0)
        if frame.kind == "planar":
            surf_n[miss] = frame.n_axis
        elif frame.kind == "cylindrical":
            th = uu[miss] / max(frame.radius_ref, 1e-6)
            surf_n[miss] = _unit(np.cos(th)[:, None] * frame.rad_u + np.sin(th)[:, None] * frame.rad_v)
        else:
            surf_n[miss] = frame.axis

    entries = []
    if views_doc is not None:
        entries.extend(_normalize_view_entries(views_doc, views_dir))
    if extra_views:
        entries.extend(extra_views)
    if view_override:
        entries = [e for e in entries if e.get("name") == view_override and e.get("reference", True)]
        if not entries:
            raise ValueError(f"{view_override!r} is unavailable as a registered relief reference")

    loaded_views = _load_views_list(entries, views_dir, scene_triangles=scene_triangles)
    if not loaded_views:
        return np.zeros((grid_h, grid_w, 3), np.float32), np.zeros((grid_h, grid_w), bool), [], [], 0.0, [], surf_p, surf_n

    # First pass: track max effective resolution per pixel so crisp detail views are never blurred by coarse sheet views
    best_scale_map = np.zeros((grid_h, grid_w), np.float32)
    per_view_samples = []
    for lv in loaded_views:
        cam = lv["cam"]
        arr = lv["arr"]
        cos_t = np.einsum("hwc,c->hw", surf_n, cam.back)
        if float(cos_t.max()) < 0.25:
            continue
        proj_xy, depth = cam.project(surf_p.reshape(-1, 3))
        map_x = (proj_xy[:, 0].reshape(grid_h, grid_w) - .5).astype(np.float32)
        map_y = (proj_xy[:, 1].reshape(grid_h, grid_w) - .5).astype(np.float32)
        sampled = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        valid = hit & (sampled[..., 3] > 180.0) & (cos_t > 0.22)
        visibility = lv["visibility"]
        if visibility is not None:
            candidates = np.flatnonzero(valid)
            clear = visibility.clear(proj_xy[candidates], depth[candidates])
            valid.flat[candidates] = clear
            lv["unchecked_samples"] = int((~clear).sum())
        if valid.sum() < 16:
            continue
        valid = ndimage.binary_erosion(valid, iterations=1) if valid.sum() > 64 else valid
        eff_sc = np.where(valid, lv["scale"] * np.maximum(cos_t, 0.0), 0.0).astype(np.float32)
        best_scale_map = np.maximum(best_scale_map, eff_sc)
        per_view_samples.append((lv, sampled, valid, cos_t, eff_sc))

    acc_rgb = np.zeros((grid_h, grid_w, 3), np.float64)
    acc_w = np.zeros((grid_h, grid_w), np.float64)
    per_view_luma = []
    chosen_views = []
    cam_px_per_mm = 0.0
    for lv, sampled, valid, cos_t, eff_sc in per_view_samples:
        sharp_enough = eff_sc >= (0.62 * best_scale_map)
        use_v = valid & sharp_enough
        w = np.where(use_v, (np.maximum(cos_t, 0.0) ** 4) * (lv["scale"] ** 2), 0.0)
        acc_rgb += sampled[..., :3] * w[..., None]
        acc_w += w
        chosen_views.append((lv["name"], float(w.sum())))
        cam_px_per_mm = max(cam_px_per_mm, float(lv["scale"]))
        lin = retex_mesh.to_linear(sampled[..., :3] / 255.0)
        per_view_luma.append((_luma(lin), valid & (cos_t > 0.35)))

    rgb_out = np.zeros((grid_h, grid_w, 3), np.float32)
    win_grid = frame.window(surf_p.reshape(-1, 3), surf_n.reshape(-1, 3)).reshape(grid_h, grid_w)
    ok = (acc_w > 1e-6) & (win_grid > 0.25)
    has_px = acc_w > 1e-6
    rgb_out[has_px] = (acc_rgb[has_px] / acc_w[has_px, None]).astype(np.float32)
    if has_px.any() and not has_px.all():
        _, idx = ndimage.distance_transform_edt(~has_px, return_indices=True)
        rgb_out[~has_px] = rgb_out[idx[0][~has_px], idx[1][~has_px]]
    per_view_luma = [(lm, vm & (win_grid > 0.25)) for lm, vm in per_view_luma]
    chosen_views.sort(key=lambda kv: -kv[1])
    return rgb_out, ok, per_view_luma, [k for k, _ in chosen_views], cam_px_per_mm, loaded_views, surf_p, surf_n


def _sample_patch_from_colormap(frame, part_pts_mm, part_tris, part_normals_mm, part_uv, color_img, grid_w, grid_h):
    """Sample RGB (0..255 float32) on the frame's local (u, v) grid from the part's embedded base_color map."""
    u0, u1, v0, v1 = frame.local_bounds()
    bmin, bmax = frame.bbox_min - 4.0, frame.bbox_max + 4.0
    tri_pts = part_pts_mm[part_tris]
    in_box = (
        (tri_pts[..., 0].max(1) >= bmin[0]) & (tri_pts[..., 0].min(1) <= bmax[0])
        & (tri_pts[..., 1].max(1) >= bmin[1]) & (tri_pts[..., 1].min(1) <= bmax[1])
        & (tri_pts[..., 2].max(1) >= bmin[2]) & (tri_pts[..., 2].min(1) <= bmax[2])
    )
    active_tris = part_tris[in_box] if in_box.any() else part_tris
    tp, tuv = part_pts_mm[active_tris], part_uv[active_tris]
    if frame.normal_hint is not None:
        face_n = _unit(np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0]))
        keep = (face_n @ frame.normal_hint) > max(frame.normal_min_dot - 0.25, 0.05)
        if keep.any():
            tp, tuv = tp[keep], tuv[keep]

    fu, fv, foff = frame.to_local(tp.reshape(-1, 3))
    tu, tv, toff = fu.reshape(-1, 3), fv.reshape(-1, 3), foff.reshape(-1, 3)

    if frame.kind == "cylindrical" and frame.theta_range is None:
        span_u = u1 - u0
        wrap = (tu.max(1) - tu.min(1)) > 0.5 * span_u
        if wrap.any():
            tu = np.vstack([tu[~wrap], np.where(tu[wrap] < 0, tu[wrap] + span_u, tu[wrap]), np.where(tu[wrap] > 0, tu[wrap] - span_u, tu[wrap])])
            tv = np.vstack([tv[~wrap], tv[wrap], tv[wrap]])
            toff = np.vstack([toff[~wrap], toff[wrap], toff[wrap]])
            tuv = np.vstack([tuv[~wrap], tuv[wrap], tuv[wrap]])

    px = (tu - u0) / max(u1 - u0, 1e-9) * (grid_w - 1)
    py = (v1 - tv) / max(v1 - v0, 1e-9) * (grid_h - 1)
    face_id, bary, _, _ = raster.fill(np.stack([px, py], axis=-1), (grid_w, grid_h), -toff)
    hit = face_id >= 0
    arr = np.asarray(color_img.convert("RGB"), np.float32)
    ch, cw = arr.shape[:2]
    rgb = np.zeros((grid_h, grid_w, 3), np.float32)
    if hit.any():
        f_idx = face_id[hit]
        b = bary[hit][..., None]
        uv_hit = (tuv[f_idx] * b).sum(1) % 1.0
        mx = (uv_hit[:, 0] * (cw - 1)).astype(np.float32)
        my = (uv_hit[:, 1] * (ch - 1)).astype(np.float32)
        x0, y0 = np.clip(np.floor(mx).astype(np.int32), 0, cw - 1), np.clip(np.floor(my).astype(np.int32), 0, ch - 1)
        x1, y1 = np.clip(x0 + 1, 0, cw - 1), np.clip(y0 + 1, 0, ch - 1)
        fx, fy = (mx - x0)[:, None], (my - y0)[:, None]
        rgb[hit] = (
            arr[y0, x0] * (1 - fx) * (1 - fy) + arr[y0, x1] * fx * (1 - fy)
            + arr[y1, x0] * (1 - fx) * fy + arr[y1, x1] * fx * fy
        )
    if hit.any() and not hit.all():
        _, idx = ndimage.distance_transform_edt(~hit, return_indices=True)
        rgb[~hit] = rgb[idx[0][~hit], idx[1][~hit]]
    uu, vv = np.meshgrid(np.linspace(u0, u1, grid_w), np.linspace(v1, v0, grid_h))
    win_grid = frame.window(frame.from_local(uu.ravel(), vv.ravel(), 0.0)).reshape(grid_h, grid_w)
    return rgb, hit & (win_grid > 0.25)


# ---------------------------------------------------------------------------
# 3. Tell Colour from Shape (Burnt-out Highlights Strictly Excluded!)
# ---------------------------------------------------------------------------

def classify_colour_vs_shape(rgb_patch, valid_mask, per_view_luma=()):
    """Tell printed/painted colour from engraved/embossed 3D relief. Burnt-out highlights are never used as shape evidence."""
    rgb_u8 = np.clip(np.rint(rgb_patch), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0

    # Strictly exclude burnt-out highlight regions from ALL shape/colour evidence!
    glare = _glare_mask(rgb_patch, valid_mask)
    mask = valid_mask & (~glare)
    glare_share = float((valid_mask & glare).sum() / max(int(valid_mask.sum()), 1))
    if mask.sum() < 64:
        return {
            "verdict": "ask", "confidence": 0.0, "chroma_ratio": 0.0, "dipole_score": 0.0,
            "multiview_shift": 0.0, "glare_share": round(glare_share, 3),
            "question": "Too few glare-free pixels remain in the marked region to tell colour from shape. Should it be made as 3D relief (shape) or kept as colour?",
        }

    # Intensity-normalized chromaticity: pure shading on warm brass/iron keeps (a/L, b/L) constant,
    # whereas painted/printed pigment shifts (a/L, b/L) strongly.
    L_safe = np.maximum(L, 20.0)
    an = a * (50.0 / L_safe)
    bn = b * (50.0 / L_safe)

    sigma_bg = max(5.0, min(L.shape) * 0.08)
    L_hp = cv2.GaussianBlur(L - cv2.GaussianBlur(L, (0, 0), sigma_bg), (0, 0), 0.7)
    a_hp = cv2.GaussianBlur(an - cv2.GaussianBlur(an, (0, 0), sigma_bg), (0, 0), 0.7)
    b_hp = cv2.GaussianBlur(bn - cv2.GaussianBlur(bn, (0, 0), sigma_bg), (0, 0), 0.7)

    dL_map = np.abs(L_hp)
    dC_map = np.hypot(a_hp, b_hp)
    dL, dC = dL_map[mask], dC_map[mask]
    energy = np.hypot(dL, dC)
    thr = float(np.percentile(energy, 80))
    feat = energy >= max(thr, 1.5)
    if feat.sum() < 16:
        return {
            "verdict": "ask", "confidence": 0.2, "chroma_ratio": 0.0, "dipole_score": 0.0,
            "multiview_shift": 0.0, "glare_share": round(glare_share, 3),
            "question": "Contrast in the glare-free region is too faint to tell whether it is relief or flat colour. Should it be made as 3D shape or kept as colour?",
        }

    med_a, med_b = float(np.median(an[mask])), float(np.median(bn[mask]))
    base_C = math.hypot(med_a, med_b)
    cur_C = np.hypot(an[mask], bn[mask])
    chroma_gain = np.maximum(cur_C - base_C, 0.0)
    if base_C > 4.0:
        ux, uy = med_a / base_C, med_b / base_C
        hue_perp = np.abs((an[mask] - med_a) * (-uy) + (bn[mask] - med_b) * ux)
    else:
        hue_perp = np.hypot(an[mask] - med_a, bn[mask] - med_b)
    pigment_dist = np.maximum(chroma_gain, hue_perp)
    chroma_p90 = float(np.percentile(pigment_dist, 90))
    L_bg_dist = np.abs(L[mask] - np.median(L[mask]))
    luma_p90 = float(np.percentile(L_bg_dist, 90))
    chroma_ratio_global = float(chroma_p90 / max(luma_p90, 1e-3))

    dC_pigment = np.where((L_hp[mask] > 3.0) & (cur_C < base_C), hue_perp, dC)
    chroma_feat_med = float(np.median(dC_pigment[feat]))
    luma_feat_med = float(np.median(dL[feat]))
    chroma_ratio = float(chroma_feat_med / max(luma_feat_med, 1e-3))

    # Directional highlight-shadow dipole restricted to glare-free feature bands
    feat_2d = mask & (np.hypot(dL_map, dC_map) >= max(thr, 1.5))
    feat_band = mask & (cv2.dilate(feat_2d.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    pos = np.where(feat_band, np.maximum(L_hp, 0.0), 0.0)
    neg = np.where(feat_band, np.maximum(-L_hp, 0.0), 0.0)
    pos_norm, neg_norm = float(np.linalg.norm(pos)), float(np.linalg.norm(neg))
    best_dipole, dipole_asym, dipole_peak = 0.0, 0.0, 0.0
    best_dir = (0.0, 1.0)
    if pos_norm > 1e-3 and neg_norm > 1e-3:
        pos_u, neg_u = pos / pos_norm, neg / neg_norm
        scores = {}
        for dist in (2, 3, 4, 5):
            for k in range(12):
                ang = k * (math.pi / 6.0)
                dx, dy = int(round(dist * math.cos(ang))), int(round(dist * math.sin(ang)))
                if dx == 0 and dy == 0:
                    continue
                c = float((pos_u * np.roll(np.roll(neg_u, dy, axis=0), dx, axis=1)).sum())
                scores[(dx, dy)] = c
                if c > best_dipole:
                    best_dipole = c
                    best_dir = (math.cos(ang), math.sin(ang))
        if scores:
            best_k = max(scores, key=scores.get)
            opp = scores.get((-best_k[0], -best_k[1]), 0.0)
            dipole_asym = float((best_dipole - opp) / max(best_dipole + opp, 1e-6))
            dipole_peak = float(best_dipole - float(np.mean(list(scores.values()))))

    mv_shift = 0.0
    if len(per_view_luma) >= 2:
        diffs = []
        for i in range(len(per_view_luma)):
            for j in range(i + 1, len(per_view_luma)):
                la, ma = per_view_luma[i]
                lb, mb = per_view_luma[j]
                both = ma & mb & feat_band
                if both.sum() > 64:
                    ha = la - cv2.GaussianBlur(la, (0, 0), sigma_bg)
                    hb = lb - cv2.GaussianBlur(lb, (0, 0), sigma_bg)
                    na, nb = float(np.linalg.norm(ha[both])), float(np.linalg.norm(hb[both]))
                    if na > 1e-4 and nb > 1e-4:
                        diffs.append(1.0 - max(float((ha[both] * hb[both]).sum() / (na * nb)), 0.0))
        if diffs:
            mv_shift = float(np.median(diffs))

    is_vivid_colour = (
        (chroma_ratio > 0.55 and chroma_feat_med >= 7.5)
        or (chroma_p90 >= 10.5 and chroma_ratio_global > 0.55)
    )
    has_strong_dipole = (
        (best_dipole > 0.20 and (dipole_asym > 0.12 or dipole_peak > 0.035))
        or (best_dipole > 0.13 and dipole_asym > 0.16)
        or (mv_shift > 0.35 and chroma_p90 < 9.5)
    )
    is_monochrome_relief = (
        chroma_p90 < 6.5 and chroma_feat_med < 5.5 and (best_dipole > 0.14 or dipole_asym > 0.12)
    )

    if is_vivid_colour and not has_strong_dipole:
        verdict = "colour"
        conf = min(0.95, 0.65 + 0.3 * min(chroma_ratio, 1.0))
        q = None
    elif has_strong_dipole or (is_monochrome_relief and not is_vivid_colour):
        verdict = "shape"
        conf = min(0.95, 0.60 + 0.35 * min(best_dipole * 2.0 + max(dipole_asym, 0.0), 1.0))
        q = None
    else:
        verdict = "ask"
        conf = 0.45
        q = (
            f"Glare-free pictures do not clearly separate flat colour from 3D relief "
            f"(chroma_ratio={chroma_ratio:.2f}, chroma_p90={chroma_p90:.1f}, dipole={best_dipole:.2f}, asym={dipole_asym:.2f}). "
            f"Should this area be built as real 3D relief (shape) or kept as colour?"
        )

    return {
        "verdict": verdict, "confidence": round(conf, 3),
        "chroma_ratio": round(chroma_ratio, 3), "chroma_feat_med": round(chroma_feat_med, 2),
        "chroma_p90": round(chroma_p90, 2), "dipole_score": round(best_dipole, 3),
        "dipole_asym": round(dipole_asym, 3), "light_dir_2d": [round(best_dir[0], 3), round(best_dir[1], 3)],
        "multiview_shift": round(mv_shift, 3), "glare_share": round(glare_share, 3), "question": q,
    }


# ---------------------------------------------------------------------------
# 4. Vector Outlines: (A) Text Outlines, (B) Engraver Traced & Repeated Motifs, (C) Analytic Thread/Knurl
# ---------------------------------------------------------------------------

def _chaikin_closed(pts, iters=2):
    """Smooth a closed 2D polygon using Chaikin corner-cutting subdivision."""
    p = np.asarray(pts, np.float64)
    if len(p) < 3:
        return p
    for _ in range(iters):
        p_next = np.roll(p, -1, axis=0)
        q = 0.75 * p + 0.25 * p_next
        r = 0.25 * p + 0.75 * p_next
        out = np.empty((len(p) * 2, 2), np.float64)
        out[0::2] = q
        out[1::2] = r
        p = out
    return p


def _contours_to_sdf_mm(contours_mm, width_mm, height_mm, px_per_mm=24.0):
    """Rasterize closed 2D vector curves (in mm, centered at (0,0)) with XOR holes into an exact Euclidean SDF (mm)."""
    ss = 4
    gw = max(48, int(round(width_mm * px_per_mm)))
    gh = max(48, int(round(height_mm * px_per_mm)))
    hw_ss, hh_ss = gw * ss, gh * ss
    mask = np.zeros((hh_ss, hw_ss), np.uint8)
    for poly in contours_mm:
        p = np.asarray(poly, np.float64)
        if len(p) < 3:
            continue
        px = (p[:, 0] / width_mm + 0.5) * (hw_ss - 1)
        py = (0.5 - p[:, 1] / height_mm) * (hh_ss - 1)
        ipts = np.rint(np.column_stack([px, py])).astype(np.int32)
        layer = np.zeros_like(mask)
        cv2.fillPoly(layer, [ipts], 1)
        mask ^= layer
    dist_in = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dist_out = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sdf_ss = (dist_in - dist_out) / (px_per_mm * ss)
    return cv2.resize(sdf_ss, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32)


def _render_vector_text_sdf(text, width_mm, height_mm, font_path, *, px_per_mm=24.0, rotate_deg=0.0,
                            letter_spacing=1.0, flip_x=False, flip_y=False, margin=0.06):
    """Build an exact vector-curve signed distance field (in mm, >0 inside glyphs) from TrueType outlines."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    fp = FontProperties(fname=font_path)
    polys_all = []
    if abs(letter_spacing - 1.0) < 1e-3:
        polys_all = TextPath((0, 0), text, size=100.0, prop=fp).to_polygons(closed_only=True)
    else:
        cursor = 0.0
        for ch in text:
            if ch == " ":
                cursor += 35.0 * letter_spacing
                continue
            ch_polys = TextPath((0, 0), ch, size=100.0, prop=fp).to_polygons(closed_only=True)
            if ch_polys:
                pts = np.vstack(ch_polys)
                x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
                for poly in ch_polys:
                    p = poly.copy()
                    p[:, 0] += cursor - x0
                    polys_all.append(p)
                cursor += (x1 - x0) + 14.0 * letter_spacing
            else:
                cursor += 40.0 * letter_spacing
    if not polys_all:
        raise ValueError(f"No vector glyph outlines produced for text {text!r}")

    pts_cat = np.vstack(polys_all)
    c = 0.5 * (pts_cat.min(0) + pts_cat.max(0))
    rad = math.radians(rotate_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    rot_polys = []
    for poly in polys_all:
        p = poly - c[None, :]
        if flip_x:
            p[:, 0] = -p[:, 0]
        if flip_y:
            p[:, 1] = -p[:, 1]
        rot_polys.append(np.column_stack([p[:, 0] * ca - p[:, 1] * sa, p[:, 0] * sa + p[:, 1] * ca]))

    r_cat = np.vstack(rot_polys)
    rw, rh = max(float(np.ptp(r_cat[:, 0])), 1e-6), max(float(np.ptp(r_cat[:, 1])), 1e-6)
    rc = 0.5 * (r_cat.min(0) + r_cat.max(0))
    scale = min((width_mm * (1.0 - 2.0 * margin)) / rw, (height_mm * (1.0 - 2.0 * margin)) / rh)
    scaled_polys = [(poly - rc[None, :]) * scale for poly in rot_polys]
    sdf = _contours_to_sdf_mm(scaled_polys, width_mm, height_mm, px_per_mm=px_per_mm)
    return sdf, len(scaled_polys)


def _align_text_to_patch(sdf_mm, rgb_patch, valid_mask, mode, px_per_mm, max_shift_mm=1.8):
    """Refine vector-text placement by small translation (du, dv) against glare-free contrast of rgb_patch."""
    if rgb_patch is None or valid_mask is None or valid_mask.sum() < 64:
        return sdf_mm, (0.0, 0.0), 0.0
    gh, gw = sdf_mm.shape
    glare = _glare_mask(rgb_patch, valid_mask)
    clean_vm = valid_mask & (~glare)
    if clean_vm.sum() < 48:
        return sdf_mm, (0.0, 0.0), 0.0
    lin = retex_mesh.to_linear(np.clip(rgb_patch / 255.0, 0.0, 1.0))
    luma = cv2.resize(_luma(lin).astype(np.float32), (gw, gh), interpolation=cv2.INTER_LINEAR)
    vm = cv2.resize(clean_vm.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
    sigma_bg = max(5.0, min(gw, gh) * 0.14)
    hp = luma - cv2.GaussianBlur(luma, (0, 0), sigma_bg)
    edge_img = np.hypot(cv2.Sobel(hp, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=3))
    target = (np.maximum(-hp, 0.0) * 1.5 + edge_img * 0.6) if mode == "sunk" else (np.abs(hp) + edge_img * 0.8)
    target = cv2.GaussianBlur(np.where(vm, target, 0.0), (0, 0), max(1.0, px_per_mm * 0.15))
    t_norm = float(np.linalg.norm(target))
    if t_norm < 1e-5:
        return sdf_mm, (0.0, 0.0), 0.0
    target /= t_norm

    tmpl = cv2.GaussianBlur(np.clip(sdf_mm / max(float(sdf_mm.max()), 0.2), 0.0, 1.0).astype(np.float32), (0, 0), max(1.0, px_per_mm * 0.15))
    m_norm = float(np.linalg.norm(tmpl))
    if m_norm < 1e-5:
        return sdf_mm, (0.0, 0.0), 0.0
    tmpl /= m_norm

    max_px = int(round(max_shift_mm * px_per_mm))
    step = max(1, max_px // 6)
    best_score, best_dx, best_dy = -1.0, 0, 0
    for dy in range(-max_px, max_px + 1, step):
        for dx in range(-max_px, max_px + 1, step):
            sc = float((np.roll(np.roll(tmpl, dy, axis=0), dx, axis=1) * target).sum())
            if sc > best_score:
                best_score, best_dx, best_dy = sc, dx, dy
    for dy in range(best_dy - step, best_dy + step + 1):
        for dx in range(best_dx - step, best_dx + step + 1):
            if abs(dx) > max_px or abs(dy) > max_px:
                continue
            sc = float((np.roll(np.roll(tmpl, dy, axis=0), dx, axis=1) * target).sum())
            if sc > best_score:
                best_score, best_dx, best_dy = sc, dx, dy
    if best_dx != 0 or best_dy != 0:
        M = np.float32([[1, 0, best_dx], [0, 1, best_dy]])
        sdf_mm = cv2.warpAffine(sdf_mm, M, (gw, gh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-5.0)
    return sdf_mm, (round(best_dx / px_per_mm, 3), round(-best_dy / px_per_mm, 3)), round(best_score, 3)


def _motif_signal(rgb_cell, valid_cell, polarity="auto"):
    """Extract clean glare-free motif contrast image (float32 >= 0 on motif strokes, 0 on flat ground)."""
    lin = retex_mesh.to_linear(np.clip(rgb_cell / 255.0, 0.0, 1.0))
    luma = _luma(lin).astype(np.float32)
    h, w = luma.shape
    # Edge-preserving denoise to strip patina speckles before background subtraction
    u8 = np.clip(np.rint(retex_mesh.to_srgb(luma) * 255.0), 0, 255).astype(np.uint8)
    den = retex_mesh.to_linear(cv2.bilateralFilter(u8, d=5, sigmaColor=20, sigmaSpace=2.5).astype(np.float32) / 255.0)
    sigma_bg = max(4.0, min(h, w) * 0.22)
    bg = np.maximum(cv2.GaussianBlur(den, (0, 0), sigma_bg), 0.03)
    hp = (den - bg) / bg
    hp = np.where(valid_cell, hp, 0.0)
    if polarity == "dark":
        sig = np.maximum(-hp, 0.0)
    elif polarity == "bright":
        sig = np.maximum(hp, 0.0)
    else:
        # Compare dark-stroke contrast vs bright-stroke contrast (pick whichever defines cleaner localized strokes)
        p_pos = float(np.percentile(np.maximum(hp[valid_cell], 0.0), 96)) if valid_cell.any() else 0.0
        p_neg = float(np.percentile(np.maximum(-hp[valid_cell], 0.0), 96)) if valid_cell.any() else 0.0
        sig = np.maximum(-hp, 0.0) if p_neg >= p_pos * 0.92 else np.maximum(hp, 0.0)
    return sig.astype(np.float32)


def _score_copy_clarity(rgb_cell, valid_cell, glare_cell, polarity="auto"):
    """Score a single motif copy's suitability for clean vector tracing. Rejects burnt-out glare copies."""
    n_tot = max(int(valid_cell.size), 1)
    valid_share = float(valid_cell.sum() / n_tot)
    glare_share = float((valid_cell & glare_cell).sum() / max(int(valid_cell.sum()), 1))
    if valid_share < 0.80 or glare_share > 0.06:
        return {"ok": False, "score": 0.0, "snr": 0.0, "coherence": 0.0, "glare_share": round(glare_share, 3), "valid_share": round(valid_share, 3)}
    clean = valid_cell & (~glare_cell)
    sig = _motif_signal(rgb_cell, clean, polarity=polarity)
    vals = sig[clean]
    if len(vals) < 64:
        return {"ok": False, "score": 0.0, "snr": 0.0, "coherence": 0.0, "glare_share": round(glare_share, 3), "valid_share": round(valid_share, 3)}
    # Contrast-to-noise ratio of motif strokes vs flat background
    med = float(np.median(vals))
    mad = max(float(np.median(np.abs(vals - med))) * 1.4826, 0.008)
    p95 = float(np.percentile(vals, 95))
    snr = float((p95 - med) / mad)
    # Edge coherence: crisp motifs have strong coherent gradients vs diffuse blur
    gx = cv2.Sobel(sig, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sig, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    g95 = float(np.percentile(grad[clean], 95))
    g_med = max(float(np.median(grad[clean])), 1e-4)
    coherence = float(g95 / g_med)
    # Penalize copies whose contrast sits only on the border (border artifact)
    h, w = sig.shape
    interior = np.zeros_like(clean)
    interior[max(1, h // 8):h - max(1, h // 8), max(1, w // 8):w - max(1, w // 8)] = True
    int_p95 = float(np.percentile(sig[clean & interior], 95)) if (clean & interior).any() else 0.0
    score = snr * min(coherence / 4.0, 2.5) * (1.0 - glare_share * 4.0) * (1.0 if int_p95 >= 0.55 * p95 else 0.2)
    return {
        "ok": True,
        "score": round(float(score), 3),
        "snr": round(snr, 3),
        "coherence": round(coherence, 3),
        "contrast": round(p95, 4),
        "glare_share": round(glare_share, 3),
        "valid_share": round(valid_share, 3),
    }


def _trace_single_motif_vectors(rgb_cell, valid_cell, width_mm, height_mm, *, polarity="auto",
                                mirror=False, simplify_mm=0.14, min_area_mm2=0.35,
                                threshold_quantile=None, border_margin=0.04):
    """Trace the single clearest motif copy into smooth closed vector polygons (in mm, centered at (0,0))."""
    sig = _motif_signal(rgb_cell, valid_cell, polarity=polarity)
    # Upsample cleanly for smooth sub-pixel contour tracing
    up = 3
    uh, uw = max(64, sig.shape[0] * up), max(64, sig.shape[1] * up)
    sig_u = cv2.resize(sig, (uw, uh), interpolation=cv2.INTER_CUBIC)
    sig_u = cv2.GaussianBlur(np.maximum(sig_u, 0.0), (0, 0), 1.4)
    if mirror:
        sig_u = 0.5 * (sig_u + sig_u[:, ::-1])

    # Clear tiny outer border margin so open boundary edges close cleanly inside the tile
    if border_margin > 0:
        my, mx = max(1, int(round(uh * border_margin))), max(1, int(round(uw * border_margin)))
        win_y = np.ones(uh, np.float32)
        win_y[:my] = np.linspace(0, 1, my)
        win_y[-my:] = np.linspace(1, 0, my)
        sig_u *= win_y[:, None]

    peak = float(np.percentile(sig_u, 98))
    if peak < 0.025:
        return None, {"reason": "peak contrast too low to trace", "peak": round(peak, 4)}

    # Adaptive Otsu threshold on normalized signal (or explicit quantile)
    norm_u8 = np.clip(np.rint((sig_u / max(peak, 1e-4)) * 255.0), 0, 255).astype(np.uint8)
    if threshold_quantile is not None:
        thr_val = float(np.percentile(norm_u8, threshold_quantile * 100.0))
        bw = (norm_u8 >= max(thr_val, 35)).astype(np.uint8)
    else:
        otsu_t, bw = cv2.threshold(norm_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bw = (norm_u8 >= max(float(otsu_t), 48.0)).astype(np.uint8)

    # Clean isolated speckles & close hairline gaps
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k3)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k3)

    fill_share = float(bw.mean())
    if fill_share < 0.03 or fill_share > 0.72:
        return None, {"reason": f"traced fill share {fill_share:.3f} outside valid motif range [0.03, 0.72]", "fill_share": round(fill_share, 4)}

    # Extract closed contours with hierarchy (outer boundaries + inner holes)
    contours, _ = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    px_per_mm_x = uw / max(width_mm, 1e-6)
    px_per_mm_y = uh / max(height_mm, 1e-6)
    min_area_px = max(12.0, min_area_mm2 * px_per_mm_x * px_per_mm_y)
    eps_px = max(0.8, simplify_mm * 0.5 * (px_per_mm_x + px_per_mm_y))

    polys_mm = []
    kept_area_px = 0.0
    total_perim_px = 0.0
    for cnt in contours:
        area = abs(cv2.contourArea(cnt))
        if area < min_area_px:
            continue
        approx = cv2.approxPolyDP(cnt, eps_px, closed=True)
        if len(approx) < 3:
            continue
        pts_px = approx.reshape(-1, 2).astype(np.float64)
        # Convert to centered mm coordinates (u right, v up)
        u_mm = (pts_px[:, 0] / max(uw - 1, 1) - 0.5) * width_mm
        v_mm = (0.5 - pts_px[:, 1] / max(uh - 1, 1)) * height_mm
        smooth_mm = _chaikin_closed(np.column_stack([u_mm, v_mm]), iters=2)
        polys_mm.append(smooth_mm)
        kept_area_px += area
        total_perim_px += cv2.arcLength(cnt, True)

    if not polys_mm:
        return None, {"reason": "no coherent closed vector contours above minimum area"}

    # Check contour compactness / clutter (reject pure random grain noise)
    n_cnt = len(polys_mm)
    if n_cnt > 48:
        return None, {"reason": f"too many fragmented contours ({n_cnt}), looks like grain noise rather than a traceable motif"}

    return polys_mm, {
        "contours": n_cnt,
        "fill_share": round(fill_share, 4),
        "peak_contrast": round(peak, 4),
        "simplify_mm": simplify_mm,
        "mirror": bool(mirror),
    }


def _auto_detect_band_count(rgb_band, valid_band, glare_band, min_count=6, max_count=40, polarity="auto"):
    """Auto-detect repeat count around a 360-deg cylindrical band via 2D glare-masked circular autocorrelation."""
    clean = valid_band & (~glare_band)
    if clean.mean() < 0.35:
        return min(max(12, min_count), max_count)
    sig = _motif_signal(rgb_band, clean, polarity=polarity)
    # Downsample slightly for fast 2D circular autocorrelation across the full height
    gh, gw = sig.shape
    tw = min(gw, 720)
    th = max(24, min(gh, 64))
    s_small = cv2.resize(sig, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
    v_small = (cv2.resize(clean.astype(np.float32), (tw, th), interpolation=cv2.INTER_AREA) > 0.7).astype(np.float32)
    if v_small.sum() < th * tw * 0.3:
        return min(max(12, min_count), max_count)
    scores = {}
    q90 = tw * 0.25
    for n in range(min_count, max_count + 1):
        lag = int(round(tw / n))
        if lag < 4:
            continue
        # Evaluate correlation at lag (and 2*lag ONLY when 2*lag does not land on 90/180-deg multi-view lighting symmetry!)
        s_acc, w_acc = 0.0, 0.0
        for mult in (1, 2):
            sh = (lag * mult) % tw
            if mult > 1 and min(abs((sh % q90)), abs(q90 - (sh % q90))) < max(3.0, tw * 0.015):
                continue
            both = v_small * np.roll(v_small, sh, axis=1)
            bsum = float(both.sum())
            if bsum < 32.0:
                continue
            a = s_small * both
            b = np.roll(s_small, sh, axis=1) * both
            a = a - (float(a.sum()) / bsum) * both
            b = b - (float(b.sum()) / bsum) * both
            denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
            s_acc += float((a * b).sum()) / denom
            w_acc += 1.0
        scores[n] = s_acc / max(w_acc, 1.0)
    if not scores:
        return min_count
    best_n = max(scores, key=scores.get)
    # Prefer the true fundamental over a half-frequency subharmonic (e.g. n=20 over n=10 when 20 repeats around 360 deg!)
    while (best_n * 2) in scores and scores[best_n * 2] >= max(0.18, 0.72 * scores[best_n]):
        best_n *= 2
    return int(best_n)


def _extract_ring_copy(rgb_patch, valid_patch, glare_patch, frame, theta_rad, r_mid, w_mm, h_mm, cell_w=96, cell_h=96):
    """Extract a canonical radially-oriented motif cell centered at (r_mid, theta_rad) on a polar ring."""
    gh, gw = rgb_patch.shape[:2]
    u0, u1, v0, v1 = frame.local_bounds()
    # Local cell coords: su tangential (right of outward ray), sv radial (outward +r)
    su = np.linspace(-0.5 * w_mm, 0.5 * w_mm, cell_w, dtype=np.float64)
    sv = np.linspace(0.5 * h_mm, -0.5 * h_mm, cell_h, dtype=np.float64)
    SU, SV = np.meshgrid(su, sv)
    # Outward unit radial = (cos t, sin t), right tangential = (sin t, -cos t)
    ct, st = math.cos(theta_rad), math.sin(theta_rad)
    px_mm = (r_mid + SV) * ct + SU * st
    py_mm = (r_mid + SV) * st - SU * ct
    mx = ((px_mm - u0) / max(u1 - u0, 1e-9) * (gw - 1)).astype(np.float32)
    my = ((v1 - py_mm) / max(v1 - v0, 1e-9) * (gh - 1)).astype(np.float32)
    c_rgb = cv2.remap(rgb_patch, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    c_val = cv2.remap(valid_patch.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.5
    c_glr = cv2.remap(glare_patch.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.5
    return c_rgb, c_val, c_glr


def _extract_band_copy(rgb_patch, valid_patch, glare_patch, u_center_px, cell_w_px, cell_w=96, cell_h=96):
    """Extract a motif cell centered at horizontal pixel `u_center_px` from a 360-deg periodic cylindrical band."""
    gh, gw = rgb_patch.shape[:2]
    xs = (np.linspace(u_center_px - 0.5 * cell_w_px, u_center_px + 0.5 * cell_w_px, cell_w) % gw).astype(np.float32)
    ys = np.linspace(0, gh - 1, cell_h, dtype=np.float32)
    mx, my = np.meshgrid(xs, ys)
    c_rgb = cv2.remap(rgb_patch, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    c_val = cv2.remap(valid_patch.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP) > 0.5
    c_glr = cv2.remap(glare_patch.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP) > 0.5
    return c_rgb, c_val, c_glr


def _chaikin_open(pts, iters=2):
    """Smooth an open 2D polyline using Chaikin subdivision while keeping exact start/end points."""
    p = np.asarray(pts, np.float64)
    if len(p) < 3:
        return p
    for _ in range(iters):
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r = 0.25 * p[:-1] + 0.75 * p[1:]
        out = np.empty((len(p) * 2, 2), np.float64)
        out[0] = p[0]
        out[1:-1:2] = q
        out[2:-1:2] = r
        out[-1] = p[-1]
        p = out
    return p


# --- SVG Path Parser (M/L/H/V/C/S/Q/T/A/Z + .svg files) ---

_SVG_TOK_RE = re.compile(r"[MmZzLlHhVvCcSsQqTtAa]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _svg_arc_to_pts(x1, y1, rx, ry, phi_deg, large_arc, sweep, x2, y2, n_seg=18):
    """Sample an SVG elliptical arc from (x1, y1) to (x2, y2) per W3C SVG 1.1 F.6.5."""
    if math.hypot(x2 - x1, y2 - y1) < 1e-9 or abs(rx) < 1e-9 or abs(ry) < 1e-9:
        return [(x2, y2)]
    rx, ry = abs(rx), abs(ry)
    phi = math.radians(phi_deg % 360.0)
    cp, sp = math.cos(phi), math.sin(phi)
    dx2, dy2 = 0.5 * (x1 - x2), 0.5 * (y1 - y2)
    x1p = cp * dx2 + sp * dy2
    y1p = -sp * dx2 + cp * dy2
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s
    num = max(0.0, rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p)
    den = max(rx * rx * y1p * y1p + ry * ry * x1p * x1p, 1e-12)
    coef = math.sqrt(num / den) * (-1.0 if bool(large_arc) == bool(sweep) else 1.0)
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)
    cx = cp * cxp - sp * cyp + 0.5 * (x1 + x2)
    cy = sp * cxp + cp * cyp + 0.5 * (y1 + y2)

    def _ang(ux, uy, vx, vy):
        dot = ux * vx + uy * vy
        n = max(math.hypot(ux, uy) * math.hypot(vx, vy), 1e-12)
        a = math.acos(max(-1.0, min(1.0, dot / n)))
        return -a if (ux * vy - uy * vx) < 0 else a

    ux, uy = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx, vy = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    th1 = _ang(1.0, 0.0, ux, uy)
    dth = _ang(ux, uy, vx, vy)
    if not sweep and dth > 0:
        dth -= 2.0 * math.pi
    elif sweep and dth < 0:
        dth += 2.0 * math.pi
    pts = []
    for k in range(1, n_seg + 1):
        t = th1 + dth * (k / n_seg)
        ct, st = math.cos(t), math.sin(t)
        px = cp * (rx * ct) - sp * (ry * st) + cx
        py = sp * (rx * ct) + cp * (ry * st) + cy
        pts.append((px, py))
    return pts


def _parse_svg_d(d_str, curve_steps=16):
    """Parse an SVG path `d` string into a list of (points_Nx2, is_closed) tuples."""
    data = str(d_str)
    if len(data) > 2**20:
        raise ValueError("SVG path exceeds the 1 MiB input limit; split or simplify it before importing")
    tokens = _SVG_TOK_RE.findall(data)
    i, n = 0, len(tokens)
    cmd = None
    cx = cy = sx = sy = 0.0
    prev_ctrl = None
    prev_cmd = None
    cur = []
    out = []

    def _is_cmd(t):
        return len(t) == 1 and t.isalpha()

    def _next_f():
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    while i < n:
        if _is_cmd(tokens[i]):
            cmd = tokens[i]
            i += 1
        elif cmd is None:
            raise ValueError(f"SVG path must start with a command, got {tokens[i]!r}")
        if cmd in ("M", "m"):
            if len(cur) >= 2:
                out.append((np.asarray(cur, np.float64), False))
            x, y = _next_f(), _next_f()
            if cmd == "m":
                x += cx
                y += cy
            cx, cy = sx, sy = x, y
            cur = [(cx, cy)]
            prev_ctrl = None
            prev_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = _next_f(), _next_f()
            if cmd == "l":
                x += cx
                y += cy
            cx, cy = x, y
            cur.append((cx, cy))
            prev_ctrl = None
            prev_cmd = cmd
        elif cmd in ("H", "h"):
            x = _next_f()
            cx = (cx + x) if cmd == "h" else x
            cur.append((cx, cy))
            prev_ctrl = None
            prev_cmd = cmd
        elif cmd in ("V", "v"):
            y = _next_f()
            cy = (cy + y) if cmd == "v" else y
            cur.append((cx, cy))
            prev_ctrl = None
            prev_cmd = cmd
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = _next_f(), _next_f(), _next_f(), _next_f(), _next_f(), _next_f()
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; x += cx; y += cy
            for k in range(1, curve_steps + 1):
                t = k / curve_steps
                mt = 1.0 - t
                px = mt**3 * cx + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x
                py = mt**3 * cy + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y
                cur.append((px, py))
            prev_ctrl = (x2, y2)
            cx, cy = x, y
            prev_cmd = cmd
        elif cmd in ("S", "s"):
            x2, y2, x, y = _next_f(), _next_f(), _next_f(), _next_f()
            if cmd == "s":
                x2 += cx; y2 += cy; x += cx; y += cy
            if prev_cmd in ("C", "c", "S", "s") and prev_ctrl is not None:
                x1, y1 = 2 * cx - prev_ctrl[0], 2 * cy - prev_ctrl[1]
            else:
                x1, y1 = cx, cy
            for k in range(1, curve_steps + 1):
                t = k / curve_steps
                mt = 1.0 - t
                px = mt**3 * cx + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x
                py = mt**3 * cy + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y
                cur.append((px, py))
            prev_ctrl = (x2, y2)
            cx, cy = x, y
            prev_cmd = cmd
        elif cmd in ("Q", "q"):
            x1, y1, x, y = _next_f(), _next_f(), _next_f(), _next_f()
            if cmd == "q":
                x1 += cx; y1 += cy; x += cx; y += cy
            for k in range(1, curve_steps + 1):
                t = k / curve_steps
                mt = 1.0 - t
                px = mt**2 * cx + 2 * mt * t * x1 + t**2 * x
                py = mt**2 * cy + 2 * mt * t * y1 + t**2 * y
                cur.append((px, py))
            prev_ctrl = (x1, y1)
            cx, cy = x, y
            prev_cmd = cmd
        elif cmd in ("T", "t"):
            x, y = _next_f(), _next_f()
            if cmd == "t":
                x += cx; y += cy
            if prev_cmd in ("Q", "q", "T", "t") and prev_ctrl is not None:
                x1, y1 = 2 * cx - prev_ctrl[0], 2 * cy - prev_ctrl[1]
            else:
                x1, y1 = cx, cy
            for k in range(1, curve_steps + 1):
                t = k / curve_steps
                mt = 1.0 - t
                px = mt**2 * cx + 2 * mt * t * x1 + t**2 * x
                py = mt**2 * cy + 2 * mt * t * y1 + t**2 * y
                cur.append((px, py))
            prev_ctrl = (x1, y1)
            cx, cy = x, y
            prev_cmd = cmd
        elif cmd in ("A", "a"):
            rx, ry, rot, la, sw, x, y = _next_f(), _next_f(), _next_f(), _next_f(), _next_f(), _next_f(), _next_f()
            if cmd == "a":
                x += cx; y += cy
            cur.extend(_svg_arc_to_pts(cx, cy, rx, ry, rot, la, sw, x, y, n_seg=curve_steps))
            cx, cy = x, y
            prev_ctrl = None
            prev_cmd = cmd
        elif cmd in ("Z", "z"):
            if len(cur) >= 2:
                if math.hypot(cur[-1][0] - sx, cur[-1][1] - sy) > 1e-6:
                    cur.append((sx, sy))
                out.append((np.asarray(cur, np.float64), True))
            cx, cy = sx, sy
            cur = []
            prev_ctrl = None
            prev_cmd = cmd
            cmd = None
        else:
            raise ValueError(f"Unsupported SVG path command: {cmd!r}")
    if len(cur) >= 2:
        out.append((np.asarray(cur, np.float64), False))
    return out


def _load_svg_file(svg_path):
    """Extract (paths, viewbox) from a standard .svg file."""
    if Path(svg_path).stat().st_size > 2**20:
        raise ValueError("SVG file exceeds the 1 MiB input limit; split or simplify it before importing")
    tree = ET.parse(str(svg_path))
    root = tree.getroot()
    vb = None
    if "viewBox" in root.attrib:
        parts = [float(x) for x in re.split(r"[,\s]+", root.attrib["viewBox"].strip()) if x]
        if len(parts) == 4:
            vb = tuple(parts)
    paths = []
    for elem in root.iter():
        if elem.attrib.get("transform"):
            raise ValueError(f"{svg_path}: flatten SVG transforms into the shape coordinates before importing")
        tag = elem.tag.split("}")[-1].lower()
        if tag == "path" and elem.attrib.get("d"):
            paths.extend(_parse_svg_d(elem.attrib["d"]))
        elif tag == "circle":
            cx, cy, r = float(elem.attrib.get("cx", 0)), float(elem.attrib.get("cy", 0)), float(elem.attrib.get("r", 0))
            if r > 0:
                ang = np.linspace(0, 2 * math.pi, 49)
                paths.append((np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)]), True))
        elif tag == "ellipse":
            cx, cy = float(elem.attrib.get("cx", 0)), float(elem.attrib.get("cy", 0))
            rx, ry = float(elem.attrib.get("rx", 0)), float(elem.attrib.get("ry", 0))
            if rx > 0 and ry > 0:
                ang = np.linspace(0, 2 * math.pi, 49)
                paths.append((np.column_stack([cx + rx * np.cos(ang), cy + ry * np.sin(ang)]), True))
        elif tag == "rect":
            x, y = float(elem.attrib.get("x", 0)), float(elem.attrib.get("y", 0))
            w, h = float(elem.attrib.get("width", 0)), float(elem.attrib.get("height", 0))
            if w > 0 and h > 0:
                paths.append((np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]], np.float64), True))
        elif tag in ("polygon", "polyline") and elem.attrib.get("points"):
            nums = [float(x) for x in re.split(r"[,\s]+", elem.attrib["points"].strip()) if x]
            if len(nums) >= 4:
                pts = np.asarray(nums[: (len(nums) // 2) * 2], np.float64).reshape(-1, 2)
                closed = tag == "polygon"
                if closed and np.linalg.norm(pts[-1] - pts[0]) > 1e-6:
                    pts = np.vstack([pts, pts[0:1]])
                paths.append((pts, closed))
    return paths, vb


def _svg_spec_to_mm(svg_input, width_mm, height_mm, *, viewbox=None, flip_y=True, base_dir=None, mirror=False):
    """Convert caller-supplied SVG path string(s) or .svg file into centered motif mm [(pts_Nx2, closed), ...]."""
    raw_paths = []
    file_vb = None
    if isinstance(svg_input, (str, Path)):
        s = str(svg_input).strip()
        if s.lower().endswith(".svg"):
            p = Path(s)
            if not p.is_absolute() and base_dir is not None and not p.is_file():
                p = Path(base_dir) / p
            raw_paths, file_vb = _load_svg_file(p)
        else:
            raw_paths = _parse_svg_d(s)
    elif isinstance(svg_input, (list, tuple)):
        for item in svg_input:
            if isinstance(item, str):
                raw_paths.extend(_parse_svg_d(item))
    if not raw_paths:
        raise ValueError("Caller SVG path produced no geometry")
    if sum(len(p) for p, _ in raw_paths) > 200_000:
        raise ValueError("SVG exceeds the 200,000 vector sample limit; split or simplify it before importing")

    vb = viewbox or file_vb
    if vb is not None:
        vx, vy, vw, vh = [float(x) for x in vb]
    else:
        all_p = np.vstack([p for p, _ in raw_paths])
        vx, vy = float(all_p[:, 0].min()), float(all_p[:, 1].min())
        vw = max(float(all_p[:, 0].max() - vx), 1e-6)
        vh = max(float(all_p[:, 1].max() - vy), 1e-6)

    out = []
    for pts, closed in raw_paths:
        u = ((pts[:, 0] - vx) / max(vw, 1e-9) - 0.5) * width_mm
        if flip_y:
            v = (0.5 - (pts[:, 1] - vy) / max(vh, 1e-9)) * height_mm
        else:
            v = ((pts[:, 1] - vy) / max(vh, 1e-9) - 0.5) * height_mm
        mm = np.column_stack([u, v])
        out.append((mm, closed))
        if mirror:
            mm_m = np.column_stack([-u, v])
            out.append((mm_m, closed))
    return out


# --- Engraved Stroke Centerline Tracing (Skeleton -> Prune Spurs -> Close Small Gaps -> Uniform Width & Groove) ---

def _neighbor_count(skel_u8):
    k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)
    return cv2.filter2D(skel_u8, cv2.CV_16S, k, borderType=cv2.BORDER_CONSTANT)


def _prune_skeleton_spurs(skel_bool, min_spur_px=6):
    """Remove dead-end skeleton branches shorter than `min_spur_px` leading into a junction."""
    sk = skel_bool.astype(np.uint8).copy()
    H, W = sk.shape
    for _ in range(3):
        nc = _neighbor_count(sk)
        endpoints = np.argwhere((sk > 0) & (nc == 1))
        if not len(endpoints):
            break
        removed = False
        for ey, ex in endpoints:
            if sk[ey, ex] == 0:
                continue
            path = [(int(ey), int(ex))]
            cy, cx = int(ey), int(ex)
            py, px = -1, -1
            hit_junction = False
            for _step in range(int(min_spur_px) + 1):
                nbrs = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < H and 0 <= nx < W and sk[ny, nx] and not (ny == py and nx == px):
                            nbrs.append((ny, nx))
                if not nbrs:
                    break
                if len(nbrs) >= 2:
                    hit_junction = True
                    break
                ny, nx = nbrs[0]
                if nc[ny, nx] >= 3:
                    hit_junction = True
                    break
                path.append((ny, nx))
                py, px = cy, cx
                cy, cx = ny, nx
            if hit_junction and len(path) <= min_spur_px:
                for y, x in path:
                    sk[y, x] = 0
                removed = True
        if not removed:
            break
    return sk > 0


def _endpoint_tangent(sk, ey, ex, step_px=6):
    """Estimate outward unit tangent vector (dx, dy) pointing AWAY from the skeleton at endpoint (ey, ex)."""
    H, W = sk.shape
    cy, cx = int(ey), int(ex)
    py, px = -1, -1
    pts = [(cx, cy)]
    for _ in range(step_px):
        found = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < H and 0 <= nx < W and sk[ny, nx] and not (ny == py and nx == px):
                    found = (ny, nx)
                    break
            if found:
                break
        if not found:
            break
        py, px = cy, cx
        cy, cx = found
        pts.append((cx, cy))
    if len(pts) < 2:
        return np.array([0.0, 0.0], np.float64)
    v = np.array([pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]], np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.array([0.0, 0.0], np.float64)


def _bridge_skeleton_gaps(skel_bool, resp_norm, max_gap_px=12.0):
    """Close small collinear breaks along engraved centerlines between aligned endpoints or endpoint-to-branch."""
    sk = skel_bool.astype(np.uint8).copy()
    if max_gap_px < 2.0:
        return skel_bool
    H, W = sk.shape
    nc = _neighbor_count(sk)
    ep_yx = np.argwhere((sk > 0) & (nc == 1))
    if len(ep_yx) < 2:
        return skel_bool
    n_cc, cc_map = cv2.connectedComponents(sk, connectivity=8)
    tangs = [_endpoint_tangent(sk, int(y), int(x), step_px=7) for y, x in ep_yx]

    # 1. Endpoint-to-endpoint aligned gap bridging
    candidates = []
    for i in range(len(ep_yx)):
        if np.linalg.norm(tangs[i]) < 0.5:
            continue
        yi, xi = int(ep_yx[i, 0]), int(ep_yx[i, 1])
        for j in range(i + 1, len(ep_yx)):
            if np.linalg.norm(tangs[j]) < 0.5:
                continue
            yj, xj = int(ep_yx[j, 0]), int(ep_yx[j, 1])
            d = math.hypot(xj - xi, yj - yi)
            if d < 1.5 or d > max_gap_px:
                continue
            # Avoid folding a tiny loop back onto itself unless genuinely separated
            dir_ij = np.array([(xj - xi) / d, (yj - yi) / d], np.float64)
            ci = float(np.dot(tangs[i], dir_ij))
            cj = float(np.dot(tangs[j], -dir_ij))
            if ci < 0.42 or cj < 0.42:
                continue
            # Sample midpoint ridge response along the bridge
            ts = np.linspace(0.2, 0.8, max(3, int(d)))
            mx = np.clip(np.rint(xi + ts * (xj - xi)).astype(np.int32), 0, W - 1)
            my = np.clip(np.rint(yi + ts * (yj - yi)).astype(np.int32), 0, H - 1)
            mid_resp = float(resp_norm[my, mx].mean())
            if mid_resp < 0.06 and d > 0.55 * max_gap_px:
                continue
            diff_cc_bonus = 1.25 if cc_map[yi, xi] != cc_map[yj, xj] else 0.9
            score = (ci + cj) * (0.5 + mid_resp) * diff_cc_bonus / (1.0 + d / max(max_gap_px, 1.0))
            candidates.append((score, i, j))
    candidates.sort(key=lambda x: -x[0])
    used = set()
    bridged = 0
    for _, i, j in candidates:
        if i in used or j in used:
            continue
        yi, xi = int(ep_yx[i, 0]), int(ep_yx[i, 1])
        yj, xj = int(ep_yx[j, 0]), int(ep_yx[j, 1])
        cv2.line(sk, (xi, yi), (xj, yj), 1, thickness=1)
        used.add(i)
        used.add(j)
        bridged += 1

    # 2. Remaining endpoints pointing directly into another skeleton branch (closing T-junctions)
    skel_pts = np.argwhere(sk > 0)
    if len(skel_pts):
        for i in range(len(ep_yx)):
            if i in used or np.linalg.norm(tangs[i]) < 0.5:
                continue
            yi, xi = int(ep_yx[i, 0]), int(ep_yx[i, 1])
            my_cc = cc_map[yi, xi]
            dy = skel_pts[:, 0] - yi
            dx = skel_pts[:, 1] - xi
            dist = np.hypot(dx, dy)
            near = (dist >= 2.0) & (dist <= max_gap_px * 0.78)
            if not near.any():
                continue
            cand_idx = np.flatnonzero(near)
            best_sc, best_pt = 0.0, None
            for idx in cand_idx:
                ty, tx = int(skel_pts[idx, 0]), int(skel_pts[idx, 1])
                if cc_map[ty, tx] == my_cc and dist[idx] < 6.0:
                    continue
                d = float(dist[idx])
                al = float((tangs[i][0] * (tx - xi) + tangs[i][1] * (ty - yi)) / d)
                if al < 0.72:
                    continue
                sc = al / (1.0 + d * 0.2)
                if sc > best_sc:
                    best_sc, best_pt = sc, (tx, ty)
            if best_pt is not None:
                cv2.line(sk, (xi, yi), best_pt, 1, thickness=1)
                bridged += 1

    if bridged > 0:
        sk = skeletonize(sk > 0).astype(np.uint8)
    return sk > 0


def _skeleton_to_polylines(skel_bool, width_mm, height_mm, simplify_mm=0.14, min_len_mm=0.9):
    """Trace a 1-px skeleton into ordered, simplified, Chaikin-smoothed vector polylines (in centered mm)."""
    sk = skel_bool.astype(np.uint8).copy()
    H, W = sk.shape
    px_per_mm_x = (W - 1) / max(width_mm, 1e-6)
    px_per_mm_y = (H - 1) / max(height_mm, 1e-6)
    px_per_mm = 0.5 * (px_per_mm_x + px_per_mm_y)

    nc = _neighbor_count(sk)
    visited_edges = set()

    def _nbrs(y, x):
        res = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and sk[ny, nx]:
                    res.append((ny, nx))
        return res

    raw_chains = []
    # Start from endpoints (deg==1) and junctions (deg>=3)
    seeds = np.argwhere((sk > 0) & ((nc == 1) | (nc >= 3)))
    for sy, sx in seeds:
        sy, sx = int(sy), int(sx)
        for ny, nx in _nbrs(sy, sx):
            ek = ((sy, sx), (ny, nx)) if (sy, sx) < (ny, nx) else ((ny, nx), (sy, sx))
            if ek in visited_edges:
                continue
            chain = [(sy, sx), (ny, nx)]
            visited_edges.add(ek)
            cy, cx = ny, nx
            py, px = sy, sx
            while nc[cy, cx] == 2:
                nxt = None
                for ay, ax in _nbrs(cy, cx):
                    if ay == py and ax == px:
                        continue
                    ek2 = ((cy, cx), (ay, ax)) if (cy, cx) < (ay, ax) else ((ay, ax), (cy, cx))
                    if ek2 not in visited_edges:
                        visited_edges.add(ek2)
                        nxt = (ay, ax)
                        break
                if nxt is None:
                    break
                chain.append(nxt)
                py, px = cy, cx
                cy, cx = nxt
            raw_chains.append((chain, False))

    # Remaining unvisited pixels belong to pure closed loops (all deg==2)
    rem = np.argwhere(sk > 0)
    for sy, sx in rem:
        sy, sx = int(sy), int(sx)
        for ny, nx in _nbrs(sy, sx):
            ek = ((sy, sx), (ny, nx)) if (sy, sx) < (ny, nx) else ((ny, nx), (sy, sx))
            if ek in visited_edges:
                continue
            chain = [(sy, sx), (ny, nx)]
            visited_edges.add(ek)
            cy, cx = ny, nx
            py, px = sy, sx
            while True:
                nxt = None
                for ay, ax in _nbrs(cy, cx):
                    if ay == py and ax == px:
                        continue
                    ek2 = ((cy, cx), (ay, ax)) if (cy, cx) < (ay, ax) else ((ay, ax), (cy, cx))
                    if ek2 not in visited_edges:
                        visited_edges.add(ek2)
                        nxt = (ay, ax)
                        break
                if nxt is None:
                    break
                chain.append(nxt)
                py, px = cy, cx
                cy, cx = nxt
                if cy == sy and cx == sx:
                    break
            is_closed = len(chain) >= 4 and math.hypot(chain[-1][0] - chain[0][0], chain[-1][1] - chain[0][1]) <= 2.0
            raw_chains.append((chain, is_closed))

    polylines = []
    total_len_mm = 0.0
    eps_px = max(0.8, simplify_mm * px_per_mm)
    for chain, is_closed in raw_chains:
        if len(chain) < 3:
            continue
        pts_px = np.array([[x, y] for y, x in chain], np.float32)
        length_mm = float(np.linalg.norm(np.diff(pts_px, axis=0), axis=1).sum()) / max(px_per_mm, 1e-6)
        if length_mm < min_len_mm:
            continue
        approx = cv2.approxPolyDP(pts_px.reshape(-1, 1, 2), eps_px, closed=is_closed).reshape(-1, 2).astype(np.float64)
        if len(approx) < 2:
            continue
        u_mm = (approx[:, 0] / max(W - 1, 1) - 0.5) * width_mm
        v_mm = (0.5 - approx[:, 1] / max(H - 1, 1)) * height_mm
        mm = np.column_stack([u_mm, v_mm])
        mm = _chaikin_closed(mm, iters=2) if (is_closed and len(mm) >= 3) else _chaikin_open(mm, iters=2)
        polylines.append((mm, is_closed))
        total_len_mm += length_mm
    return polylines, round(total_len_mm, 2)


def _polylines_to_stroke_profile(polylines_mm, width_mm, height_mm, stroke_width_mm, *,
                                 profile="v", bevel_mm=0.18, px_per_mm=24.0, periodic_x=False):
    """Rasterize vector centerlines at 4x supersampling into one uniform-width groove profile [0, 1] (no broken lines)."""
    ss = 4
    gw = max(48, int(round(width_mm * px_per_mm)))
    gh = max(48, int(round(height_mm * px_per_mm)))
    hw_ss, hh_ss = gw * ss, gh * ss
    pad_x = int(round(max(stroke_width_mm * 2.5, 2.0) * px_per_mm * ss)) if periodic_x else 0
    canvas = np.zeros((hh_ss, hw_ss + 2 * pad_x), np.uint8)
    shifts = (-width_mm, 0.0, width_mm) if periodic_x else (0.0,)
    for pts_mm, is_closed in polylines_mm:
        p = np.asarray(pts_mm, np.float64)
        if len(p) < 2:
            continue
        for du in shifts:
            px = ((p[:, 0] + du) / width_mm + 0.5) * (hw_ss - 1) + pad_x
            py = (0.5 - p[:, 1] / height_mm) * (hh_ss - 1)
            ipts = np.rint(np.column_stack([px, py])).astype(np.int32)
            cv2.polylines(canvas, [ipts], bool(is_closed), 1, thickness=1, lineType=cv2.LINE_8)
    dist_px = cv2.distanceTransform(1 - canvas, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    if pad_x > 0:
        dist_px = dist_px[:, pad_x:pad_x + hw_ss]
    dist_mm = dist_px / (px_per_mm * ss)
    half_w = max(0.5 * stroke_width_mm, 0.08)
    u = np.clip(dist_mm / half_w, 0.0, 1.0)
    if profile == "v":
        prof_ss = 1.0 - u
    elif profile in ("u", "round"):
        prof_ss = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    elif profile == "step":
        prof_ss = _smoothstep(0.0, 0.35, 1.0 - u)
    else:  # bevelled channel
        prof_ss = _edge_profile(half_w - dist_mm, min(bevel_mm, half_w * 0.85), profile="bevel")
    prof = cv2.resize(prof_ss.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    center_mask = cv2.resize((dist_mm <= max(0.28 * half_w, 0.08)).astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0.2
    return prof, center_mask


def _trace_single_motif_strokes(rgb_cell, valid_cell, width_mm, height_mm, *, polarity="dark",
                                mirror=False, stroke_width_mm=None, simplify_mm=0.14,
                                max_gap_mm=None, min_stroke_len_mm=None, border_margin=0.03):
    """Trace engraved lines as 1-px centerlines, close small gaps, and return smooth vector polylines + uniform stroke width."""
    # Preserve isotropic mm aspect ratio during skeletonization and gap bridging!
    long_side = 256
    if width_mm >= height_mm:
        uw = long_side
        uh = max(64, int(round(long_side * (height_mm / max(width_mm, 1e-6)))))
    else:
        uh = long_side
        uw = max(64, int(round(long_side * (width_mm / max(height_mm, 1e-6)))))
    px_per_mm = 0.5 * (uw / max(width_mm, 1e-6) + uh / max(height_mm, 1e-6))

    lin = retex_mesh.to_linear(np.clip(rgb_cell / 255.0, 0.0, 1.0))
    luma = _luma(lin).astype(np.float32)
    luma_u = cv2.resize(luma, (uw, uh), interpolation=cv2.INTER_CUBIC)
    val_u = cv2.resize(valid_cell.astype(np.float32), (uw, uh), interpolation=cv2.INTER_NEAREST) > 0.5
    u8 = np.clip(np.rint(retex_mesh.to_srgb(np.clip(luma_u, 0, 1)) * 255.0), 0, 255).astype(np.uint8)
    den = retex_mesh.to_linear(cv2.bilateralFilter(u8, d=5, sigmaColor=18, sigmaSpace=2.5).astype(np.float32) / 255.0)
    sigma_bg = max(6.0, min(uw, uh) * 0.16)
    bg = np.maximum(cv2.GaussianBlur(den, (0, 0), sigma_bg), 0.03)
    hp = (den - bg) / bg
    dark_mode = (polarity == "dark")
    if polarity == "auto":
        p_neg = float(np.percentile(np.maximum(-hp[val_u], 0.0), 96)) if val_u.any() else 0.0
        p_pos = float(np.percentile(np.maximum(hp[val_u], 0.0), 96)) if val_u.any() else 0.0
        dark_mode = p_neg >= p_pos * 0.9
    contrast_resp = np.maximum(-hp if dark_mode else hp, 0.0)
    # Multi-scale Sato ridge filter responds cleanly to thin continuous engraved lines
    s1 = max(1.0, min(uw, uh) * 0.012)
    s2 = max(2.2, min(uw, uh) * 0.032)
    ridge = sato(den, sigmas=np.linspace(s1, s2, 4), black_ridges=dark_mode, mode="reflect").astype(np.float32)
    r98 = max(float(np.percentile(ridge[val_u], 98)) if val_u.any() else 0.0, 1e-4)
    c98 = max(float(np.percentile(contrast_resp[val_u], 98)) if val_u.any() else 0.0, 1e-4)
    if c98 < 0.035:
        return None, None, {"reason": "stroke contrast too low to trace", "peak_contrast": round(c98, 4)}
    resp_norm = np.clip(0.55 * (contrast_resp / c98) + 0.45 * (ridge / r98), 0.0, 1.5)
    resp_norm = np.where(val_u, resp_norm, 0.0).astype(np.float32)
    resp_norm = cv2.GaussianBlur(resp_norm, (0, 0), 1.1)
    if mirror:
        resp_norm = 0.5 * (resp_norm + resp_norm[:, ::-1])
    if border_margin > 0:
        my = max(1, int(round(uh * border_margin)))
        resp_norm[:my, :] *= np.linspace(0.0, 1.0, my)[:, None]
        resp_norm[-my:, :] *= np.linspace(1.0, 0.0, my)[:, None]

    # Clean stroke mask + morphological seal
    p96 = float(np.percentile(resp_norm[val_u], 96)) if val_u.any() else 0.0
    bw = (resp_norm >= max(0.38 * p96, 0.24)).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k3)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fill_share = float(bw.mean())
    if fill_share < 0.02 or fill_share > 0.65:
        return None, None, {"reason": f"stroke mask fill share {fill_share:.3f} outside valid line range", "fill_share": round(fill_share, 4)}

    # 1-px skeleton + estimate median stroke width in mm
    dt_in = cv2.distanceTransform(bw, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    skel = skeletonize(bw > 0)
    if skel.sum() < 16:
        return None, None, {"reason": "no coherent centerline skeleton extracted"}
    est_w_mm = float(2.0 * np.median(dt_in[skel]) / max(px_per_mm, 1e-6))
    est_w_mm = float(np.clip(est_w_mm, 0.28, 0.25 * min(width_mm, height_mm)))
    final_w_mm = float(stroke_width_mm) if stroke_width_mm is not None else round(est_w_mm, 3)

    # Prune tiny noisy spurs and bridge small aligned gaps along the centerline!
    spur_px = max(4, int(round(max(0.75 * final_w_mm, 0.35) * px_per_mm)))
    skel = _prune_skeleton_spurs(skel, min_spur_px=spur_px)
    gap_mm = float(max_gap_mm) if max_gap_mm is not None else max(1.9 * final_w_mm, 1.3)
    skel = _bridge_skeleton_gaps(skel, resp_norm, max_gap_px=gap_mm * px_per_mm)
    skel = _prune_skeleton_spurs(skel, min_spur_px=max(3, spur_px // 2))

    min_len = float(min_stroke_len_mm) if min_stroke_len_mm is not None else max(1.4 * final_w_mm, 0.9)
    polylines, total_len_mm = _skeleton_to_polylines(skel, width_mm, height_mm, simplify_mm=simplify_mm, min_len_mm=min_len)
    if not polylines:
        return None, None, {"reason": "no continuous strokes above minimum length"}
    if len(polylines) > 40:
        return None, None, {"reason": f"too many fragmented strokes ({len(polylines)})"}

    return polylines, final_w_mm, {
        "trace_mode": "stroke",
        "strokes": len(polylines),
        "total_length_mm": total_len_mm,
        "stroke_width_mm": round(final_w_mm, 3),
        "estimated_width_mm": round(est_w_mm, 3),
        "gap_close_mm": round(gap_mm, 3),
        "peak_contrast": round(c98, 4),
        "mirror": bool(mirror),
    }


# --- Likeness Check (Replaces Offset Check: Same-View & Per-Copy Line Coverage vs Spurious Added Lines) ---

def _extract_picture_lines(rgb_img, valid_mask, trace_mode="area", polarity="auto", feature_px=None):
    """Extract clean reference motif lines (ridge centerlines for strokes, coherent boundaries for areas) from glare-free picture."""
    glare = _glare_mask(rgb_img, valid_mask)
    clean = valid_mask & (~glare)
    if clean.sum() < 48:
        return np.zeros(valid_mask.shape, bool)
    H, W = valid_mask.shape
    lin = retex_mesh.to_linear(np.clip(rgb_img / 255.0, 0.0, 1.0))
    luma = _luma(lin).astype(np.float32)
    u8 = np.clip(np.rint(retex_mesh.to_srgb(np.clip(luma, 0, 1)) * 255.0), 0, 255).astype(np.uint8)
    den = retex_mesh.to_linear(cv2.bilateralFilter(u8, d=5, sigmaColor=18, sigmaSpace=2.5).astype(np.float32) / 255.0)

    # Scale local background blur to the motif size using normalized convolution inside `clean`
    # so dark boundaries (e.g. an adjacent knob or background silhouette) never bleed a fake halo into `hp`!
    ref_dim = float(feature_px) if (feature_px is not None and feature_px > 12.0) else float(min(H, W))
    sigma_bg = float(np.clip(ref_dim * 0.14, 4.0, 26.0))
    c_f = clean.astype(np.float32)
    bg_num = cv2.GaussianBlur(den * c_f, (0, 0), sigma_bg)
    bg_den = np.maximum(cv2.GaussianBlur(c_f, (0, 0), sigma_bg), 1e-4)
    bg = np.maximum(bg_num / bg_den, 0.03)
    hp = np.where(clean, (den - bg) / bg, 0.0)
    dark_mode = (polarity == "dark")
    if polarity == "auto":
        p_neg = float(np.percentile(np.maximum(-hp[clean], 0.0), 96))
        p_pos = float(np.percentile(np.maximum(hp[clean], 0.0), 96))
        dark_mode = p_neg >= p_pos * 0.92
    sig = np.maximum(-hp if dark_mode else hp, 0.0)
    sig = cv2.GaussianBlur(sig, (0, 0), 1.0)
    vals = sig[clean]
    p96 = float(np.percentile(vals, 96))
    if p96 < 0.03:
        return np.zeros((H, W), bool)
    if trace_mode == "stroke":
        # Combine local contrast with multi-scale Sato ridge tubeness so broad shading gradients never become fake lines!
        s1 = float(np.clip(ref_dim * 0.012, 1.0, 4.5))
        s2 = float(np.clip(ref_dim * 0.032, 2.2, 10.0))
        ridge = sato(den, sigmas=np.linspace(s1, s2, 4), black_ridges=dark_mode, mode="reflect").astype(np.float32)
        r98 = max(float(np.percentile(ridge[clean], 98)), 1e-4)
        comb = np.where(clean, 0.50 * (sig / max(p96, 1e-4)) + 0.50 * (ridge / r98), 0.0)
        c96 = float(np.percentile(comb[clean], 96))
        bw = (clean & (comb >= max(0.42 * c96, 0.28))).astype(np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        if bw.sum() < 12:
            return np.zeros((H, W), bool)
        return skeletonize(bw > 0) & clean
    bw = (clean & (sig >= max(0.42 * p96, 0.025))).astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    edges = (cv2.morphologyEx(bw, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) & clean
    return edges


def _extract_placed_lines(prof_01, trace_mode="area", thresh=0.22):
    """Extract motif lines from a rendered or tiled relief profile [0, 1]."""
    bw = (np.abs(prof_01) >= thresh).astype(np.uint8)
    if bw.sum() < 8:
        return np.zeros(prof_01.shape, bool)
    if trace_mode == "stroke":
        return skeletonize(bw > 0)
    return cv2.morphologyEx(bw, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0


def _compare_line_maps(placed_lines, pic_lines, tol_px=3.0):
    """Compare placed motif lines against picture motif lines: coverage (recall), added (false positives), and F1."""
    n_pic = int(pic_lines.sum())
    n_pl = int(placed_lines.sum())
    if n_pic < 8 or n_pl < 8:
        return {"line_coverage": 0.0, "line_added": 1.0, "f1": 0.0, "picture_px": n_pic, "placed_px": n_pl}
    dt_pl = cv2.distanceTransform((~placed_lines).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dt_pic = cv2.distanceTransform((~pic_lines).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    cov = float((dt_pl[pic_lines] <= tol_px).mean())
    added = float((dt_pic[placed_lines] > tol_px).mean())
    prec = 1.0 - added
    f1 = float(2.0 * cov * prec / max(cov + prec, 1e-6))
    return {
        "line_coverage": round(cov, 3),
        "line_added": round(added, 3),
        "f1": round(f1, 3),
        "picture_px": n_pic,
        "placed_px": n_pl,
    }


def _evaluate_view_likeness(height_fn, frame, part_pts_mm, part_tris, part_nrm_mm, loaded_views,
                            trace_mode, polarity, depth_mm, motif_px_est):
    """Render the placed motif's 3D relief directly in the sharpest picture's camera and compare its lines with the picture."""
    if not loaded_views:
        return None
    bmin, bmax = frame.bbox_min - 4.0, frame.bbox_max + 4.0
    tri_pts = part_pts_mm[part_tris]
    in_box = (
        (tri_pts[..., 0].max(1) >= bmin[0]) & (tri_pts[..., 0].min(1) <= bmax[0])
        & (tri_pts[..., 1].max(1) >= bmin[1]) & (tri_pts[..., 1].min(1) <= bmax[1])
        & (tri_pts[..., 2].max(1) >= bmin[2]) & (tri_pts[..., 2].min(1) <= bmax[2])
    )
    act_tris = part_tris[in_box] if in_box.any() else part_tris
    tp = part_pts_mm[act_tris]
    tn = part_nrm_mm[act_tris]
    if frame.normal_hint is not None:
        fn = _unit(np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0]))
        keep = (fn @ frame.normal_hint) > max(frame.normal_min_dot - 0.25, 0.05)
        if keep.any():
            tp, tn = tp[keep], tn[keep]

    # Pick the highest-resolution view that sees the active region squarely with low glare
    best_lv, best_rank = None, -1.0
    for lv in loaded_views:
        cam = lv["cam"]
        arr = lv["arr"]
        vh, vw = arr.shape[:2]
        cos_t = np.einsum("tc,c->t", _unit(tn.mean(1)), cam.back)
        if float(cos_t.max()) < 0.35:
            continue
        vis = cos_t > 0.35
        proj, _ = cam.project(tp[vis].reshape(-1, 3))
        in_v = (proj[:, 0] >= 2) & (proj[:, 0] <= vw - 3) & (proj[:, 1] >= 2) & (proj[:, 1] <= vh - 3)
        if float(in_v.mean()) < 0.15:
            continue
        rank = lv["scale"] * (1.4 if lv["is_detail"] else 1.0) * float(cos_t[vis].mean()) * min(1.0, float(in_v.mean()) * 2.0)
        if rank > best_rank:
            best_rank, best_lv = rank, lv
    if best_lv is None:
        return None

    cam = best_lv["cam"]
    arr = best_lv["arr"]
    vh, vw = arr.shape[:2]
    cos_f = np.einsum("tc,c->t", _unit(tn.mean(1)), cam.back)
    vis = cos_f > 0.30
    tp_v, tn_v = tp[vis], tn[vis]
    proj_xy, proj_z = cam.project(tp_v.reshape(-1, 3))
    xy = proj_xy.reshape(-1, 3, 2)
    zz = proj_z.reshape(-1, 3)
    in_b = (xy[..., 0].max(1) >= 0) & (xy[..., 0].min(1) <= vw - 1) & (xy[..., 1].max(1) >= 0) & (xy[..., 1].min(1) <= vh - 1)
    if not in_b.any():
        return None
    xy, zz, tp_v, tn_v = xy[in_b], zz[in_b], tp_v[in_b], tn_v[in_b]
    x0 = max(0, int(math.floor(xy[..., 0].min())) - 4)
    x1 = min(vw, int(math.ceil(xy[..., 0].max())) + 5)
    y0 = max(0, int(math.floor(xy[..., 1].min())) - 4)
    y1 = min(vh, int(math.ceil(xy[..., 1].max())) + 5)
    cw, ch = x1 - x0, y1 - y0
    if cw < 16 or ch < 16:
        return None

    xy_c = xy.copy()
    xy_c[..., 0] -= x0
    xy_c[..., 1] -= y0
    fid, bary, _, _ = raster.fill(xy_c, (cw, ch), zz)
    hit = fid >= 0
    if hit.sum() < 64:
        return None
    ys, xs = np.nonzero(hit)
    p_hit = (tp_v[fid[ys, xs]] * bary[ys, xs][..., None]).sum(1)
    if cam.distance:
        weights = bary[ys, xs] * -zz[fid[ys, xs]]
        p_hit = (tp_v[fid[ys, xs]] * (weights / weights.sum(1, keepdims=True))[..., None]).sum(1)
    n_hit = _unit((tn_v[fid[ys, xs]] * bary[ys, xs][..., None]).sum(1))
    win = frame.window(p_hit, n_hit)
    active = win > 0.25
    if best_lv.get("visibility") is not None:
        active &= _observed_surface(p_hit, [best_lv])
    if active.sum() < 64:
        return None

    # Render placed relief heightfield at exact reference picture pixel coordinates!
    h_vals = np.zeros(len(p_hit), np.float64)
    h_vals[active] = height_fn(p_hit[active]) * win[active]
    h_cam = np.zeros((ch, cw), np.float32)
    h_cam[ys, xs] = (np.abs(h_vals) / max(depth_mm, 1e-4)).astype(np.float32)

    valid_cam = np.zeros((ch, cw), bool)
    valid_cam[ys[active], xs[active]] = True
    ref_crop = arr[y0:y1, x0:x1, :3]
    alpha_crop = arr[y0:y1, x0:x1, 3] > 180.0
    valid_cam &= alpha_crop
    glare = _glare_mask(ref_crop, valid_cam)
    glare_share = float((valid_cam & glare).sum() / max(int(valid_cam.sum()), 1))
    clean_cam = valid_cam & (~glare)
    if clean_cam.sum() < 64:
        return None

    pic_lines = _extract_picture_lines(ref_crop, clean_cam, trace_mode=trace_mode, polarity=polarity, feature_px=motif_px_est)
    placed_lines = _extract_placed_lines(h_cam, trace_mode=trace_mode, thresh=0.22) & clean_cam
    tol_px = float(np.clip(motif_px_est * 0.055, 2.5, 16.0))
    cmp = _compare_line_maps(placed_lines, pic_lines, tol_px=tol_px)
    return {
        "view": best_lv["name"],
        "is_detail": bool(best_lv["is_detail"]),
        "scale_px_per_mm": round(float(best_lv["scale"]), 2),
        "tol_px": round(tol_px, 2),
        "glare_share": round(glare_share, 3),
        **cmp,
    }


def _align_template_shift(tmpl_01, rgb_cell, valid_cell, w_mm, h_mm, polarity="auto", max_shift_frac=0.18):
    """Small translation refinement (du_mm, dv_mm) to center a traced/SVG motif on visible copies before likeness check."""
    sig = _motif_signal(rgb_cell, valid_cell, polarity=polarity)
    ch, cw = sig.shape
    t = cv2.resize(tmpl_01.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
    t = cv2.GaussianBlur(t, (0, 0), 1.0)
    s = cv2.GaussianBlur(np.where(valid_cell, sig, 0.0), (0, 0), 1.0)
    t0, s0 = t - t.mean(), s - s.mean()
    tn, sn = float(np.linalg.norm(t0)), float(np.linalg.norm(s0))
    if tn < 1e-5 or sn < 1e-5:
        return 0.0, 0.0
    t0 /= tn
    s0 /= sn
    max_dx = max(2, int(round(cw * max_shift_frac)))
    max_dy = max(2, int(round(ch * max_shift_frac)))
    best_c, best_dx, best_dy = -1.0, 0, 0
    for dy in range(-max_dy, max_dy + 1):
        for dx in range(-max_dx, max_dx + 1):
            c = float((np.roll(np.roll(t0, dy, axis=0), dx, axis=1) * s0).sum())
            if c > best_c:
                best_c, best_dx, best_dy = c, dx, dy
    return best_dx * (w_mm / max(cw, 1)), -best_dy * (h_mm / max(ch, 1))


def _ring_cell_world_grid(frame, surf_p, surf_n, theta_rad, r_mid, w_mm, h_mm, cell_w=192, cell_h=192):
    """Build (cell_h, cell_w, 3) 3D surface points & normals for one canonical ring motif copy."""
    gh, gw = surf_p.shape[:2]
    u0, u1, v0, v1 = frame.local_bounds()
    su = np.linspace(-0.5 * w_mm, 0.5 * w_mm, cell_w, dtype=np.float64)
    sv = np.linspace(0.5 * h_mm, -0.5 * h_mm, cell_h, dtype=np.float64)
    SU, SV = np.meshgrid(su, sv)
    ct, st = math.cos(theta_rad), math.sin(theta_rad)
    px_mm = (r_mid + SV) * ct + SU * st
    py_mm = (r_mid + SV) * st - SU * ct
    mx = ((px_mm - u0) / max(u1 - u0, 1e-9) * (gw - 1)).astype(np.float32)
    my = ((v1 - py_mm) / max(v1 - v0, 1e-9) * (gh - 1)).astype(np.float32)
    p3 = cv2.remap(surf_p.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
    n3 = _unit(cv2.remap(surf_n.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64))
    return p3, n3


def _band_cell_world_grid(surf_p, surf_n, u_center_px, cell_w_px, cell_w=192, cell_h=192):
    """Build (cell_h, cell_w, 3) 3D surface points & normals for one canonical cylindrical band motif copy."""
    gh, gw = surf_p.shape[:2]
    xs = (np.linspace(u_center_px - 0.5 * cell_w_px, u_center_px + 0.5 * cell_w_px, cell_w) % gw).astype(np.float32)
    ys = np.linspace(0, gh - 1, cell_h, dtype=np.float32)
    mx, my = np.meshgrid(xs, ys)
    p3 = cv2.remap(surf_p.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float64)
    n3 = _unit(cv2.remap(surf_n.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float64))
    return p3, n3


def _prepare_svg_tile(paths, width, height, stroke, periodic, feature, triangles_so_far, copies, *, retained_bytes=0):
    """Plan triangle and raster work before sampling a supplied SVG."""
    step = float(feature.get("step_mm", .42))
    tolerance = float(feature.get("simplify_mm", 0.))
    if not np.isfinite([width, height, step, tolerance, stroke or 0.]).all() or min(width, height, step) <= 0 or tolerance < 0:
        raise ValueError("SVG relief requires positive finite dimensions and step_mm, with nonnegative simplify_mm")
    if stroke is not None:
        if stroke <= 0:
            raise ValueError("SVG stroke_width_mm must be positive")
        step = min(step, .3 * stroke)
    capacity = int(feature.get("max_tris", triangles_so_far + int(feature.get("max_added_tris", 75_000))))
    available = _physical_ram_mib(available=True)
    if available is not None:
        capacity = min(capacity, available * 2**20 // 6400)

    def estimate(lines):
        segments = sum(len(p) - int(not closed) for p, closed in lines)
        lengths = [np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
                   + (np.linalg.norm(p[-1]-p[0]) if closed else 0.) for p, closed in lines]
        if stroke is None:
            area = sum(abs(np.sum(p[:, 0]*np.roll(p[:, 1], -1) - p[:, 1]*np.roll(p[:, 0], -1))) / 2
                       for p, _ in lines)
        else:
            area = sum(lengths) * stroke
        return triangles_so_far + copies * math.ceil(max(2*segments, 2*area/step**2, 2*sum(lengths)/step))

    estimated = estimate(paths)
    if estimated > capacity and tolerance > 0:
        simplified = []
        for p, closed in paths:
            shape = cv2.approxPolyDP(p.astype(np.float32)[:, None], .45*tolerance, closed).reshape(-1, 2)
            simplified.append((shape.astype(float) if len(shape) >= (3 if closed else 2) else p, closed))
        paths = simplified
        estimated = estimate(paths)
    if estimated > capacity:
        raise ValueError(f"SVG relief estimated {estimated:,} triangles above the {capacity:,} triangle limit; "
                         "crop the area or supply a safe simplify_mm tolerance")

    # Bound the simultaneous distance fields, masks and OpenCV workspace.
    budget_mib = min(256, max(1, available // 8)) if available is not None else 128
    budget = budget_mib * 2**20 - retained_bytes

    def raster_bytes(resolution):
        w = max(48, round(width*resolution))*4
        h = max(48, round(height*resolution))*4
        pad = round(max(stroke*2.5, 2.) * resolution * 4) if periodic and stroke is not None else 0
        return 48*h*(w + 2*pad)

    resolution = 24.
    if raster_bytes(resolution) > budget and tolerance > 0:
        resolution = min(resolution, 2*math.sqrt(2)/tolerance)
    cost = raster_bytes(resolution)
    if cost > budget:
        raise ValueError(f"SVG relief estimated {estimated:,} triangles, but the raster needs {math.ceil((cost+retained_bytes) / 2**20):,} MiB "
                         f"above the {budget_mib} MiB limit; crop the area or supply a safe simplify_mm tolerance")
    return paths, resolution, {"estimated_triangles": estimated, "triangle_limit": capacity,
                               "raster_mib": round(cost / 2**20, 2), "raster_limit_mib": budget_mib}


def _build_engraver_ornament(rgb_patch, valid_patch, frame, feature, depth_mm, mode, cam_px_per_mm,
                             *, loaded_views=(), surf_p=None, surf_n=None, part_pts_mm=None,
                             part_tris=None, part_nrm_mm=None, base_dir=None, mesh_triangles=0):
    """Engraver pipeline: detail-picture & min-size gate, SVG or centerline-stroke / closed-outline tracing, repeat by rule, likeness check."""
    glare = _glare_mask(rgb_patch, valid_patch)
    repeat = feature.get("repeat") or {}
    rtype = repeat.get("type", "band" if frame.kind == "cylindrical" else ("ring" if frame.kind == "polar" else "single"))
    polarity = feature.get("polarity", "dark" if mode == "sunk" else "auto")
    mirror = bool(repeat.get("mirror", feature.get("mirror", False)))
    trace_mode = str(feature.get("trace_mode", "stroke" if mode == "sunk" else "area")).lower()
    if trace_mode not in ("stroke", "area"):
        trace_mode = "stroke" if mode == "sunk" else "area"
    profile = feature.get("profile", "v" if trace_mode == "stroke" else "bevel")
    bevel_mm = float(feature.get("bevel_mm", max(0.16, min(0.45, depth_mm * 0.65))))
    stroke_width_opt = feature.get("stroke_width_mm")
    min_snr = float(feature.get("min_snr", 2.4))
    min_contrast = float(feature.get("min_contrast", 0.055))
    simplify_mm = float(feature.get("simplify_mm", 0.14))
    min_area_mm2 = float(feature.get("min_area_mm2", 0.24))
    thr_q = feature.get("threshold_quantile")

    # Empirical minimum native motif size for auto-tracing without a caller SVG path:
    # motifs below ~64x48 px cannot be traced cleanly without fragments -> ask for a detail picture!
    min_motif_px = float(feature.get("min_motif_px", 64.0))
    min_motif_short_px = float(feature.get("min_motif_short_px", 48.0))
    min_line_cov = max(0.68, float(feature.get("min_line_coverage", 0.68)))
    max_line_added = min(0.25, float(feature.get("max_line_added", 0.25)))
    min_likeness_f1 = max(0.75, float(feature.get("min_likeness_f1", 0.75)))

    svg_spec = feature.get("svg_paths") if feature.get("svg_paths") is not None else (
        feature.get("svg_path") if feature.get("svg_path") is not None else feature.get("svg_file")
    )
    has_svg = svg_spec is not None
    svg_vb = feature.get("svg_viewbox")
    svg_flip_y = bool(feature.get("svg_flip_y", True))

    u0, u1, v0, v1 = frame.local_bounds()
    span_u, span_v = max(u1 - u0, 1.0), max(v1 - v0, 1.0)
    sign = 1.0 if mode == "raised" else -1.0

    estimated_triangles, retained_bytes = mesh_triangles, 0
    svg_budget = {**feature, "max_tris": int(feature.get("max_tris", mesh_triangles + int(feature.get("max_added_tris", 75_000))))}

    def _build_tile_from_svg(svg_item, w_mm, h_mm, periodic_x=False, copies=1):
        nonlocal estimated_triangles, retained_bytes
        paths_mm = _svg_spec_to_mm(svg_item, w_mm, h_mm, viewbox=svg_vb, flip_y=svg_flip_y, base_dir=base_dir, mirror=mirror)
        sw = None
        if trace_mode == "stroke":
            sw = float(stroke_width_opt) if stroke_width_opt is not None else round(max(0.45, min(w_mm, h_mm) * 0.08), 3)
        paths_mm, resolution, budget = _prepare_svg_tile(paths_mm, w_mm, h_mm, sw, periodic_x,
                                                         svg_budget, estimated_triangles, copies,
                                                         retained_bytes=retained_bytes)
        estimated_triangles = budget["estimated_triangles"]
        if trace_mode == "stroke":
            prof_t, _ = _polylines_to_stroke_profile(
                paths_mm, w_mm, h_mm, sw, profile=profile, bevel_mm=bevel_mm, px_per_mm=resolution, periodic_x=periodic_x,
            )
            info_t = {"source": "svg", "trace_mode": "stroke", "paths": len(paths_mm), "stroke_width_mm": sw, "profile": profile}
        else:
            closed_polys = [p for p, _ in paths_mm if len(p) >= 3]
            sdf_t = _contours_to_sdf_mm(closed_polys, w_mm, h_mm, px_per_mm=resolution)
            prof_t = _edge_profile(sdf_t, bevel_mm, profile=profile)
            info_t = {"source": "svg", "trace_mode": "area", "contours": len(closed_polys), "bevel_mm": bevel_mm, "profile": profile}
        retained_bytes += prof_t.nbytes
        return prof_t, {**info_t, **budget}

    def _trace_tile_from_cell(cell_rgb, cell_clean, w_mm, h_mm, periodic_x=False):
        if trace_mode == "stroke":
            polys, sw_mm, tinfo = _trace_single_motif_strokes(
                cell_rgb, cell_clean, w_mm, h_mm, polarity=polarity, mirror=mirror,
                stroke_width_mm=stroke_width_opt, simplify_mm=simplify_mm,
                max_gap_mm=feature.get("max_gap_mm"), min_stroke_len_mm=feature.get("min_stroke_len_mm"),
            )
            if polys is None:
                return None, tinfo
            prof_t, _ = _polylines_to_stroke_profile(
                polys, w_mm, h_mm, sw_mm, profile=profile, bevel_mm=bevel_mm, px_per_mm=24.0, periodic_x=periodic_x,
            )
            return prof_t, tinfo
        polys_mm, tinfo = _trace_single_motif_vectors(
            cell_rgb, cell_clean, w_mm, h_mm, polarity=polarity, mirror=mirror,
            simplify_mm=simplify_mm, min_area_mm2=min_area_mm2, threshold_quantile=thr_q,
        )
        if polys_mm is None:
            return None, tinfo
        sdf_t = _contours_to_sdf_mm(polys_mm, w_mm, h_mm, px_per_mm=24.0)
        prof_t = _edge_profile(sdf_t, bevel_mm, profile=profile)
        tinfo["trace_mode"] = "area"
        return prof_t, tinfo

    def _check_likeness_gate(view_lik, copy_liks):
        covs = [c["line_coverage"] for c in copy_liks]
        adds = [c["line_added"] for c in copy_liks]
        f1s = [c["f1"] for c in copy_liks]
        med_cov = round(float(np.median(covs)), 3) if covs else 0.0
        med_add = round(float(np.median(adds)), 3) if adds else 1.0
        med_f1 = round(float(np.median(f1s)), 3) if f1s else 0.0
        # Primary likeness score: same-view rendered check when available, backed by per-copy median
        if view_lik is not None and view_lik.get("picture_px", 0) >= 16:
            chk_cov = view_lik["line_coverage"]
            chk_add = view_lik["line_added"]
            chk_f1 = view_lik["f1"]
        else:
            chk_cov, chk_add, chk_f1 = med_cov, med_add, med_f1
        passed = chk_cov >= min_line_cov and chk_add <= max_line_added and chk_f1 >= min_likeness_f1
        summary = {
            "passed": bool(passed),
            "same_view": view_lik,
            "line_coverage": chk_cov,
            "line_added": chk_add,
            "f1": chk_f1,
            "median_copy_coverage": med_cov,
            "median_copy_added": med_add,
            "median_copy_f1": med_f1,
            "thresholds": {"min_line_coverage": min_line_cov, "max_line_added": max_line_added, "min_likeness_f1": min_likeness_f1},
            "per_copy": copy_liks,
        }
        return passed, summary

    # --- CASE 1: RING OF REPEATING / ALTERNATING MOTIFS ---
    if rtype == "ring":
        count = int(repeat.get("count", 12))
        alternating = int(repeat.get("alternating", 1))
        if has_svg and not 1 <= alternating <= count <= 256:
            raise ValueError("SVG ring requires 1 to 256 repeats and at most one motif group per repeat")
        raw_rmid = repeat.get("r_mid", 0.5 * (frame.r_range[0] + frame.r_range[1]))
        if isinstance(raw_rmid, (list, tuple)):
            r_mid_per_g = [float(raw_rmid[g % len(raw_rmid)]) for g in range(alternating)]
        else:
            r_mid_per_g = [float(raw_rmid)] * alternating
        r_mid = float(np.mean(r_mid_per_g))
        m_size = repeat.get("motif_size_mm")
        if m_size is None:
            arc_step = (2.0 * math.pi * r_mid) / max(count, 1)
            rad_span = max(frame.r_range[1] - frame.r_range[0], 4.0)
            w_mm, h_mm = min(arc_step * 0.92, rad_span * 0.85), min(rad_span * 0.85, arc_step * 1.1)
        else:
            w_mm, h_mm = float(m_size[0]), float(m_size[1])

        raw_phase = repeat.get("phase_deg", "auto")
        step_deg = 360.0 / count
        if raw_phase == "auto" or raw_phase is None:
            best_ph, best_sc = 0.0, -1e9
            for ph in np.linspace(0.0, step_deg, 30, endpoint=False):
                tot, used = 0.0, 0
                for k in range(count):
                    g = k % alternating
                    th = math.radians(ph + k * step_deg)
                    cr, cv_m, cg = _extract_ring_copy(rgb_patch, valid_patch, glare, frame, th, r_mid_per_g[g], w_mm, h_mm, 48, 48)
                    if (cv_m & cg).sum() > 0.06 * max(cv_m.sum(), 1) or cv_m.mean() < 0.8:
                        continue
                    sig = _motif_signal(cr, cv_m & (~cg), polarity=polarity)
                    tot += float(sig[10:38, 10:38].mean() - 0.8 * (sig[:, :6].mean() + sig[:, -6:].mean()))
                    used += 1
                if used and tot / used > best_sc:
                    best_sc, best_ph = tot / used, float(ph)
            phase_deg = best_ph
        else:
            phase_deg = float(raw_phase)

        group_profs, group_reports = [], []
        best_native_w_px, best_native_h_px = 0.0, 0.0
        for g in range(alternating):
            r_g = r_mid_per_g[g]
            if has_svg:
                svg_item = svg_spec[g] if (isinstance(svg_spec, (list, tuple)) and len(svg_spec) == alternating and alternating > 1) else svg_spec
                prof_g, tinfo = _build_tile_from_svg(svg_item, w_mm, h_mm, copies=len(range(g, count, alternating)))
                group_profs.append(prof_g)
                group_reports.append({"group": g, "source": "svg", "trace": tinfo})
                best_native_w_px = max(best_native_w_px, w_mm * max(cam_px_per_mm, 1.0))
                best_native_h_px = max(best_native_h_px, h_mm * max(cam_px_per_mm, 1.0))
                continue

            slots = [k for k in range(count) if k % alternating == g]
            best_k, best_info, best_cell, best_scale, best_vname = None, None, None, 0.0, "sheet"
            for k in slots:
                th = math.radians(phase_deg + k * step_deg)
                # Prefer direct full-resolution sampling from loaded views (picks detail pictures at native resolution!)
                direct = None
                if loaded_views and surf_p is not None and surf_n is not None:
                    p3, n3 = _ring_cell_world_grid(frame, surf_p, surf_n, th, r_g, w_mm, h_mm, 192, 192)
                    direct = _sample_cell_from_views(p3, n3, loaded_views)
                if direct is not None:
                    cr, cv_m, cg, sc_mm, vname, _ = direct
                else:
                    cr, cv_m, cg = _extract_ring_copy(rgb_patch, valid_patch, glare, frame, th, r_g, w_mm, h_mm, 128, 128)
                    sc_mm = cam_px_per_mm if cam_px_per_mm > 0 else (min(rgb_patch.shape[:2]) / max(span_u, 1.0))
                    vname = "patch"
                info = _score_copy_clarity(cr, cv_m, cg, polarity=polarity)
                # Rank by resolution * clarity so a crisp detail picture always beats a coarse sheet view
                rank_val = (info["score"] if info["ok"] else 0.0) * max(sc_mm, 0.5)
                prev_rank = (best_info["score"] if best_info is not None else 0.0) * max(best_scale, 0.5)
                if info["ok"] and (best_info is None or rank_val > prev_rank):
                    best_k, best_info, best_cell, best_scale, best_vname = k, info, (cr, cv_m & (~cg)), sc_mm, vname

            nat_w = w_mm * best_scale
            nat_h = h_mm * best_scale
            best_native_w_px = max(best_native_w_px, nat_w)
            best_native_h_px = max(best_native_h_px, nat_h)
            if max(nat_w, nat_h) < min_motif_px or min(nat_w, nat_h) < min_motif_short_px:
                return None, None, {
                    "status": "needs_detail_picture",
                    "needs_detail_picture": True,
                    "reason": (
                        f"needs a detail picture: motif in ring group {g} is only {nat_w:.1f}x{nat_h:.1f} px "
                        f"in {best_vname} (minimum {min_motif_px:.0f}x{min_motif_short_px:.0f} px to trace without fragments); left as colour."
                    ),
                    "native_motif_px": [round(nat_w, 1), round(nat_h, 1)],
                    "min_motif_px": [min_motif_px, min_motif_short_px],
                    "source_view": best_vname,
                }
            if best_info is None or best_info["snr"] < min_snr or best_info["contrast"] < min_contrast:
                return None, None, {
                    "status": "untraceable_kept_as_colour",
                    "reason": f"No glare-free copy in ring group {g} is clear enough to trace (snr={0.0 if best_info is None else best_info['snr']}). Left as colour.",
                    "group": g, "best_info": best_info,
                }
            prof_g, trace_info = _trace_tile_from_cell(best_cell[0], best_cell[1], w_mm, h_mm, periodic_x=False)
            if prof_g is None:
                return None, None, {"status": "untraceable_kept_as_colour", "reason": f"Ring group {g} could not be traced cleanly: {trace_info.get('reason')}. Left as colour.", "trace": trace_info}
            group_profs.append(prof_g)
            group_reports.append({
                "group": g, "source_copy": best_k, "source_view": best_vname,
                "source_angle_deg": round(phase_deg + best_k * step_deg, 1),
                "native_motif_px": [round(nat_w, 1), round(nat_h, 1)],
                "clarity": best_info, "trace": trace_info,
            })

        # Align ring groups gently once, then evaluate per-copy LIKENESS on every visible glare-free copy
        r_mid_adj = list(r_mid_per_g)
        ang_adj_deg = [0.0] * alternating
        if feature.get("align_to_image", True):
            per_g_du, per_g_dv = [[] for _ in range(alternating)], [[] for _ in range(alternating)]
            for k in range(count):
                g = k % alternating
                th = math.radians(phase_deg + k * step_deg)
                cr, cv_m, cg = _extract_ring_copy(rgb_patch, valid_patch, glare, frame, th, r_mid_adj[g], w_mm, h_mm, 96, 96)
                if float((cv_m & cg).sum() / max(int(cv_m.sum()), 1)) > 0.08 or cv_m.mean() < 0.75:
                    continue
                du, dv = _align_template_shift(group_profs[g], cr, cv_m & (~cg), w_mm, h_mm, polarity=polarity)
                per_g_du[g].append(du)
                per_g_dv[g].append(dv)
            for g in range(alternating):
                if per_g_du[g]:
                    ang_adj_deg[g] += math.degrees(float(np.median(per_g_du[g])) / max(r_mid_adj[g], 1.0))
                    r_mid_adj[g] += float(np.median(per_g_dv[g]))

        copy_liks, skipped_glare = [], []
        for k in range(count):
            g = k % alternating
            th = math.radians(phase_deg + k * step_deg + ang_adj_deg[g])
            direct = None
            if loaded_views and surf_p is not None and surf_n is not None:
                p3, n3 = _ring_cell_world_grid(frame, surf_p, surf_n, th, r_mid_adj[g], w_mm, h_mm, 128, 128)
                direct = _sample_cell_from_views(p3, n3, loaded_views)
            if direct is not None:
                cr, cv_m, cg, _, _, g_sh = direct
            else:
                cr, cv_m, cg = _extract_ring_copy(rgb_patch, valid_patch, glare, frame, th, r_mid_adj[g], w_mm, h_mm, 128, 128)
                g_sh = float((cv_m & cg).sum() / max(int(cv_m.sum()), 1))
            if g_sh > 0.08 or cv_m.mean() < 0.75:
                skipped_glare.append(k)
                continue
            pic_l = _extract_picture_lines(cr, cv_m & (~cg), trace_mode=trace_mode, polarity=polarity)
            prof_r = cv2.resize(group_profs[g], (cr.shape[1], cr.shape[0]), interpolation=cv2.INTER_AREA)
            pl_l = _extract_placed_lines(prof_r, trace_mode=trace_mode, thresh=0.22) & cv_m & (~cg)
            tol_c = float(np.clip(cr.shape[1] * 0.045, 2.5, 6.0))
            cmp = _compare_line_maps(pl_l, pic_l, tol_px=tol_c)
            copy_liks.append({"copy": k, "group": g, "angle_deg": round((phase_deg + k * step_deg + ang_adj_deg[g]) % 360.0, 1), **cmp})

        def eval_ring(pts_mm):
            u, v, _ = frame.to_local(pts_mm)
            r = np.hypot(u, v)
            theta = np.arctan2(v, u)
            out = np.zeros(len(pts_mm), np.float64)
            step_r = 2.0 * math.pi / count
            for k in range(count):
                g = k % alternating
                th_k = math.radians(phase_deg + k * step_deg + ang_adj_deg[g])
                dth = (theta - th_k + math.pi) % (2.0 * math.pi) - math.pi
                sel = (np.abs(dth) <= step_r * 0.58) & (np.abs(r - r_mid_adj[g]) <= 0.52 * h_mm)
                if not sel.any():
                    continue
                ct, st = math.cos(th_k), math.sin(th_k)
                su = u[sel] * st - v[sel] * ct
                sv = (u[sel] * ct + v[sel] * st) - r_mid_adj[g]
                prof_g = group_profs[g]
                gh_g, gw_g = prof_g.shape
                fx = (su / w_mm + 0.5) * (gw_g - 1)
                fy = (0.5 - sv / h_mm) * (gh_g - 1)
                in_b = (fx >= 0) & (fx <= gw_g - 1) & (fy >= 0) & (fy <= gh_g - 1)
                if not in_b.any():
                    continue
                idx_sel = np.flatnonzero(sel)[in_b]
                x, y = fx[in_b], fy[in_b]
                x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
                x1, y1 = np.minimum(x0 + 1, gw_g - 1), np.minimum(y0 + 1, gh_g - 1)
                wx, wy = x - x0, y - y0
                val = (
                    prof_g[y0, x0] * (1 - wx) * (1 - wy) + prof_g[y0, x1] * wx * (1 - wy)
                    + prof_g[y1, x0] * (1 - wx) * wy + prof_g[y1, x1] * wx * wy
                )
                out[idx_sel] = np.maximum(out[idx_sel], val)
            return sign * out * depth_mm

        view_lik = _evaluate_view_likeness(
            eval_ring, frame, part_pts_mm, part_tris, part_nrm_mm, loaded_views,
            trace_mode, polarity, depth_mm, max(best_native_w_px, best_native_h_px),
        ) if (loaded_views and part_pts_mm is not None) else None
        passed, lik_summary = _check_likeness_gate(view_lik, copy_liks)
        rep_info = {
            "rule": {"type": "ring", "count": count, "alternating": alternating, "phase_deg": round(phase_deg, 2),
                     "r_mid_mm": [round(x, 2) for x in r_mid_adj], "motif_size_mm": [round(w_mm, 2), round(h_mm, 2)], "mirror": mirror},
            "trace_mode": trace_mode, "profile": profile, "bevel_mm": round(bevel_mm, 3),
            "motifs": group_reports, "copies_compared": len(copy_liks), "copies_skipped_glare": skipped_glare,
            "likeness": lik_summary,
        }
        if not passed:
            rep_info["status"] = "likeness_failed_kept_as_colour"
            rep_info["reason"] = (
                f"Placed motif failed likeness check (line_coverage={lik_summary['line_coverage']}, "
                f"line_added={lik_summary['line_added']}, f1={lik_summary['f1']}); left as colour to avoid fragments."
            )
            return None, None, rep_info
        return eval_ring, group_profs[0], rep_info

    # --- CASE 2: PERIODIC BAND AROUND A CYLINDER ---
    if rtype == "band":
        gw_b, gh_b = rgb_patch.shape[1], rgb_patch.shape[0]
        raw_cnt = repeat.get("count", "auto")
        if raw_cnt == "auto" or raw_cnt is None:
            if "spacing_mm" in repeat:
                count = max(4, int(round(span_u / float(repeat["spacing_mm"]))))
            else:
                count = _auto_detect_band_count(
                    rgb_patch, valid_patch, glare,
                    min_count=int(repeat.get("min_count", 8)),
                    max_count=int(repeat.get("max_count", 36)),
                    polarity=polarity,
                )
        else:
            count = int(raw_cnt)
        if has_svg and not 1 <= count <= 256:
            raise ValueError("SVG band requires 1 to 256 repeats; crop the band or increase spacing_mm")

        w_mm = span_u / count
        h_mm = span_v
        cell_w_px = gw_b / count

        raw_phase = repeat.get("phase_deg", "auto")
        if raw_phase == "auto" or raw_phase is None:
            best_u0, best_sc = 0.0, -1e9
            for u_off in np.linspace(0.0, cell_w_px, 16, endpoint=False):
                tot, used = 0.0, 0
                for k in range(count):
                    uc = (u_off + (k + 0.5) * cell_w_px) % gw_b
                    cr, cv_m, cg = _extract_band_copy(rgb_patch, valid_patch, glare, uc, cell_w_px, 48, 48)
                    if (cv_m & cg).sum() > 0.06 * max(cv_m.sum(), 1) or cv_m.mean() < 0.8:
                        continue
                    sig = _motif_signal(cr, cv_m & (~cg), polarity=polarity)
                    tot += float(sig[:, 10:38].mean() - 0.8 * (sig[:, :5].mean() + sig[:, -5:].mean()))
                    used += 1
                if used and tot / used > best_sc:
                    best_sc, best_u0 = tot / used, float(u_off)
            u0_px = best_u0
        else:
            u0_px = (float(raw_phase) / 360.0) * gw_b

        best_k, best_info, best_cell, best_scale, best_vname = None, None, None, 0.0, "sheet"
        if has_svg:
            prof_tile, trace_info = _build_tile_from_svg(svg_spec, w_mm, h_mm, periodic_x=True, copies=count)
            best_scale = max(cam_px_per_mm, 1.0)
            nat_w, nat_h = w_mm * best_scale, h_mm * best_scale
            best_vname = "svg"
        else:
            # Aspect-preserving cell sampling dimensions
            cw_s = 192 if w_mm >= h_mm else max(96, int(round(192 * w_mm / max(h_mm, 1e-6))))
            ch_s = 192 if h_mm > w_mm else max(96, int(round(192 * h_mm / max(w_mm, 1e-6))))
            for k in range(count):
                uc = (u0_px + (k + 0.5) * cell_w_px) % gw_b
                direct = None
                if loaded_views and surf_p is not None and surf_n is not None:
                    p3, n3 = _band_cell_world_grid(surf_p, surf_n, uc, cell_w_px, cw_s, ch_s)
                    direct = _sample_cell_from_views(p3, n3, loaded_views)
                if direct is not None:
                    cr, cv_m, cg, sc_mm, vname, _ = direct
                else:
                    cr, cv_m, cg = _extract_band_copy(rgb_patch, valid_patch, glare, uc, cell_w_px, cw_s, ch_s)
                    sc_mm = cam_px_per_mm if cam_px_per_mm > 0 else (gw_b / max(span_u, 1.0))
                    vname = "patch"
                info = _score_copy_clarity(cr, cv_m, cg, polarity=polarity)
                rank_val = (info["score"] if info["ok"] else 0.0) * max(sc_mm, 0.5)
                prev_rank = (best_info["score"] if best_info is not None else 0.0) * max(best_scale, 0.5)
                if info["ok"] and (best_info is None or rank_val > prev_rank):
                    best_k, best_info, best_cell, best_scale, best_vname = k, info, (cr, cv_m & (~cg)), sc_mm, vname

            nat_w = w_mm * best_scale
            nat_h = h_mm * best_scale
            if max(nat_w, nat_h) < min_motif_px or min(nat_w, nat_h) < min_motif_short_px:
                return None, None, {
                    "status": "needs_detail_picture",
                    "needs_detail_picture": True,
                    "reason": (
                        f"needs a detail picture: single band motif is only {nat_w:.1f}x{nat_h:.1f} px "
                        f"in {best_vname} (minimum {min_motif_px:.0f}x{min_motif_short_px:.0f} px to trace without fragments); left as colour."
                    ),
                    "native_motif_px": [round(nat_w, 1), round(nat_h, 1)],
                    "min_motif_px": [min_motif_px, min_motif_short_px],
                    "source_view": best_vname,
                    "detected_count": count,
                }
            if best_info is None or best_info["snr"] < min_snr or best_info["contrast"] < min_contrast:
                return None, None, {
                    "status": "untraceable_kept_as_colour",
                    "reason": f"No single band copy is clear enough to trace (snr={0.0 if best_info is None else best_info['snr']}). Left as colour.",
                    "best_info": best_info,
                }
            prof_tile, trace_info = _trace_tile_from_cell(best_cell[0], best_cell[1], w_mm, h_mm, periodic_x=True)
            if prof_tile is None:
                return None, None, {"status": "untraceable_kept_as_colour", "reason": f"Clearest band copy could not be traced cleanly: {trace_info.get('reason')}. Left as colour.", "trace": trace_info}

        # Gentle alignment refinement across visible copies (preferring detail-sampled copies!), then per-copy LIKENESS check
        du_adj_mm, dv_adj_mm = 0.0, 0.0
        if feature.get("align_to_image", True):
            dus, dvs = [], []
            for k in range(count):
                uc = (u0_px + (k + 0.5) * cell_w_px) % gw_b
                direct = None
                if loaded_views and surf_p is not None and surf_n is not None:
                    p3, n3 = _band_cell_world_grid(surf_p, surf_n, uc, cell_w_px, 128, 128)
                    direct = _sample_cell_from_views(p3, n3, loaded_views)
                if direct is not None:
                    cr, cv_m, cg, _, _, g_sh = direct
                else:
                    cr, cv_m, cg = _extract_band_copy(rgb_patch, valid_patch, glare, uc, cell_w_px, 96, 96)
                    g_sh = float((cv_m & cg).sum() / max(int(cv_m.sum()), 1))
                if g_sh > 0.08 or cv_m.mean() < 0.75:
                    continue
                du, dv = _align_template_shift(prof_tile, cr, cv_m & (~cg), w_mm, h_mm, polarity=polarity)
                dus.append(du)
                dvs.append(dv)
            if dus:
                du_adj_mm = float(np.median(dus))
                dv_adj_mm = float(np.median(dvs))

        phase_u_mm = (u0_px / gw_b) * span_u + du_adj_mm
        copy_liks, skipped_glare = [], []
        cw_l = 128 if w_mm >= h_mm else max(64, int(round(128 * w_mm / max(h_mm, 1e-6))))
        ch_l = 128 if h_mm > w_mm else max(64, int(round(128 * h_mm / max(w_mm, 1e-6))))
        for k in range(count):
            uc = (u0_px + (k + 0.5) * cell_w_px + (du_adj_mm / w_mm) * cell_w_px) % gw_b
            direct = None
            if loaded_views and surf_p is not None and surf_n is not None:
                p3, n3 = _band_cell_world_grid(surf_p, surf_n, uc, cell_w_px, cw_l, ch_l)
                direct = _sample_cell_from_views(p3, n3, loaded_views)
            if direct is not None:
                cr, cv_m, cg, _, _, g_sh = direct
            else:
                cr, cv_m, cg = _extract_band_copy(rgb_patch, valid_patch, glare, uc, cell_w_px, cw_l, ch_l)
                g_sh = float((cv_m & cg).sum() / max(int(cv_m.sum()), 1))
            if g_sh > 0.08 or cv_m.mean() < 0.75:
                skipped_glare.append(k)
                continue
            pic_l = _extract_picture_lines(cr, cv_m & (~cg), trace_mode=trace_mode, polarity=polarity)
            prof_r = cv2.resize(prof_tile, (cr.shape[1], cr.shape[0]), interpolation=cv2.INTER_AREA)
            pl_l = _extract_placed_lines(prof_r, trace_mode=trace_mode, thresh=0.22) & cv_m & (~cg)
            tol_c = float(np.clip(max(cr.shape[:2]) * 0.045, 2.5, 6.0))
            cmp = _compare_line_maps(pl_l, pic_l, tol_px=tol_c)
            copy_liks.append({"copy": k, "angle_deg": round(((uc / gw_b) * 360.0 - 180.0) % 360.0, 1), **cmp})

        def eval_band(pts_mm):
            u, v, _ = frame.to_local(pts_mm)
            u_rel = ((u - u0 - phase_u_mm) % w_mm) - 0.5 * w_mm
            v_rel = (v - 0.5 * (v0 + v1)) - dv_adj_mm
            gh_t, gw_t = prof_tile.shape
            fx = (u_rel / w_mm + 0.5) * (gw_t - 1)
            fy = (0.5 - v_rel / h_mm) * (gh_t - 1)
            in_b = (fy >= 0) & (fy <= gh_t - 1)
            out = np.zeros(len(pts_mm), np.float64)
            if not in_b.any():
                return out
            x = np.clip(fx[in_b], 0, gw_t - 1)
            y = fy[in_b]
            x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
            x1, y1 = (x0 + 1) % gw_t, np.minimum(y0 + 1, gh_t - 1)
            wx, wy = x - x0, y - y0
            val = (
                prof_tile[y0, x0] * (1 - wx) * (1 - wy) + prof_tile[y0, x1] * wx * (1 - wy)
                + prof_tile[y1, x0] * (1 - wx) * wy + prof_tile[y1, x1] * wx * wy
            )
            out[in_b] = val
            return sign * out * depth_mm

        view_lik = _evaluate_view_likeness(
            eval_band, frame, part_pts_mm, part_tris, part_nrm_mm, loaded_views,
            trace_mode, polarity, depth_mm, max(nat_w, nat_h),
        ) if (loaded_views and part_pts_mm is not None) else None
        passed, lik_summary = _check_likeness_gate(view_lik, copy_liks)
        rep_info = {
            "rule": {"type": "band", "count": count, "spacing_mm": round(w_mm, 3), "phase_u_mm": round(phase_u_mm, 3), "mirror": mirror},
            "trace_mode": trace_mode, "profile": profile, "bevel_mm": round(bevel_mm, 3),
            "source_copy": best_k, "source_view": best_vname,
            "native_motif_px": [round(nat_w, 1), round(nat_h, 1)],
            "clarity": best_info, "trace": trace_info,
            "copies_compared": len(copy_liks), "copies_skipped_glare": skipped_glare,
            "likeness": lik_summary,
        }
        if not passed:
            rep_info["status"] = "likeness_failed_kept_as_colour"
            rep_info["reason"] = (
                f"Placed band motif failed likeness check (line_coverage={lik_summary['line_coverage']}, "
                f"line_added={lik_summary['line_added']}, f1={lik_summary['f1']}); left as colour to avoid fragments."
            )
            return None, None, rep_info
        return eval_band, prof_tile, rep_info

    # --- CASE 3: SINGLE PLANAR MOTIF ---
    best_scale = cam_px_per_mm if cam_px_per_mm > 0 else (min(rgb_patch.shape[:2]) / max(min(span_u, span_v), 1.0))
    nat_w, nat_h = span_u * best_scale, span_v * best_scale
    info = None
    if has_svg:
        prof, trace_info = _build_tile_from_svg(svg_spec, span_u, span_v, periodic_x=False)
    else:
        if max(nat_w, nat_h) < min_motif_px or min(nat_w, nat_h) < min_motif_short_px:
            return None, None, {
                "status": "needs_detail_picture",
                "needs_detail_picture": True,
                "reason": (
                    f"needs a detail picture: single motif is only {nat_w:.1f}x{nat_h:.1f} px "
                    f"(minimum {min_motif_px:.0f}x{min_motif_short_px:.0f} px to trace without fragments); left as colour."
                ),
                "native_motif_px": [round(nat_w, 1), round(nat_h, 1)],
                "min_motif_px": [min_motif_px, min_motif_short_px],
            }
        info = _score_copy_clarity(rgb_patch, valid_patch, glare, polarity=polarity)
        if not info["ok"] or info["snr"] < min_snr or info["contrast"] < min_contrast:
            return None, None, {"status": "untraceable_kept_as_colour", "reason": f"Single motif not clear enough to trace (snr={info['snr']}, glare={info['glare_share']}). Left as colour.", "clarity": info}
        prof, trace_info = _trace_tile_from_cell(rgb_patch, valid_patch & (~glare), span_u, span_v, periodic_x=False)
        if prof is None:
            return None, None, {"status": "untraceable_kept_as_colour", "reason": f"Single motif could not be traced cleanly: {trace_info.get('reason')}. Left as colour.", "trace": trace_info}

    h_grid = (sign * prof * depth_mm).astype(np.float32)
    eval_single = lambda pts: _eval_grid_height(h_grid, frame, pts, periodic_x=False)
    pic_l = _extract_picture_lines(rgb_patch, valid_patch & (~glare), trace_mode=trace_mode, polarity=polarity)
    prof_r = cv2.resize(prof, (rgb_patch.shape[1], rgb_patch.shape[0]), interpolation=cv2.INTER_AREA)
    pl_l = _extract_placed_lines(prof_r, trace_mode=trace_mode, thresh=0.22) & valid_patch & (~glare)
    tol_s = float(np.clip(max(rgb_patch.shape[:2]) * 0.045, 2.5, 6.0))
    cmp_s = _compare_line_maps(pl_l, pic_l, tol_px=tol_s)
    view_lik = _evaluate_view_likeness(
        eval_single, frame, part_pts_mm, part_tris, part_nrm_mm, loaded_views,
        trace_mode, polarity, depth_mm, max(nat_w, nat_h),
    ) if (loaded_views and part_pts_mm is not None) else None
    passed, lik_summary = _check_likeness_gate(view_lik, [{"copy": 0, **cmp_s}])
    rep_info = {
        "rule": {"type": "single", "mirror": mirror}, "trace_mode": trace_mode,
        "profile": profile, "bevel_mm": round(bevel_mm, 3),
        "native_motif_px": [round(nat_w, 1), round(nat_h, 1)],
        "clarity": info, "trace": trace_info,
        "copies_compared": 1, "copies_skipped_glare": [],
        "likeness": lik_summary,
    }
    if not passed:
        rep_info["status"] = "likeness_failed_kept_as_colour"
        rep_info["reason"] = (
            f"Placed single motif failed likeness check (line_coverage={lik_summary['line_coverage']}, "
            f"line_added={lik_summary['line_added']}, f1={lik_summary['f1']}); left as colour."
        )
        return None, None, rep_info
    return eval_single, prof, rep_info


def _eval_grid_height(grid_mm, frame, pts_mm, periodic_x=False):
    gh, gw = grid_mm.shape
    u0, u1, v0, v1 = frame.local_bounds()
    u, v, _ = frame.to_local(pts_mm)
    if periodic_x:
        span_u = u1 - u0
        u = ((u - u0) % span_u) + u0
    fx = (u - u0) / max(u1 - u0, 1e-9) * (gw - 1)
    fy = (v1 - v) / max(v1 - v0, 1e-9) * (gh - 1)
    in_bounds = (fx >= 0) & (fx <= gw - 1) & (fy >= 0) & (fy <= gh - 1)
    out = np.zeros(len(pts_mm), np.float64)
    if not in_bounds.any():
        return out
    x, y = fx[in_bounds], fy[in_bounds]
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    x1 = (x0 + 1) % gw if periodic_x else np.minimum(x0 + 1, gw - 1)
    y1 = np.minimum(y0 + 1, gh - 1)
    wx, wy = x - x0, y - y0
    out[in_bounds] = (
        grid_mm[y0, x0] * (1 - wx) * (1 - wy) + grid_mm[y0, x1] * wx * (1 - wy)
        + grid_mm[y1, x0] * (1 - wx) * wy + grid_mm[y1, x1] * wx * wy
    )
    return out


def _thread_geometry(frame, pitch_mm, angle_deg, starts, handedness):
    if frame.kind != "cylindrical" or not np.isfinite(frame.radius_ref) or frame.radius_ref <= 0:
        raise ValueError("thread needs a cylindrical area with a positive reference radius")
    if not np.isfinite(pitch_mm) or pitch_mm <= 0 or handedness not in (-1, 1):
        raise ValueError("thread needs a positive pitch_mm and handedness of 1 or -1")
    if isinstance(starts, bool):
        raise ValueError("thread starts must be a number; try starts=1 or starts=2")
    circumference = 2 * math.pi * frame.radius_ref
    count = 1. if starts is None else float(starts)
    angle_count = None
    if angle_deg is not None:
        if not np.isfinite(angle_deg) or abs(angle_deg) >= 90:
            raise ValueError("thread angle_deg must be finite and below 90° in magnitude; try starts=1 or starts=2")
        angle_count = circumference * math.tan(math.radians(abs(angle_deg))) / pitch_mm
        if starts is None:
            count = angle_count
    requested = [] if starts is None else [(count, 0.)]
    if angle_count is not None:
        requested.append((angle_count, 1e-7))
    for value, tolerance in requested:
        if not math.isfinite(value):
            raise ValueError("thread starts must be finite; try starts=1 or starts=2")
        if value < 1 - tolerance or abs(value - round(value)) > tolerance:
            lower = max(1, math.floor(value))
            options = ", ".join(f"starts={n} (angle magnitude {math.degrees(math.atan2(n * pitch_mm, circumference)):.12g}°)"
                                for n in (lower, lower + 1))
            raise ValueError(f"thread must close with a positive whole number of starts; nearest options are {options}")
    count = round(count)
    if angle_count is not None and count != round(angle_count):
        raise ValueError(f"thread starts and angle_deg disagree; use starts={count} or starts={round(angle_count)} alone")
    return count, math.degrees(math.atan2(count * pitch_mm, circumference)), -handedness if angle_deg is not None and angle_deg < 0 else handedness


def _eval_thread_height(frame, pts_mm, *, pitch_mm, angle_deg=None, starts=None, depth_mm, mode="both",
                        handedness=1.0, crest_ratio=0.22, phase_offset=0.0):
    count, _, handedness = _thread_geometry(frame, pitch_mm, angle_deg, starts, handedness)
    d = pts_mm - frame.center[None, :]
    s = d @ frame.axis
    rx, ry = d @ frame.rad_u, d @ frame.rad_v
    theta = np.arctan2(ry, rx)
    phase = (s / pitch_mm + handedness * count * (theta / (2.0 * math.pi)) + phase_offset) % 1.0
    tri = 1.0 - np.abs(2.0 * phase - 1.0)
    c = np.clip(crest_ratio, 0.02, 0.42)
    prof = np.clip((tri - c) / max(1.0 - 2.0 * c, 1e-4), 0.0, 1.0)
    prof = 0.85 * prof + 0.15 * (prof * prof * (3.0 - 2.0 * prof))
    if mode == "raised":
        return prof * depth_mm
    if mode == "sunk":
        return -(1.0 - prof) * depth_mm
    return (prof - 0.5) * depth_mm


def _eval_knurling_height(frame, pts_mm, *, pitch_mm, angle_deg, depth_mm, mode="both"):
    d = pts_mm - frame.center[None, :]
    s = d @ frame.axis
    rx, ry = d @ frame.rad_u, d @ frame.rad_v
    arc = np.arctan2(ry, rx) * frame.radius_ref
    circ = 2.0 * math.pi * frame.radius_ref
    n_teeth = max(6, int(round(circ / max(pitch_mm, 1e-4))))
    eff_pitch = circ / n_teeth
    ang = math.radians(abs(float(angle_deg)))
    if ang < 1e-3:
        prof = 1.0 - np.abs(2.0 * ((arc / eff_pitch) % 1.0) - 1.0)
    else:
        t = math.tan(ang)
        w1 = 1.0 - np.abs(2.0 * (((arc + s * t) / eff_pitch) % 1.0) - 1.0)
        w2 = 1.0 - np.abs(2.0 * (((arc - s * t) / eff_pitch) % 1.0) - 1.0)
        prof = np.minimum(w1, w2)
    if mode == "raised":
        return prof * depth_mm
    if mode == "sunk":
        return -(1.0 - prof) * depth_mm
    return (prof - 0.5) * depth_mm


# ---------------------------------------------------------------------------
# 5. Feature-Adaptive Closed Subdivision & Crease-Aware Normals (Zero Square Shading Patches!)
# ---------------------------------------------------------------------------

def _weld_spatial(pos_mm, tris, uv):
    scale = max(float(np.ptp(pos_mm, axis=0).max()), 1e-9)
    keys = np.round(pos_mm / scale * 1e6).astype(np.int64)
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    return pos_mm[first].astype(np.float64), inv[tris].astype(np.int64), (uv[tris].astype(np.float64) if uv is not None else None)


def _welded_normals(P, F):
    tp = P[F]
    cross = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
    out = np.zeros_like(P)
    for k in range(3):
        np.add.at(out, F[:, k], cross)
    return _unit(out)


def _crease_corner_normals(P, F, crease_deg=35.0):
    """Per-triangle-corner area-weighted normals that NEVER average across sharp edges (> crease_deg).

    Eliminates shading seams where a finely subdivided flat patch meets coarse triangles touching a bevel/chamfer!
    """
    n_tri = len(F)
    tp = P[F]
    cross = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
    fn = _unit(cross)
    cos_thr = math.cos(math.radians(crease_deg))

    # Build dual adjacency between triangles sharing an edge ONLY when dihedral angle <= crease_deg
    e0 = np.sort(F[:, [0, 1]], axis=1)
    e1 = np.sort(F[:, [1, 2]], axis=1)
    e2 = np.sort(F[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    tri_ids = np.tile(np.arange(n_tri, dtype=np.int64), 3)
    stride = np.int64(len(P) + 1)
    keys = edges[:, 0].astype(np.int64) * stride + edges[:, 1].astype(np.int64)
    order = np.argsort(keys)
    sk = keys[order]
    st = tri_ids[order]
    same = sk[:-1] == sk[1:]
    t_a, t_b = st[:-1][same], st[1:][same]
    smooth = (fn[t_a] * fn[t_b]).sum(1) >= cos_thr
    t_a, t_b = t_a[smooth], t_b[smooth]

    # Connected smooth face patches (each flat face / smooth cylinder shell gets its own smooth patch ID!)
    if len(t_a):
        rows = np.concatenate([t_a, t_b])
        cols = np.concatenate([t_b, t_a])
        _, patch_id = connected_components(coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n_tri, n_tri)), directed=False)
    else:
        patch_id = np.arange(n_tri, dtype=np.int32)

    # Average area-weighted face normals per (spatial_vertex, smooth_patch_id)
    v_flat = F.reshape(-1).astype(np.int64)
    p_flat = np.repeat(patch_id.astype(np.int64), 3)
    c_flat = np.repeat(cross, 3, axis=0)
    vp_keys = v_flat * np.int64(patch_id.max() + 2) + p_flat
    _, inv = np.unique(vp_keys, return_inverse=True)
    acc = np.zeros((int(inv.max()) + 1, 3), np.float64)
    np.add.at(acc, inv, c_flat)
    n_corner = _unit(acc)[inv].reshape(n_tri, 3, 3)
    return n_corner.astype(np.float32)


def _count_open_edges(F):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.sort(e, axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum())


def _relief_split_fractions(a, b, height_fn, window_fn, tolerance, coarse_step):
    """Choose a shared split that best follows the sampled groove across an edge."""
    fraction = np.full(len(a), 0.5)
    near = np.linalg.norm(b - a, axis=1) <= coarse_step
    samples = np.linspace(0, 1, 9)
    p = a[near][:, None, :] + samples[None, :, None] * (b[near] - a[near])[:, None, :]
    h = height_fn(p.reshape(-1, 3)).reshape(len(p), len(samples))
    if window_fn is not None:
        h *= window_fn(p.reshape(-1, 3)).reshape(h.shape)
    lo, hi = h[:, :1], h[:, -1:]
    error = np.max(abs(h - (lo + samples * (hi - lo))), axis=1)
    # Test the midpoint first to break ties. Limit the split to the middle
    # half of the edge so a bend near one endpoint cannot create tiny faces.
    candidates = np.array([4, 3, 5, 2, 6])
    errors = []
    for j in candidates:
        before = lo + (h[:, j:j + 1] - lo) * (samples[:j] / samples[j])
        after = hi + (h[:, j:j + 1] - hi) * ((1 - samples[j + 1:]) / (1 - samples[j]))
        errors.append(np.sum((h[:, :j] - before)**2, axis=1) + np.sum((h[:, j + 1:] - after)**2, axis=1))
    best = samples[candidates[np.argmin(errors, axis=0)]]
    fraction[near] = np.where(error > tolerance, best, 0.5)
    return fraction


def _subdivide_conforming(P, F, UV_tri, active_bbox_min, active_bbox_max, step_mm, *,
                          max_iters=14, max_tris=220_000,
                          normal_hint=None, normal_min_dot=0.25,
                          height_fn=None, window_fn=None, depth_mm=1.0,
                          height_error_mm=None):
    """Feature-adaptive conforming refinement: coarse on plain areas, fine ONLY near active relief features, 0 open edges."""
    P = P.copy()
    F = F.copy()
    UV_tri = None if UV_tri is None else UV_tri.copy()
    bmin = np.asarray(active_bbox_min, np.float64)
    bmax = np.asarray(active_bbox_max, np.float64)
    # Coarse grid ensures every letter/motif is detected; finer splits run ONLY where height != 0 or varies!
    coarse_step = max(step_mm * 3.5, 1.8) if height_fn is not None else step_mm
    h_eps = max(depth_mm * 0.015, 1e-4)

    for _ in range(max_iters):
        if len(F) + 2 > max_tris:
            break
        tp = P[F]
        active = (
            (tp[..., 0].max(1) >= bmin[0]) & (tp[..., 0].min(1) <= bmax[0])
            & (tp[..., 1].max(1) >= bmin[1]) & (tp[..., 1].min(1) <= bmax[1])
            & (tp[..., 2].max(1) >= bmin[2]) & (tp[..., 2].min(1) <= bmax[2])
        )
        if normal_hint is not None and active.any():
            fn = _unit(np.cross(tp[active, 1] - tp[active, 0], tp[active, 2] - tp[active, 0]))
            act_idx = np.flatnonzero(active)
            active[act_idx] = (fn @ normal_hint) > max(normal_min_dot - 0.25, 0.05)
        if not active.any():
            break

        act_idx = np.flatnonzero(active)
        act_f = F[act_idx]
        act_tp = tp[act_idx]
        # Compute longest edge per active triangle
        l01 = np.linalg.norm(act_tp[:, 1] - act_tp[:, 0], axis=1)
        l12 = np.linalg.norm(act_tp[:, 2] - act_tp[:, 1], axis=1)
        l20 = np.linalg.norm(act_tp[:, 0] - act_tp[:, 2], axis=1)
        max_l = np.maximum(np.maximum(l01, l12), l20)

        need_coarse = max_l > coarse_step
        local_step = np.full(len(act_f), step_mm)
        edge_error = np.zeros((3, len(act_f))) if height_error_mm is not None else None
        interior_error = np.zeros(len(act_f)) if height_error_mm is not None else None
        min_step = step_mm * 0.35 if height_error_mm is not None else step_mm
        need_fine = (max_l > min_step) & (~need_coarse)
        if height_fn is not None and need_fine.any():
            # Sample height at 7 points per candidate triangle (3 corners, 3 edge midpoints, centroid)
            fi = np.flatnonzero(need_fine)
            ft = act_tp[fi]
            pts7 = np.concatenate([
                ft[:, 0], ft[:, 1], ft[:, 2],
                0.5 * (ft[:, 0] + ft[:, 1]),
                0.5 * (ft[:, 1] + ft[:, 2]),
                0.5 * (ft[:, 2] + ft[:, 0]),
                (ft[:, 0] + ft[:, 1] + ft[:, 2]) / 3.0,
            ], axis=0)
            h7 = height_fn(pts7)
            if window_fn is not None:
                h7 = h7 * window_fn(pts7)
            h7 = h7.reshape(7, len(fi))
            # Refine ONLY near actual relief (height non-zero or varying across the triangle; keep plain surface coarse!)
            has_feature = (np.abs(h7).max(axis=0) > h_eps) | (np.ptp(h7, axis=0) > h_eps)
            if height_error_mm is not None:
                a, b, c = h7[:3]
                linear = np.stack(((a + b) / 2, (b + c) / 2, (c + a) / 2, (a + b + c) / 3))
                sample_error = np.abs(h7[3:] - linear)
                edge_error[:, fi], interior_error[fi] = sample_error[:3], sample_error[3]
                nonlinear = np.max(sample_error, axis=0) > height_error_mm
                local_step[fi] = np.where(nonlinear, min_step, step_mm * 2)
            need_fine[fi] = has_feature & (max_l[fi] > local_step[fi])

        split_tri_mask = need_coarse | need_fine
        if not split_tri_mask.any():
            break

        sel_f = act_f[split_tri_mask]
        sel_thr = np.where(need_coarse[split_tri_mask], coarse_step, local_step[split_tri_mask])
        e_list, priorities = [], []
        for i, ((c_a, c_b), lengths) in enumerate(zip(((0, 1), (1, 2), (2, 0)), (l01, l12, l20))):
            ee = np.sort(sel_f[:, [c_a, c_b]], axis=1)
            el = lengths[split_tri_mask]
            split_edge = el > sel_thr
            if edge_error is not None:
                side = edge_error[i, split_tri_mask]
                middle = interior_error[split_tri_mask]
                longest = el >= max_l[split_tri_mask] * (1 - 1e-12)
                coarse = need_coarse[split_tri_mask]
                # Refine across the stroke where the edge bends. A triangle with
                # a curved interior still needs a split if its edges look straight.
                split_edge &= coarse | (el > step_mm * 2) | (side > height_error_mm) | (
                    longest & (middle > height_error_mm)
                )
                priorities.append(np.where(coarse, max(depth_mm, 1), np.maximum(side, middle * longest))[split_edge])
            e_list.append(ee[split_edge])
        long_e = np.vstack(e_list)
        if not len(long_e):
            break
        uniq_e, inverse = np.unique(long_e, axis=0, return_inverse=True)
        if len(F) + len(uniq_e) * 2 > max_tris:
            el_u = np.linalg.norm(P[uniq_e[:, 1]] - P[uniq_e[:, 0]], axis=1)
            budget = (max_tris - len(F)) // 2
            if edge_error is None:
                keep = np.argpartition(el_u, -budget)[-budget:]
            else:
                edge_priority = np.zeros(len(uniq_e))
                np.maximum.at(edge_priority, inverse.reshape(-1), np.concatenate(priorities))
                keep = np.lexsort((el_u, edge_priority))[-budget:]
            uniq_e = uniq_e[keep]

        a_idx, b_idx = uniq_e[:, 0], uniq_e[:, 1]
        fraction = np.full(len(uniq_e), 0.5)
        if height_error_mm is not None:
            fraction = _relief_split_fractions(
                P[a_idx], P[b_idx], height_fn, window_fn, height_error_mm, coarse_step
            )
        mids = P[a_idx] + fraction[:, None] * (P[b_idx] - P[a_idx])
        base_v = len(P)
        P = np.vstack([P, mids])

        stride = np.int64(base_v + len(mids) + 1)
        edge_keys = a_idx.astype(np.int64) * stride + b_idx.astype(np.int64)
        order = np.argsort(edge_keys)
        sorted_keys = edge_keys[order]
        sorted_mids = (base_v + order).astype(np.int64)

        def lookup(va, vb):
            lo, hi = np.minimum(va, vb).astype(np.int64), np.maximum(va, vb).astype(np.int64)
            k = lo * stride + hi
            pos = np.searchsorted(sorted_keys, k)
            ok = (pos < len(sorted_keys)) & (sorted_keys[np.minimum(pos, len(sorted_keys) - 1)] == k)
            return np.where(ok, sorted_mids[np.minimum(pos, len(sorted_keys) - 1)], -1)

        m01, m12, m20 = lookup(F[:, 0], F[:, 1]), lookup(F[:, 1], F[:, 2]), lookup(F[:, 2], F[:, 0])
        s01, s12, s20 = m01 >= 0, m12 >= 0, m20 >= 0
        cnt = s01.astype(np.int8) + s12.astype(np.int8) + s20.astype(np.int8)

        uv_mids = []
        if UV_tri is not None:
            for ca, cb, mid in ((0, 1, m01), (1, 2, m12), (2, 0, m20)):
                t = fraction[np.maximum(mid - base_v, 0)]
                t = np.where(F[:, ca] < F[:, cb], t, 1 - t)
                uv_mids.append(UV_tri[:, ca] + t[:, None] * (UV_tri[:, cb] - UV_tri[:, ca]))

        new_f, new_uv = [], ([] if UV_tri is not None else None)
        c0 = cnt == 0
        if c0.any():
            new_f.append(F[c0])
            if UV_tri is not None:
                new_uv.append(UV_tri[c0])

        c3 = cnt == 3
        if c3.any():
            f3 = F[c3]
            a, b, c = f3[:, 0], f3[:, 1], f3[:, 2]
            ab, bc, ca = m01[c3], m12[c3], m20[c3]
            new_f.extend([np.column_stack([a, ab, ca]), np.column_stack([ab, b, bc]),
                          np.column_stack([ca, bc, c]), np.column_stack([ab, bc, ca])])
            if UV_tri is not None:
                u3 = UV_tri[c3]
                ua, ub, uc = u3[:, 0], u3[:, 1], u3[:, 2]
                uab, ubc, uca = (v[c3] for v in uv_mids)
                new_uv.extend([np.stack([ua, uab, uca], 1), np.stack([uab, ub, ubc], 1),
                               np.stack([uca, ubc, uc], 1), np.stack([uab, ubc, uca], 1)])

        for mask, rot in (((cnt == 1) & s01, (0, 1, 2)), ((cnt == 1) & s12, (1, 2, 0)), ((cnt == 1) & s20, (2, 0, 1))):
            if not mask.any():
                continue
            r0, r1, r2 = rot
            a, b, c = F[mask, r0], F[mask, r1], F[mask, r2]
            m = (m01 if r0 == 0 else (m12 if r0 == 1 else m20))[mask]
            new_f.extend([np.column_stack([a, m, c]), np.column_stack([m, b, c])])
            if UV_tri is not None:
                ua, ub, uc = UV_tri[mask, r0], UV_tri[mask, r1], UV_tri[mask, r2]
                um = uv_mids[r0][mask]
                new_uv.extend([np.stack([ua, um, uc], 1), np.stack([um, ub, uc], 1)])

        for mask, rot in (((cnt == 2) & s01 & s12, (0, 1, 2)), ((cnt == 2) & s12 & s20, (1, 2, 0)), ((cnt == 2) & s20 & s01, (2, 0, 1))):
            if not mask.any():
                continue
            r0, r1, r2 = rot
            a, b, c = F[mask, r0], F[mask, r1], F[mask, r2]
            mab = (m01 if r0 == 0 else (m12 if r0 == 1 else m20))[mask]
            mbc = (m12 if r0 == 0 else (m20 if r0 == 1 else m01))[mask]
            use_a = np.linalg.norm(P[a] - P[mbc], axis=1) <= np.linalg.norm(P[c] - P[mab], axis=1)
            new_f.append(np.column_stack([mab, b, mbc]))
            if use_a.any():
                new_f.extend([np.column_stack([a[use_a], mab[use_a], mbc[use_a]]), np.column_stack([a[use_a], mbc[use_a], c[use_a]])])
            if (~use_a).any():
                na = ~use_a
                new_f.extend([np.column_stack([a[na], mab[na], c[na]]), np.column_stack([mab[na], mbc[na], c[na]])])
            if UV_tri is not None:
                ua, ub, uc = UV_tri[mask, r0], UV_tri[mask, r1], UV_tri[mask, r2]
                uab, ubc = uv_mids[r0][mask], uv_mids[r1][mask]
                new_uv.append(np.stack([uab, ub, ubc], 1))
                if use_a.any():
                    new_uv.extend([np.stack([ua[use_a], uab[use_a], ubc[use_a]], 1), np.stack([ua[use_a], ubc[use_a], uc[use_a]], 1)])
                if (~use_a).any():
                    na = ~use_a
                    new_uv.extend([np.stack([ua[na], uab[na], uc[na]], 1), np.stack([uab[na], ubc[na], uc[na]], 1)])

        F = np.vstack(new_f)
        if UV_tri is not None:
            UV_tri = np.vstack(new_uv)

    return P, F, UV_tri


def _unweld_for_gltf(P, F, UV_tri, crease_deg=35.0):
    """Expand welded (P, F, UV_tri) into indexed glTF vertices split along UV seams AND sharp creases."""
    N_corner = _crease_corner_normals(P, F, crease_deg=crease_deg)  # (T, 3, 3)
    p_flat = F.reshape(-1)
    n_flat = N_corner.reshape(-1, 3)
    if UV_tri is None:
        keys = np.column_stack([p_flat.astype(np.int64), np.round(n_flat * 1e3).astype(np.int64)])
        _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        return P[p_flat[first]], n_flat[first].astype(np.float32), inv.reshape(-1, 3).astype(np.int64), None
    uv_flat = UV_tri.reshape(-1, 2)
    keys = np.column_stack([
        p_flat.astype(np.int64),
        np.round(uv_flat[:, 0] * 1e5).astype(np.int64),
        np.round(uv_flat[:, 1] * 1e5).astype(np.int64),
        np.round(n_flat * 1e3).astype(np.int64),
    ])
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    return P[p_flat[first]], n_flat[first].astype(np.float32), inv.reshape(-1, 3).astype(np.int64), uv_flat[first]


# ---------------------------------------------------------------------------
# 6. Normal Map Baked ONLY from master.glb's Shape onto light.glb + Colour De-shading
# ---------------------------------------------------------------------------

def _blend_rnm(base_n, detail_n):
    """Exact Reoriented Normal Mapping blend of two unit tangent-space normals (z > 0).

    Note: RNM((0,0,1), (0,0,1)) = (0,0,1) identically!
    """
    t = base_n.copy()
    t[..., 2] += 1.0
    u = detail_n.copy()
    u[..., 0] = -u[..., 0]
    u[..., 1] = -u[..., 1]
    dot = (t * u).sum(-1, keepdims=True)
    r = t * dot - u * t[..., 2:3]
    return _unit(r)


def _triangle_tangents(pos_mm, uv, tris):
    p0, p1, p2 = pos_mm[tris[:, 0]], pos_mm[tris[:, 1]], pos_mm[tris[:, 2]]
    uv0, uv1, uv2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    dp1, dp2 = p1 - p0, p2 - p0
    du1, dv1 = uv1[:, 0] - uv0[:, 0], uv1[:, 1] - uv0[:, 1]
    du2, dv2 = uv2[:, 0] - uv0[:, 0], uv2[:, 1] - uv0[:, 1]
    det = du1 * dv2 - du2 * dv1
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    T = (dv2[:, None] * dp1 - dv1[:, None] * dp2) * inv[:, None]
    B_gl = -((-du2[:, None] * dp1 + du1[:, None] * dp2) * inv[:, None])
    return T, B_gl, ok


def _bake_normal_from_master_and_deshade(
    light_pos_mm, light_nrm_mm, light_tris, light_uv,
    master_P, master_F, master_UV_tri, master_h_v,
    base_color_img, base_normal_img, depth_mm, *,
    deshade=True, replace_base_normal=False, clear_frame=None, observed=None,
):
    """Bake tangent-space normal map ONLY from master.glb's displaced 3D shape onto light.glb.

    Zero picture brightness or grain is ever written into the normal map.
    Zero pixels outside the displaced relief triangles are modified.
    """
    cw, ch = base_color_img.size
    col_rgba = np.asarray(base_color_img.convert("RGBA"), np.uint8)
    col_lin = retex_mesh.to_linear(col_rgba[..., :3].astype(np.float32) / 255.0)
    if base_normal_img is not None:
        nrm_in_u8 = np.asarray(base_normal_img.convert("RGB").resize((cw, ch), Image.BILINEAR), np.uint8)
        base_n_ts = _unit((nrm_in_u8.astype(np.float64) / 255.0) * 2.0 - 1.0)
    else:
        nrm_in_u8 = np.full((ch, cw, 3), (128, 128, 255), np.uint8)
        base_n_ts = np.zeros((ch, cw, 3), np.float64)
        base_n_ts[..., 2] = 1.0

    # Select ONLY master triangles that actually carry non-zero relief displacement!
    tri_h = master_h_v[master_F]  # (Tm, 3)
    disp_tri = np.abs(tri_h).max(axis=1) > 1e-4
    if not disp_tri.any() or master_UV_tri is None:
        return base_color_img.copy(), Image.fromarray(nrm_in_u8, "RGB"), Image.new("L", (cw, ch), 128), {"deshaded_texels": 0, "baked_texels": 0}

    # Compute clean crease-aware corner normals on the displaced master mesh AND on the undisplaced master base mesh!
    N_master_corner = _crease_corner_normals(master_P, master_F, crease_deg=35.0)
    # Build tangent frame from the original light mesh (exact same frame light.glb renders with!)
    T_light_tri, B_light_tri, ok_light_tri = _triangle_tangents(light_pos_mm, light_uv, light_tris)
    vT_l = np.zeros_like(light_pos_mm)
    vB_l = np.zeros_like(light_pos_mm)
    for k in range(3):
        np.add.at(vT_l, light_tris[ok_light_tri, k], T_light_tri[ok_light_tri])
        np.add.at(vB_l, light_tris[ok_light_tri, k], B_light_tri[ok_light_tri])

    # Step 1: Rasterize ONLY displaced master triangles into UV space (cw, ch) -> exact N_master & height h
    m_uv_px = np.stack([master_UV_tri[disp_tri, :, 0] * cw, master_UV_tri[disp_tri, :, 1] * ch], axis=-1)
    m_fid, m_bary, _, _ = raster.fill(m_uv_px, (cw, ch), np.zeros((int(disp_tri.sum()), 3), np.float64))
    m_hit = m_fid >= 0
    if not m_hit.any():
        return base_color_img.copy(), Image.fromarray(nrm_in_u8, "RGB"), Image.new("L", (cw, ch), 128), {"deshaded_texels": 0, "baked_texels": 0}

    ys, xs = np.nonzero(m_hit)
    x0, x1 = max(0, int(xs.min()) - 4), min(cw, int(xs.max()) + 5)
    y0, y1 = max(0, int(ys.min()) - 4), min(ch, int(ys.max()) + 5)

    disp_N = N_master_corner[disp_tri]  # (Td, 3, 3)
    disp_h = tri_h[disp_tri]            # (Td, 3)
    f_loc = m_fid[ys, xs]
    b = m_bary[ys, xs]
    N_master_px = _unit((disp_N[f_loc] * b[..., None]).sum(1))
    h_px = (disp_h[f_loc] * b).sum(1)

    # Step 2: Rasterize the light mesh into the exact crop [y0:y1, x0:x1] to get light.glb's exact (T, B, N) at every texel!
    l_uv_crop = np.stack([light_uv[:, 0] * cw - x0, light_uv[:, 1] * ch - y0], axis=-1)[light_tris]
    crop_w, crop_h = x1 - x0, y1 - y0
    in_uv = (
        (l_uv_crop[..., 0].max(1) >= 0) & (l_uv_crop[..., 0].min(1) <= crop_w)
        & (l_uv_crop[..., 1].max(1) >= 0) & (l_uv_crop[..., 1].min(1) <= crop_h)
    )
    l_act = np.flatnonzero(in_uv)
    if not len(l_act):
        return base_color_img.copy(), Image.fromarray(nrm_in_u8, "RGB"), Image.new("L", (cw, ch), 128), {"deshaded_texels": 0, "baked_texels": 0}
    l_fid, l_bary, _, _ = raster.fill(l_uv_crop[l_act], (crop_w, crop_h), np.zeros((len(l_act), 3), np.float64))

    # Match light texels at (ys - y0, xs - x0)
    ly, lx = ys - y0, xs - x0
    lf = l_fid[ly, lx]
    ok_both = lf >= 0
    if not ok_both.any():
        return base_color_img.copy(), Image.fromarray(nrm_in_u8, "RGB"), Image.new("L", (cw, ch), 128), {"deshaded_texels": 0, "baked_texels": 0}

    ys, xs = ys[ok_both], xs[ok_both]
    N_master_px = N_master_px[ok_both]
    h_px = h_px[ok_both]
    lb = l_bary[ly[ok_both], lx[ok_both]][..., None]
    l_tri_verts = light_tris[l_act[lf[ok_both]]]

    # Use crease-aware light base normal so tangent basis matches light.glb cleanly!
    N_light_px = _unit((light_nrm_mm[l_tri_verts] * lb).sum(1))
    T_px = (vT_l[l_tri_verts] * lb).sum(1)
    B_px = (vB_l[l_tri_verts] * lb).sum(1)
    T_px = T_px - ((T_px * N_light_px).sum(1, keepdims=True)) * N_light_px
    t_bad = np.linalg.norm(T_px, axis=1) < 1e-9
    if t_bad.any():
        ref = np.where(np.abs(N_light_px[t_bad, 0:1]) < 0.8, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
        T_px[t_bad] = _unit(np.cross(ref, N_light_px[t_bad]))
    T_px = _unit(T_px)
    B_o = _unit(np.cross(N_light_px, T_px))
    B_px = B_o * np.where((B_o * B_px).sum(1, keepdims=True) >= 0.0, 1.0, -1.0)

    # Project master.glb's true world normal into light.glb's exact tangent frame!
    nx = (N_master_px * T_px).sum(1)
    ny = (N_master_px * B_px).sum(1)
    nz = np.maximum((N_master_px * N_light_px).sum(1), 0.05)
    relief_n_ts = _unit(np.column_stack([nx, ny, nz]))

    # Modify ONLY texels where master actually displaced or tilted normal (nothing outside relief changes!)
    # If replace_base_normal=True and clear_frame is given, clear stale pre-baked normals inside the marked frame first.
    tilted = (np.abs(h_px) > 1e-4) | (nz < 0.9995)
    if observed is not None:
        covered = observed((light_pos_mm[l_tri_verts] * lb).sum(1))
        tilted &= covered
        h_px[~covered] = 0
    out_n_u8 = nrm_in_u8.copy()
    if replace_base_normal and clear_frame is not None:
        # Rasterize light triangles inside clear_frame to neutralize any stale pre-baked normal of the same feature
        l_pts_t = light_pos_mm[light_tris]
        bmin_c, bmax_c = clear_frame.bbox_min - 2.0, clear_frame.bbox_max + 2.0
        in_c = (
            (l_pts_t[..., 0].max(1) >= bmin_c[0]) & (l_pts_t[..., 0].min(1) <= bmax_c[0])
            & (l_pts_t[..., 1].max(1) >= bmin_c[1]) & (l_pts_t[..., 1].min(1) <= bmax_c[1])
            & (l_pts_t[..., 2].max(1) >= bmin_c[2]) & (l_pts_t[..., 2].min(1) <= bmax_c[2])
        )
        if in_c.any():
            ci = np.flatnonzero(in_c)
            c_uv = np.stack([light_uv[:, 0] * cw, light_uv[:, 1] * ch], axis=-1)[light_tris[ci]]
            cfid, cbary, _, _ = raster.fill(c_uv, (cw, ch), np.zeros((len(ci), 3), np.float64))
            chit = cfid >= 0
            if chit.any():
                cy, cx = np.nonzero(chit)
                cp = (light_pos_mm[light_tris[ci[cfid[cy, cx]]]] * cbary[cy, cx][..., None]).sum(1)
                cn = _unit((light_nrm_mm[light_tris[ci[cfid[cy, cx]]]] * cbary[cy, cx][..., None]).sum(1))
                in_win = clear_frame.window(cp, cn) > 0.25
                if observed is not None:
                    in_win &= observed(cp)
                if in_win.any():
                    out_n_u8[cy[in_win], cx[in_win]] = (128, 128, 255)
    if tilted.any():
        yt, xt = ys[tilted], xs[tilted]
        rn = relief_n_ts[tilted]
        if replace_base_normal:
            final_n = rn
        else:
            final_n = _blend_rnm(base_n_ts[yt, xt], rn)
        out_n_u8[yt, xt] = np.clip(np.rint((final_n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    # Height preview map
    h_map = np.zeros((ch, cw), np.float32)
    h_map[ys, xs] = h_px.astype(np.float32)
    h_u8 = np.clip(np.rint(128.0 + (h_map / max(depth_mm, 1e-4)) * 120.0), 0, 255).astype(np.uint8)

    # De-shading: remove baked directional relief shading & cavity darkening ONLY on displaced texels
    deshade_stats = {"deshaded_texels": 0, "baked_texels": int(tilted.sum()), "slope_corr_before": 0.0, "slope_corr_after": 0.0}
    out_lin = col_lin.copy()
    if deshade and tilted.sum() >= 32:
        h_crop = h_map[y0:y1, x0:x1]
        m_crop = np.zeros((crop_h, crop_w), bool)
        m_crop[ys[tilted] - y0, xs[tilted] - x0] = True
        gx_crop = np.zeros((crop_h, crop_w), np.float32)
        gy_crop = np.zeros((crop_h, crop_w), np.float32)
        gx_crop[ys[tilted] - y0, xs[tilted] - x0] = (-relief_n_ts[tilted, 0] / np.maximum(relief_n_ts[tilted, 2], 0.15)).astype(np.float32)
        gy_crop[ys[tilted] - y0, xs[tilted] - x0] = (-relief_n_ts[tilted, 1] / np.maximum(relief_n_ts[tilted, 2], 0.15)).astype(np.float32)

        cav_crop = cv2.GaussianBlur(h_crop, (0, 0), 3.0) - h_crop
        luma_crop = _luma(col_lin[y0:y1, x0:x1])
        log_l = np.log(np.maximum(luma_crop, 0.01))
        log_bg = cv2.GaussianBlur(log_l, (0, 0), 12.0)
        dlog = log_l - log_bg

        slope_mag = np.hypot(gx_crop, gy_crop)
        rel_active = m_crop & ((slope_mag > 0.04) | (np.abs(h_crop) > 0.1 * depth_mm))
        if rel_active.sum() >= 24:
            X = np.column_stack([
                gx_crop[rel_active],
                gy_crop[rel_active],
                cav_crop[rel_active] / max(depth_mm, 1e-4),
                h_crop[rel_active] / max(depth_mm, 1e-4),
            ])
            y_obs = dlog[rel_active]
            w_fit = np.ones(len(y_obs), np.float64)
            beta = np.zeros(4, np.float64)
            for _ in range(4):
                Xw = X * w_fit[:, None]
                beta = np.linalg.solve(Xw.T @ X + 1e-2 * np.eye(4), Xw.T @ y_obs)
                res = np.abs(y_obs - X @ beta)
                mad = max(float(np.median(res)) * 1.4826, 0.03)
                w_fit = np.minimum(1.0, (1.5 * mad) / np.maximum(res, 1e-6))
            beta[2] = min(beta[2], 0.0)
            pred = (
                beta[0] * gx_crop + beta[1] * gy_crop
                + beta[2] * (cav_crop / max(depth_mm, 1e-4))
                + beta[3] * (h_crop / max(depth_mm, 1e-4))
            )
            pred_act = pred[rel_active]
            corr_before = float(np.corrcoef(y_obs, pred_act)[0, 1]) if (float(np.std(pred_act)) > 1e-4 and float(np.std(y_obs)) > 1e-4) else 0.0
            if corr_before > 0.05:
                support = cv2.GaussianBlur(np.clip((np.abs(h_crop) / max(depth_mm * 0.08, 1e-4)) + slope_mag * 2.5, 0.0, 1.0).astype(np.float32), (0, 0), 1.0)
                corr_log = np.clip(0.68 * pred * support, -0.55, 0.55)
                gain = np.exp(-corr_log).astype(np.float32)
                sub = out_lin[y0:y1, x0:x1]
                out_lin[y0:y1, x0:x1] = np.where(m_crop[..., None], np.clip(sub * gain[..., None], 0.0, 1.0), sub)
                y_after = np.log(np.maximum(_luma(out_lin[y0:y1, x0:x1])[rel_active], 0.01)) - log_bg[rel_active]
                corr_after = float(np.corrcoef(y_after, pred_act)[0, 1]) if float(np.std(y_after)) > 1e-4 else 0.0
                deshade_stats = {
                    "deshaded_texels": int(rel_active.sum()),
                    "baked_texels": int(tilted.sum()),
                    "slope_corr_before": round(corr_before, 3),
                    "slope_corr_after": round(corr_after, 3),
                    "beta": [round(float(b), 3) for b in beta],
                }

    out_rgb_u8 = np.clip(np.rint(retex_mesh.to_srgb(out_lin) * 255.0), 0, 255).astype(np.uint8)
    out_col_img = Image.fromarray(np.dstack([out_rgb_u8, col_rgba[..., 3]]), "RGBA") if base_color_img.mode == "RGBA" else Image.fromarray(out_rgb_u8, "RGB")
    return out_col_img, Image.fromarray(out_n_u8, "RGB"), Image.fromarray(h_u8, "L"), deshade_stats


# ---------------------------------------------------------------------------
# 7. GLB Export Helpers
# ---------------------------------------------------------------------------

def _atlas_groups(model):
    doc = model.doc
    mats = doc.get("materials", [])
    img_to_group, mat_to_group = {}, {}
    for m_idx, mat in enumerate(mats):
        bc = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        colour = glb_maps.image_index(doc, bc) if bc is not None else ("plain", m_idx)
        # A common colour image does not imply that the materials share relief.
        normal = mat.get("normalTexture", {}).get("index")
        key = (colour, normal)
        mat_to_group[m_idx] = img_to_group.setdefault(key, len(img_to_group))
    return mat_to_group


def _write_glb_updated(model_path, *, updated_parts=None, color_by_group=None, normal_by_group=None, out_path):
    doc, blob, _ = glbcheck._parse_glb_container(Path(model_path))
    doc = json.loads(json.dumps(doc))
    buffer = spatial.GLBuffer()
    buffer.data = bytearray(blob or b"")
    buffer.views = doc.setdefault("bufferViews", [])
    accessors = doc.setdefault("accessors", [])

    if updated_parts:
        nodes = doc.get("nodes", [])
        scene = doc.get("scenes", [{"nodes": list(range(len(nodes)))}])[doc.get("scene", 0)]
        stack = [(i, np.eye(4)) for i in scene.get("nodes", [])]
        while stack:
            ni, parent = stack.pop()
            node = nodes[ni]
            world = parent @ glbcheck._node_local_matrix(node, ni, [])
            stack += [(c, world) for c in node.get("children", [])]
            if "mesh" not in node:
                continue
            name = node.get("name") or doc["meshes"][node["mesh"]].get("name") or f"mesh{node['mesh']}"
            if name not in updated_parts:
                continue
            primitive, (v_pos_mm, v_nrm_mm, v_tris, v_uv) = updated_parts[name]
            pos_glb = to_glb(v_pos_mm)
            nrm_glb = _unit(to_glb(v_nrm_mm))
            inv_w = np.linalg.inv(world)
            pos_loc = (pos_glb @ inv_w[:3, :3].T + inv_w[:3, 3]).astype(np.float32)
            nrm_loc = _unit(nrm_glb @ world[:3, :3]).astype(np.float32)
            tris_out = v_tris[:, [0, 2, 1]] if np.linalg.det(world[:3, :3]) < 0 else v_tris

            prim = doc["meshes"][node["mesh"]]["primitives"][primitive]
            pos_bv = buffer.append(np.ascontiguousarray(pos_loc, "<f4").tobytes(), target=34962)
            accessors.append({"bufferView": pos_bv, "componentType": 5126, "count": len(pos_loc), "type": "VEC3",
                              "min": pos_loc.min(0).tolist(), "max": pos_loc.max(0).tolist()})
            prim["attributes"]["POSITION"] = len(accessors) - 1
            nrm_bv = buffer.append(np.ascontiguousarray(nrm_loc, "<f4").tobytes(), target=34962)
            accessors.append({"bufferView": nrm_bv, "componentType": 5126, "count": len(nrm_loc), "type": "VEC3"})
            prim["attributes"]["NORMAL"] = len(accessors) - 1
            if v_uv is not None:
                uv_f32 = np.ascontiguousarray(v_uv, "<f4")
                uv_bv = buffer.append(uv_f32.tobytes(), target=34962)
                accessors.append({"bufferView": uv_bv, "componentType": 5126, "count": len(uv_f32), "type": "VEC2"})
                prim["attributes"]["TEXCOORD_0"] = len(accessors) - 1
            for drop_k in ("TANGENT", "COLOR_0"):
                prim["attributes"].pop(drop_k, None)
            idx_flat = tris_out.reshape(-1)
            ctype, idx_arr = (5125, np.ascontiguousarray(idx_flat, "<u4")) if len(pos_loc) > 65535 else (5123, np.ascontiguousarray(idx_flat, "<u2"))
            idx_bv = buffer.append(idx_arr.tobytes(), target=34963)
            accessors.append({"bufferView": idx_bv, "componentType": ctype, "count": len(idx_arr), "type": "SCALAR"})
            prim["indices"] = len(accessors) - 1

    model_probe = retex_mesh.load(model_path)
    mat_to_group = _atlas_groups(model_probe)
    mats_by_group = {}
    for m_idx, g in mat_to_group.items():
        mats_by_group.setdefault(g, []).append(m_idx)

    for slot, img_dict in (("base_color", color_by_group or {}), ("normal", normal_by_group or {})):
        for g, pil_img in img_dict.items():
            m_list = mats_by_group.get(g, [])
            if not m_list:
                continue
            data, _ = glb_maps.png(pil_img)
            images = doc.setdefault("images", [])
            source = len(images)
            images.append({"bufferView": buffer.append(data), "mimeType": "image/png", "name": f"{slot}_{g}"})
            textures_by_sampler = {}
            for m_idx in m_list:
                where, key = glb_maps.holder(doc["materials"][m_idx], slot, create=True)
                had_map = key in where
                where[key] = glb_maps.with_replacement_image(doc, where.get(key, {}), source, textures_by_sampler)
                if slot == "base_color" and not had_map:
                    # The flat fallback already encodes the untextured material factor.
                    where["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]

    glb_maps.compact(doc, buffer)
    buffer.write(Path(out_path), doc)


# ---------------------------------------------------------------------------
# 8. Side-Light (Raking Light) Renderer (Supports Zoomed Crops at 3x+ Native Resolution!)
# ---------------------------------------------------------------------------

def render_lit(glb_path, cam, size=(1024, 1024), *, light_dir=None, use_normal_map=True,
               neutral_clay=False, ambient=0.22, bg=(240, 240, 240), crop_box=None, zoom=1):
    """Render a GLB from `cam` with raking side light and glTF tangent-space normal maps.

    When `crop_box=(x0, y0, x1, y1)` and `zoom >= 1` are supplied, renders ONLY that zoomed crop natively
    at `zoom * (x1-x0)` x `zoom * (y1-y0)` so enlarged 3x+ comparisons stay razor-sharp and fast!
    """
    w_full, h_full = int(size[0]), int(size[1])
    if crop_box is not None:
        x0, y0, x1, y1 = [float(v) for v in crop_box]
        w = int(round((x1 - x0) * zoom))
        h = int(round((y1 - y0) * zoom))
        cam_eff = Sight(
            cam.yaw, cam.pitch, cam.roll, cam.scale * zoom, cam.at,
            ((cam.pixel[0] - x0) * zoom, (cam.pixel[1] - y0) * zoom),
            distance=cam.distance, size=(w, h),
        )
    else:
        w, h, cam_eff = w_full, h_full, cam

    model = retex_mesh.load(glb_path)
    maps_rows = glb_maps.read(Path(glb_path))

    all_pts, all_nrm, all_uv, all_tris, all_mat, all_T, all_B = [], [], [], [], [], [], []
    v_off = 0
    for p in model.parts:
        pos_mm = from_glb(p.pos)
        nrm_mm = _unit(from_glb(p.normal))
        uv = p.uv if p.uv is not None else np.zeros((len(pos_mm), 2), np.float64)
        T_tri, B_tri, ok_tri = _triangle_tangents(pos_mm, uv, p.tris)
        vT, vB = np.zeros_like(pos_mm), np.zeros_like(pos_mm)
        for k in range(3):
            np.add.at(vT, p.tris[ok_tri, k], T_tri[ok_tri])
            np.add.at(vB, p.tris[ok_tri, k], B_tri[ok_tri])
        all_pts.append(pos_mm); all_nrm.append(nrm_mm); all_uv.append(uv)
        all_T.append(vT); all_B.append(vB)
        all_tris.append(p.tris + v_off)
        all_mat.append(np.full(len(p.tris), -1 if p.material is None else p.material, np.int32))
        v_off += len(pos_mm)

    pts, nrm, uvs = np.vstack(all_pts), np.vstack(all_nrm), np.vstack(all_uv)
    vT, vB = np.vstack(all_T), np.vstack(all_B)
    tris, tri_mat = np.vstack(all_tris), np.concatenate(all_mat)

    xy, depth = cam_eff.project(pts)
    face_id, bary, _, _ = raster.fill(xy[tris], (w, h), depth[tris])
    hit = face_id >= 0
    out = np.full((h, w, 3), np.array(bg, np.float32) / 255.0, np.float32)
    if not hit.any():
        return Image.fromarray((out * 255).astype(np.uint8), "RGB")

    ldir = _unit(cam.back * 0.28 - cam.right * 0.88 + cam.up * 0.38) if light_dir is None else _unit(np.asarray(light_dir, np.float64))
    ys, xs = np.nonzero(hit)
    f_idx = face_id[ys, xs]
    b = bary[ys, xs][..., None]
    fv = tris[f_idx]
    p_hit = (pts[fv] * b).sum(1)
    n_hit = _unit((nrm[fv] * b).sum(1))
    uv_hit = (uvs[fv] * b).sum(1) % 1.0
    m_hit = tri_mat[f_idx]

    T_h, B_h = (vT[fv] * b).sum(1), (vB[fv] * b).sum(1)
    T_h = T_h - ((T_h * n_hit).sum(1, keepdims=True)) * n_hit
    t_ok = np.linalg.norm(T_h, axis=1) > 1e-9
    if not t_ok.all():
        ref = np.where(np.abs(n_hit[~t_ok, 0:1]) < 0.8, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
        T_h[~t_ok] = _unit(np.cross(ref, n_hit[~t_ok]))
    T_h = _unit(T_h)
    B_o = _unit(np.cross(n_hit, T_h))
    B_h = B_o * np.where((B_o * B_h).sum(1, keepdims=True) >= 0.0, 1.0, -1.0)

    col_lin = np.full((len(ys), 3), 0.52, np.float32)
    rough = np.full((len(ys), 1), 0.42, np.float32)
    metal = np.full((len(ys), 1), 0.0, np.float32)
    n_shaded = n_hit.copy()

    def sample_tex(arr, u, v):
        th, tw = arr.shape[:2]
        fx, fy = np.clip(u * (tw - 1), 0, tw - 1), np.clip(v * (th - 1), 0, th - 1)
        x0, y0 = np.floor(fx).astype(np.int32), np.floor(fy).astype(np.int32)
        x1, y1 = np.minimum(x0 + 1, tw - 1), np.minimum(y0 + 1, th - 1)
        wx, wy = (fx - x0)[:, None], (fy - y0)[:, None]
        return (arr[y0, x0] * (1 - wx) * (1 - wy) + arr[y0, x1] * wx * (1 - wy)
                + arr[y1, x0] * (1 - wx) * wy + arr[y1, x1] * wx * wy)

    mat_cache = {}
    for mid in np.unique(m_hit):
        if mid < 0 or mid >= len(maps_rows):
            continue
        sel = m_hit == mid
        row = maps_rows[mid]
        pbr = model.doc["materials"][mid].get("pbrMetallicRoughness", {})
        if not neutral_clay:
            if "base_color" in row["maps"]:
                arr = mat_cache.setdefault((mid, "c"), np.asarray(row["maps"]["base_color"].convert("RGB"), np.float32) / 255.0)
                col_lin[sel] = retex_mesh.to_linear(sample_tex(arr, uv_hit[sel, 0], uv_hit[sel, 1]))
            else:
                col_lin[sel] = np.array(pbr.get("baseColorFactor", [0.6, 0.6, 0.6, 1.0])[:3], np.float32)
            if "orm" in row["maps"]:
                oarr = mat_cache.setdefault((mid, "o"), np.asarray(row["maps"]["orm"].convert("RGB"), np.float32) / 255.0)
                osamp = sample_tex(oarr, uv_hit[sel, 0], uv_hit[sel, 1])
                rough[sel] = np.clip(osamp[:, 1:2] * pbr.get("roughnessFactor", 1.0), 0.08, 0.98)
                metal[sel] = np.clip(osamp[:, 2:3] * pbr.get("metallicFactor", 1.0), 0.0, 1.0)
            else:
                rough[sel] = float(pbr.get("roughnessFactor", 0.45))
                metal[sel] = float(pbr.get("metallicFactor", 0.0))
        if use_normal_map and "normal" in row["maps"]:
            narr = mat_cache.setdefault((mid, "n"), np.asarray(row["maps"]["normal"].convert("RGB"), np.float32) / 255.0)
            ns = _unit(sample_tex(narr, uv_hit[sel, 0], uv_hit[sel, 1]) * 2.0 - 1.0)
            n_shaded[sel] = _unit(ns[:, 0:1] * T_h[sel] + ns[:, 1:2] * B_h[sel] + ns[:, 2:3] * n_hit[sel])

    vdir = cam.back if not cam.distance else _unit((cam.at + cam.back * cam.distance)[None, :] - p_hit)
    if vdir.ndim == 1:
        vdir = np.broadcast_to(vdir[None, :], p_hit.shape)
    hdir = _unit(ldir[None, :] + vdir)
    ndotl = np.clip((n_shaded * ldir[None, :]).sum(1, keepdims=True), 0.0, 1.0)
    fill_dir = _unit(cam.back * 0.5 + cam.right * 0.6 - cam.up * 0.3)
    fill = np.clip((n_shaded * fill_dir[None, :]).sum(1, keepdims=True), 0.0, 1.0) * 0.14
    ndoth = np.clip((n_shaded * hdir).sum(1, keepdims=True), 0.0, 1.0)
    spec_pow = 4.0 + 96.0 * (1.0 - rough) ** 2
    spec = (ndoth ** spec_pow) * (0.18 + 0.82 * (1.0 - rough)) * (0.06 * (1.0 - metal) + col_lin * metal * 1.15)
    diff = col_lin * (1.0 - 0.55 * metal) * (ambient + 1.05 * ndotl + fill)
    metal_amb = col_lin * metal * (0.30 + 0.75 * ndotl + 0.20 * fill)
    out[ys, xs] = retex_mesh.to_srgb(np.clip(diff + metal_amb + spec * 0.95, 0.0, 1.0))
    return Image.fromarray(np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8), "RGB")


# ---------------------------------------------------------------------------
# 9. Main Pipeline: run() & CLI
# ---------------------------------------------------------------------------

def _apply_one_feature(feature, state):
    pname = feature["part"]
    if pname not in state["parts_by_name"]:
        raise ValueError(f"Part {pname!r} not found. Parts: {list(state['parts_by_name'])}")
    p_rec = state["parts_by_name"][pname]
    tris_before = int(len(p_rec["F"]))
    kind = relief_kind(feature)
    mode = feature.get("mode", "raised").lower()
    if mode not in ("raised", "sunk", "both"):
        raise ValueError(f"Invalid mode {mode!r}; expected 'raised', 'sunk', or 'both'")

    # Explicit depth required — depth-from-shading is dropped as a way to make shape!
    raw_depth = feature.get("depth_mm")
    if raw_depth is None or str(raw_depth).lower() == "auto":
        raise ValueError("Depth from shading is disabled; provide an explicit positive depth_mm in millimetres.")
    depth_mm = abs(float(raw_depth))
    if depth_mm <= 0:
        raise ValueError(f"depth_mm must be positive, got {raw_depth}")

    frame = build_frame(
        feature["area"], p_rec["base_pos_mm"], p_rec["base_nrm_mm"], p_rec["base_uv"],
        views=state["views_doc"], views_dir=state["views_dir"],
    )
    u0, u1, v0, v1 = frame.local_bounds()
    span_u, span_v = max(u1 - u0, 1.0), max(v1 - v0, 1.0)

    px_per_mm = float(feature.get("grid_px_per_mm", 8.0))
    grid_w = int(np.clip(round(span_u * px_per_mm), 120, 1440))
    grid_h = int(np.clip(round(span_v * px_per_mm), 64, 1440))

    source_pref = feature.get("source", "auto")
    view_override = feature.get("view")
    rgb_patch, valid_mask, per_view_luma, chosen_views, cam_px_per_mm = None, None, [], [], 0.0
    loaded_views, surf_p, surf_n = [], None, None
    source_used = "rule"
    scene_triangles = state["scene_triangles"]

    feat_extra_views = list(state.get("detail_entries", ()))
    for dk in ("detail_views", "detail_view", "detail_picture"):
        if feature.get(dk) is not None:
            feat_extra_views.extend(_normalize_view_entries(feature[dk], state["views_dir"]))

    if kind not in ("thread", "knurling") or feature.get("check_colour_vs_shape"):
        if (state["views_doc"] is not None or feat_extra_views) and source_pref != "colormap":
            rgb_patch, valid_mask, per_view_luma, chosen_views, cam_px_per_mm, loaded_views, surf_p, surf_n = _sample_patch_from_views(
                frame, p_rec["base_pos_mm"], p_rec["base_tris"], p_rec["base_nrm_mm"],
                state["views_doc"], state["views_dir"], grid_w, grid_h,
                view_override=view_override, extra_views=feat_extra_views, scene_triangles=scene_triangles,
            )
            source_used = f"views:{','.join(chosen_views[:4])}" if chosen_views else "views"
        elif p_rec["color_img"] is not None:
            rgb_patch, valid_mask = _sample_patch_from_colormap(
                frame, p_rec["base_pos_mm"], p_rec["base_tris"], p_rec["base_nrm_mm"],
                p_rec["base_uv"], p_rec["color_img"], grid_w, grid_h,
            )
            source_used = "colormap"

    photo_coverage = {}
    observed = None
    if source_used.startswith("views") and kind in ("ornament", "motif", "auto"):
        blocked = {lv["name"]: lv.get("unchecked_samples", 0) for lv in loaded_views}
        photo_coverage = {"photo_coverage": {"status": "not checked" if any(blocked.values()) or not valid_mask.any()
                                               else "checked", "unverified_samples_by_view": blocked}}
        if not valid_mask.any():
            return {"part": pname, "kind": kind, "status": "not checked", "missing_shape": True,
                    "reason": "No registered picture shows the marked surface as the first hit. Add an unobstructed view.",
                    "triangles_before": tris_before, "triangles_after": tris_before, **photo_coverage}
        supported_grid = valid_mask.astype(np.float32)

        def observed(pts):
            visible = _eval_grid_height(supported_grid, frame, pts) >= .999
            visible[visible] = _observed_surface(pts[visible], loaded_views)
            return visible

    # Tell colour from shape (glare-free!)
    classification = {"verdict": "shape", "confidence": 1.0, "question": None}
    check_cvs = feature.get("check_colour_vs_shape", kind in ("ornament", "motif", "auto"))
    decision = feature.get("decision")
    if check_cvs and rgb_patch is not None and valid_mask is not None:
        classification = classify_colour_vs_shape(rgb_patch, valid_mask, per_view_luma)
        if decision in ("shape", "colour"):
            classification["verdict_auto"] = classification["verdict"]
            classification["verdict"] = decision
            classification["question"] = None
        elif not feature.get("force", False):
            if classification["verdict"] == "colour":
                return {
                    "part": pname, "kind": kind, "status": "kept_as_colour",
                    "classification": classification, "source": source_used,
                    "triangles_before": tris_before, "triangles_after": tris_before,
                    "needs_decision": False, **photo_coverage,
                }
            if classification["verdict"] == "ask":
                return {
                    "part": pname, "kind": kind, "status": "needs_decision",
                    "classification": classification, "source": source_used,
                    "triangles_before": tris_before, "triangles_after": tris_before,
                    "needs_decision": True, "question": classification["question"], **photo_coverage,
                }

    # Build clean vector / analytic height evaluator
    extra_info = dict(photo_coverage)
    if kind == "text":
        if find_spec(RELIEF_TEXT_PACKAGE) is None:
            raise ValueError(f"Vector text relief requires matplotlib. Run {relief_text_install_command()}")
        os.environ.setdefault("MPLCONFIGDIR", str(runtime_path("data/artpipe/cache/matplotlib")))
        font_path = _find_font(feature.get("font"))
        text_str = feature.get("text")
        if not text_str:
            raise ValueError("kind='text' requires explicit readable 'text' string")
        text_px_mm = float(feature.get("text_px_per_mm", 24.0))
        sdf_mm, n_contours = _render_vector_text_sdf(
            text_str, span_u, span_v, font_path,
            px_per_mm=text_px_mm,
            rotate_deg=float(feature.get("rotate_deg", 0.0)),
            letter_spacing=float(feature.get("letter_spacing", 1.0)),
            flip_x=bool(feature.get("flip_x", False)),
            flip_y=bool(feature.get("flip_y", False)),
            margin=float(feature.get("margin", 0.06)),
        )
        shift_mm, align_score = (0.0, 0.0), 0.0
        if feature.get("align_to_image", True) and rgb_patch is not None and valid_mask is not None:
            sdf_mm, shift_mm, align_score = _align_text_to_patch(
                sdf_mm, rgb_patch, valid_mask, mode, text_px_mm, max_shift_mm=float(feature.get("max_align_mm", 1.8)),
            )
        bevel_mm = float(feature.get("bevel_mm", max(0.18, min(0.45, depth_mm * 0.65))))
        prof = _edge_profile(sdf_mm, bevel_mm, profile=feature.get("profile", "bevel"))
        sign = 1.0 if mode == "raised" else -1.0
        h_grid = (sign * prof * depth_mm).astype(np.float32)
        height_fn = lambda pts, hg=h_grid: _eval_grid_height(hg, frame, pts, periodic_x=False)
        extra_info.update({
            "text": text_str, "vector_contours": n_contours, "font": Path(font_path).name,
            "align_shift_mm": list(shift_mm), "align_score": align_score, "bevel_mm": round(bevel_mm, 3),
        })
    elif kind in ("ornament", "motif", "auto"):
        if rgb_patch is None and not any(feature.get(k) is not None for k in ("svg_path", "svg_paths", "svg_file")):
            raise ValueError(f"kind={kind!r} requires a colour map, sheet/detail views, or an SVG path")
        if rgb_patch is None:
            rgb_patch = np.full((grid_h, grid_w, 3), 160.0, np.float32)
            valid_mask = np.ones((grid_h, grid_w), bool)
        height_fn, _, engraver_info = _build_engraver_ornament(
            rgb_patch, valid_mask, frame, feature, depth_mm, mode, cam_px_per_mm,
            loaded_views=loaded_views, surf_p=surf_p, surf_n=surf_n,
            part_pts_mm=p_rec["base_pos_mm"], part_tris=p_rec["base_tris"], part_nrm_mm=p_rec["base_nrm_mm"],
            base_dir=state["views_dir"], mesh_triangles=tris_before,
        )
        if height_fn is None:
            st = engraver_info.get("status", "untraceable_kept_as_colour")
            return {
                "part": pname, "kind": kind, "status": st,
                "needs_detail_picture": bool(engraver_info.get("needs_detail_picture", st == "needs_detail_picture")),
                "reason": engraver_info.get("reason"), "engraver": engraver_info,
                "missing_shape": True,
                "classification": classification, "source": source_used,
                "triangles_before": tris_before, "triangles_after": tris_before,
                "needs_decision": False, **photo_coverage,
            }
        extra_info["engraver"] = engraver_info
    elif kind == "thread":
        pitch = float(feature["pitch_mm"])
        angle = feature.get("angle_deg")
        starts, angle, handed = _thread_geometry(frame, pitch, None if angle is None else float(angle),
                                                 feature.get("starts"), float(feature.get("handedness", 1.0)))
        crest = float(feature.get("crest_ratio", 0.22))
        phase_off = float(feature.get("phase_offset", 0.0))
        if "phase_offset" not in feature and state["views_doc"] is not None:
            rgb_th, ok_th, _, _, _, _, _, _ = _sample_patch_from_views(
                frame, p_rec["base_pos_mm"], p_rec["base_tris"], p_rec["base_nrm_mm"],
                state["views_doc"], state["views_dir"], 160, 160, scene_triangles=scene_triangles,
            )
            if ok_th.sum() > 64:
                luma_th = _luma(retex_mesh.to_linear(np.clip(rgb_th / 255.0, 0.0, 1.0))).astype(np.float32)
                hp_th = luma_th - cv2.GaussianBlur(luma_th, (0, 0), 8.0)
                uu_t, vv_t = np.meshgrid(np.linspace(u0, u1, 160), np.linspace(v1, v0, 160))
                p_th = frame.from_local(uu_t[ok_th], vv_t[ok_th], 0.0)
                best_c, best_ph = -1e9, 0.0
                for ph in np.linspace(0.0, 1.0, 16, endpoint=False):
                    ht = _eval_thread_height(frame, p_th, pitch_mm=pitch, starts=starts, depth_mm=1.0,
                                             mode="both", handedness=handed, crest_ratio=crest, phase_offset=ph)
                    c = float(np.dot(hp_th[ok_th], ht))
                    if c > best_c:
                        best_c, best_ph = c, float(ph)
                phase_off = round(best_ph, 4)
        height_fn = lambda pts, po=phase_off: _eval_thread_height(
            frame, pts, pitch_mm=pitch, starts=starts, depth_mm=depth_mm,
            mode=mode, handedness=handed, crest_ratio=crest, phase_offset=po,
        )
        extra_info.update({"pitch_mm": pitch, "starts": starts, "angle_deg": angle, "handedness": handed,
                           "crest_ratio": crest, "phase_offset": phase_off})
    elif kind == "knurling":
        pitch = float(feature["pitch_mm"])
        angle = float(feature.get("angle_deg", 30.0))
        height_fn = lambda pts: _eval_knurling_height(frame, pts, pitch_mm=pitch, angle_deg=angle, depth_mm=depth_mm, mode=mode)
        extra_info.update({"pitch_mm": pitch, "angle_deg": angle})
    else:
        raise ValueError(f"Unknown relief kind: {kind!r}")

    # 1. Feature-adaptive conforming subdivision (plain surface stays coarse; relief contours refine to step_mm!)
    engraver = extra_info.get("engraver")
    step_mm = float(feature.get("step_mm", 0.42 if engraver is not None else 0.38))
    if engraver is not None and engraver["trace_mode"] == "stroke":
        motifs = engraver.get("motifs", [engraver])
        widths = [m["trace"]["stroke_width_mm"] for m in motifs if m["trace"].get("stroke_width_mm")]
        if widths:
            step_mm = min(step_mm, 0.30 * min(widths))
    max_add = int(feature.get("max_added_tris", 75_000))
    max_tris = int(feature.get("max_tris", len(p_rec["F"]) + max_add))
    P_sub, F_sub, UV_sub = _subdivide_conforming(
        p_rec["P"], p_rec["F"], p_rec["UV_tri"],
        frame.bbox_min, frame.bbox_max, step_mm,
        max_tris=max_tris,
        normal_hint=frame.normal_hint,
        normal_min_dot=frame.normal_min_dot,
        height_fn=height_fn,
        window_fn=lambda pts: frame.window(pts),
        depth_mm=depth_mm,
        height_error_mm=max(depth_mm * 0.05, 0.005) if engraver is not None else None,
    )
    # Use crease-aware smooth normals for clean outward displacement (zero chamfer bleed on flat faces!)
    N_corner_base = _crease_corner_normals(P_sub, F_sub, crease_deg=35.0)
    # Per spatial vertex: average normals of faces inside the active normal_hint (or all faces if no hint)
    N_disp = np.zeros_like(P_sub)
    if frame.normal_hint is not None:
        fn_s = _unit(np.cross(P_sub[F_sub[:, 1]] - P_sub[F_sub[:, 0]], P_sub[F_sub[:, 2]] - P_sub[F_sub[:, 0]]))
        face_ok = (fn_s @ frame.normal_hint) > max(frame.normal_min_dot - 0.15, 0.05)
        for k in range(3):
            np.add.at(N_disp, F_sub[face_ok, k], N_corner_base[face_ok, k])
        zero_n = np.linalg.norm(N_disp, axis=1) < 1e-6
        if zero_n.any():
            N_all = _welded_normals(P_sub, F_sub)
            N_disp[zero_n] = N_all[zero_n]
        N_disp = _unit(N_disp)
    else:
        N_disp = _welded_normals(P_sub, F_sub)

    win_v = frame.window(P_sub, N_disp)
    h_v = np.zeros(len(P_sub), np.float64)
    act_v = win_v > 1e-4
    if observed is not None and act_v.any():
        candidates = np.flatnonzero(act_v)
        act_v[candidates] = observed(P_sub[candidates])
    if act_v.any():
        h_v[act_v] = height_fn(P_sub[act_v]) * win_v[act_v]
    displaced = int((np.abs(h_v) > 1e-4).sum())
    if not displaced:
        return {
            "part": pname, "kind": kind, "status": "not checked", "missing_shape": True,
            "reason": "No vertices received relief. Check the area placement and reduce step_mm if the feature is too narrow.",
            "classification": classification, "source": source_used, "displaced_vertices": 0,
            "triangles_before": tris_before, "triangles_after": tris_before, **extra_info,
        }
    P_disp = P_sub + h_v[:, None] * N_disp

    open_after = _count_open_edges(F_sub)
    p_rec["P"], p_rec["F"], p_rec["UV_tri"] = P_disp, F_sub, UV_sub
    p_rec["modified"] = True

    # 2. Bake tangent-space normal map ONLY from master.glb's displaced 3D shape onto light.glb + de-shade colour!
    g = p_rec["atlas_group"]
    new_color, new_normal, h_preview, deshade_stats = _bake_normal_from_master_and_deshade(
        p_rec["base_pos_mm"], p_rec["base_nrm_mm"], p_rec["base_tris"], p_rec["base_uv"],
        P_disp, F_sub, UV_sub, h_v,
        state["color_by_group"][g], state["normal_by_group"][g], depth_mm,
        deshade=bool(feature.get("deshade", True)),
        replace_base_normal=bool(feature.get("replace_base_normal", False)),
        clear_frame=frame if feature.get("replace_base_normal", False) else None,
        observed=observed,
    )
    # Clear stale pre-baked normals inside clear_frame on master.glb too when replace_base_normal=True
    if feature.get("replace_base_normal", False) and g in state["master_normal_by_group"]:
        mn_u8 = np.asarray(state["master_normal_by_group"][g].convert("RGB"), np.uint8).copy()
        mw, mh = mn_u8.shape[1], mn_u8.shape[0]
        l_pts_t = p_rec["base_pos_mm"][p_rec["base_tris"]]
        bmin_c, bmax_c = frame.bbox_min - 2.0, frame.bbox_max + 2.0
        in_c = (
            (l_pts_t[..., 0].max(1) >= bmin_c[0]) & (l_pts_t[..., 0].min(1) <= bmax_c[0])
            & (l_pts_t[..., 1].max(1) >= bmin_c[1]) & (l_pts_t[..., 1].min(1) <= bmax_c[1])
            & (l_pts_t[..., 2].max(1) >= bmin_c[2]) & (l_pts_t[..., 2].min(1) <= bmax_c[2])
        )
        if in_c.any():
            ci = np.flatnonzero(in_c)
            c_uv = np.stack([p_rec["base_uv"][:, 0] * mw, p_rec["base_uv"][:, 1] * mh], axis=-1)[p_rec["base_tris"][ci]]
            cfid, cbary, _, _ = raster.fill(c_uv, (mw, mh), np.zeros((len(ci), 3), np.float64))
            chit = cfid >= 0
            if chit.any():
                cy, cx = np.nonzero(chit)
                cp = (p_rec["base_pos_mm"][p_rec["base_tris"][ci[cfid[cy, cx]]]] * cbary[cy, cx][..., None]).sum(1)
                cn = _unit((p_rec["base_nrm_mm"][p_rec["base_tris"][ci[cfid[cy, cx]]]] * cbary[cy, cx][..., None]).sum(1))
                in_win = frame.window(cp, cn) > 0.25
                if observed is not None:
                    in_win &= observed(cp)
                if in_win.any():
                    mn_u8[cy[in_win], cx[in_win]] = (128, 128, 255)
        state["master_normal_by_group"][g] = Image.fromarray(mn_u8, "RGB")

    state["color_by_group"][g] = new_color
    state["normal_by_group"][g] = new_normal
    state["height_preview"] = h_preview

    return {
        "part": pname, "kind": kind, "mode": mode, "status": "applied",
        "depth_mm": round(depth_mm, 3), "depth_source": "given",
        "classification": classification, "source": source_used, "needs_decision": False,
        "step_mm": step_mm, "displaced_vertices": displaced,
        "max_displacement_mm": round(float(np.abs(h_v).max()) if len(h_v) else 0.0, 4),
        "triangles_before": tris_before, "triangles_after": int(len(F_sub)),
        "open_edges": open_after, "deshade": deshade_stats, **extra_info,
    }


def run(model_path, spec, out_dir, *, views_path=None, detail_path=None):
    """Apply relief specifications to `model_path` and write master.glb, light.glb, maps and report.json."""
    model_path, out_dir = Path(model_path), Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"{out_dir}: choose a new or empty output folder")
    spec_doc = read_json(Path(spec)) if isinstance(spec, (str, Path)) else spec
    spec_dir = Path(spec).parent if isinstance(spec, (str, Path)) else model_path.parent
    features = relief_features(spec_doc)

    views_doc, views_dir = None, model_path.parent
    vp = views_path or spec_doc.get("views")
    if vp is not None:
        vp = Path(vp)
        if not vp.is_absolute() and not vp.is_file():
            vp = model_path.parent / vp
        if not vp.is_file():
            raise ValueError(f"Missing views file: {vp}")
        views_doc = json.loads(vp.read_text())
        views_dir = vp.parent

    detail_entries = []
    if detail_path is not None:
        detail_entries.extend(_normalize_view_entries(detail_path, model_path.parent))
    for dk in ("detail_views", "detail_view", "detail_picture"):
        if spec_doc.get(dk) is not None:
            detail_entries.extend(_normalize_view_entries(spec_doc[dk], spec_dir))

    model = retex_mesh.load(model_path, instances=True)
    target_names = {feature["part"] for feature in features}
    occurrences = Counter(part.name for part in model.parts)
    instances = Counter((part.mesh, part.index) for part in model.parts)
    for part in model.parts:
        if part.name not in target_names:
            continue
        if occurrences[part.name] > 1:
            raise ValueError(f"Part {part.name!r} has multiple primitives or copies. Split it into uniquely named parts first.")
        if instances[part.mesh, part.index] > 1:
            raise ValueError(f"Part {part.name!r} shares geometry with another instance. Make the mesh single-user first.")
        if part.uv is None or part.material is None:
            raise ValueError(f"Part {part.name!r}: unwrap TEXCOORD_0 and assign a material using finish.py before applying relief")
        primitive = model.doc["meshes"][part.mesh]["primitives"][part.index]
        unsupported = primitive["attributes"].keys() - {"POSITION", "NORMAL", "TEXCOORD_0"}
        if primitive.get("targets"):
            unsupported.add("morph targets")
        if unsupported:
            names = ", ".join(sorted(unsupported))
            raise ValueError(f"Part {part.name!r}: relief cannot carry {names} through subdivision; prepare a static copy with one UV set and baked materials")
    maps_rows = glb_maps.read(model_path)
    mat_to_group = _atlas_groups(model)

    color_by_group, normal_by_group, master_normal_by_group = {}, {}, {}
    for m_idx, g in mat_to_group.items():
        if g in color_by_group:
            continue
        row = maps_rows[m_idx] if m_idx < len(maps_rows) else {"maps": {}}
        mat_doc = model.doc["materials"][m_idx]
        c_img = row["maps"].get("base_color") or glb_maps.neutral(mat_doc, "base_color", (1024, 1024))
        n_img = row["maps"].get("normal") or Image.new("RGB", c_img.size, (128, 128, 255))
        color_by_group[g] = c_img.copy()
        normal_by_group[g] = n_img.copy()
        if "normal" in row["maps"]:
            master_normal_by_group[g] = row["maps"]["normal"].copy()

    parts_by_name = {}
    for part in model.parts:
        pos_mm = from_glb(part.pos)
        nrm_mm = _unit(from_glb(part.normal))
        uv = part.uv if part.uv is not None else np.zeros((len(pos_mm), 2), np.float64)
        P, F, UV_tri = _weld_spatial(pos_mm, part.tris, uv)
        g = mat_to_group.get(part.material, 0)
        parts_by_name[part.name] = {
            "part": part, "atlas_group": g, "color_img": color_by_group.get(g),
            "base_pos_mm": pos_mm, "base_nrm_mm": nrm_mm, "base_tris": part.tris, "base_uv": uv,
            "P": P, "F": F, "UV_tri": UV_tri,
            "tris_before": int(len(F)), "open_before": _count_open_edges(F), "modified": False,
        }

    state = {
        "parts_by_name": parts_by_name, "color_by_group": color_by_group,
        "normal_by_group": normal_by_group, "master_normal_by_group": master_normal_by_group,
        "views_doc": views_doc, "views_dir": views_dir, "detail_entries": detail_entries,
        "scene_triangles": np.concatenate([from_glb(part.pos[part.tris]) for part in model.parts])
        if views_doc is not None or detail_entries or any(
            feat.get(k) for feat in features for k in ("detail_views", "detail_view", "detail_picture")
        ) else None,
        "height_preview": None,
    }

    results, needs_decision, needs_detail = [], False, False
    for feat in features:
        res = _apply_one_feature(feat, state)
        results.append(res)
        if res.get("needs_decision"):
            needs_decision = True
        if res.get("needs_detail_picture"):
            needs_detail = True

    updated_parts = {}
    part_summary = {}
    for pname, rec in parts_by_name.items():
        if rec["modified"]:
            updated_parts[pname] = (rec["part"].index, _unweld_for_gltf(rec["P"], rec["F"], rec["UV_tri"], crease_deg=35.0))
            part_summary[pname] = {
                "triangles_before": rec["tris_before"],
                "triangles_after": int(len(rec["F"])),
                "open_edges": _count_open_edges(rec["F"]),
            }

    out_dir.mkdir(parents=True, exist_ok=True)
    master_path, light_path = out_dir / "master.glb", out_dir / "light.glb"

    if updated_parts:
        changed_groups = {parts_by_name[name]["atlas_group"] for name in updated_parts}
        changed_colour = {g: state["color_by_group"][g] for g in changed_groups}
        _write_glb_updated(
            model_path, updated_parts=updated_parts, color_by_group=changed_colour,
            normal_by_group={g: image for g, image in state["master_normal_by_group"].items() if g in changed_groups},
            out_path=master_path,
        )
        _write_glb_updated(
            model_path, color_by_group=changed_colour,
            normal_by_group={g: state["normal_by_group"][g] for g in changed_groups}, out_path=light_path,
        )
    else:
        shutil.copyfile(model_path, master_path)
        shutil.copyfile(model_path, light_path)

    applied = next((row for row in reversed(results) if row["status"] == "applied"), None)
    preview_part = applied["part"] if applied is not None else None
    preview_group = parts_by_name[preview_part]["atlas_group"] if preview_part is not None else min(color_by_group, default=None)
    color_out, normal_out, height_out = out_dir / "color.png", out_dir / "normal.png", out_dir / "height.png"
    if preview_group is not None:
        color_by_group[preview_group].save(color_out)
        normal_by_group[preview_group].save(normal_out)
    if state["height_preview"] is not None:
        state["height_preview"].save(height_out)

    report = {
        "ok": True, "needs_decision": needs_decision, "needs_detail_picture": needs_detail,
        "master": str(master_path), "light": str(light_path),
        "color": str(color_out) if preview_group is not None else None,
        "normal": str(normal_out) if preview_group is not None else None,
        "height": str(height_out) if state["height_preview"] is not None else None,
        "preview": {"part": preview_part, "atlas": preview_group} if preview_group is not None else None,
        "parts": part_summary, "features": results,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Turn fine surface relief into real closed 3D shape and a normal map.")
    ap.add_argument("model", help="Input finished GLB with unwrapped parts")
    ap.add_argument("spec", nargs="?", help="JSON relief specification file")
    ap.add_argument("--out", required=True, help="Output folder")
    ap.add_argument("--views", help="Optional views.json for sheet pictures")
    ap.add_argument("--detail", help="Optional detail-picture camera JSON (or views.json of close-ups)")
    ap.add_argument("--part", help="Target part name (when not using a spec JSON)")
    ap.add_argument("--kind", default="ornament", choices=["text", "ornament", "motif", "thread", "knurling", "auto"])
    ap.add_argument("--mode", default="raised", choices=["raised", "sunk", "both"])
    ap.add_argument("--trace-mode", choices=["stroke", "area"], help="Cut center-line strokes or filled closed areas")
    ap.add_argument("--svg", help="Optional caller-supplied SVG path string or .svg file for ornament outline/strokes")
    ap.add_argument("--depth", type=float, help="Explicit depth in mm")
    ap.add_argument("--text", help="Readable text string for kind=text")
    ap.add_argument("--pitch", type=float, help="Pitch in mm for thread/knurling")
    ap.add_argument("--angle", type=float, help="Lead/diamond angle in degrees")
    ap.add_argument("--starts", type=float, help="Whole number of starts for a cylindrical thread")
    ap.add_argument("--area", help="Inline JSON area spec")
    ap.add_argument("--step-mm", type=float, default=0.38, help="Target triangle edge length in mm")
    ap.add_argument("--force", action="store_true", help="Proceed even if colour-vs-shape is ambiguous")
    args = ap.parse_args(argv)

    try:
        if args.spec:
            spec = Path(args.spec)
        else:
            if not args.part or not args.area or args.depth is None:
                raise ValueError("Provide either a SPEC.json file or --part, --area and explicit --depth")
            spec = {
                "part": args.part, "kind": args.kind, "mode": args.mode,
                "depth_mm": float(args.depth), "area": json.loads(args.area),
                "step_mm": args.step_mm, "force": args.force,
            }
            if args.trace_mode:
                spec["trace_mode"] = args.trace_mode
            if args.svg:
                spec["svg_path"] = args.svg
            if args.text:
                spec["text"] = args.text
            if args.pitch is not None:
                spec["pitch_mm"] = args.pitch
            if args.angle is not None:
                spec["angle_deg"] = args.angle
            elif args.kind == "knurling":
                spec["angle_deg"] = 0.0
            if args.starts is not None:
                spec["starts"] = args.starts
        rep = run(args.model, spec, args.out, views_path=args.views, detail_path=args.detail)
        print(json.dumps(rep))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
