"""Exact small layer fixture for testing format, motion, isolation, hidden paint, joints and checks.

Builds a deterministic 384x256 scene with exact rest composite, per-layer 16-bit depth, `made`/`ways` masks
marking true hidden pixels, and a complete `artpipe.parttree/1` tree:
- Sky, cobbled courtyard ground, interior workshop room and stone mill wall with a doorway opening.
- A wooden door ajar (`hinge` in exact 3D perspective with `faces`: hidden `door_back` and `door_edge`).
- A four-armed tilted windmill wheel (`turn` in exact 3D perspective on `wheel_hub`, carrying four twin arms).
- A standing figure (`anna`) in a forest-green belted coat (`coat`, with bending `coat_tail` and sleeves
  borrowing the body's shoulder joints) holding a diagonal wooden pole (`pole_front` and `pole_back`) that
  crosses the figure twice (in front of the coat/legs and behind the left arm/sleeve).

Public helpers:
- `build(size=(384, 256)) -> (LayerSet, source_rgba, truth)`
- `write(dest, size=(384, 256)) -> Path` (writes `layerset.json`, `tree.json`, `layers/`, `masks/`, `depth/`, `source.png`)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))


def _K(width: int, height: int, focal_px: float):
    import numpy as np

    return np.array([[focal_px, 0.0, width / 2.0], [0.0, focal_px, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _project_3d(pts_3d, K):
    import numpy as np

    pts = np.asarray(pts_3d, dtype=np.float64)
    proj = pts @ K.T
    return proj[..., :2] / proj[..., 2:3]


def _homography(src, dst):
    import numpy as np

    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i in range(4):
        x, y = src[i]
        u, v = dst[i]
        A[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]
        b[2 * i] = u
        A[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]
        b[2 * i + 1] = v
    h = np.linalg.solve(A, b)
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64)


def _warp_rgba(tex, src_corners, dst_corners, w: int, h: int):
    import cv2
    import numpy as np

    H = _homography(src_corners, dst_corners)
    # Premultiply RGB before warping so edges never pull in transparent black.
    f = tex.astype(np.float32)
    a = f[..., 3:4] / 255.0
    pm = np.concatenate([f[..., :3] * a, f[..., 3:4]], axis=-1)
    warped = cv2.warpPerspective(pm, H, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    wa = np.clip(warped[..., 3:4], 0.0, 255.0)
    rgb = np.where(wa > 0.5, np.clip(warped[..., :3] / np.maximum(wa / 255.0, 1e-4), 0.0, 255.0), 0.0)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., :3] = np.rint(rgb).astype(np.uint8)
    out[..., 3] = np.rint(wa[..., 0]).astype(np.uint8)
    return out


def _depth_plane(H_plane_to_img, r1, r2, t0, K, w: int, h: int, z_near: float, z_far: float):
    """Exact 16-bit inverse-linear depth map (0=far, 65535=near) for a 3D plane."""
    import numpy as np

    B = np.linalg.inv(K) @ H_plane_to_img
    b1, b2, b3 = B[:, 0], B[:, 1], B[:, 2]
    lam = float(np.linalg.norm(b1))
    if float(b3[2]) < 0:
        B = -B
        b1, b2, b3 = B[:, 0], B[:, 1], B[:, 2]
    # Exact ray intersection with plane (p - t0) . n = 0.
    n = np.cross(r1, r2)
    n = n / float(np.linalg.norm(n))
    d_plane = float(np.dot(t0, n))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    fx, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    rx = (xx - cx) / fx
    ry = (yy - cy) / fx
    denom = rx * n[0] + ry * n[1] + n[2]
    z = np.where(np.abs(denom) > 1e-5, d_plane / np.where(np.abs(denom) > 1e-5, denom, 1.0), z_far)
    norm = np.clip((z_far - z) / max(z_far - z_near, 1e-6), 0.0, 1.0)
    return np.rint(norm * 65535.0).astype(np.uint16)


def _flat_depth(val: float, w: int, h: int):
    import numpy as np

    return np.full((h, w), int(round(max(0.0, min(1.0, val)) * 65535.0)), dtype=np.uint16)


def _draw_capsule(rgba, p0, p1, r0: float, r1: float, base_col, shade_col, outline_col, *, closed_start=True, closed_end=True):
    """Draw a smooth anti-aliased shaded limb/bar capsule from p0 (radius r0) to p1 (radius r1)."""
    import numpy as np

    h, w = rgba.shape[:2]
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    rmax = max(r0, r1) + 3.0
    ix0 = max(0, int(math.floor(min(x0, x1) - rmax)))
    ix1 = min(w, int(math.ceil(max(x0, x1) + rmax)) + 1)
    iy0 = max(0, int(math.floor(min(y0, y1) - rmax)))
    iy1 = min(h, int(math.ceil(max(y0, y1) + rmax)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    yy, xx = np.mgrid[iy0:iy1, ix0:ix1].astype(np.float64)
    vx, vy = x1 - x0, y1 - y0
    L = max(math.hypot(vx, vy), 1e-6)
    ux, uy = vx / L, vy / L
    # Perpendicular unit vector (pointing right of segment direction).
    nx, ny = -uy, ux
    dx, dy = xx - x0, yy - y0
    proj = dx * ux + dy * uy
    t_raw = proj / L
    t = np.clip(t_raw, 0.0, 1.0)
    px = x0 + t * vx
    py = y0 + t * vy
    dist = np.hypot(xx - px, yy - py)
    rad = r0 + t * (r1 - r0)
    sdf = dist - rad
    if not closed_start:
        sdf = np.maximum(sdf, -proj)
    if not closed_end:
        sdf = np.maximum(sdf, proj - L)
    alpha = np.clip(0.5 - sdf, 0.0, 1.0)
    if not np.any(alpha > 0):
        return
    # Cylindrical cross-shading across the limb.
    side = np.clip((dx * nx + dy * ny) / np.maximum(rad, 1.0), -1.0, 1.0)
    mix = 0.5 + 0.45 * side
    col = (1.0 - mix[..., None]) * np.asarray(base_col, float) + mix[..., None] * np.asarray(shade_col, float)
    # Soft 1.2 px outline near sdf in [-1.4, 0.2] on sides (and closed ends only).
    rim = np.clip((sdf + 1.5) / 1.2, 0.0, 1.0)
    if not closed_start:
        rim = np.where(t_raw < 0.08, 0.0, rim)
    if not closed_end:
        rim = np.where(t_raw > 0.92, 0.0, rim)
    if outline_col is not None:
        col = (1.0 - 0.75 * rim[..., None]) * col + (0.75 * rim[..., None]) * np.asarray(outline_col, float)
    dst = rgba[iy0:iy1, ix0:ix1].astype(np.float64)
    da = dst[..., 3:4] / 255.0
    sa = alpha[..., None]
    out_a = sa + da * (1.0 - sa)
    out_rgb = np.where(out_a > 1e-4, (col * sa + dst[..., :3] * da * (1.0 - sa)) / np.maximum(out_a, 1e-4), 0.0)
    rgba[iy0:iy1, ix0:ix1, :3] = np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)
    rgba[iy0:iy1, ix0:ix1, 3] = np.clip(np.rint(out_a[..., 0] * 255.0), 0, 255).astype(np.uint8)


def _draw_ellipse(rgba, cx: float, cy: float, rx: float, ry: float, col, shade_col=None, outline_col=None):
    import numpy as np

    h, w = rgba.shape[:2]
    ix0 = max(0, int(math.floor(cx - rx - 3)))
    ix1 = min(w, int(math.ceil(cx + rx + 3)) + 1)
    iy0 = max(0, int(math.floor(cy - ry - 3)))
    iy1 = min(h, int(math.ceil(cy + ry + 3)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    yy, xx = np.mgrid[iy0:iy1, ix0:ix1].astype(np.float64)
    nx = (xx - cx) / max(rx, 1e-6)
    ny = (yy - cy) / max(ry, 1e-6)
    r = np.hypot(nx, ny)
    px_dist = (r - 1.0) * min(rx, ry)
    alpha = np.clip(0.5 - px_dist, 0.0, 1.0)
    if not np.any(alpha > 0):
        return
    base = np.asarray(col, dtype=np.float64)
    if shade_col is not None:
        mix = np.clip(0.5 + 0.45 * nx + 0.25 * ny, 0.0, 1.0)
        rgb = (1.0 - mix[..., None]) * base + mix[..., None] * np.asarray(shade_col, float)
    else:
        rgb = np.broadcast_to(base, (*alpha.shape, 3)).copy()
    if outline_col is not None:
        rim = np.clip((px_dist + 1.4) / 1.1, 0.0, 1.0)
        rgb = (1.0 - 0.75 * rim[..., None]) * rgb + (0.75 * rim[..., None]) * np.asarray(outline_col, float)
    dst = rgba[iy0:iy1, ix0:ix1].astype(np.float64)
    da = dst[..., 3:4] / 255.0
    sa = alpha[..., None]
    out_a = sa + da * (1.0 - sa)
    out_rgb = np.where(out_a > 1e-4, (rgb * sa + dst[..., :3] * da * (1.0 - sa)) / np.maximum(out_a, 1e-4), 0.0)
    rgba[iy0:iy1, ix0:ix1, :3] = np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)
    rgba[iy0:iy1, ix0:ix1, 3] = np.clip(np.rint(out_a[..., 0] * 255.0), 0, 255).astype(np.uint8)


def _draw_poly(rgba, pts, col, shade_x=None, outline_col=None):
    import cv2
    import numpy as np

    h, w = rgba.shape[:2]
    poly = np.asarray(pts, dtype=np.float64)
    # Supersample 2x for crisp anti-aliased edges.
    mask2 = np.zeros((h * 2, w * 2), dtype=np.uint8)
    cv2.fillPoly(mask2, [np.rint(poly * 2.0).astype(np.int32)], 255)
    alpha = mask2.reshape(h, 2, w, 2).mean(axis=(1, 3)) / 255.0
    if not np.any(alpha > 0):
        return
    rgb = np.zeros((h, w, 3), dtype=np.float64)
    if shade_x is not None:
        x0, x1 = float(poly[:, 0].min()), float(poly[:, 0].max())
        xx = np.arange(w, dtype=np.float64)[None, :]
        t = np.clip((xx - x0) / max(x1 - x0, 1.0), 0.0, 1.0)
        rgb[:] = (1.0 - t[..., None]) * np.asarray(col, float) + t[..., None] * np.asarray(shade_x, float)
    else:
        rgb[:] = np.asarray(col, float)
    if outline_col is not None:
        line2 = np.zeros((h * 2, w * 2), dtype=np.uint8)
        cv2.polylines(line2, [np.rint(poly * 2.0).astype(np.int32)], True, 255, 2, cv2.LINE_AA)
        edge = line2.reshape(h, 2, w, 2).mean(axis=(1, 3)) / 255.0
        rgb = (1.0 - 0.75 * edge[..., None]) * rgb + (0.75 * edge[..., None]) * np.asarray(outline_col, float)
        alpha = np.maximum(alpha, edge)
    dst = rgba.astype(np.float64)
    da = dst[..., 3:4] / 255.0
    sa = alpha[..., None]
    out_a = sa + da * (1.0 - sa)
    out_rgb = np.where(out_a > 1e-4, (rgb * sa + dst[..., :3] * da * (1.0 - sa)) / np.maximum(out_a, 1e-4), 0.0)
    rgba[..., :3] = np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(np.rint(out_a[..., 0] * 255.0), 0, 255).astype(np.uint8)


def _door_textures():
    """Canonical front, back and edge textures for the wooden door."""
    import cv2
    import numpy as np

    tw, th = 160, 300
    front = np.zeros((th, tw, 4), dtype=np.uint8)
    # Warm oak wood planks with vertical grain.
    yy, xx = np.mgrid[0:th, 0:tw]
    grain = (6.0 * np.sin(xx * 0.25) + 4.0 * np.sin(yy * 0.07 + xx * 0.15)).astype(np.float64)
    front[..., 0] = np.clip(146 + grain, 0, 255).astype(np.uint8)
    front[..., 1] = np.clip(92 + grain * 0.7, 0, 255).astype(np.uint8)
    front[..., 2] = np.clip(50 + grain * 0.4, 0, 255).astype(np.uint8)
    front[..., 3] = 255
    # Border stiles and recessed panels.
    cv2.rectangle(front, (0, 0), (tw - 1, th - 1), (72, 42, 22, 255), 4)
    for px in (40, 80, 120):
        cv2.line(front, (px, 6), (px, th - 7), (96, 58, 30, 255), 2)
    for y0, y1 in ((22, 134), (162, 274)):
        cv2.rectangle(front, (22, y0), (tw - 23, y1), (122, 74, 38, 255), -1)
        cv2.rectangle(front, (22, y0), (tw - 23, y1), (84, 48, 24, 255), 4)
        cv2.line(front, (24, y1 - 2), (tw - 25, y1 - 2), (176, 118, 68, 255), 3)
        cv2.line(front, (tw - 25, y0 + 2), (tw - 25, y1 - 2), (176, 118, 68, 255), 3)
    # Iron strap hinges on the left (hinge) edge.
    for hy in (58, 232):
        cv2.rectangle(front, (2, hy - 8), (44, hy + 8), (52, 56, 62, 255), -1)
        cv2.circle(front, (34, hy), 3, (112, 116, 122, 255), -1)
    # Brass round knob on the right (free) side.
    cv2.circle(front, (tw - 24, 152), 11, (164, 124, 38, 255), -1)
    cv2.circle(front, (tw - 27, 149), 4, (238, 206, 112, 255), -1)
    cv2.circle(front, (tw - 24, 152), 11, (86, 60, 18, 255), 2)

    # Back face: darker interior oak planks with cross-bracing and inner iron latch.
    back = np.zeros((th, tw, 4), dtype=np.uint8)
    back[..., 0] = np.clip(104 + grain * 0.8, 0, 255).astype(np.uint8)
    back[..., 1] = np.clip(66 + grain * 0.5, 0, 255).astype(np.uint8)
    back[..., 2] = np.clip(38 + grain * 0.3, 0, 255).astype(np.uint8)
    back[..., 3] = 255
    cv2.rectangle(back, (0, 0), (tw - 1, th - 1), (56, 34, 18, 255), 4)
    for px in (40, 80, 120):
        cv2.line(back, (px, 4), (px, th - 5), (72, 44, 22, 255), 2)
    for hy in (52, 240):
        cv2.rectangle(back, (8, hy - 14), (tw - 9, hy + 14), (86, 52, 28, 255), -1)
        cv2.rectangle(back, (8, hy - 14), (tw - 9, hy + 14), (54, 32, 16, 255), 2)
    cv2.line(back, (16, 66), (tw - 17, 226), (78, 46, 24, 255), 14)
    cv2.rectangle(back, (tw - 42, 144), (tw - 8, 160), (66, 70, 76, 255), -1)

    # Edge strip texture.
    ew = 24
    edge = np.zeros((th, ew, 4), dtype=np.uint8)
    edge[..., :3] = (118, 72, 38)
    edge[..., 3] = 255
    cv2.rectangle(edge, (0, 0), (ew - 1, th - 1), (68, 40, 20, 255), 2)
    cv2.rectangle(edge, (5, 140), (ew - 6, 164), (192, 152, 58, 255), -1)
    return front, back, edge


def _wheel_arm_texture(angle_rad: float):
    """Canonical 256x256 texture of one windmill arm + lattice sail rotated by `angle_rad` around (128, 128)."""
    import cv2
    import numpy as np

    S = 256
    tex = np.zeros((S, S, 4), dtype=np.uint8)
    # Build arm pointing along +X (from center 128 to 244), then rotate into slot.
    base = np.zeros((S, S, 4), dtype=np.uint8)
    # Main timber spar.
    cv2.rectangle(base, (128, 122), (242, 134), (112, 72, 40, 255), -1)
    cv2.rectangle(base, (128, 122), (242, 134), (62, 38, 20, 255), 2)
    # Cream canvas sail mounted beside the spar.
    cv2.rectangle(base, (152, 133), (236, 168), (236, 224, 198, 255), -1)
    cv2.rectangle(base, (152, 133), (236, 168), (104, 68, 38, 255), 3)
    # Wooden lattice ribs across the sail.
    for sx in (172, 194, 216):
        cv2.line(base, (sx, 134), (sx, 167), (124, 82, 46, 255), 2)
    cv2.line(base, (153, 150), (235, 150), (124, 82, 46, 255), 2)
    # Subtle fold shading on canvas.
    base[151:166, 154:234, :3] = np.clip(base[151:166, 154:234, :3].astype(np.int32) - 14, 0, 255).astype(np.uint8)
    # Rotate clockwise by angle_rad in texture coords (y down).
    deg = -math.degrees(angle_rad)  # OpenCV getRotationMatrix2D uses counter-clockwise positive
    M = cv2.getRotationMatrix2D((128.0, 128.0), deg, 1.0)
    f = base.astype(np.float32)
    a = f[..., 3:4] / 255.0
    pm = np.concatenate([f[..., :3] * a, f[..., 3:4]], axis=-1)
    rot = cv2.warpAffine(pm, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    ra = np.clip(rot[..., 3:4], 0.0, 255.0)
    rgb = np.where(ra > 0.5, np.clip(rot[..., :3] / np.maximum(ra / 255.0, 1e-4), 0.0, 255.0), 0.0)
    tex[..., :3] = np.rint(rgb).astype(np.uint8)
    tex[..., 3] = np.rint(ra[..., 0]).astype(np.uint8)
    return tex


def _wheel_hub_texture():
    import cv2
    import numpy as np

    S = 256
    tex = np.zeros((S, S, 4), dtype=np.uint8)
    cv2.circle(tex, (128, 128), 26, (94, 60, 34, 255), -1, cv2.LINE_AA)
    cv2.circle(tex, (128, 128), 26, (48, 30, 16, 255), 3, cv2.LINE_AA)
    cv2.circle(tex, (128, 128), 16, (72, 76, 82, 255), -1, cv2.LINE_AA)
    cv2.circle(tex, (128, 128), 16, (42, 44, 48, 255), 2, cv2.LINE_AA)
    cv2.circle(tex, (125, 125), 6, (152, 158, 166, 255), -1, cv2.LINE_AA)
    return tex


def _scene_layers(w: int, h: int, door_opening_uv):
    """Build sky, cobbled ground, interior room and stone mill wall with exact doorway cutout."""
    import cv2
    import numpy as np

    # 1. Sky
    sky = np.zeros((h, w, 4), dtype=np.uint8)
    yy = np.linspace(0.0, 1.0, h)[:, None]
    top = np.array([78.0, 138.0, 204.0])
    hor = np.array([228.0, 236.0, 240.0])
    grad = (1.0 - yy ** 0.85) * top + (yy ** 0.85) * hor
    sky[..., :3] = np.rint(grad[:, None, :]).astype(np.uint8)
    sky[..., 3] = 255
    for cx, cy, rx, ry in ((110, 44, 34, 12), (132, 40, 26, 11), (86, 46, 22, 9),
                           (310, 36, 30, 10), (332, 34, 22, 9), (288, 39, 18, 8)):
        _draw_ellipse(sky, cx, cy, rx, ry, (250, 250, 252), (222, 228, 236))

    # 2. Ground (cobbled courtyard from y=166 down to bottom).
    ground = np.zeros((h, w, 4), dtype=np.uint8)
    gy0 = 166
    gy = np.linspace(0.0, 1.0, h - gy0)[:, None]
    g_far = np.array([154.0, 142.0, 124.0])
    g_near = np.array([128.0, 116.0, 100.0])
    ground[gy0:, :, :3] = np.rint(((1.0 - gy) * g_far + gy * g_near)[:, None, :]).astype(np.uint8)
    ground[gy0:, :, 3] = 255
    # Subtle stone rows in perspective.
    y_cur = float(gy0 + 4)
    row_i = 0
    while y_cur < h:
        step_y = 6.0 + 0.08 * (y_cur - gy0)
        iy = int(round(y_cur))
        cv2.line(ground, (0, iy), (w - 1, iy), (98, 88, 76, 255), 1)
        step_x = int(round(16 + 0.14 * (y_cur - gy0)))
        off = (step_x // 2) if (row_i % 2) else 0
        for sx in range(off, w, max(8, step_x)):
            cv2.line(ground, (sx, iy), (sx, min(h - 1, int(round(y_cur + step_y)))), (104, 94, 82, 255), 1)
            tone = 8 if ((sx + row_i * 7) % 3 == 0) else (-6 if ((sx + row_i) % 5 == 0) else 0)
            y_end = min(h, int(round(y_cur + step_y)))
            x_end = min(w, sx + step_x - 1)
            if y_end > iy + 1 and x_end > sx + 1:
                patch = ground[iy + 1:y_end, sx + 1:x_end, :3].astype(np.int32) + tone
                ground[iy + 1:y_end, sx + 1:x_end, :3] = np.clip(patch, 0, 255).astype(np.uint8)
        y_cur += step_y
        row_i += 1

    # 3. Room interior (behind doorway opening, oversized slightly so edges tuck cleanly behind wall).
    room = np.zeros((h, w, 4), dtype=np.uint8)
    ox0, oy0 = int(math.floor(door_opening_uv[:, 0].min())) - 6, int(math.floor(door_opening_uv[:, 1].min())) - 6
    ox1, oy1 = int(math.ceil(door_opening_uv[:, 0].max())) + 6, int(math.ceil(door_opening_uv[:, 1].max())) + 6
    room[oy0:oy1, ox0:ox1, :3] = (62, 50, 42)
    room[oy0:oy1, ox0:ox1, 3] = 255
    # Warm sunlit floor & wooden shelf with a copper jug inside the room.
    floor_y = oy1 - 24
    room[floor_y:oy1, ox0:ox1, :3] = (92, 68, 46)
    for fy in range(floor_y, oy1, 6):
        cv2.line(room, (ox0, fy), (ox1, fy), (68, 48, 32, 255), 1)
    shelf_y = oy0 + 38
    cv2.rectangle(room, (ox0 + 10, shelf_y), (ox1 - 10, shelf_y + 5), (106, 72, 42, 255), -1)
    # Copper jug and small green bottle on the shelf.
    _draw_ellipse(room, ox0 + 26, shelf_y - 7, 6, 8, (186, 114, 62), (124, 68, 34), (62, 34, 18))
    cv2.rectangle(room, (ox0 + 38, shelf_y - 12), (ox0 + 45, shelf_y - 1), (78, 126, 94, 255), -1)
    cv2.rectangle(room, (ox0 + 48, shelf_y - 15), (ox0 + 54, shelf_y - 1), (144, 72, 58, 255), -1)
    # Hanging brass lantern at top of room.
    lx = (ox0 + ox1) / 2.0
    cv2.line(room, (int(round(lx)), oy0), (int(round(lx)), oy0 + 13), (48, 36, 26, 255), 2)
    _draw_ellipse(room, lx, oy0 + 17, 5.5, 6.5, (232, 198, 114), (196, 146, 62), (76, 52, 26))
    cv2.rectangle(room, (int(round(lx)) - 6, oy0 + 11), (int(round(lx)) + 6, oy0 + 14), (72, 50, 28, 255), -1)

    # 4. Stone mill wall on the left/center with terracotta roof overhang and doorway cutout.
    wall = np.zeros((h, w, 4), dtype=np.uint8)
    wx0, wx1, wy0, wy1 = 0, 244, 44, 188
    wall[wy0:wy1, wx0:wx1, :3] = (208, 194, 168)
    wall[wy0:wy1, wx0:wx1, 3] = 255
    # Subtle horizontal plaster/stone texture and corner quoins.
    for row_y in range(wy0 + 12, wy1, 16):
        cv2.line(wall, (wx0, row_y), (wx1 - 1, row_y), (186, 172, 146, 255), 1)
    for qi, qy in enumerate(range(wy0 + 4, wy1 - 10, 18)):
        qw = 22 if qi % 2 == 0 else 14
        cv2.rectangle(wall, (wx1 - qw, qy), (wx1 - 2, qy + 14), (178, 164, 140, 255), -1)
        cv2.rectangle(wall, (wx1 - qw, qy), (wx1 - 2, qy + 14), (144, 130, 108, 255), 1)
    # Horizontal timber beam across upper facade.
    cv2.rectangle(wall, (wx0, 70), (wx1 - 1, 78), (112, 76, 46, 255), -1)
    cv2.line(wall, (wx0, 78), (wx1 - 1, 78), (74, 48, 28, 255), 2)
    # Sloped terracotta roof overhang at top.
    roof_poly = [[0, 24], [256, 36], [254, 52], [0, 48]]
    _draw_poly(wall, roof_poly, (166, 78, 52), (134, 58, 38), (82, 34, 22))
    for rx in range(14, 250, 18):
        cv2.line(wall, (rx, 27 + rx // 22), (rx - 2, 48 + rx // 70), (112, 48, 32, 255), 2)
    # Dark timber door frame around the exact doorway opening.
    dx0, dy0 = int(round(door_opening_uv[:, 0].min())), int(round(door_opening_uv[:, 1].min()))
    dx1, dy1 = int(round(door_opening_uv[:, 0].max())), int(round(door_opening_uv[:, 1].max()))
    cv2.rectangle(wall, (dx0 - 6, dy0 - 6), (dx1 + 6, dy1 + 2), (96, 62, 36, 255), -1)
    cv2.rectangle(wall, (dx0 - 6, dy0 - 6), (dx1 + 6, dy1 + 2), (58, 36, 20, 255), 2)
    # Cut out the exact doorway opening (transparent alpha inside opening!).
    hole = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(hole, [np.rint(door_opening_uv).astype(np.int32)], 255)
    wall[hole > 0] = 0
    return sky, ground, room, wall


def _figure_and_pole(w: int, h: int):
    """Build Anna (figure in a forest-green belted coat) and the diagonal wooden pole crossing her twice."""
    import cv2
    import numpy as np

    # Anatomical anchor coordinates (Anna faces viewer: her right `_r` is viewer left, her left `_l` is viewer right).
    cx = 184.0
    sh_r, sh_l = (167.0, 122.0), (201.0, 122.0)
    hip_r, hip_l = (176.0, 160.0), (192.0, 160.0)
    neck_pt = (184.0, 108.0)
    head_c = (184.0, 91.0)
    elb_r = (156.0, 144.0)
    hand_r = (165.0, 166.0)   # right hand grips the lower pole in front of her hip
    elb_l = (211.0, 138.0)
    hand_l = (216.0, 157.0)   # left arm hangs cleanly over the upper pole so both hands show
    foot_r = (173.0, 224.0)
    foot_l = (196.0, 224.0)

    skin, skin_s, skin_o = (236, 196, 164), (208, 162, 130), (126, 86, 62)
    hair, hair_s, hair_o = (88, 54, 38), (58, 34, 22), (38, 22, 14)
    shirt, shirt_s, shirt_o = (232, 224, 206), (196, 186, 168), (108, 98, 86)
    pant, pant_s, pant_o = (64, 72, 88), (44, 50, 64), (26, 30, 38)
    boot, boot_s, boot_o = (88, 54, 34), (58, 34, 20), (34, 20, 12)
    coat, coat_s, coat_o = (56, 104, 74), (36, 72, 50), (20, 42, 30)
    pole_c, pole_s, pole_o = (168, 118, 66), (118, 76, 38), (64, 40, 18)

    layers = {}

    # Contact shadow on cobblestones (multiply blend).
    sh = np.zeros((h, w, 4), dtype=np.uint8)
    _draw_ellipse(sh, 184.0, 226.0, 34.0, 7.5, (148, 142, 138))
    layers["figure_shadow"] = sh

    # Hair back (behind neck/shoulders).
    hb = np.zeros((h, w, 4), dtype=np.uint8)
    _draw_ellipse(hb, 184.0, 99.0, 19.5, 22.0, hair, hair_s, hair_o)
    layers["anna_hair_back"] = hb

    # Legs (complete rounded thigh tops under the coat, plus leather boots).
    for side, hip, foot in (("r", hip_r, foot_r), ("l", hip_l, foot_l)):
        la = np.zeros((h, w, 4), dtype=np.uint8)
        knee = ((hip[0] + foot[0]) * 0.5, (hip[1] + foot[1]) * 0.52)
        _draw_capsule(la, (hip[0], hip[1] - 4.0), knee, 8.5, 7.2, pant, pant_s, pant_o)
        _draw_capsule(la, knee, (foot[0], foot[1] - 10.0), 7.0, 5.8, pant, pant_s, pant_o)
        _draw_capsule(la, (foot[0], foot[1] - 12.0), (foot[0], foot[1] - 1.0), 6.2, 6.0, boot, boot_s, boot_o)
        toe_dx = -5.5 if side == "r" else 5.5
        _draw_ellipse(la, foot[0] + toe_dx, foot[1] + 1.0, 7.5, 4.2, boot, boot_s, boot_o)
        layers[f"anna_leg_{side}"] = la

    # Trunk (complete cream undershirt + full neck rising behind chin).
    tr = np.zeros((h, w, 4), dtype=np.uint8)
    _draw_capsule(tr, (cx, 100.0), (cx, 120.0), 5.8, 6.4, skin, skin_s, skin_o)
    _draw_poly(tr, [[165, 118], [203, 118], [198, 166], [170, 166]], shirt, shirt_s, shirt_o)
    _draw_ellipse(tr, cx, 164.0, 15.0, 8.0, pant, pant_s, pant_o)
    layers["anna_trunk"] = tr

    # Coat tail (free-hanging skirt of coat below belt, bends cleanly with `bend`).
    ct = np.zeros((h, w, 4), dtype=np.uint8)
    _draw_poly(ct, [[169, 150], [199, 150], [208, 196], [160, 196]], coat, coat_s, coat_o)
    cv2.line(ct, (184, 152), (184, 195), (28, 56, 38, 255), 2)
    layers["coat_tail"] = ct

    # Coat trunk (complete buttoned coat torso with collar lapels and belt, fully painted behind pole).
    ctr = np.zeros((h, w, 4), dtype=np.uint8)
    _draw_poly(ctr, [[164, 116], [204, 116], [200, 157], [168, 157]], coat, coat_s, coat_o)
    _draw_poly(ctr, [[174, 115], [184, 128], [176, 130], [168, 117]], (74, 128, 92), coat, coat_o)
    _draw_poly(ctr, [[194, 115], [184, 128], [192, 130], [200, 117]], (74, 128, 92), coat, coat_o)
    cv2.line(ctr, (184, 128), (184, 156), (26, 52, 36, 255), 2)
    for by in (133, 141, 149):
        _draw_ellipse(ctr, 180.0, float(by), 2.1, 2.1, (226, 192, 92), (176, 136, 46))
    cv2.rectangle(ctr, (168, 150), (200, 156), (92, 56, 32, 255), -1)
    cv2.rectangle(ctr, (180, 149), (188, 157), (214, 176, 74, 255), 2)
    layers["coat_trunk"] = ctr

    # Arms (complete rounded shoulder ball + upper/lower arm + visible hand past the sleeve cuff).
    for side, sh_pt, elb_pt, hnd_pt in (
        ("r", sh_r, elb_r, hand_r),
        ("l", sh_l, elb_l, hand_l),
    ):
        arm = np.zeros((h, w, 4), dtype=np.uint8)
        _draw_capsule(arm, sh_pt, elb_pt, 6.0, 5.0, shirt, shirt_s, shirt_o)
        _draw_capsule(arm, elb_pt, hnd_pt, 4.8, 4.2, skin, skin_s, skin_o)
        _draw_ellipse(arm, hnd_pt[0], hnd_pt[1], 5.0, 4.6, skin, skin_s, skin_o)
        layers[f"anna_arm_{side}"] = arm

        # Matching coat sleeve borrowing the arm's exact shoulder joint, ending cleanly at wrist!
        slv = np.zeros((h, w, 4), dtype=np.uint8)
        cuff = (elb_pt[0] * 0.48 + hnd_pt[0] * 0.52, elb_pt[1] * 0.48 + hnd_pt[1] * 0.52)
        _draw_capsule(slv, sh_pt, elb_pt, 7.4, 6.4, coat, coat_s, coat_o)
        _draw_capsule(slv, elb_pt, cuff, 6.2, 5.6, coat, coat_s, coat_o)
        layers[f"coat_arm_{side}"] = slv

    # Head (clean illustrated face with complete forehead under hair_front).
    hd = np.zeros((h, w, 4), dtype=np.uint8)
    _draw_ellipse(hd, 170.0, 93.0, 3.0, 4.2, skin, skin_s, skin_o)
    _draw_ellipse(hd, 198.0, 93.0, 3.0, 4.2, skin, skin_s, skin_o)
    _draw_ellipse(hd, head_c[0], head_c[1], 13.8, 15.5, skin, skin_s, skin_o)
    # Soft rosy cheeks.
    _draw_ellipse(hd, 175.5, 96.5, 2.8, 1.8, (232, 166, 152))
    _draw_ellipse(hd, 192.5, 96.5, 2.8, 1.8, (232, 166, 152))
    # Anti-aliased eyes, brows, nose, warm smile.
    for ex in (178.5, 189.5):
        _draw_ellipse(hd, ex, 92.0, 2.8, 2.2, (248, 248, 250))
        _draw_ellipse(hd, ex, 92.0, 1.7, 1.8, (54, 78, 94))
        _draw_ellipse(hd, ex, 92.0, 0.9, 1.0, (22, 24, 28))
        _draw_ellipse(hd, ex - 0.6, 91.3, 0.6, 0.6, (255, 255, 255))
        _draw_capsule(hd, (ex - 2.6, 87.6), (ex + 2.6, 87.6), 0.7, 0.7, hair, hair_s, None)
    _draw_capsule(hd, (184.0, 93.5), (183.6, 96.8), 0.6, 0.6, (186, 140, 112), (168, 122, 96), None)
    cv2.ellipse(hd, (184, 99), (4, 2), 0, 15, 165, (158, 86, 74, 255), 1, cv2.LINE_AA)
    layers["anna_head"] = hd

    # Hair front (soft rounded bangs and side locks framing the face).
    hf = np.zeros((h, w, 4), dtype=np.uint8)
    _draw_ellipse(hf, 184.0, 80.5, 15.2, 8.8, hair, hair_s, hair_o)
    _draw_capsule(hf, (170.5, 81.0), (169.0, 95.0), 3.2, 1.8, hair, hair_s, hair_o)
    _draw_capsule(hf, (197.5, 81.0), (199.0, 95.0), 3.2, 1.8, hair, hair_s, hair_o)
    _draw_ellipse(hf, 178.0, 83.5, 5.5, 3.2, hair, hair_s)
    _draw_ellipse(hf, 190.0, 83.5, 5.5, 3.2, hair, hair_s)
    layers["anna_hair_front"] = hf

    # Diagonal wooden pole crossing Anna twice:
    # Runs straight through right hand (165, 166) and behind left sleeve (208, 134):
    # - `pole_front` (lower half, in front of coat_trunk / coat_tail / anna_leg_r, ending cleanly under coat_arm_l)
    # - `pole_back` (upper half, tucked behind coat_arm_l / anna_arm_l and emerging cleanly above her left shoulder)
    p_bot = (128.0, 224.0)
    p_top = (242.0, 82.0)
    dx, dy = p_top[0] - p_bot[0], p_top[1] - p_bot[1]
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    # Place the stratum split right behind the center of her left arm/sleeve (t ~ 0.66 along pole) -> invisible at rest!
    t_split = 0.66
    p_mid = (p_bot[0] + t_split * dx, p_bot[1] + t_split * dy)
    pf = np.zeros((h, w, 4), dtype=np.uint8)
    _draw_capsule(pf, p_bot, (p_mid[0] - 2.0 * ux, p_mid[1] - 2.0 * uy), 3.6, 3.6, pole_c, pole_s, pole_o, closed_end=False)
    _draw_capsule(pf, p_bot, (p_bot[0] + 8.0 * ux, p_bot[1] + 8.0 * uy), 3.8, 3.8, (186, 152, 68), (124, 96, 38), (72, 52, 20))
    layers["pole_front"] = pf

    pb = np.zeros((h, w, 4), dtype=np.uint8)
    _draw_capsule(pb, (p_mid[0] - 8.0 * ux, p_mid[1] - 8.0 * uy), p_top, 3.6, 3.6, pole_c, pole_s, pole_o, closed_start=False)
    _draw_capsule(pb, (p_top[0] - 8.0 * ux, p_top[1] - 8.0 * uy), p_top, 3.8, 3.8, (186, 152, 68), (124, 96, 38), (72, 52, 20))
    layers["pole_back"] = pb

    anchors = {"sh_r": sh_r, "sh_l": sh_l, "hip_r": hip_r, "hip_l": hip_l, "neck": neck_pt,
               "hand_r": hand_r, "hand_l": hand_l, "p_bot": p_bot, "p_mid": p_mid, "p_top": p_top}
    return layers, anchors


def build(size=(384, 256)):
    """Build the exact fixture `(LayerSet, source_rgba, truth)`."""
    import numpy as np
    import layerset

    w, h = int(size[0]), int(size[1])
    if (w, h) != (384, 256):
        raise ValueError("layer_fixture currently builds at 384x256")
    focal_px = 420.0
    K = _K(w, h, focal_px)

    # -- Exact 3D door geometry (hinged on left jamb, ajar 35 deg towards viewer) --
    door_L0, door_L1 = 0.90, 0.48
    door_t0 = np.array([-1.35, -0.35, 4.0], dtype=np.float64)
    door_r1 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    rest_open = math.radians(35.0)
    door_r2_closed = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    door_n_closed = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    door_r2 = math.cos(rest_open) * door_r2_closed + math.sin(rest_open) * door_n_closed
    door_n_view = -math.sin(rest_open) * door_r2_closed + math.cos(rest_open) * door_n_closed

    def project_door(angle_deg: float):
        th = math.radians(angle_deg)
        r2_t = math.cos(th) * door_r2 + math.sin(th) * door_n_view
        n_t = math.cos(th) * door_n_view - math.sin(th) * door_r2
        c3 = np.array([
            door_t0,
            door_t0 + door_L0 * door_r1,
            door_t0 + door_L0 * door_r1 + door_L1 * r2_t,
            door_t0 + door_L1 * r2_t,
        ])
        center = door_t0 + 0.5 * door_L0 * door_r1 + 0.5 * door_L1 * r2_t
        dot = float(np.dot(n_t, center) / np.linalg.norm(center))
        side = "front" if dot < -1e-4 else ("back" if dot > 1e-4 else "edge")
        return _project_3d(c3, K), side

    door_open_uv, _ = project_door(0.0)
    door_closed_uv, _ = project_door(-35.0)
    door_front_tex, door_back_tex, door_edge_tex = _door_textures()
    tw, th_tex = door_front_tex.shape[1], door_front_tex.shape[0]
    door_src = np.array([[0.0, 0.0], [0.0, th_tex - 1.0], [tw - 1.0, th_tex - 1.0], [tw - 1.0, 0.0]], dtype=np.float64)
    door_rgba = _warp_rgba(door_front_tex, door_src, door_open_uv, w, h)
    door_back_rgba = _warp_rgba(door_back_tex, door_src, door_open_uv, w, h)
    # Narrow 4-px edge strip along the free edge at rest.
    edge_dst = np.array([
        door_open_uv[3],
        door_open_uv[2],
        door_open_uv[2] + np.array([4.0, 0.0]),
        door_open_uv[3] + np.array([4.0, 0.0]),
    ], dtype=np.float64)
    ew = door_edge_tex.shape[1]
    edge_src = np.array([[0.0, 0.0], [0.0, th_tex - 1.0], [ew - 1.0, th_tex - 1.0], [ew - 1.0, 0.0]], dtype=np.float64)
    door_edge_rgba = _warp_rgba(door_edge_tex, edge_src, edge_dst, w, h)

    # -- Exact 3D tilted four-armed wheel geometry (yaw 34 deg, pitch 14 deg) --
    wheel_center = np.array([1.06, -0.18, 4.15], dtype=np.float64)
    wheel_R = 0.62
    yaw, pitch = math.radians(34.0), math.radians(14.0)
    Ry = np.array([[math.cos(yaw), 0.0, math.sin(yaw)], [0.0, 1.0, 0.0], [-math.sin(yaw), 0.0, math.cos(yaw)]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(pitch), -math.sin(pitch)], [0.0, math.sin(pitch), math.cos(pitch)]])
    R_wheel = Rx @ Ry
    w_u = R_wheel[:, 0]  # local +x on wheel plane
    w_v = R_wheel[:, 1]  # local +y on wheel plane
    w_t0 = wheel_center - wheel_R * w_u - wheel_R * w_v

    def project_wheel(angle_deg: float):
        """Exact 3D projection of the 4 wheel plane corners rotated clockwise by `angle_deg` as seen."""
        th = math.radians(angle_deg)
        ct, st = math.cos(th), math.sin(th)
        local = np.array([[-wheel_R, -wheel_R], [wheel_R, -wheel_R], [wheel_R, wheel_R], [-wheel_R, wheel_R]])
        pts = []
        for lx, ly in local:
            rx = ct * lx - st * ly
            ry = st * lx + ct * ly
            pts.append(wheel_center + rx * w_u + ry * w_v)
        return _project_3d(np.array(pts), K)

    wheel_quad_uv = project_wheel(0.0)
    wheel_hub_uv = _project_3d(wheel_center[None, :], K)[0]
    tex_quad = np.array([[0.0, 0.0], [255.0, 0.0], [255.0, 255.0], [0.0, 255.0]], dtype=np.float64)
    wheel_hub_rgba = _warp_rgba(_wheel_hub_texture(), tex_quad, wheel_quad_uv, w, h)
    base_arm_angle = math.radians(22.0)
    wheel_arms_rgba = [
        _warp_rgba(_wheel_arm_texture(base_arm_angle + k * math.pi / 2.0), tex_quad, wheel_quad_uv, w, h)
        for k in range(4)
    ]

    # Timber support post behind the tilted wheel.
    wheel_post = np.zeros((h, w, 4), dtype=np.uint8)
    hx, hy = float(wheel_hub_uv[0]), float(wheel_hub_uv[1])
    _draw_poly(wheel_post, [[hx - 7, hy - 8], [hx + 9, hy - 8], [hx + 16, 198], [hx - 14, 198]],
               (124, 84, 50), (92, 60, 34), (56, 36, 20))
    _draw_poly(wheel_post, [[hx - 20, 188], [hx + 22, 188], [hx + 24, 202], [hx - 22, 202]],
               (108, 72, 42), (78, 50, 28), (48, 30, 16))

    # Scene & figure layers.
    sky, ground, room, wall = _scene_layers(w, h, door_closed_uv)
    fig, anchors = _figure_and_pole(w, h)

    # Exact plane depths for door and wheel (normalized to scene z_near=2.0, z_far=6.0).
    H_door = _homography(np.array([[0.0, 0.0], [door_L0, 0.0], [door_L0, door_L1], [0.0, door_L1]]), door_open_uv)
    door_depth_u16 = _depth_plane(H_door, door_r1, door_r2, door_t0, K, w, h, 2.0, 6.0)
    H_wheel = _homography(np.array([[0.0, 0.0], [2 * wheel_R, 0.0], [2 * wheel_R, 2 * wheel_R], [0.0, 2 * wheel_R]]), wheel_quad_uv)
    wheel_depth_u16 = _depth_plane(H_wheel, w_u, w_v, w_t0, K, w, h, 2.0, 6.0)

    def _d_range(du16, alpha):
        m = alpha > 0
        if not m.any():
            return [0.0, 0.0]
        vals = du16[m].astype(np.float64) / 65535.0
        return [round(float(vals.min()), 4), round(float(vals.max()), 4)]

    # Ground depth ramps smoothly from far horizon (0.18) to near bottom edge (0.58).
    gy = np.linspace(0.18, 0.58, h)[:, None]
    ground_depth_u16 = np.broadcast_to(np.rint(gy * 65535.0).astype(np.uint16), (h, w)).copy()

    # Assemble LayerSet back-to-front.
    ls = layerset.LayerSet(w, h, profile="scene", source={"name": "layer_fixture"})
    # (name, rgba, group, role, side, visible, blend, depth_u16)
    specs = [
        ("sky", sky, (), "background", None, True, "normal", _flat_depth(0.05, w, h)),
        ("ground", ground, (), "background", None, True, "normal", ground_depth_u16),
        ("room_interior", room, (), "background", None, True, "normal", _flat_depth(0.28, w, h)),
        ("wall", wall, (), "background", None, True, "normal", _flat_depth(0.42, w, h)),
        ("door", door_rgba, ("doorway",), "element", None, True, "normal", door_depth_u16),
        ("door_back", door_back_rgba, ("doorway",), "element", None, False, "normal", door_depth_u16),
        ("door_edge", door_edge_rgba, ("doorway",), "element", None, False, "normal", door_depth_u16),
        ("wheel_post", wheel_post, ("wheel",), "element", None, True, "normal", _flat_depth(0.45, w, h)),
        ("wheel_arm_1", wheel_arms_rgba[0], ("wheel",), "part", None, True, "normal", wheel_depth_u16),
        ("wheel_arm_2", wheel_arms_rgba[1], ("wheel",), "part", None, True, "normal", wheel_depth_u16),
        ("wheel_arm_3", wheel_arms_rgba[2], ("wheel",), "part", None, True, "normal", wheel_depth_u16),
        ("wheel_arm_4", wheel_arms_rgba[3], ("wheel",), "part", None, True, "normal", wheel_depth_u16),
        ("wheel_hub", wheel_hub_rgba, ("wheel",), "part", None, True, "normal", wheel_depth_u16),
        ("figure_shadow", fig["figure_shadow"], ("anna",), "shadow", None, True, "multiply", _flat_depth(0.56, w, h)),
        ("anna_hair_back", fig["anna_hair_back"], ("anna",), "part", None, True, "normal", _flat_depth(0.66, w, h)),
        ("anna_leg_r", fig["anna_leg_r"], ("anna",), "part", "r", True, "normal", _flat_depth(0.68, w, h)),
        ("anna_leg_l", fig["anna_leg_l"], ("anna",), "part", "l", True, "normal", _flat_depth(0.68, w, h)),
        ("anna_trunk", fig["anna_trunk"], ("anna",), "part", None, True, "normal", _flat_depth(0.70, w, h)),
        ("coat_tail", fig["coat_tail"], ("coat",), "part", None, True, "normal", _flat_depth(0.72, w, h)),
        ("coat_trunk", fig["coat_trunk"], ("coat",), "part", None, True, "normal", _flat_depth(0.74, w, h)),
        ("pole_back", fig["pole_back"], ("pole",), "part", None, True, "normal", _flat_depth(0.75, w, h)),
        ("anna_arm_r", fig["anna_arm_r"], ("anna",), "part", "r", True, "normal", _flat_depth(0.76, w, h)),
        ("coat_arm_r", fig["coat_arm_r"], ("coat",), "part", "r", True, "normal", _flat_depth(0.78, w, h)),
        ("pole_front", fig["pole_front"], ("pole",), "part", None, True, "normal", _flat_depth(0.80, w, h)),
        ("anna_arm_l", fig["anna_arm_l"], ("anna",), "part", "l", True, "normal", _flat_depth(0.81, w, h)),
        ("coat_arm_l", fig["coat_arm_l"], ("coat",), "part", "l", True, "normal", _flat_depth(0.82, w, h)),
        ("anna_head", fig["anna_head"], ("anna",), "part", None, True, "normal", _flat_depth(0.84, w, h)),
        ("anna_hair_front", fig["anna_hair_front"], ("anna",), "part", None, True, "normal", _flat_depth(0.86, w, h)),
    ]
    for name, rgba, grp, role, side, vis, blend, du16 in specs:
        ls.add(name, layerset.bleed_colour(rgba, 2), group=grp, role=role, side=side, visible=vis, blend=blend, depth=du16)

    # Mark true hidden pixels in `made` and `ways` (hidden faces count as hidden at rest).
    hidden = ls.hidden_masks()
    truth_way = [{"way": "truth", "engine": "fixture", "seed": 0, "why": "true hidden pixels"}]
    for la in ls.ordered():
        hid = (la.alpha > 0) if not la.visible else (hidden[la.name] & (la.alpha > 0))
        if hid.any():
            la.made = hid.astype(np.uint8)
            la.completed = hid
            la.ways = [dict(truth_way[0])]

    # Build the semantic tree (`artpipe.parttree/1`).
    def _box(name):
        return ls.get(name).bbox()

    def _area(name):
        return int((ls.get(name).alpha >= 128).sum())

    def _dep(name):
        la = ls.get(name)
        return _d_range(la.depth, la.alpha)

    arm_names = ["wheel_arm_1", "wheel_arm_2", "wheel_arm_3", "wheel_arm_4"]
    wheel_plane = [[round(float(x), 4), round(float(y), 4)] for x, y in wheel_quad_uv]
    door_plane = [[round(float(x), 4), round(float(y), 4)] for x, y in door_open_uv]

    parts = [
        {"name": "sky", "say": "afternoon sky with soft clouds", "role": "scene", "parent": None,
         "depth": _dep("sky"), "box": _box("sky"), "area": _area("sky")},
        {"name": "ground", "say": "cobbled courtyard ground", "role": "scene", "parent": None,
         "depth": _dep("ground"), "box": _box("ground"), "area": _area("ground")},
        {"name": "room_interior", "say": "workshop room seen behind the doorway", "role": "scene", "parent": None,
         "depth": _dep("room_interior"), "box": _box("room_interior"), "area": _area("room_interior")},
        {"name": "wall", "say": "stone mill wall with open doorway and tiled roof", "role": "scene", "parent": None,
         "depth": _dep("wall"), "box": _box("wall"), "area": _area("wall")},
        {"name": "door", "say": "oak paneled door ajar on left hinge", "role": "object", "parent": "wall",
         "depth": _dep("door"), "box": _box("door"), "area": _area("door"),
         "faces": {"back": "door_back", "edge": "door_edge", "thick": 4},
         "motion": {"kind": "hinge", "range": [-35, 115], "plane": door_plane, "size": [door_L0, door_L1]}},
        {"name": "wheel", "say": "four-armed windmill wheel seen at an angle", "role": "object", "parent": None},
        {"name": "wheel_post", "say": "timber post carrying the wheel", "role": "object", "of": "wheel", "parent": None,
         "depth": _dep("wheel_post"), "box": _box("wheel_post"), "area": _area("wheel_post")},
        {"name": "wheel_hub", "say": "wooden wheel hub and axle", "role": "object", "of": "wheel", "parent": "wheel_post",
         "depth": _dep("wheel_hub"), "box": _box("wheel_hub"), "area": _area("wheel_hub"),
         "joint": {"x": round(float(wheel_hub_uv[0]), 4), "y": round(float(wheel_hub_uv[1]), 4), "half": 10.0, "by": "caller", "sure": 1.0},
         "motion": {"kind": "turn", "range": [-180, 180], "plane": wheel_plane, "size": [1.0, 1.0]}},
        *[
            {"name": an, "say": f"windmill sail arm {k + 1}", "role": "object", "of": "wheel", "parent": "wheel_hub",
             "depth": _dep(an), "box": _box(an), "area": _area(an),
             "twins": {"names": arm_names, "step": 90}}
            for k, an in enumerate(arm_names)
        ],
        {"name": "anna", "say": "standing adult figure in a green coat", "role": "character", "parent": None},
        {"name": "coat", "say": "belted forest-green coat", "role": "clothing", "of": "anna", "parent": "anna_trunk"},
        {"name": "pole", "say": "wooden staff crossing the figure twice", "role": "item", "parent": "anna_arm_r",
         "held_by": ["anna_arm_r", "anna_arm_l"]},
        {"name": "figure_shadow", "say": "contact shadow cast on cobblestones", "role": "shadow", "of": "anna", "parent": None,
         "depth": _dep("figure_shadow"), "box": _box("figure_shadow"), "area": _area("figure_shadow")},
        {"name": "anna_hair_back", "say": "back hair behind neck and shoulders", "role": "character", "of": "anna",
         "parent": "anna_head", "stratum": "back", "stratum_of": "anna_hair",
         "depth": _dep("anna_hair_back"), "box": _box("anna_hair_back"), "area": _area("anna_hair_back")},
        {"name": "anna_leg_r", "say": "figure right leg and boot", "role": "character", "of": "anna",
         "parent": "anna_trunk", "side": "r",
         "depth": _dep("anna_leg_r"), "box": _box("anna_leg_r"), "area": _area("anna_leg_r"),
         "joint": {"x": anchors["hip_r"][0], "y": anchors["hip_r"][1], "half": 8.0, "by": "pose", "sure": 1.0},
         "motion": {"kind": "turn", "range": [-25, 30]}},
        {"name": "anna_leg_l", "say": "figure left leg and boot", "role": "character", "of": "anna",
         "parent": "anna_trunk", "side": "l",
         "depth": _dep("anna_leg_l"), "box": _box("anna_leg_l"), "area": _area("anna_leg_l"),
         "joint": {"x": anchors["hip_l"][0], "y": anchors["hip_l"][1], "half": 8.0, "by": "pose", "sure": 1.0},
         "motion": {"kind": "turn", "range": [-30, 25]}},
        {"name": "anna_trunk", "say": "figure torso and neck", "role": "character", "of": "anna", "parent": None,
         "depth": _dep("anna_trunk"), "box": _box("anna_trunk"), "area": _area("anna_trunk")},
        {"name": "coat_tail", "say": "lower skirt of the green coat", "role": "clothing", "of": "coat",
         "parent": "anna_trunk", "over": ["anna_leg_r", "anna_leg_l"], "binding": "soft",
         "depth": _dep("coat_tail"), "box": _box("coat_tail"), "area": _area("coat_tail"),
         "motion": {"kind": "bend", "range": [-20, 20], "line": [[184.0, 152.0], [184.0, 194.0]], "blend": 14.0}},
        {"name": "coat_trunk", "say": "buttoned torso of the green coat", "role": "clothing", "of": "coat",
         "parent": "anna_trunk", "over": ["anna_trunk"], "binding": "soft",
         "depth": _dep("coat_trunk"), "box": _box("coat_trunk"), "area": _area("coat_trunk")},
        {"name": "pole_back", "say": "upper half of the pole behind the left arm", "role": "item", "of": "pole",
         "parent": "anna_arm_r", "stratum": "back", "stratum_of": "pole",
         "depth": _dep("pole_back"), "box": _box("pole_back"), "area": _area("pole_back")},
        {"name": "anna_arm_r", "say": "figure right arm and hand", "role": "character", "of": "anna",
         "parent": "anna_trunk", "side": "r",
         "depth": _dep("anna_arm_r"), "box": _box("anna_arm_r"), "area": _area("anna_arm_r"),
         "joint": {"x": anchors["sh_r"][0], "y": anchors["sh_r"][1], "half": 6.5, "by": "pose", "sure": 1.0},
         "motion": {"kind": "turn", "range": [-40, 40]}},
        {"name": "coat_arm_r", "say": "right sleeve of the green coat", "role": "clothing", "of": "coat",
         "parent": "anna_arm_r", "side": "r", "over": ["anna_arm_r"], "binding": "soft",
         "depth": _dep("coat_arm_r"), "box": _box("coat_arm_r"), "area": _area("coat_arm_r"),
         "joint": {"x": anchors["sh_r"][0], "y": anchors["sh_r"][1], "half": 7.5, "by": "pose", "sure": 1.0}},
        {"name": "pole_front", "say": "lower half of the pole in front of the coat", "role": "item", "of": "pole",
         "parent": "anna_arm_r", "stratum": "front", "stratum_of": "pole",
         "depth": _dep("pole_front"), "box": _box("pole_front"), "area": _area("pole_front")},
        {"name": "anna_arm_l", "say": "figure left arm and hand", "role": "character", "of": "anna",
         "parent": "anna_trunk", "side": "l",
         "depth": _dep("anna_arm_l"), "box": _box("anna_arm_l"), "area": _area("anna_arm_l"),
         "joint": {"x": anchors["sh_l"][0], "y": anchors["sh_l"][1], "half": 6.5, "by": "pose", "sure": 1.0},
         "motion": {"kind": "turn", "range": [-40, 40]}},
        {"name": "coat_arm_l", "say": "left sleeve of the green coat", "role": "clothing", "of": "coat",
         "parent": "anna_arm_l", "side": "l", "over": ["anna_arm_l"], "binding": "soft",
         "depth": _dep("coat_arm_l"), "box": _box("coat_arm_l"), "area": _area("coat_arm_l"),
         "joint": {"x": anchors["sh_l"][0], "y": anchors["sh_l"][1], "half": 7.5, "by": "pose", "sure": 1.0}},
        {"name": "anna_head", "say": "figure head and face", "role": "character", "of": "anna",
         "parent": "anna_trunk",
         "depth": _dep("anna_head"), "box": _box("anna_head"), "area": _area("anna_head"),
         "joint": {"x": anchors["neck"][0], "y": anchors["neck"][1], "half": 6.5, "by": "pose", "sure": 1.0},
         "motion": {"kind": "turn", "range": [-20, 20]}},
        {"name": "anna_hair_front", "say": "front bangs and side hair", "role": "character", "of": "anna",
         "parent": "anna_head", "stratum": "front", "stratum_of": "anna_hair",
         "depth": _dep("anna_hair_front"), "box": _box("anna_hair_front"), "area": _area("anna_hair_front")},
    ]
    orders = [
        {"front": "wall", "behind": "room_interior", "at": [46, 86, 106, 190], "by": "caller", "sure": 1.0},
        {"front": "door", "behind": "wall", "at": [48, 86, 90, 192], "by": "caller", "sure": 1.0},
        {"front": "wheel_hub", "behind": "wheel_arm_1", "at": [280, 94, 314, 126], "by": "caller", "sure": 1.0},
        {"front": "wheel_arm_1", "behind": "wheel_post", "at": [284, 96, 316, 198], "by": "caller", "sure": 1.0},
        {"front": "pole_front", "behind": "coat_trunk", "at": [164, 140, 196, 165], "by": "caller", "sure": 1.0},
        {"front": "pole_front", "behind": "coat_tail", "at": [158, 152, 186, 196], "by": "caller", "sure": 1.0},
        {"front": "coat_arm_l", "behind": "pole_back", "at": [196, 118, 220, 148], "by": "caller", "sure": 1.0},
        {"front": "anna_arm_l", "behind": "pole_back", "at": [196, 118, 220, 148], "by": "caller", "sure": 1.0},
    ]
    tree = {
        "schema": "artpipe.parttree/1",
        "width": w,
        "height": h,
        "camera": {"focal_px": focal_px, "by": "caller"},
        "picture": [0, 0, w, h],
        "parts": parts,
        "orders": orders,
        "questions": [],
    }
    ls.tree = tree
    source = ls.composite()

    # Visible element rows for discovery/apply/build consumers.
    vis_masks = ls.visible_masks()
    rows = []
    for la in ls.ordered():
        if not la.visible:
            continue
        vm = vis_masks[la.name].astype(np.float32)
        rows.append({"name": la.name, "role": la.role, "side": la.side, "mask": vm,
                     "box": la.bbox(), "area": int((vm > 0.5).sum()), "source": "fixture"})

    truth = {
        "rows": rows,
        "camera": {"focal_px": focal_px, "width": w, "height": h, "K": K},
        "door_3d": {"project": project_door, "opening_uv": door_closed_uv, "rest_uv": door_open_uv,
                    "rest_open_deg": 35.0, "size": [door_L0, door_L1]},
        "wheel_3d": {"project": project_wheel, "rest_uv": wheel_quad_uv, "hub_uv": wheel_hub_uv, "radius": wheel_R},
    }
    return ls, source, truth


def write(dest, size=(384, 256)) -> Path:
    """Save the fixture stack, tree, depth maps, made masks and `source.png` into `dest`."""
    from PIL import Image

    dest = Path(dest)
    ls, source, _ = build(size=size)
    path = ls.save(dest)
    Image.fromarray(source, "RGBA").save(dest / "source.png")
    return path
