"""Plain grey pictures of a mesh on the processor: z-buffer in numpy, smooth normals."""

import numpy as np


def normals(x, tris):
    f = np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]])
    n = np.zeros_like(x)
    for k in range(3):
        for c in range(3):
            n[:, c] += np.bincount(tris[:, k], f[:, c], len(x))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def through(camera, angle):
    """The one camera of a sheet: distance_m, height_m and per angle focal_pixels, axis_column, middle_row, turn, tilt_down_degrees."""
    v = camera["views"][str(int(angle))]
    return (
        camera["distance_m"],
        camera["height_m"],
        v["focal_pixels"],
        v["axis_column"],
        v["middle_row"],
        v["turn"],
        v["tilt_down_degrees"],
    )


def sample(chart, spot):
    """Colours of a picture at places between 0 and 1, blended between its points."""
    h, w = chart.shape[:2]
    p = np.clip(spot * [w, h] - 0.5, 0, [w - 1, h - 1])
    low = np.minimum(p.astype(int), [w - 2, h - 2])
    fx, fy = (p - low).T[:, :, None]
    x, y = low.T
    return (
        chart[y, x] * (1 - fx) * (1 - fy)
        + chart[y, x + 1] * fx * (1 - fy)
        + chart[y + 1, x] * (1 - fx) * fy
        + chart[y + 1, x + 1] * fx * fy
    )


def fit(x, camera, size, edge=12):
    """The same camera, drawn smaller when a pose would leave the picture."""
    far, high, focal, column, row, yaw, tilt = camera
    a, p = np.radians(yaw), np.radians(tilt)
    across, up, near = (
        x @ [np.cos(a), 0, -np.sin(a)],
        x[:, 1] - high,
        far - x @ [np.sin(a), 0, np.cos(a)],
    )
    depth = near * np.cos(p) - up * np.sin(p)
    mid = np.array(size) / 2
    seen = (
        np.c_[
            column + focal * across / depth,
            row - focal * (up * np.cos(p) + near * np.sin(p)) / depth,
        ]
        - mid
    )
    k = min(1.0, float(((mid - edge) / np.abs(seen).max(0)).min()))
    return (
        far,
        high,
        focal * k,
        mid[0] + (column - mid[0]) * k,
        mid[1] + (row - mid[1]) * k,
        yaw,
        tilt,
    )


def picture(
    x,
    tris,
    size,
    centre=None,
    span=None,
    yaw=0.0,
    colour=None,
    ss=2,
    both=None,
    camera=None,
    paint=None,
):
    """size = (w, h); span = height of the picture in metres; yaw as the drawings' angle: 90 shows the left side of the picture's figure.
    paint: (picture per triangle or -1, its corners in the pictures, the pictures)."""
    w, h = size[0] * ss, size[1] * ss
    far = high = focal = column = row = tilt = 0.0
    if camera:
        far, high, focal, column, row, yaw, tilt = camera
    a, p = np.radians(yaw), np.radians(tilt)
    R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    if camera:
        q = x @ R.T - [0, high, 0]
        depth = (far - q[:, 2]) * np.cos(p) - q[:, 1] * np.sin(p)
        lift = q[:, 1] * np.cos(p) + (far - q[:, 2]) * np.sin(p)
        s = np.c_[
            (column + focal * q[:, 0] / depth) * ss,
            (row - focal * lift / depth) * ss,
            -depth,
        ]
    else:
        q = (x - centre) @ R.T
        k = h / span
        s = np.c_[w / 2 + q[:, 0] * k, h / 2 - q[:, 1] * k, q[:, 2]]
    face_n = (
        np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]) @ R.T
    )
    face_n /= np.maximum(np.linalg.norm(face_n, axis=1, keepdims=True), 1e-12)
    n = normals(x, tris) @ R.T
    img = np.full((h * w, 3), 238, np.float32)
    np.full(h * w, -1e9)
    t = s[tris]
    lo = np.floor(t[:, :, :2].min(1)).astype(int)
    hi = np.ceil(t[:, :, :2].max(1)).astype(int)
    ok = (hi[:, 0] > 0) & (hi[:, 1] > 0) & (lo[:, 0] < w) & (lo[:, 1] < h)
    area = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (
        t[:, 2, 0] - t[:, 0, 0]
    ) * (t[:, 1, 1] - t[:, 0, 1])
    ok &= np.abs(area) > 1e-9
    if both is not None:  # closed skin hides its own far side
        ok &= both[tris[:, 0]] | (area < 0)
    box = (hi - lo).max(1) + 1
    keyL = np.array([-0.45, 0.55, 0.7])
    keyL /= np.linalg.norm(keyL)
    fillL = np.array([0.8, 0.1, 0.35])
    fillL /= np.linalg.norm(fillL)
    base = np.full((len(x), 3), 172.0) if colour is None else colour
    I, Z, C = [], [], []
    for c in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        e = np.flatnonzero(ok & (box <= c) & (box > (c // 2 if c > 4 else 0)))
        if not len(e):
            continue
        gx, gy = np.meshgrid(np.arange(c), np.arange(c))
        gx, gy = gx.ravel(), gy.ravel()
        for part in np.array_split(e, max(1, len(e) * c * c // 4_000_000 + 1)):
            px = lo[part, 0, None] + gx
            py = lo[part, 1, None] + gy
            T = t[part]
            ar = area[part, None]
            fx, fy = px + 0.5, py + 0.5
            b1 = (
                (fx - T[:, 0, 0, None]) * (T[:, 2, 1, None] - T[:, 0, 1, None])
                - (T[:, 2, 0, None] - T[:, 0, 0, None]) * (fy - T[:, 0, 1, None])
            ) / ar
            b2 = (
                (T[:, 1, 0, None] - T[:, 0, 0, None]) * (fy - T[:, 0, 1, None])
                - (fx - T[:, 0, 0, None]) * (T[:, 1, 1, None] - T[:, 0, 1, None])
            ) / ar
            b0 = 1 - b1 - b2
            m = (
                (b0 >= -1e-6)
                & (b1 >= -1e-6)
                & (b2 >= -1e-6)
                & (px >= 0)
                & (py >= 0)
                & (px < w)
                & (py < h)
            )
            r, _ = np.nonzero(m)
            B = np.stack([b0[m], b1[m], b2[m]], 1)
            V = tris[part][r]
            I.append(py[m] * w + px[m])
            Z.append((B * T[r][:, :, 2]).sum(1))
            nn = np.einsum("nk,nkc->nc", B, n[V])
            nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
            if (
                both is not None
            ):  # teeth and tongue: plain faces, a smooth shade would bend round their sharp edges
                flat = both[V[:, 0]]
                nn[flat] = face_n[part][r[flat]]
                flip = both[V[:, 0]] & (nn[:, 2] < 0)
                nn[flip] *= -1
            inside = nn[:, 2] < -0.15
            lum = (
                0.30
                + 0.62 * np.clip(nn @ keyL, 0, 1)
                + 0.22 * np.clip(nn @ fillL, 0, 1)
            )
            col = np.einsum("nk,nkc->nc", B, base[V])
            for k, chart in enumerate(paint[2] if paint else ()):
                here = np.flatnonzero(paint[0][part][r] == k)
                if len(here):
                    spot = np.einsum("nk,nkc->nc", B[here], paint[1][part[r[here]]])
                    col[here] = sample(chart, spot)
            col *= lum[:, None] * 1.15
            if both is None:
                col[inside] = (90, 60, 200)  # the wrong side of an open sheet
            C.append(col)
    I, Z, C = np.concatenate(I), np.concatenate(Z), np.concatenate(C)
    o = np.argsort(Z)
    img[I[o]] = C[o]
    return np.clip(
        img.reshape(h, w, 3).reshape(size[1], ss, size[0], ss, 3).mean((1, 3)), 0, 255
    ).astype(np.uint8)
