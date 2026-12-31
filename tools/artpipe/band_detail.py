"""Measure belt details on the exposed front drawing in original sheet pixels."""

from pathlib import Path

import cv2 as cv
import numpy as np
from scipy import ndimage as nd


from band_edges import runs, visible_waist, swatch


def waist(image, pixels_per_metre):
    rgb = image[:, :, :3]
    mask = image[:, :, 3] > 127
    x, y, w, width = visible_waist(image)
    pitch = 1000 / pixels_per_metre
    path = np.column_stack((x, nd.median_filter(y, 7))).round().astype(int)
    centre = float(np.median(y))
    result = dict(
        width_mm=round(width * pitch, 1),
        path=path[::4].tolist(),
        row=centre,
        keepers=[],
        holes=[],
        open=[],
        count=1,
        order=[0],
    )
    h, s, v = cv.split(cv.cvtColor(rgb, cv.COLOR_RGB2HSV))
    band = np.abs(np.arange(mask.shape[0])[:, None] - centre) < width
    bright = (v > max(95, np.percentile(v[mask & band], 88))) & mask & band
    metal = bright & ((s < 65) | ((h >= 13) & (h <= 32)))
    parts = cv.connectedComponentsWithStats(metal.astype("uint8"))[2][1:]
    parts = [
        r for r in parts if r[4] > 0.045 * width**2 and max(r[2:4]) >= 0.56 * width
    ]
    if not parts:
        result["open"].append("No reflective buckle rim was found in front.")
        return result
    a, b, bw, bh, _ = map(int, max(parts, key=lambda r: r[-1]))
    columns = np.where(metal[b : b + bh].sum(axis=0) > 0.22 * width)[0]
    columns = columns[(columns >= a) & (columns < a + bw)]
    if len(columns) > width * 0.7:
        a = int(columns.min())
        bw = int(columns.max() - a + 1)
        rows = np.where(metal[:, a : a + bw].sum(1) > 0.22 * width)[0]
        if len(rows):
            b, bh = int(rows.min()), int(np.ptp(rows) + 1)
    centre_x = round(a + bw / 2)
    result["buckle"] = [centre_x, round(b + bh / 2)]
    result["size_mm"] = [round(dim * pitch, 1) for dim in (bw, bh)]
    region = rgb[b : b + bh, a : a + bw]
    result["metal"] = (
        np.median(region[metal[b : b + bh, a : a + bw]], axis=0).astype(int).tolist()
    )
    radius = round(np.median(w))
    offset = max(0, round(centre) - radius)
    grey = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    grey[~mask] = 10
    circles = cv.HoughCircles(
        grey[offset : round(centre) + radius],
        cv.HOUGH_GRADIENT,
        1,
        16,
        param1=70,
        param2=max(18, round(radius * 0.88)),
        minRadius=round(0.46 * radius),
        maxRadius=round(0.82 * radius),
    )
    if circles is not None:
        for u, vv, r in circles[0]:
            if (
                abs(u - centre_x) > 2 * width
                or abs(offset + vv - centre) > 0.45 * width
            ):
                continue
            result.pop("buckle")
            centre_x = int(round(u))
            result["ring"] = [centre_x, round(float(vv) + offset)]
            result["outer_px"] = round(float(r) * 2.15)
            result["inner_px"] = round(float(r) * 1.48)
            break
    if "buckle" in result and bw < 0.85 * bh:
        # A dark keeper can obscure the second upright. Search for its
        # transverse edge a frame width away, rather than cropping a sliver.
        start, end = a + round(0.93 * bh), a + round(1.56 * bh)
        profile = np.median(
            grey[b + bh // 4 : b + 3 * bh // 4, start:end].astype(float), axis=0
        )
        if len(profile) > 2 and np.max(np.diff(profile)) > 12:
            bw = start + int(np.argmax(np.diff(profile))) + 1 - a
            centre_x = a + bw // 2
            result["buckle"][0] = centre_x
            result["size_mm"][0] = round(bw * pitch, 1)
    if "ring" in result:
        bw = result["outer_px"] * 1.7
        result.pop("size_mm")
    # A keeper forms a narrow transverse region with a different hue.
    core = rgb[
        np.rint(y[:, None] + np.linspace(-0.28, 0.28, 13) * w[:, None]).astype(int),
        x[:, None],
    ].astype(float)
    chroma = np.median(core[:, :, 0] - core[:, :, 1], axis=1)
    difference = abs(nd.median_filter(chroma, max(9, round(width))) - chroma)
    edges = (difference > max(6, np.median(abs(chroma)) * 0.28)) & (
        abs(x - centre_x) > bw * 0.6
    )
    for i, j in runs(nd.binary_closing(edges, iterations=1)):
        if 0.11 * width <= j - i <= 0.49 * width:
            result["keepers"].append(path[(i + j) // 2].tolist())
    # Small compact dark islands on the centre line, away from frame edges.
    grey = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    radius = max(2, round(width * 0.12))
    size = 2 * radius + 1
    dark = cv.morphologyEx(
        grey,
        cv.MORPH_BLACKHAT,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size)),
    )
    for a, b, d, e, area in cv.connectedComponentsWithStats(
        ((dark > 8) & mask).astype("uint8")
    )[2][1:]:
        if not (4 <= area <= radius**2 * 4 and 2 <= d <= size and 2 <= e <= size):
            continue
        col, row = int(a + d / 2), int(b + e / 2)
        if (
            abs(row - np.interp(col, x, y)) > 0.19 * width
            or min(col - x.min(), x.max() - col) < width * 0.4
        ):
            continue
        gap = abs(col - centre_x)
        if ("ring" in result and gap < bw * 0.65) or abs(gap - bw / 2) < 0.11 * width:
            continue
        result["holes"].append([col, row])
    result["width_px"] = width
    result["mm_per_px"] = round(pitch, 4)
    return result


def read(folder, name, pixels_per_metre):
    file = Path(folder) / "2-layers" / name / "seen_000.png"
    src = cv.imread(str(file), cv.IMREAD_UNCHANGED)
    if src is None or src.ndim != 3 or src.shape[-1] != 4:
        raise ValueError("Expected the visible front as a transparent picture.")
    return waist(cv.cvtColor(src, cv.COLOR_BGRA2RGBA), pixels_per_metre)


def crossed(rgb, mask, paths, pixels_per_metre):
    """Rank occluding diagonals by transverse detail on continuous leather."""
    from scipy.signal import find_peaks

    centre, spread = swatch(rgb, mask)
    distance = cv.distanceTransform(mask.astype("uint8"), cv.DIST_L2, 5)
    rows = []
    for index, path in enumerate(paths):
        if len(path) < 9:
            continue
        x, y = np.asarray(path)[2:-2].T
        if np.ptp(y) < 8 or len(np.unique(y)) < 3:
            continue
        line = np.polyfit(y, x, 2)
        u = np.arange(y.min(), y.max(), 0.67)
        a = np.polyval(line, u)
        r = np.polyval(np.polyder(line), u)
        support = cv.remap(
            distance, np.float32(a[:, None]), np.float32(u[:, None]), cv.INTER_LINEAR
        ).ravel()
        width = (
            float(np.percentile(support[support > 1], 35) * 2)
            if (support > 1).any()
            else 0.0
        )
        if width < 4:
            continue
        v = np.linspace(-0.35 * width, 0.35 * width, 17)
        sx = v[None, :] / np.hypot(1, r)[:, None]
        patch = cv.remap(
            rgb,
            np.float32(a[:, None] + sx),
            np.float32(u[:, None] - sx * r[:, None]),
            cv.INTER_LINEAR,
        )
        light = patch.astype(float).mean(2)
        body = np.median(patch, axis=1)
        agrees = (abs(body - centre) <= 3.5 * spread).all(1)
        diff = light[3:] - light[:-3]
        mag = np.abs(np.median(diff, axis=1))
        arc = np.cumsum(np.hypot(np.diff(a, prepend=a[0]), np.diff(u, prepend=u[0])))
        peaks = find_peaks(mag, distance=max(4, round(width * 0.7)), height=15)[0] + 1
        groups = []
        for i in peaks:
            if groups and arc[i] - arc[groups[-1][0]] < 1.2 * width:
                groups[-1].append(i)
            else:
                groups.append([i])
        peak = np.array([round(np.mean(g)) for g in groups], dtype=int)
        marks = np.column_stack((a[peak], u[peak])).round().astype(int).tolist()
        score = float(np.mean((support > width * 0.2) & agrees))
        rows.append((score, index, marks, width, arc[peak] / arc[-1]))
    if not rows:
        raise ValueError("No visible crossing could be followed.")
    rows.sort(reverse=True)
    score, index, marks, width, fraction = rows[0]
    result = dict(
        count=len(paths),
        order=[z[1] for z in rows],
        keepers=marks,
        open=[],
        width_mm=round(width * 1000 / pixels_per_metre, 1),
        continuity=round(score, 3),
    )
    if len(rows) != 2 or rows[0][0] - rows[-1][0] < 0.14:
        result["open"].append(
            "Check the crossing order where both paths have similar support."
        )
    if marks and fraction[-1] > 0.8:
        result["buckle"] = marks.pop()
        result["open"].append("Confirm whether the last seam is a buckle.")

    return result


def ownership(info, sheet):
    """Separate cloth loops from the belt using registered colour beneath."""
    rgb = sheet[:, :, :3].astype(float)
    p = np.array(info["path"])
    width = info["width_px"]

    def section(x, y):
        return np.median(rgb[max(0, y - 4) : y + 5, max(0, x - 1) : x + 2], axis=(0, 1))

    def chroma(c):
        return c / max(1, sum(c))

    sample = np.array([section(x, y) for x, y in p])
    strength = sample[:, 0] - sample[:, 1]
    lit = sample[
        (strength >= np.median(strength))
        & (sample.max(1) < np.percentile(sample.max(1), 97))
    ]
    if not len(lit):
        info["open"].append("No distinct lit face was found for the leather.")
        lit = sample
    leather = np.median(lit, axis=0)
    info["leather"] = leather.astype(int).tolist()
    info["loops"] = []
    for x, y in info["keepers"]:
        pixel = section(x, y)
        patch = rgb[y - 4 : y + 10, x - 2 : x + 3].reshape(-1, 3)
        pixel = np.median(patch[patch.sum(1) >= np.median(patch.sum(1))], axis=0)
        under = section(x, min(len(rgb) - 1, y + round(1.35 * width)))
        cloth = np.linalg.norm(chroma(pixel) - chroma(under))
        skin = np.linalg.norm(chroma(pixel) - chroma(leather))
        owner = "under" if cloth + 0.012 < skin else "band"
        info["loops"].append(
            dict(
                at=[x, y],
                owner=owner,
                rgb=pixel.astype(int).tolist(),
                margin=round(float(skin - cloth), 4),
            )
        )
        if owner == "under":
            info["open"].append(
                f"Place the matching garment loop at {x}, {y} on the layer below."
            )
    if "buckle" in info:
        # Look for the crease at the tab beside the right rim.
        x, y = info["buckle"]
        rim = round(x + 0.5 * info["size_mm"][0] / info["mm_per_px"])
        left = max(1, rim - round(width * 0.26))
        stop = min(rgb.shape[1] - 1, rim + round(width * 0.22))
        vals = rgb[y - 4 : y + 5, left:stop].mean(axis=(0, 2))
        if len(vals) > 4 and np.ptp(vals) > 14:
            x = left + int(np.argmin(vals[: max(4, rim - left)])) + 2
            pixel = section(x, y)
            if np.linalg.norm(chroma(pixel) - chroma(leather)) < 0.09:
                info["loops"].append(
                    dict(at=[x, y], owner="band", rgb=pixel.astype(int).tolist())
                )
    return info
