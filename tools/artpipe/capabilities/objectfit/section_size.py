"""Reconcile transverse section measurements, retaining the card's contours."""
import numpy as np
from scipy.interpolate import PchipInterpolator


def section_size(turns, drawn, projected, stations, heights):
    """One row per view, one column per station. NaN means hidden."""
    angle = np.radians(turns)
    design = np.stack((np.cos(angle)**2, np.sin(angle)**2), axis=1)
    targets = np.asarray(drawn) / np.asarray(projected)
    axes = []
    issues = []
    for station, values in zip(stations, targets.T, strict=True):
        seen = np.isfinite(values)
        if not seen.any():
            raise ValueError(f"No visible width at {station}. Supply the missing outline.")
        matrix = design[seen]
        if np.linalg.matrix_rank(matrix) < 2:
            raise ValueError(f"Missing transverse axis at {station}. Supply another view.")
        scale = np.linalg.lstsq(matrix, values[seen], rcond=None)[0]
        for turn, ratio in zip(turns, values):
            if abs(ratio - 1) > .15:
                issues.append(dict(view=turn, station=station, ratio=float(ratio)))
        if np.max(abs(scale - 1)) > .15:
            issues.append(dict(station=station, axes=scale.tolist()))
        axes.append(np.clip(scale, .85, 1.15))
    curve = PchipInterpolator(stations, axes)
    return curve(np.clip(heights, stations[0], stations[-1])), dict(
        axes=np.asarray(axes).tolist(), needs_review=bool(issues), outside_limit=issues)


def landmarks(rgb, centre, diameter, expected, direction, reach):
    """Locate transverse boundaries by robust colour steps across the central strip.

    Direction selects onset (+1), end (-1) or unrestricted edge (0).
    Return row and the span between longitudinal edges inside the feature.
    """
    from scipy.ndimage import gaussian_filter1d

    u = np.arange(rgb.shape[1]) - centre
    pixels = rgb[:, abs(u) < diameter, :3].astype(float)
    u = u[abs(u) < diameter]
    sigma = max(.8, diameter * .012)
    contrast = gaussian_filter1d(pixels, sigma, axis=0, order=1)
    # Increase in luminance or chroma at a rolled edge.
    signal = np.linalg.norm(contrast, axis=2)
    if direction:
        signed = np.mean(contrast, axis=2) * direction
        signal = np.maximum(signed, 0) + .25 * signal
    rows = np.arange(len(pixels))
    near = abs(rows - expected) < reach
    score = gaussian_filter1d(np.mean(signal[:, abs(u) < .30 * diameter], axis=1), sigma)
    row = int(np.argmax(score * near * np.exp(-((rows-expected)/reach)**2)))
    band = pixels[abs(rows-row-direction*.087*diameter) < .026*diameter]
    profile = np.mean(np.linalg.norm(gaussian_filter1d(band, sigma, axis=1, order=1),axis=2),axis=0)
    edges = [u[np.argmax(profile * np.exp(-((u/diameter-sign*.5)/.18)**2))]
             for sign in (-1, 1)]
    return row, float(edges[1] - edges[0])


def span(rgb, centre, diameter, row):
    """Measure width well away from the rolled end of a band."""
    from scipy.ndimage import gaussian_filter1d

    u = np.arange(rgb.shape[1]) - centre
    band = rgb[abs(np.arange(len(rgb))-row) < .04*diameter, :, :3].astype(float)
    response = gaussian_filter1d(band, max(.8, diameter*.009), axis=1, order=1)
    profile = np.log1p(np.mean(np.linalg.norm(response, axis=2), axis=0))
    limits = [u[np.argmax(profile * np.exp(-((u/diameter-sign*.5)/.175)**2))]
              for sign in (-1, 1)]
    return float(limits[1]-limits[0])


def visible_width(mask, centre, row, diameter, fallback):
    """Prefer uninterrupted free sides. A merged silhouette needs local edges."""
    widths = []
    for line in mask[abs(np.arange(len(mask))-row) < .035*diameter]:
        edges = np.flatnonzero(np.diff(np.r_[False, line, False]))
        for left, right in edges.reshape(-1, 2):
            if left <= centre < right and .7*diameter < right-left < 1.3*diameter:
                widths.append(right-left)
    return float(np.median(widths)) if widths else fallback


def near_centre(mask, centre, row, diameter):
    """When projection falls in a gap, track the run continuing lowest in frame."""
    line = mask[int(row)]
    if line[int(centre)]:
        return centre
    edges = np.flatnonzero(np.diff(np.r_[False, line, False]))
    candidates = []
    for lo, hi in edges.reshape(-1, 2):
        x = (lo + hi) / 2
        if abs(x-centre) < diameter and .55*diameter < hi-lo < 1.5*diameter:
            candidates.append((np.nonzero(mask[:, lo:hi])[0].max(), x))
    return max(candidates)[1] if candidates else centre


def axial_size(turns, offsets_px, pixels_per_mm, length_mm, stations, heights, limit_mm=12):
    """Shift stations in mm, keeping both ends of an unmeasured interval fixed.

    Stations and heights are distances from the fixed end divided by length.
    Positive measured offsets mean shortening. A zero station anchors the sole.
    """
    turns = list(turns)
    stations = np.asarray(stations, float)
    scale = np.asarray(pixels_per_mm, float)
    if np.any(scale <= 0) or length_mm <= 0 or np.any(np.diff(stations) <= 0):
        raise ValueError("Supply positive camera scales and length, and ordered stations.")
    measured = np.asarray(offsets_px, float) / scale[:, None]
    if measured.shape != (len(turns), len(stations)) or not np.isfinite(measured).any(axis=0).all():
        raise ValueError("Supply one visible offset per station and NaN for hidden views.")
    mean = np.nanmean(measured, axis=0)
    cap = .15*length_mm
    bounded = mean.clip(-cap, cap)
    disagreements = []
    for station, values in zip(stations, measured.T):
        lo, hi = np.nanargmin(values), np.nanargmax(values)
        if values[hi]-values[lo] > limit_mm:
            disagreements.append(dict(views=[turns[lo],turns[hi]], place=float(station),
                                      difference_mm=float(values[hi]-values[lo])))
    if np.any(np.diff(stations)*length_mm <= np.diff(bounded)):
        raise ValueError("Station order would reverse. Check the edge readings.")
    shift = PchipInterpolator(stations, bounded)(np.clip(heights, stations[0], stations[-1]))
    return shift, dict(shift_mm=bounded.tolist(), residual_mm=(mean-bounded).tolist(),
                       drawings_disagree=disagreements,
                       needs_review=bool(disagreements or np.any(bounded != mean)))
