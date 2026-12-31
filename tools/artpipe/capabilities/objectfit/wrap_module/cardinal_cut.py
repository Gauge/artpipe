"""Complete front and back drawing outlines and cut a registered volume."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from capabilities.garmentextract.projection import project
from garment_cut import marked_patch
from .plate_panels import camera_rays
from .rim_sampling import resample_rims


@dataclass(frozen=True)
class DrawingOutline:
    points: np.ndarray
    seen: np.ndarray
    mirrored: np.ndarray
    mask: np.ndarray


def complete_outline(keep, own, axis_column, *, directions=720):
    """Preserve the seen outer edge and reflect its opposite into covered arcs."""
    if keep.shape != own.shape or not keep.any() or not own.any():
        raise ValueError(
            "The drawing needs a nonempty piece and its observed edge pixels"
        )
    rows, cols = np.nonzero(keep)
    centre = np.array([axis_column, (rows.min() + rows.max()) / 2])
    if not cols.min() < centre[0] < cols.max():
        raise ValueError(
            "The fitted view centre must lie inside the drawn piece's span"
        )
    turn = np.arange(directions) * (2 * np.pi / directions)
    rays = np.c_[np.cos(turn), np.sin(turn)]
    radius = np.arange(0, np.hypot(np.ptp(rows), np.ptp(cols)) + 2.0, 0.35)
    samples = centre[None, None, :] + rays[:, None, :] * radius[None, :, None]
    # Pixel centres are at half-integers in the fitted camera.
    seen_samples = map_coordinates(
        keep.astype(float),
        (samples - 0.5).transpose(2, 0, 1)[::-1],
        order=1,
        mode="constant",
        cval=0.0,
    )
    distance = np.max(np.where(seen_samples >= 0.5, radius[None], -1.0), axis=1)
    observed = centre + rays * distance[:, None]
    green_yx = np.argwhere(own)
    tree = cKDTree(green_yx[:, ::-1] + 0.5)
    error, _ = tree.query(observed)
    known = (error <= 1.50) & (distance >= 0)
    # Local extrema sometimes touch a green pixel from the adjacent edge;
    # keep the measured ray location rather than snapping to that pixel.
    if known.sum() < 8:
        raise ValueError(
            "Too little of the exterior is labelled for outline completion"
        )
    other = (directions // 2 - np.arange(directions)) % directions
    reflected = ~known & known[other]
    estimate = distance.copy()
    estimate[reflected] = distance[other[reflected]]
    use = known | reflected
    ring = np.flatnonzero(use)
    # Keep the seams on the visible line. Blend the reflected radius into
    # the measured endpoints over a short arc so it cannot form a step.
    shift = np.zeros(directions)
    for begin in np.flatnonzero(reflected & ~np.roll(reflected, 1)):
        count = 1
        while reflected[(begin + count) % directions] and count < directions:
            count += 1
        arc = (begin + np.arange(count)) % directions
        before, after = (begin - 1) % directions, (begin + count) % directions
        if known[before]:
            fix = estimate[before] - estimate[arc[0]]
            shift[arc] += fix * np.exp(-np.arange(1, count + 1) / 10.0)
        if known[after]:
            fix = estimate[after] - estimate[arc[-1]]
            shift[arc] += fix * np.exp(-np.arange(count, 0, -1) / 10.0)
    estimate += shift
    periodic = PchipInterpolator(
        np.r_[ring - directions, ring, ring + directions], np.tile(estimate[ring], 3)
    )
    estimate[~use] = periodic(np.flatnonzero(~use))
    softened = gaussian_filter1d(estimate, 1.3, mode="wrap")
    estimate = np.where(
        known, estimate + np.clip(softened - estimate, -0.50, 0.50), softened
    )
    points = centre + rays * estimate[:, None]
    mask = np.zeros(keep.shape, np.uint8)
    polygon = np.rint((points - 0.5) * 16).astype(np.int32)
    cv2.fillPoly(mask, [polygon], 1, shift=4)
    return DrawingOutline(points, known, reflected, mask.astype(bool))


def _project_distance(mesh, camera, view, outline):
    xy, inv = project(mesh.vertices, camera, view)
    signed = distance_transform_edt(outline.mask) - distance_transform_edt(
        ~outline.mask
    )
    signed -= 0.5 * np.sign(signed)
    val = map_coordinates(
        signed, (xy - 0.5).T[::-1], order=1, mode="constant", cval=-500.0
    )
    return val / (inv * view["focal_pixels"]), xy, inv


def _direction(mesh, camera, view):
    eye, _ = camera_rays([[view["axis_column"], view["middle_row"]]], camera, view)
    towards = eye - mesh.vertices
    towards /= np.maximum(1.0e-8, np.linalg.norm(towards, axis=1, keepdims=True))
    return np.maximum(0.0, np.einsum("ij,ij->i", towards, mesh.vertex_normals)) ** 2


def cut_cardinal(mesh, camera, outlines, *, side_edges=None, ridge_z=None):
    """Split at the directional zero from completed cardinal outlines.

    Side edges are direct, labelled arm or hem evidence. Unobserved side
    stretches continue from the front and rear. Coordinates use metres.
    """
    front, rear = outlines["000"], outlines["180"]
    front_value, front_xy, front_inv = _project_distance(mesh, camera, camera["views"]["000"], front)
    rear_value, rear_xy, rear_inv = _project_distance(mesh, camera, camera["views"]["180"], rear)
    wf, wb = (_direction(mesh, camera, camera["views"][a]) for a in ("000", "180"))
    if ridge_z is None:
        ridge_z = np.median(mesh.vertices[:, 2])
    # The two drawings continue equally across grazing stretches with no own
    # side evidence. Direct observations use their camera-facing weight.
    portion = np.clip((mesh.vertices[:, 2] - ridge_z) / .040 + .5, 0., 1.)
    front_share = portion ** 2 * (3. - 2. * portion)
    fallback = np.maximum(0., .10 - wf - wb)
    numerator = wf * front_value + wb * rear_value
    numerator += fallback * (front_share * front_value + (1. - front_share) * rear_value)
    weights = wf + wb + fallback
    used = {}
    for angle, visible in (side_edges or {}).items():
        side = outlines.get(angle)
        if angle in {"000", "180"} or side is None or not visible.any():
            continue
        camera_view = camera["views"][angle]
        signed, xy, inverse = _project_distance(mesh, camera, camera_view, side)
        dist = cKDTree(np.argwhere(visible)[:, ::-1] + 0.5).query(xy)[0]
        distance = dist / (inverse * camera_view["focal_pixels"])
        trust = np.clip(1 - distance / 0.035, 0.0, 1.0)
        trust = trust * trust * (3 - 2 * trust)
        weight = _direction(mesh, camera, camera_view) * trust
        numerator += signed * weight
        weights += weight
        used[angle] = int(np.count_nonzero(weight > 0.02))
    field = numerator / weights
    # A receding side cannot grow a wing outside the complete upper outline
    # of either facing panel. Use the same test on both sides of the ridge.
    for angle, outline, xy, inverse, share, facing in (
        ("000", front, front_xy, front_inv, front_share, wf),
        ("180", rear, rear_xy, rear_inv, 1. - front_share, wb),
    ):
        silhouette = outline.mask
        rows = np.flatnonzero(silhouette.any(axis=1))
        shoulder_zone_end = rows[0] + .65 * np.ptp(rows)
        y = np.clip(np.floor(xy[:, 1]).astype(int), 0, len(silhouette) - 1)
        left = np.argmax(silhouette, axis=1)[y]
        right = silhouette.shape[1] - np.argmax(silhouette[:, ::-1], axis=1)[y]
        envelope = np.minimum(xy[:, 0] - left, right - xy[:, 0])
        margin = envelope / (inverse * camera["views"][angle]["focal_pixels"])
        use = silhouette[y].any(axis=1) & (y < shoulder_zone_end) & (share > .5)
        confidence = np.clip((np.sqrt(facing) - .20) / .15, 0., 1.)
        field[use] = np.minimum(field[use], margin[use] + .02 * (1. - confidence[use]))
    vertices, faces, rim = marked_patch(mesh.vertices, mesh.faces, field)
    vertices, faces, rim = resample_rims(vertices, faces, rim)
    return vertices, faces, rim, {"side_vertices": used, "ridge_z_m": float(ridge_z)}
