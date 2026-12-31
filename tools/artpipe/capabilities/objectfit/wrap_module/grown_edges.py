"""Read edge ownership and pull observed openings onto a grown surface."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

import item_course
from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill
from .plate_panels import camera_rays


@dataclass(frozen=True)
class EdgeEvidence:
    seen: np.ndarray
    own: np.ndarray
    hidden: np.ndarray
    silhouette: np.ndarray
    unknown: np.ndarray
    occluders: np.ndarray


def reconcile_readings(image, first, second, *, neighbourhood=7., unknown=-2):
    """Resolve competing labels using local colour and texture on each side."""
    if first.shape != second.shape or image.shape[:2] != first.shape:
        raise ValueError("The two label maps must use the picture's pixel coordinates.")
    same = first == second
    result = np.where(same, first, unknown)
    if same.all():
        return result
    lab = cv2.cvtColor(np.asarray(image, dtype=np.float32) / 255., cv2.COLOR_RGB2LAB)
    texture = gaussian_filter(abs(lab[..., 0] - gaussian_filter(lab[..., 0], 1.1)), 1.6)
    features = np.dstack((lab, texture * 3.))
    costs = np.full((2, *first.shape), np.inf)
    disagreement = ~same
    for key in np.unique(np.r_[first[disagreement], second[disagreement]]):
        known = same & (first == key)
        if key == unknown or not known.any():
            continue
        local = gaussian_filter(known.astype(float), neighbourhood)
        sufficient = local > .025
        spread = np.zeros(first.shape)
        for band in features.transpose(2, 0, 1):
            mean = gaussian_filter(band * known, neighbourhood) / np.maximum(local, 1e-7)
            variance = gaussian_filter(band**2 * known, neighbourhood) / np.maximum(local, 1e-7) - mean**2
            spread += (band - mean)**2 / (np.maximum(0., variance) + 16.)
        for index, labels in enumerate((first, second)):
            active = disagreement & sufficient & (labels == key)
            costs[index][active] = spread[active]
    both = disagreement & np.isfinite(costs).all(axis=0)
    accept_first = both & ((costs[0] + .45) < .80 * costs[1])
    accept_second = both & ((costs[1] + .45) < .80 * costs[0])
    result[accept_first] = first[accept_first]
    result[accept_second] = second[accept_second]
    return result


def edge_ownership(layers, order, piece, foreground):
    """Classify boundary neighbours using an outermost-first layer order."""
    if piece not in layers or piece not in order or len(order) != len(set(order)):
        raise ValueError("Supply the piece mask and one occurrence in the layer order.")
    target = order.index(piece)
    foreground = np.asarray(foreground, dtype=bool)
    owner = np.full(foreground.shape, -1, dtype=np.intp)
    owner[foreground] = -2
    for i in range(len(order) - 1, -1, -1):
        if order[i] in layers:
            owner[np.asarray(layers[order[i]], dtype=bool)] = i
    seen = owner == target
    square = np.ones((3, 3), dtype=bool)

    def adjacent(region):
        return binary_dilation(region, structure=square) & seen

    occluders = (owner >= 0) & (owner < target)
    hidden = adjacent(occluders)
    under = adjacent(owner > target)
    background = adjacent(owner == -1)
    own = (under | background) & ~hidden
    unknown = adjacent(owner == -2) & ~own & ~hidden
    return EdgeEvidence(seen, own, hidden, own & background & ~under, unknown, occluders)


def _view(camera, key):
    view = camera["views"][key]
    return dict(view, middle_row=view.get("middle_row", camera.get("middle_row")))


def _turns(points, origin, axis):
    u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    relative = points - origin
    return np.arctan2(relative @ v, relative @ u) / (2 * np.pi)


def _seeds(mesh, planes):
    import trimesh

    clouds = []
    for opening, axis in planes:
        segments = trimesh.intersections.mesh_plane(mesh, axis, opening.origin)
        if opening.radius is not None and len(segments):
            radius = np.linalg.norm(segments.mean(axis=1) - opening.origin, axis=1)
            segments = segments[radius <= opening.radius * 1.35]
        cloud = (segments[:, :1] + np.linspace(0., 1., 5)[None, :, None] *
                 (segments[:, 1:] - segments[:, :1])).reshape(-1, 3)
        clouds.append(cKDTree(cloud) if len(cloud) else None)
    return clouds


def _hits(mesh, xy, camera, view):
    if not len(xy):
        return np.empty((0, 3)), np.empty(0, dtype=int)
    eye, directions = camera_rays(xy, camera, view)
    contact, which = [], []
    for start in range(0, len(xy), 96):
        rays = directions[start:start + 96]
        points, ids, _ = mesh.ray.intersects_location(np.broadcast_to(eye, rays.shape), rays,
                                                       multiple_hits=False)
        contact.append(np.asarray(points).reshape(-1, 3))
        which.append(ids + start)
    return np.concatenate(contact), np.concatenate(which)


def seen_corners(marks):
    """Find large turns within three percent of visible height on own edges."""
    occupied = np.nonzero(marks.seen)[0]
    if not len(occupied):
        return np.empty((0, 2))
    span = max(2, round(.015 * np.ptp(occupied)))
    contours, _ = cv2.findContours(marks.seen.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    corners = []
    for contour in contours:
        xy = contour[:, 0].astype(float)
        if len(xy) <= 4 * span:
            continue
        ahead = np.roll(xy, -span, axis=0) - xy
        behind = xy - np.roll(xy, span, axis=0)
        lengths = np.linalg.norm(ahead, axis=1) * np.linalg.norm(behind, axis=1)
        cosine = (ahead * behind).sum(axis=1) / np.maximum(lengths, 1e-6)
        own = marks.own[tuple(xy.astype(int).T[::-1])]
        seen = own & np.roll(own, span) & np.roll(own, -span)
        candidates = np.flatnonzero(seen & (lengths > span) & (cosine < np.cos(np.deg2rad(50))))
        for i in candidates[np.argsort(cosine[candidates])]:
            if not any(np.linalg.norm(old - xy[i]) < 2 * span for old in corners):
                corners.append(xy[i])
    return np.asarray(corners).reshape(-1, 2)


def opening_courses(mesh, planes, camera, evidence):
    """Ray-cast the own non-silhouette edges and fit the assigned axial curves."""
    seeds = _seeds(mesh, planes)
    samples = [[] for _ in planes]
    rays_by_view = {}
    for key, marks in evidence.items():
        view = _view(camera, key)
        pixels = np.argwhere(marks.own & ~marks.silhouette)[:, ::-1] + .5
        if not len(pixels):
            continue
        hits, indices = _hits(mesh, pixels, camera, view)
        corners = seen_corners(marks)
        rays_by_view[key] = {"own_non_silhouette": len(pixels), "surface_hits": len(hits),
                             "seen_corners": corners.astype(int).tolist()}
        if not len(hits):
            continue
        distances = np.column_stack([
            seed.query(hits)[0] if seed is not None else np.linalg.norm(hits - opening.origin, axis=1)
            for seed, (opening, _) in zip(seeds, planes)
        ])
        labels = distances.argmin(axis=1)
        for i, (opening, axis) in enumerate(planes):
            pick = labels == i
            selected = hits[pick]
            if not len(selected):
                continue
            turns = _turns(selected, opening.origin, axis)
            mirrored = selected.copy()
            mirrored[:, 0] = 2 * opening.origin[0] - mirrored[:, 0]
            reflected = _turns(mirrored, opening.origin, axis)
            station = (selected - opening.origin) @ axis
            confidence = np.ones(len(selected))
            if len(corners):
                distance, _ = cKDTree(corners).query(pixels[indices[pick]])
                confidence[distance <= 2.] *= 1.5
            samples[i].append((turns, station, confidence, reflected))
    fields, counts = [], []
    for observations, (opening, axis) in zip(samples, planes):
        relative = mesh.vertices - opening.origin
        station = relative @ axis
        radius = np.linalg.norm(relative - station[:, None] * axis, axis=1)
        field = -station
        count = sum(len(turns) for turns, _, _, _ in observations)
        if count >= 4:
            turns, offsets, weight, reflected = map(np.concatenate, zip(*observations))
            # Zero-offset stations provide a prior only in angular sectors
            # with no own edge. Measured edge positions keep their full range.
            grid = np.linspace(0., 1., 32, endpoint=False)
            distance = abs((grid[:, None] - turns + .5) % 1. - .5).min(axis=1)
            hidden = grid[distance > .10]
            hidden_offset = np.zeros(len(hidden))
            if abs(axis[1]) > .75 and len(hidden):
                distance_to_mirror = abs((hidden[:, None] - reflected + .5) % 1. - .5)
                closest = distance_to_mirror.argmin(axis=1)
                available = distance_to_mirror[np.arange(len(hidden)), closest] < .065
                hidden_offset[available] = offsets[closest[available]]
            coefficients = item_course.fit(
                np.r_[turns, hidden], np.r_[offsets, hidden_offset],
                np.r_[weight, np.full(len(hidden), .16 * weight.sum() / max(1, len(hidden)))],
            )
            fitted = item_course.basis(_turns(mesh.vertices, opening.origin, axis)) @ coefficients
            field += np.clip(fitted, offsets.min() - .008, max(.006, offsets.max() + .008))
        if opening.radius is not None:
            aperture = opening.radius
            if observations:
                observed = np.concatenate([item[1] for item in observations])
                aperture += min(.020, float(np.ptp(observed)) * .18)
            field = np.maximum(field, radius - aperture)
        fields.append(field)
        counts.append(count)
    return fields, counts, rays_by_view


def constrain_to_seen(mesh, camera, evidence, prior):
    """Honor observed boundaries locally and keep the curve across occlusion."""
    result = prior.copy()
    movement = np.zeros(len(mesh.vertices))
    weights = np.zeros(len(mesh.vertices))
    for key, marks in evidence.items():
        corners = seen_corners(marks)
        edge = marks.own & ~marks.silhouette
        if not edge.any():
            continue
        view = _view(camera, key)
        xy, inverse = project(mesh.vertices, camera, view)
        pixels = [xy[:, 1] - .5, xy[:, 0] - .5]
        eye, _ = camera_rays(np.zeros((1, 2)), camera, view)
        rays = eye - mesh.vertices
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        facing = np.einsum("ij,ij->i", rays, mesh.vertex_normals)
        unit = 1 / (inverse * view["focal_pixels"])
        own = map_coordinates(distance_transform_edt(~edge), pixels, order=1,
                              mode="constant", cval=200)
        hidden = map_coordinates(distance_transform_edt(~(marks.hidden | marks.unknown)),
                                 pixels, order=1, mode="constant", cval=0)
        signed = distance_transform_edt(marks.seen) - distance_transform_edt(~marks.seen)
        value = map_coordinates(gaussian_filter(signed, .65), pixels, order=1, mode="constant", cval=-100)
        if len(corners):
            distance, indices = cKDTree(corners).query(xy)
            height_rows = np.nonzero(marks.seen)[0]
            span = np.ptp(height_rows)
            near = distance < 2.5
            lower = corners[indices, 1] > height_rows.min() + .76 * span
            sharp = near & ~lower
            value[sharp] = map_coordinates(signed, [pixels[0][sharp], pixels[1][sharp]], order=1,
                                           mode="constant", cval=-100)
            radius = max(1., .015 * span)
            softly = lower & (distance < radius * 2)
            rounded = map_coordinates(gaussian_filter(signed, radius * .60),
                                      [pixels[0][softly], pixels[1][softly]], order=1,
                                      mode="constant", cval=-100)
            blend = np.clip(2 - distance[softly] / radius, 0, 1)
            value[softly] = (1 - blend) * value[softly] + blend * rounded
        weight = np.clip((facing - .12) / .20, 0, 1)
        weight *= np.clip((.036 - own * unit) / .024, 0, 1)
        weight *= np.clip((hidden - own) / 2., 0, 1)
        movement += weight * (value * unit - prior)
        weights += weight
    np.add(result, movement / np.maximum(weights, 1.), out=result)
    return result


def fit_image_pose(base, camera, evidence, shell, max_roll_degrees):
    """Alternate an edge fit with a bounded image shift and roll per view."""
    rim = shell.outer_vertices[shell.rim]
    fraction = np.linspace(0., 1., 6)[None, :, None]
    samples = (rim[:, :1] + fraction * (rim[:, 1:] - rim[:, :1])).reshape(-1, 3)
    for angle, marks in evidence.items():
        if marks.own.sum() < 32:
            continue
        view = camera["views"][angle]
        xy, depth = project(shell.outer_vertices, camera, view)
        ids, _, _, z = fill(xy[shell.outer_triangles], camera["image_size"], -depth[shell.outer_triangles])
        visible = (ids >= 0) & ~marks.occluders
        contour = visible & ~binary_erosion(visible)
        screen, inverse = project(samples, camera, view)
        col, row = np.floor(screen).astype(int).T
        valid = (col>=0)&(row>=0)&(col<z.shape[1])&(row<z.shape[0])
        col, row, inverse = col[valid], row[valid], inverse[valid]
        seen = (inverse >= -z[row,col] - .0002) & ~marks.occluders[row,col]
        target, source = [], []
        for mark, prediction in ((marks.own & ~marks.silhouette, np.c_[col[seen],row[seen]] + .5),
                                  (marks.silhouette, np.argwhere(contour)[:, ::-1] + .5)):
            wanted = np.argwhere(mark)[:, ::-1] + .5
            if not len(wanted) or not len(prediction):
                continue
            distance, nearest = cKDTree(prediction).query(wanted)
            limit = min(18., max(3., float(np.quantile(distance, .70))))
            take = distance <= limit
            target.append(wanted[take])
            source.append(prediction[nearest[take]])
        if not source or sum(map(len, source)) < 24:
            continue
        before, after = np.vstack(source), np.vstack(target)
        previous = view.get("image_adjustment")
        if previous is None:
            center, _ = project(base.centroid[None], camera, view)
            previous = [0., 0., 0., *center[0].tolist()]
        pivot = np.asarray(previous[3:])
        offsets = before - pivot
        leverage = max(45., float(np.linalg.norm(np.ptp(before, axis=0))) * .5)
        model = np.zeros((len(before), 2, 3))
        model[:, 0, 0] = model[:, 1, 1] = 1.
        model[:, 0, 2], model[:, 1, 2] = -offsets[:, 1] / leverage, offsets[:, 0] / leverage
        regularizer = np.diag([.8, .8, 1.3]) * np.sqrt(len(before))
        params = np.r_[previous[:2], previous[2] * leverage]
        step = np.linalg.lstsq(np.vstack((model.reshape(-1, 3), regularizer)),
                               np.r_[(after-before).ravel(), -.35 * regularizer @ params], rcond=None)[0]
        params += step
        max_shift = .02 * view.get("figure_height_px", camera["image_size"][1])
        params[:2] *= min(1., max_shift / max(1e-8, np.linalg.norm(params[:2])))
        turn = np.clip(params[2] / leverage, -np.deg2rad(max_roll_degrees), np.deg2rad(max_roll_degrees))
        view["image_adjustment"] = [*params[:2].tolist(), float(turn), *pivot.tolist()]
