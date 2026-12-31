"""Fit an open or encircling panel from a smooth, anatomical support volume."""

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from skimage.morphology import isotropic_closing

from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill
from garment_cut import cut_surface, line_surface
from ..skin_shell import verify_shell
from .press import press_under
from .stiff_collar import closest_support
from .plate_panels import camera_rays
from .grown_edges import constrain_to_seen, fit_image_pose
from .garment_shell import opening_loops
from .grown_joint import fit_shape, match_sections, separate_outline
from .cardinal_cut import complete_outline
from .closed_rims import cover_shoulders, smooth_outline
from .panel_shell import build_panel_shell

_SECTION_GRID = (20, 12)
_UP = np.array([0., 1., 0.])


@dataclass(frozen=True)
class Opening:
    """An outward bone-axis plane, optionally used to attach a lower panel."""

    origin: tuple
    axis: tuple
    join: bool = False
    radius: float | None = None


@dataclass
class GrownPanel:
    mesh: trimesh.Trimesh
    outer: trimesh.Trimesh
    lining: trimesh.Trimesh
    rim: np.ndarray
    join_edges: np.ndarray
    anchors: np.ndarray | None
    outer_anchors: np.ndarray | None
    rigid_bone: str | None
    pressed: trimesh.Trimesh | None
    report: dict

    def join_chains(self):
        """Return the directed waist paths, repeating the first index for a loop."""
        following = dict(self.join_edges.tolist())
        starts = sorted(set(following) - set(following.values()))
        chains = []
        while following:
            point = starts.pop(0) if starts else min(following)
            path = [point]
            while point in following:
                point = following.pop(point)
                path.append(point)
            chains.append(np.asarray(path, dtype=int))
        return chains


def torso_openings(joints, hem):
    """Read the four opening axes for a sleeveless torso from anatomy."""
    required = {"neck", "hips", "leftUpperArm", "rightUpperArm"}
    if not required <= joints.keys():
        raise ValueError("Supply the neck, hips and both upper-arm joints to fit the torso openings.")
    neck, hips = np.asarray(joints["neck"]), np.asarray(joints["hips"])
    axes = [Opening(neck, neck - hips)]
    for key, clavicle in (("leftUpperArm", "clavicle_l"), ("rightUpperArm", "clavicle_r")):
        shoulder = np.asarray(joints[key])
        if clavicle in joints:
            direction = shoulder - joints[clavicle]
        else:
            direction = shoulder - neck
            # Exclude most of the vertical neck-to-shoulder drop when no
            # clavicle is present. It is not the shoulder socket's axis.
            direction[1] *= .28
        # Limit this socket to the shoulder neighbourhood, leaving the
        # flank and waist below it continuous even on sloped shoulders.
        axes.append(Opening(shoulder, direction, radius=.53 * np.linalg.norm(shoulder - neck)))
    axes.append(Opening((hips[0], hem, hips[2]), (0., -1., 0.), join=True))
    return axes


def drawn_hem(mask, camera, spine):
    """Read the robust lower station at the depth of the torso."""
    if not np.any(mask) or "000" not in camera["views"]:
        raise ValueError("The lower opening needs a nonempty registered front mark.")
    view = camera["views"]["000"]
    view = dict(view, middle_row=view.get("middle_row", camera.get("middle_row")))
    row = np.quantile(np.nonzero(mask)[0], .98)
    eye, rays = camera_rays([[view["axis_column"], row]], camera, view)
    point = eye + rays[0] * (spine[2] - eye[2]) / rays[0, 2]
    return float(point[1])


def _axis(opening):
    axis = np.asarray(opening.axis, dtype=float)
    length = np.linalg.norm(axis)
    if axis.shape != (3,) or not np.isfinite(length) or length < 1e-8:
        raise ValueError("An opening needs a nonzero outward bone axis. Supply the joint and its axis.")
    return axis / length


def _support_volume(body, openings, region, pitch, offset, binding):
    voxels = body.voxelized(pitch).fill()
    pad = int(np.ceil((offset + .042) / pitch))
    origin = voxels.transform[:3, 3]
    lo = np.maximum(0, np.floor((region[0] - origin) / pitch).astype(int))
    hi = np.minimum(voxels.shape, np.ceil((region[1] - origin) / pitch).astype(int) + 1)
    if np.any(hi <= lo):
        raise ValueError("The marked region does not meet the support. Check its coordinates and body units.")
    filled = np.pad(voxels.matrix[tuple(slice(a, b) for a, b in zip(lo, hi))], pad)
    start = origin + (lo - pad) * pitch
    axes = [start[i] + np.arange(n) * pitch for i, n in enumerate(filled.shape)]
    grid = np.meshgrid(*axes, indexing="ij", sparse=True)
    for opening in openings:
        normal = _axis(opening)
        position = sum((coords - origin) * n for coords, origin, n in zip(grid, opening.origin, normal))
        # Leave a stump behind the eventual cut so smoothing can round the
        # shoulder without making the opening collapse into its end cap.
        filled &= position < .025
    if not filled.any():
        raise ValueError("The opening planes remove the support. Check that each axis points out of the garment.")
    sockets = [opening.origin[0] for opening in openings if opening.radius is not None]
    width = np.ptp(sockets) if len(sockets) >= 2 else np.ptp(np.argwhere(filled)[:, 0]) * pitch
    bridge = width * (.25 if binding == "stiff" else .08)
    filled = isotropic_closing(filled, bridge / (2 * pitch))
    distance = (distance_transform_edt(~filled) - distance_transform_edt(filled)) * pitch
    field = gaussian_filter(distance, max(.009, bridge * .19) / pitch)
    vertices, faces, _, _ = marching_cubes(field, level=offset + pitch, spacing=(pitch,) * 3,
                                            allow_degenerate=False)
    mesh = trimesh.Trimesh(vertices + start, faces, process=False)
    mesh = max(mesh.split(only_watertight=False), key=lambda part: part.area)
    mesh.fix_normals()
    return mesh


def fit_uncut_panel(base, camera, evidence, *, thin_overlays=None, view_roll_degrees=3.):
    """Regularize the volume and establish the measured outline before any cut."""
    trimesh.smoothing.filter_taubin(base, lamb=.5, nu=.52, iterations=10)
    evidence = separate_outline(base, camera, evidence)
    match_sections(base, camera, evidence, thin_overlays)
    return fit_shape(base, camera, evidence, overlays=thin_overlays, roll_degrees=view_roll_degrees)


def fit_grown_openings(base, camera, outlines, *, thickness, side_edges=None, body=None):
    """Sew the approved panel outlines on the support and build their lining."""
    profiles = {key: np.argwhere(edge)[:, ::-1] + .5 for key, edge in (side_edges or {}).items()
                if edge.any()}
    coverage = cover_shoulders(base, camera, outlines) if "180" in outlines else None
    mesh, rim, report = build_panel_shell(base, camera, outlines, body=body, profiles=profiles)
    report["support_coverage"] = coverage
    shell = line_surface(mesh.vertices, mesh.faces, rim, thickness=thickness, smooth_steps=0)
    return shell, report


def _edge_trees(own_edges):
    return {angle: cKDTree(np.argwhere(mark)[:, ::-1] + .5)
            for angle, mark in own_edges.items() if np.any(mark)}


def _visible_weight(points, normals, camera, view):
    turn = np.deg2rad(view["turn"])
    eye = np.array([np.sin(turn) * camera["distance_m"], camera["height_m"],
                    np.cos(turn) * camera["distance_m"]])
    toward = eye - points
    toward /= np.linalg.norm(toward, axis=1, keepdims=True)
    return np.einsum("ij,ij->i", normals, toward)


def _section_coordinates(points, bounds):
    center = bounds.mean(axis=0)
    turn = np.arctan2(points[:, 0] - center[0], points[:, 2] - center[2]) % (2 * np.pi)
    turns, rows = _SECTION_GRID
    return (turn * (turns / (2 * np.pi)),
            np.clip((points[:, 1] - bounds[0, 1]) * (rows - 1) / max(.001, np.ptp(bounds[:, 1])), 0, rows - 1))


def _fair_hidden_axilla(shell, planes, camera, evidence):
    """Continue hidden arm rims into the trunk without moving seen arcs."""
    points = shell.outer_vertices
    shift = np.zeros_like(points)
    if not evidence or not len(shell.rim):
        return shift
    rim = np.unique(shell.rim)
    edge_distance = np.full(len(rim), np.inf)
    for angle, tree in _edge_trees({key: marks.own for key, marks in evidence.items()}).items():
        view = camera["views"][angle]
        xy, inverse = project(points[rim], camera, view)
        distance, _ = tree.query(xy)
        edge_distance = np.minimum(edge_distance, distance / (view["focal_pixels"] * inverse))
    free = np.clip((edge_distance - .005) / .018, 0., 1.)
    for opening, axis in planes:
        if opening.radius is None:
            continue
        relative = points[rim] - opening.origin
        station = relative @ axis
        height = -relative[:, 1] / opening.radius
        low = np.clip((height - .49) / .46, 0., 1.)
        high = np.clip((1.63 - height) / .48, 0., 1.)
        blend = low * high
        blend *= blend * (3 - 2 * blend)
        travel = free * blend * np.clip(station - opening.radius * .045, 0., opening.radius * .21)
        shift[rim] -= travel[:, None] * axis
    source = shift[rim]
    distance, ids = cKDTree(points[rim]).query(points, k=min(8, len(rim)))
    trust = np.exp(-.5 * (distance / .009)**2)
    spread = (source[ids] * trust[..., None]).sum(axis=1) / np.maximum(1e-8, trust.sum(axis=1))[:, None]
    fade = np.clip(1. - distance[:, 0] / .024, 0., 1.)**2
    shift = spread * fade[:, None]
    shift[rim] = source
    return shift


def _outline_push(mesh, camera, trees, reference=None, prior=None, original=None):
    """Fit a smooth displacement field to the visible silhouette only."""
    reference = mesh if reference is None else reference
    points, normals = reference.vertices, reference.vertex_normals
    if original is None:
        original = (mesh.vertices.copy(), mesh.vertex_normals.copy())
    original_points, original_normals = original
    bounds = np.stack((original_points.min(axis=0), original_points.max(axis=0)))
    amount, weight = np.zeros((len(points), 2)), np.zeros(len(points))
    for angle, tree in trees.items():
        view = camera["views"][angle]
        xy, inverse = project(points, camera, view)
        indices, bary, _, _ = fill(xy[reference.faces], camera["image_size"], -inverse[reference.faces])
        footprint = indices >= 0
        row, col = np.nonzero(footprint & ~binary_erosion(footprint))
        if not len(row):
            continue
        samples = np.c_[col + .5, row + .5]
        distance, matched = cKDTree(samples).query(tree.data)
        faces = reference.faces[indices[row[matched], col[matched]]]
        weights = bary[row[matched], col[matched]]
        locations = np.einsum("ni,nij->nj", weights, points[faces])
        direction = np.einsum("ni,nij->nj", weights, normals[faces])
        projected, depth = project(locations,camera,view)
        shifted, _ = project(locations + direction * .001, camera, view)
        derivative = (shifted - projected) * 1000.
        raised, _ = project(locations + _UP * .001, camera, view)
        vertical = (raised - projected) * 1000.
        difference = tree.data - projected
        jacobian = np.stack((derivative, vertical), axis=-1)
        normal = np.einsum("nki,nkj->nij", jacobian, jacobian)
        normal += np.diag([90.**2, 170.**2])
        rhs = np.einsum("nki,nk->ni", jacobian, difference)
        move = np.linalg.solve(normal, rhs[..., None])[..., 0]
        trust = np.maximum(0., 1 - distance / (.042 * view["focal_pixels"] * depth))
        trust *= np.minimum(1., np.linalg.norm(derivative, axis=1) / 300)
        delta = np.clip(move, [-.020, -.016], [.032, .019]) * trust[:, None]
        np.add.at(amount, faces.ravel(), (weights[..., None] * delta[:, None, :]).reshape(-1, 2))
        np.add.at(weight, faces.ravel(), (weights * trust[:, None]).ravel())
    turn, height = _section_coordinates(points, bounds)
    turns, rows = _SECTION_GRID
    cells = (np.floor(turn).astype(int) % turns, np.rint(height).astype(int).clip(0, rows - 1))
    values, trust = np.zeros((*_SECTION_GRID, 2)), np.zeros(_SECTION_GRID)
    np.add.at(values, cells, amount)
    np.add.at(trust, cells, weight)
    values = gaussian_filter(values, (1.25, 1., 0.), mode=("wrap", "nearest", "nearest"))
    trust = gaussian_filter(trust, (1.25, 1.), mode=("wrap", "nearest"))
    field = values / np.maximum(trust[..., None], .14)
    if prior is not None:
        field += prior
    lower, upper = field.copy(), field.copy()
    limit = .002 / np.sqrt(2)
    for _ in range(turns // 2 + rows):
        for index in (-1, 1):
            lower = np.minimum(lower, np.roll(lower, index, axis=0) + limit)
            upper = np.maximum(upper, np.roll(upper, index, axis=0) - limit)
        lower[:, 1:] = np.minimum(lower[:, 1:], lower[:, :-1] + limit)
        lower[:, :-1] = np.minimum(lower[:, :-1], lower[:, 1:] + limit)
        upper[:, 1:] = np.maximum(upper[:, 1:], upper[:, :-1] - limit)
        upper[:, :-1] = np.maximum(upper[:, :-1], upper[:, 1:] - limit)
    field = (lower + upper) / 2
    periodic = np.vstack((field, field[:1]))
    coords = _section_coordinates(original_points, bounds)
    smooth = map_coordinates(periodic[..., 0], coords, order=1, mode="nearest")
    lift = map_coordinates(periodic[..., 1], coords, order=1, mode="nearest")
    mesh.vertices = original_points + original_normals * smooth[:, None] + _UP * lift[:, None]
    return field


def _coefficients(points, origin, axis):
    trial = np.eye(3)[np.argmin(abs(axis))]
    u = np.cross(axis, trial)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    relative = points - origin
    angle = np.arctan2(relative @ v, relative @ u)
    return np.c_[np.ones(len(points)), np.cos(angle), np.sin(angle), np.cos(2 * angle), np.sin(2 * angle)]


def _opening_field(mesh, opening, camera, trees):
    """Fit a periodic axial edge curve using measured visible rim evidence."""
    points, normals = mesh.vertices, mesh.vertex_normals
    axis = _axis(opening)
    relative = points - opening.origin
    station = relative @ axis
    transverse = np.linalg.norm(relative - station[:, None] * axis, axis=1)
    radius = opening.radius if opening.radius is not None else np.inf
    if radius <= 0:
        raise ValueError("The opening radius must be positive.")
    use = np.flatnonzero(abs(station) < .014)
    use = use[transverse[use] < radius * 1.15]
    if not len(use) or not trees:
        return np.maximum(-station, transverse - radius), 0
    on_plane = points[use] - station[use, None] * axis
    basis = _coefficients(on_plane, opening.origin, axis)
    rows, targets = [], []
    for angle, tree in trees.items():
        view = camera["views"][angle]
        xy, inverse = project(on_plane, camera, view)
        shifted, _ = project(on_plane + axis * .001, camera, view)
        derivative = (shifted - xy) * 1000
        magnitude = np.linalg.norm(derivative, axis=1)
        distance, index = tree.query(xy)
        facing = _visible_weight(on_plane, normals[use], camera, view)
        reach = .050 if abs(axis[1]) > .75 else .027
        good = (facing > .25) & (magnitude > 120) & (distance < reach * view["focal_pixels"] * inverse)
        delta = tree.data[index] - xy
        move = (delta * derivative).sum(axis=1) / np.maximum(1., magnitude**2)
        residual = np.linalg.norm(delta - derivative * move[:, None], axis=1)
        good &= residual < .008 * view["focal_pixels"] * inverse
        if good.any():
            trust = np.sqrt(facing[good])
            rows.append(basis[good] * trust[:, None])
            # The opening can be lowered into the body-grown surface.
            # Extending toward a stump end is limited to the remaining wall.
            targets.append(np.clip(move[good], -reach, .012) * trust)
    if not rows:
        return np.maximum(-station, transverse - radius), 0
    evidence = sum(map(len, targets))
    damping = np.diag([.7, 1., 1., 2., 2.]) * np.sqrt(evidence / 24)
    fit = np.linalg.lstsq(np.vstack([*rows, damping]), np.concatenate([*targets, np.zeros(5)]), rcond=None)[0]
    mark = np.clip(_coefficients(points, opening.origin, axis) @ fit, -.050, .012) - station
    return np.maximum(mark, transverse - radius), evidence


def _panel_field(mesh, camera, outlines):
    """Use marks only on the face a drawing sees, with no back-side vote."""
    total = np.zeros(len(mesh.vertices))
    weights = np.zeros(len(mesh.vertices))
    for angle, mask in outlines.items():
        view = camera["views"][angle]
        xy, inverse = project(mesh.vertices, camera, view)
        signed = gaussian_filter(distance_transform_edt(mask) - distance_transform_edt(~mask), 1.4)
        marked = map_coordinates(signed, [xy[:, 1] - .5, xy[:, 0] - .5],
                                 order=1, mode="constant", cval=-100)
        facing = _visible_weight(mesh.vertices, mesh.vertex_normals, camera, view)
        confidence = np.maximum(0., facing - .19)
        total += marked / (inverse * view["focal_pixels"]) * confidence
        weights += confidence
    return np.divide(total, weights, where=weights > 0, out=np.full(len(total), -.035))


def _front_opening(mesh, camera, mask):
    """Read the central gap between the two visible front edges."""
    view = camera["views"]["000"]
    axis = int(np.clip(round(view["axis_column"]), 0, mask.shape[1] - 1))
    columns = np.arange(mask.shape[1])
    left, right = mask[:, :axis], mask[:, axis:]
    if not left.size or not right.size:
        raise ValueError("A front opening needs garment marks on both sides of the front axis.")
    occupied = left.any(axis=1) & right.any(axis=1)
    before = axis - 1 - left[:, ::-1].argmax(axis=1)
    after = axis + right.argmax(axis=1)
    gap = occupied[:, None] & (columns > before[:, None]) & (columns < after[:, None])
    if not gap.any():
        return np.full(len(mesh.vertices), .050)
    first = np.flatnonzero(gap.any(axis=1))[0]
    gap[:first] = gap[first]
    signed = gaussian_filter(distance_transform_edt(~gap) - distance_transform_edt(gap), 1.5)
    xy, inverse = project(mesh.vertices, camera, view)
    sampled = map_coordinates(signed, [xy[:, 1] - .5, xy[:, 0] - .5],
                              order=1, mode="constant", cval=100)
    facing = _visible_weight(mesh.vertices, mesh.vertex_normals, camera, view)
    return np.maximum(sampled / (inverse * view["focal_pixels"]), (.26 - facing) * .055)


def _anchors(points, mesh, support_anchors):
    nearest, _, face = closest_support(mesh, points)
    if support_anchors is None:
        return nearest
    ids = mesh.faces[face]
    bary = np.clip(trimesh.triangles.points_to_barycentric(mesh.vertices[ids], nearest), 0., 1.)
    bary /= np.maximum(1e-12, bary.sum(axis=1, keepdims=True))
    if support_anchors.shape[1] == 3:
        support_anchors = np.c_[support_anchors, np.ones(len(support_anchors))]
    values = support_anchors.reshape(len(mesh.vertices), -1, 4)[ids].copy()
    values[..., 3] *= bary[:, :, None]
    return values.reshape(len(points), -1)


def _seat_wall(shell, skin, gap, shift=None):
    """Clear the actual skin at the openings as well as over the smooth volume."""
    count = len(shell.outer_vertices)
    inside = shell.closed_vertices[count:2 * count]
    skin_vertices = cKDTree(skin.vertices)
    shift = np.zeros_like(inside) if shift is None else shift.copy()
    near = skin_vertices.query(inside + shift)[0] < .022
    if not near.any():
        return shift
    local = np.flatnonzero(near)
    distances, neighbours = cKDTree(inside).query(inside, k=7)
    weights = np.exp(-.5 * (distances / .009)**2)
    for _ in range(3):
        nearest, length, ids = closest_support(skin, inside[local] + shift[local])
        normal = skin.face_normals[ids]
        signed = length * np.sign(np.einsum("ij,ij->i", inside[local] + shift[local] - nearest, normal))
        delta = np.maximum(0., gap + .0006 - signed)
        if not (delta > .0007).any():
            break
        correction = np.zeros_like(inside)
        correction[local] = np.minimum(delta, .020)[:, None] * normal
        smoothed = (correction[neighbours] * weights[:, :, None]).sum(axis=1) / weights.sum(axis=1)[:, None]
        shift += .8 * correction + .2 * smoothed
    return shift


def _drop_punctures(base, mark, pitch):
    """Bridge isolated sub-resolution cut islands while leaving the rims free."""
    negative = mark < 0
    edges = base.edges_unique[negative[base.edges_unique].all(axis=1)]
    connected = trimesh.graph.connected_components(edges, nodes=np.flatnonzero(negative))
    for part in connected:
        if len(part) < 24 and np.linalg.norm(np.ptp(base.vertices[part], axis=0)) < pitch * 3.7:
            mark[part] = abs(mark[part])
    return mark


def _cut_grown_surface(base, camera, outlines, planes, edge_evidence, trees, thickness, open_panel, front_open, pitch):
    fields, observations = [], []
    ray_report = {}
    for opening, _ in planes:
        values, count = _opening_field(base, opening, camera, trees)
        fields.append(values)
        observations.append(count)
    if open_panel:
        fields.append(_panel_field(base, camera, outlines))
    if front_open:
        fields.append(_front_opening(base, camera, outlines["000"]))
    prior = np.minimum.reduce(fields)
    if not edge_evidence:
        shell = cut_surface(base.vertices, base.faces, _drop_punctures(base, prior, pitch), thickness=thickness)
        return shell, fields, observations, ray_report
    observed = constrain_to_seen(base, camera, edge_evidence, prior)
    if open_panel or front_open:
        shell = cut_surface(base.vertices, base.faces, _drop_punctures(base, observed, pitch), thickness=thickness)
        return shell, fields, observations, ray_report
    # Contradictory projected seams may punch islands into the wall or join
    # unrelated openings. Prefer the strongest correction that keeps the
    # declared aperture topology.
    shell = cut_surface(base.vertices, base.faces, _drop_punctures(base, observed, pitch), thickness=thickness)
    error = abs(len(opening_loops(shell.rim)) - len(planes))
    if error:
        for blend in (.72, .43, 0.):
            mark = _drop_punctures(base, prior + blend * (observed - prior), pitch)
            candidate = cut_surface(base.vertices, base.faces, mark, thickness=thickness)
            remaining = abs(len(opening_loops(candidate.rim)) - len(planes))
            if remaining < error:
                shell, error = candidate, remaining
            if not error:
                break
    return shell, fields, observations, ray_report


def grow_panel(body, camera, outlines, openings, *, support=None, support_anchors=None,
               region=None, own_edges=None, thickness=.003, binding="soft", bone=None,
               clearance=.003, open_panel=False, front_open=False, pitch=.004, press_lower=True,
               edge_evidence=None, view_roll_degrees=0., pose_angles=None, coupled_fit=False,
               thin_overlays=None, completed_outlines=None, side_edges=None):
    """Return a lined shell, bind samples, join edges and a pressed underlayer.

    Body is the closed skin. Support is the optional fitted layer immediately
    below the panel. Pass press_lower=False for a rigid support. Openings use +Y-up metre coordinates. Only explicitly
    supplied own-edge pixels influence the outline fit. The stack's normal
    soft binding uses the returned skin locations for both weights and keys.
    The coupled fit takes a thin overlay per view as (mask, silhouette, thickness_mm).
    """
    if binding not in ("soft", "stiff") or (binding == "stiff" and not bone):
        raise ValueError("Choose soft binding or supply a bone for stiff binding.")
    if not all(np.isfinite(v) and v > 0 for v in (thickness, clearance, pitch)):
        raise ValueError("Supply positive wall thickness, clearance and voxel pitch in metres.")
    if not np.isfinite(view_roll_degrees) or not 0 <= view_roll_degrees <= 8:
        raise ValueError("Image roll must be between zero and eight degrees.")
    if coupled_fit and not edge_evidence:
        raise ValueError("Supply registered edges for the coupled fit.")
    if support_anchors is not None and (support is None or len(support_anchors) != len(support.vertices)):
        raise ValueError("Supply one support anchor row per vertex of the lower layer.")
    if open_panel and not outlines:
        raise ValueError("An open panel needs registered masks for the part it covers.")
    if front_open and ("000" not in outlines or not outlines["000"].any()):
        raise ValueError("A front opening needs a registered front mask showing both edges.")
    if not openings and not open_panel:
        raise ValueError("An encircling panel needs its anatomical opening planes.")
    if region is None:
        region = body.bounds
    region = np.asarray(region)
    if region.shape != (2, 3) or not np.isfinite(region).all() or np.any(region[0] >= region[1]):
        raise ValueError("Supply ordered lower and upper corners for the fitted region, in metres.")
    trees = _edge_trees(own_edges or {})
    silhouettes = _edge_trees({angle: marks.silhouette for angle, marks in (edge_evidence or {}).items()})
    pose_evidence = {angle: marks for angle, marks in (edge_evidence or {}).items()
                     if view_roll_degrees and (pose_angles is None or angle in pose_angles)}
    camera = dict(camera, views={angle: dict(view, middle_row=view.get("middle_row", camera.get("middle_row")))
                                 for angle, view in camera.get("views", {}).items()})
    volume = support if support is not None and support.is_watertight and support.volume > 0 else body
    if coupled_fit:
        pitch = min(pitch, .0035)
    base = _support_volume(volume, openings, region, pitch, clearance + thickness, binding)
    planes = [(opening, _axis(opening)) for opening in openings]
    original = (base.vertices.copy(), base.vertex_normals.copy())
    controls = np.zeros((*_SECTION_GRID, 2))
    fit_args = (camera, outlines, planes, edge_evidence, trees, thickness, open_panel, front_open, pitch)
    joint_report = {}
    if coupled_fit:
        joint_report["base_edge_median_mm"] = float(np.median(base.edges_unique_length) * 1000)
        joint_report["uncut"] = fit_uncut_panel(base, camera, edge_evidence, thin_overlays=thin_overlays,
                                               view_roll_degrees=view_roll_degrees)
    panel_fit = completed_outlines is not None or (not front_open and "000" in outlines and
                                                 (open_panel or "180" in outlines))
    if panel_fit:
        if completed_outlines is None:
            angles = ("000",) if open_panel else ("000", "180")
            completed_outlines = {}
            for key in angles:
                mask = outlines[key]
                edge = (own_edges or {}).get(key, mask & ~binary_erosion(mask))
                completed = complete_outline(mask, edge, camera["views"][key]["axis_column"])
                completed_outlines[key] = smooth_outline(completed)[0]
        shell, ray_report = fit_grown_openings(
            base, camera, completed_outlines, thickness=thickness, side_edges=side_edges, body=body)
        fields = [-(base.vertices - opening.origin) @ axis for opening, axis in planes]
        observations = []
    else:
        shell, fields, observations, ray_report = _cut_grown_surface(base, *fit_args)
    fit_rounds = 1
    for _ in range(4 if not panel_fit and not coupled_fit and (silhouettes or pose_evidence) else 0):
        if pose_evidence:
            fit_image_pose(base, camera, pose_evidence, shell, view_roll_degrees)
        exterior = trimesh.Trimesh(shell.outer_vertices, shell.outer_triangles, process=False)
        previous_points = base.vertices.copy()
        updated = _outline_push(base, camera, silhouettes, exterior, controls, original)
        if abs(updated - controls).max() < .00025 and not pose_evidence:
            base.vertices = previous_points
            break
        controls = updated
        shell, fields, observations, ray_report = _cut_grown_surface(base, *fit_args)
        fit_rounds += 1
    axilla = np.zeros_like(shell.outer_vertices) if panel_fit else _fair_hidden_axilla(shell, planes, camera, edge_evidence)
    shift = axilla if panel_fit else _seat_wall(shell, body, clearance, axilla)
    edge_shift = shift[shell.rim[:, 0]]
    outer = trimesh.Trimesh(shell.outer_vertices + shift, shell.outer_triangles, process=False)
    positions = shell.closed_vertices + np.vstack((shift, shift, edge_shift, edge_shift, edge_shift))
    mesh = trimesh.Trimesh(positions, shell.closed_triangles, process=False)
    verify_shell(mesh)
    count = len(outer.vertices)
    lining = trimesh.Trimesh(mesh.vertices[count:2 * count], outer.faces, process=False)
    centers = outer.vertices[shell.rim].mean(axis=1)
    if openings:
        distances = np.column_stack([abs((centers - opening.origin) @ _axis(opening)) for opening in openings])
        joins = np.asarray([opening.join for opening in openings])
        owner = np.argmin(np.column_stack([abs(field) for field in fields[:len(openings)]]), axis=1)
        # The new cut vertices do not index the uncut surface. Evaluate the
        # opening fields there with their nearest base samples.
        nearest = cKDTree(base.vertices).query(centers)[1]
        owner_distance = distances[np.arange(len(centers)), owner[nearest]]
        join_edges = shell.rim[joins[owner[nearest]] & (owner_distance < .055)]
    else:
        join_edges = np.empty((0, 2), dtype=int)
    pressed, pressure = (press_under(support, lining, body, gap=clearance)
                         if support is not None and press_lower else (None, None))
    reference = support if support_anchors is not None else body
    anchors = _anchors(mesh.vertices, reference, support_anchors) if binding == "soft" else None
    outer_anchors = anchors[:count] if anchors is not None else None
    disagreements = []
    if edge_evidence:
        from ..drawing_agreement import drawing_disagreements

        disagreements = drawing_disagreements(
            outer.vertices, camera, {angle: mark.seen for angle, mark in edge_evidence.items()},
            {angle: np.argwhere(mark.silhouette)[:, ::-1] + .5 for angle, mark in edge_evidence.items()},
            {angle: mark.unknown | mark.occluders for angle, mark in edge_evidence.items()}, 7.,
        )
    return GrownPanel(mesh, outer, lining, shell.rim, join_edges, anchors, outer_anchors,
                      bone if binding == "stiff" else None, pressed,
                      {"binding": binding, "wall_mm": thickness * 1000, "opening_samples": observations,
                       "drawings_disagree": disagreements,
                       "outline_views": sorted(silhouettes), "opening_rays": ray_report, "press": pressure,
                       "fit_rounds": fit_rounds,
                       "joint_fit": joint_report,
                       "view_turns": {angle: view["turn"] for angle, view in camera["views"].items()} if coupled_fit else {},
                       "image_adjustments": {angle: view["image_adjustment"] for angle, view in camera["views"].items()
                                             if (coupled_fit or angle in pose_evidence) and "image_adjustment" in view},
                       "hidden_axilla_max_mm": round(float(np.linalg.norm(axilla, axis=1).max()) * 1000, 2),
                       "max_skin_seat_mm": round(float(np.linalg.norm(shift, axis=1).max()) * 1000, 2)})
