"""Place an object-only mesh using the dressed cut, then fit its clearance."""
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import trimesh

from capabilities.garmentextract.finish import deterrace, graph
from capabilities.garmentextract.fit import signed_surface
from capabilities.garmentextract.marks import project, resize_mask
from capabilities.retexture.raster import silhouette


def placed(object_mesh, reference, *, uniform=False):
    """Put a front-facing unit-cube object in the reference cut's metre frame."""
    before = np.quantile(object_mesh.vertices, [.01, .99], axis=0)
    after = np.quantile(reference.vertices, [.01, .99], axis=0)
    width = np.ptp(before, axis=0)
    if np.any(width < 1e-5) or np.any(np.ptp(after, axis=0) < 1e-5):
        raise ValueError("The object and reference need a non-flat 3D extent in all three axes")
    scales = np.ptp(after, axis=0) / width
    if uniform:
        scales[:] = scales[1]
    offset = after.mean(0) - before.mean(0) * scales
    transform = np.eye(4)
    transform[:3, :3] *= scales
    transform[:3, 3] = offset
    result = object_mesh.copy()
    result.apply_transform(transform)
    return result, transform


def placed_from_marks(object_mesh, camera, piece, *, uniform=False):
    """Solve translation and three scales from registered drawing silhouettes."""
    marked = {}
    for angle, mask in piece["masks"].items():
        y, x = np.where(mask & ~piece.get("unknown",{}).get(angle,np.zeros_like(mask,dtype=bool)))
        if len(x) >= 16:
            marked[angle] = np.quantile(np.c_[x,y],[.01,.99],axis=0)
    if not marked:
        raise ValueError("An unmeasured object needs a visible silhouette in at least one view")
    center = np.asarray(object_mesh.bounds).mean(axis=0)
    points = np.asarray(object_mesh.vertices)[::max(1,len(object_mesh.vertices)//12000)] - center
    extent = np.maximum(.001, np.ptp(points,axis=0))
    across, centres, heights, widths, vertical = [], [], [], [], []
    for angle, box in marked.items():
        view = camera["views"][angle]
        unit = camera["distance_m"] / view["focal_pixels"]
        yaw = np.deg2rad(view["turn"])
        direction = np.array([np.cos(yaw), 0., -np.sin(yaw)])
        across.append(direction[[0, 2]])
        centres.append((box[:, 0].mean() - view["axis_column"]) * unit)
        widths.append(np.ptp(box[:, 0]) * unit / max(.001, np.ptp(points @ direction)))
        heights.append(np.ptp(box[:, 1]) * unit / extent[1])
        middle = view.get("middle_row", camera.get("middle_row"))
        tilt = np.deg2rad(view["tilt_down_degrees"])
        vertical.append(camera["height_m"] - unit * (box[:, 1].mean() - middle)
                        - camera["distance_m"] * np.tan(tilt))
    x, z = np.linalg.lstsq(across, centres, rcond=.05)[0]
    height = np.median(heights)
    across = np.asarray(across) ** 2
    horizontal = (across.T @ widths + .1 * height) / (across.sum(axis=0) + .1)
    start = np.r_[np.log(np.maximum(.001, [horizontal[0], height, horizontal[1]])),
                  x, np.median(vertical), z]
    dimensions = 1 if uniform else 3
    if uniform:
        start = start[[1,3,4,5]]

    def error(p):
        moved = points*np.exp(p[:dimensions])+p[dimensions:]
        residual = []
        for angle, target in marked.items():
            uv,_ = project(moved,camera,camera["views"][angle])
            bounds = np.quantile(uv,[.01,.99],axis=0)
            residual.extend(((bounds-target) / 24).ravel())
        residual.extend((p[:dimensions]-start[:dimensions])*.38)
        residual.extend((p[dimensions:]-start[dimensions:])*.26)
        return residual

    lower = np.r_[start[:dimensions]-1.3,start[dimensions:]-.52]
    upper = np.r_[start[:dimensions]+1.3,start[dimensions:]+.52]
    fitted = least_squares(error,start,bounds=(lower,upper),loss="soft_l1",max_nfev=65).x
    scale = np.repeat(np.exp(fitted[0]),3) if uniform else np.exp(fitted[:3])
    matrix = np.diag([*scale,1.])
    matrix[:3,3] = fitted[dimensions:]-center*scale
    result = object_mesh.copy()
    result.apply_transform(matrix)
    return result,matrix


def drawing_scores(mesh, camera, piece):
    """Visible mask coverage with unknown pixels kept out of the score."""
    width, height = camera["image_size"]
    scale = min(1., 450 / max(width, height))
    shape = round(width * scale), round(height * scale)
    result = {}
    for angle, mask in piece["masks"].items():
        xy, _ = project(mesh.vertices, camera, camera["views"][angle])
        seen = silhouette((xy*scale)[mesh.faces],shape)
        target = resize_mask(mask, seen.shape)
        unknown = piece.get("unknown", {}).get(angle)
        known = np.ones(seen.shape, bool) if unknown is None else ~resize_mask(unknown, seen.shape)
        # Masked areas may hide the garment behind body parts or another layer.
        # Extra silhouette by that occlusion is a diagnostic, not missing cloth.
        visible = np.count_nonzero(target & known)
        if not visible:
            continue
        true = (seen & target & known).sum()
        total = ((seen | target) & known).sum()
        result[angle] = {"iou": round(float(true / max(total, 1)), 4),
                         "coverage": round(float(true / visible), 4)}
    return result


def place_pair(mesh, camera, mark, original, turn_degrees=0, floor=None, *, uniform=False):
    """Place each side independently, mirroring only the supplied object member."""
    pieces, transforms = [], {}
    for side in ("left","right"):
        masks = {}
        for angle,value in mark["masks"].items():
            if angle not in ("090","270"):
                own_left = side=="left"
                keep_right_half = own_left == (np.cos(np.deg2rad(camera["views"][angle].get("turn",float(angle)))) > 0)
                column = camera["views"][angle]["axis_column"]
                half = (np.arange(value.shape[1]) >= column) == keep_right_half
                masks[angle] = value & half[None,:]
            elif angle == ("090" if side=="left" else "270"):
                labels,count = ndimage.label(value)
                areas = np.bincount(labels.ravel(),minlength=count+1)
                areas[0]=0
                masks[angle] = labels==areas.argmax() if areas.any() else value
        selected = mesh.copy()
        mirror=np.diag([1. if side==original else -1.,1.,1.,1.])
        selected.apply_transform(mirror)
        turn=turn_degrees if side==original else -turn_degrees
        angle=np.deg2rad(turn)
        yaw=trimesh.transformations.rotation_matrix(angle,[0,1,0],selected.bounds.mean(0))
        selected.apply_transform(yaw)
        result, matrix = placed_from_marks(selected,camera,{"masks":masks,"unknown":mark.get("unknown",{})},uniform=uniform)
        if floor is not None:
            shift=floor-result.bounds[0,1]
            result.apply_translation([0,shift,0])
            matrix[1,3]+=shift
        pieces.append(result)
        transforms[side]=(matrix@yaw@mirror).tolist()
    return trimesh.util.concatenate(pieces),transforms


def cloth_shape(mesh):
    """Accept a closed object, with a small-hole repair before refusing it."""
    piece = mesh.copy()
    if not piece.is_watertight and isinstance(piece.visual, trimesh.visual.TextureVisuals):
        welded = piece.copy()
        welded.visual = welded.visual.to_color()
        welded.merge_vertices(merge_tex=True, merge_norm=True)
        if welded.is_watertight:
            piece = welded
    if not piece.is_watertight:
        piece.fill_holes()
    if not piece.is_watertight:
        raise ValueError("The object-only cloth has open edges after the small-hole repair")
    piece.fix_normals(multibody=True)
    if not piece.is_winding_consistent or piece.volume <= 1e-9:
        raise ValueError("The object-only cloth does not enclose a consistently wound volume")
    return piece


def clearance(mesh, layers, distance, *, limit=.035, rigid=False):
    """Push only the candidate piece out from the layers already fitted."""
    result = mesh.copy()
    initial = np.asarray(mesh.vertices)
    current = initial.copy()
    topology = graph(mesh.faces, len(initial))
    for _ in range(8):
        if rigid:
            break
        thrust = np.zeros_like(initial)
        confidence = np.zeros(len(initial))
        for i, lower in enumerate(layers):
            gap, normal = signed_surface(lower, current)
            # A loose lining can be far from the body by design. Consider
            # current shell contacts and exclude the far side of other parts.
            near = (gap > -.09) & (gap < distance)
            if i:
                near &= np.sum(mesh.vertex_normals * normal, axis=1) > .08
            pressure = np.where(near, np.clip(distance - gap + .0005, 0, .012), 0)
            thrust += normal * pressure[:, None]
            confidence += pressure > 0
        if not np.any(confidence):
            break
        move = thrust / np.maximum(1., confidence[:, None])
        for _ in range(4):
            move = .69*move + .31*(topology @ move)
        delta = current + move - initial
        delta /= np.maximum(1., np.linalg.norm(delta, axis=1, keepdims=True) / limit)
        current = initial + delta
    result.vertices = current
    sampled = []
    samples = np.vstack((result.vertices, result.triangles_center))
    for i, lower in enumerate(layers):
        gap, _ = signed_surface(lower, samples)
        inside = gap < -.001
        # Report the exact posed BVH intersection separately. Signed distance
        # to an isolated closed cloth shell can use its inward-facing lining.
        sampled.append({"layer_index": i, "inside_samples": int(inside.sum()),
                        "below_requested_samples": int((gap < distance).sum()),
                        "samples": len(samples)})
    moved = np.linalg.norm(current-initial, axis=1)
    return result, {"max_adjustment_mm": round(float(moved.max()*1000), 2),
                    "requested_mm": round(distance*1000, 2), "sampled": sampled}


def limit_terraces(mesh, mm):
    result = mesh.copy()
    if mm:
        result.vertices = deterrace(mesh, np.zeros(len(mesh.vertices), bool), mm*.001)
    return result


def reference_error(shape, reference):
    a, b = shape.vertices, reference.vertices
    p = cKDTree(a).query(b)[0]
    q = cKDTree(b).query(a)[0]
    return {"reference_to_object_p90_mm": round(float(np.quantile(p, .90)*1000), 2),
            "object_to_reference_p90_mm": round(float(np.quantile(q, .90)*1000), 2)}
