"""Seat a rigid fitting on its registered visible support."""

import numpy as np
import trimesh

from capabilities.garmentextract.projection import project


GAP = 0.0015


def front_ray(camera, view, pixel):
    yaw, tilt = np.deg2rad([view["turn"], view["tilt_down_degrees"]])
    side = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    toward = np.array([np.sin(yaw), 0.0, np.cos(yaw)])
    up = np.array([0.0, 1.0, 0.0])
    centre = camera["distance_m"] * toward + camera["height_m"] * up
    middle = view["middle_row"] if "middle_row" in view else camera["middle_row"]
    pixels = np.asarray(pixel)
    x, y = (
        np.stack((pixels[..., 0] - view["axis_column"], middle - pixels[..., 1]), axis=0)
        / view["focal_pixels"]
    )
    forward = -toward * np.cos(tilt) - up * np.sin(tilt)
    vertical = up * np.cos(tilt) - toward * np.sin(tilt)
    direction = forward + x[..., None] * side + y[..., None] * vertical
    return centre, direction / np.linalg.norm(direction, axis=-1, keepdims=True)


def surface_normals(mesh, points, faces):
    weights = trimesh.triangles.points_to_barycentric(mesh.triangles[faces], points)
    normals = np.sum(weights[:, :, None] * mesh.vertex_normals[mesh.faces[faces]], axis=1)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-8)



def relief_plate(piece, item):
    """Decode a generated plate once and raise bright metal within its bevels."""
    from PIL import Image
    from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
    picture = item.get("sheet_pictures",{}).get("000")
    if piece.visual.kind != "vertex" or not picture or not picture.is_file():
        return None
    rgb = np.asarray(piece.visual.vertex_colors)[:,:3].astype(float)/255.
    # The generated GLB has linear vertex colours. Assembly consumes sRGB.
    rgb = np.power(rgb,1/2.2)*255
    points = piece.vertices.copy()
    extent = np.ptp(points,axis=0)
    if extent[2]>.2*extent[0] or min(extent)<1e-6:
        return None
    with Image.open(picture) as im:
        sheet = np.asarray(im.convert("RGB"),float)
    metal = item.get("material_marks",{}).get("metal_000")
    if not metal or not metal.is_file():
        return None
    with Image.open(metal) as im:
        mask = np.asarray(im.convert("L"))>127
    if not mask.any() or mask.shape!=sheet.shape[:2]:
        return None
    ix = np.argwhere(mask)
    tone = sheet[mask]
    tone = tone[tone.mean(1)>=np.median(tone.mean(1))]
    tint = np.median(tone,axis=0)
    silver = rgb.mean(1)
    neutral = np.ptp(rgb,axis=1)<.2*silver
    if not neutral.any():
        return None
    if np.ptp(tint)<12:
        tint[:] = tint.mean()
    # A raised spine on each separate tooth, tapering to its own boundary.
    lo = ix.min(0)
    size = ix.max(0)-lo+1
    pixel = (points[:,:2]-points[:,:2].min(0))/extent[:2]
    coords = lo[:,None]+(size-1)[:,None]*np.array([1-pixel[:,1],pixel[:,0]])
    field = gaussian_filter(distance_transform_edt(mask),.55)
    distance = map_coordinates(field,coords,order=1)
    selected = neutral & (distance>.1)
    rgb[selected] = silver[selected,None]+(tint-tint.mean())
    peak = min(.0025,extent[2]*.5)
    profile = np.clip(distance/2.,0,1)
    depth = np.clip((points[:,2]-points[:,2].min())/(.75*extent[2]),0,1)
    rise = peak*profile*depth
    points[:,2] += rise
    piece.vertices = points
    piece.visual.vertex_colors = np.rint(rgb).clip(0,255).astype('uint8')
    return dict(peak_mm=round(float(rise.max())*1000,2), tint=tint.tolist())


def belt_tangent(path, point, width):
    """Direction of a carrier over the footprint of the attachment."""
    distances = np.linalg.norm(path-point,axis=1)
    j = np.argmin(distances)
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    near = abs(arc-arc[j]) <= width*.7
    if near.sum()<3 or np.ptp(arc[near])<width*.25:
        return None
    t = np.polyfit(arc[near],path[near],1)[0]
    return t/max(1e-9,np.linalg.norm(t))


def observed_roll(reference, camera, contact, right):
    """Use the widest rectified face to refine the local belt tangent."""
    if not reference:
        return 0.
    for angle in reference.get("views", []):
        view = camera["views"].get(f"{int(angle):03}")
        corners = np.asarray(reference.get("corners", {}).get(str(angle), []))
        if not view or corners.shape != (4, 2):
            continue
        top, bottom = corners[1]-corners[0], corners[2]-corners[3]
        if min(top[0], bottom[0]) <= 0:
            continue
        drawn = np.arctan2(*(top+bottom)[::-1])
        uv, _ = project(contact+np.array([[-.01],[.01]])*right, camera, view)
        direction = uv[1]-uv[0]
        if direction[0] <= 0:
            continue
        diff = np.arctan2(direction[1],direction[0])-drawn
        return float(np.clip(diff,-np.deg2rad(10),np.deg2rad(10)))
    return 0.


def seat(piece, supports, camera, mark, *, plate=None, rails=None, reference=None):
    """Use first visible contact and average the normals under the footprint."""
    visible = {angle: mask for angle, mask in mark["masks"].items()
               if angle in camera["views"] and mask.any()}
    if not visible:
        raise ValueError("A surface mount needs a registered visible mark")
    anchor_view = max(visible, key=lambda angle:
                      visible[angle].sum() / camera["views"][angle]["focal_pixels"]**2)
    front = camera["views"][anchor_view]
    samples = np.argwhere(visible[anchor_view])[:, ::-1] + 0.5
    pixel = np.median(samples, axis=0)
    low, high = np.quantile(samples, [0.15, 0.85], axis=0)
    grid = np.array(
        [(x, y) for y in np.linspace(low[1], high[1], 5) for x in np.linspace(low[0], high[0], 5)]
    )
    i = np.argmin(((grid[:, None] - samples[None, :]) ** 2).sum(axis=2), axis=1)
    names = list(supports)
    targets = {
        a: np.median(np.argwhere(m)[:, ::-1], axis=0) + 0.5
        for a, m in mark["masks"].items()
        if a in camera["views"] and m.any()
    }
    eye, rays, contacts, normal_samples, owners = first_hits(
        supports, camera, front, np.vstack((pixel, samples[i]))
    )
    if owners[0] < 0:
        raise ValueError("The fitting's visible mark misses the layers below it")
    origin = contacts[0]
    if len(targets) > 1:
        chosen = slide(supports, camera, targets, origin, eye, anchor_view=anchor_view)
        eye, rays, contacts, normal_samples, owners = first_hits(
            supports, camera, front, np.vstack((chosen, samples[i] + chosen - pixel))
        )
    ray = rays[0]
    name, contact = names[owners[0]], contacts[0]
    anchor = contact.copy()
    # Ignore grazing and remote hits. Average the usable footprint instead of
    # treating the belt edge or fold on the central ray as the tangent plane.
    facing = -(normal_samples * rays).sum(axis=1)
    nearby = (owners >= 0) & (np.linalg.norm(contacts - contact, axis=1) < 0.14) & (facing > 0.25)
    normal = normal_samples[nearby].mean(axis=0) if nearby.any() else normal_samples[0]
    normal /= np.linalg.norm(normal)
    if plate:
        # Let a suspended plate hang more upright than the sloping support.
        normal[1] *= .5
        normal /= np.linalg.norm(normal)
    incidence = float(normal @ -ray)
    if incidence < 0.2:
        raise ValueError("The fitting mark falls on a grazing surface")
    points = np.asarray(piece.vertices)
    centre = np.quantile(points, [0.02, 0.98], axis=0).mean(axis=0)
    # A thin attachment can straddle the turn of a belt. The centre
    # normal alone foreshortens it when both projections show its face.
    side = next((a for a in ("090","270") if a in targets), None) if "000" in targets else None
    spans = None
    if rails and not plate and side and np.ptp(points[:,2]) < .25*np.ptp(points[:,0]):
        spans = np.array([np.ptp(np.argwhere(mark["masks"][a]),axis=0)+1
                          for a in ("000",side)])
        if min(spans[:,0]) >= .85*max(spans[:,0]) and min(spans[:,1]) > .45*max(spans[:,1]):
            lateral = spans[1,1] * (-1 if side == "270" else 1)
            normal = np.array([lateral,0.,spans[0,1]])
            normal /= np.linalg.norm(normal)
        else:
            spans = None
    # Keep the fitting's horizontal axis level. Aligning only the normal
    # leaves a free roll, especially on a sloping chest.
    right = np.cross([0., 1., 0.], normal)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1., 0., 0.])
    right /= np.linalg.norm(right)
    roll = 0.
    tangent = None
    if rails and not plate:
        path = min(rails,key=lambda line:np.linalg.norm(line-contact,axis=1).min())
        tangent = belt_tangent(path,contact,np.ptp(points[:,0]))
        if tangent is not None:
            direction = tangent-normal*(normal@tangent)
            if abs(right@direction)>.4:
                direction *= np.sign(right@direction)
                roll = np.arctan2(np.cross(normal,right)@direction,right@direction)
                right = direction/np.linalg.norm(direction)
    rotation = np.column_stack((right, np.cross(normal, right), normal))
    local = (points - centre) @ rotation.T
    size_gain = 1.
    if spans is not None:
        heights = [np.ptp(project(local+contact,camera,camera["views"][a])[0][:,1])
                   for a in ("000",side)]
        size_gain = float(np.clip(np.mean(spans[:,0])/np.mean(heights),.85,1.25))
        local *= size_gain
    correction = 0.
    if rails and not plate and tangent is not None:
        correction = observed_roll(reference, camera, contact, right)
        right = right*np.cos(correction) + np.cross(normal,right)*np.sin(correction)
        roll += correction
        # A change in tilt alone must not change the physical dimensions.
        rotation = np.column_stack((right, np.cross(normal, right), normal))
        local = ((points - centre) @ rotation.T) * size_gain
    if plate:
        # Compensate foreshortening on sloped supports in the plate's plane.
        projected = project(local+contact,camera,front)[0]
        height = np.ptp(samples[:,1])+1
        ratio = np.clip(height/max(1.,np.ptp(projected[:,1])),.8,1.65)
        local += (ratio-1)*(points[:,1:2]-centre[1])*rotation[:,1]
        plate.update(height_px=float(height), vertical_gain=round(float(ratio),3))
    back = float((local @ normal).min())
    location = contact - ray * ((GAP - back) / incidence)
    # The back must clear the whole footprint, including seams or a second
    # layer that crosses it away from the central ray.
    placed = location + local
    uv, _ = project(placed, camera, front)
    cell = np.floor(uv / 2.0).astype(int)
    inward = np.linalg.norm(placed - eye, axis=1)
    order = np.argsort(-inward)
    _, keep = np.unique(cell[order], axis=0, return_index=True)
    picked = order[keep]
    _, rays = front_ray(camera, front, uv[picked])
    adjustment = 0.0
    vertices = placed[picked]
    for support_name, surface in supports.items():
        intersections, ray_id, tris = surface.ray.intersects_location(
            np.broadcast_to(eye, rays.shape).copy(), rays, multiple_hits=False
        )
        if not len(intersections):
            continue
        normals = surface.face_normals[tris]
        incidence = -(normals * ray).sum(axis=1)
        along = ((vertices[ray_id] - intersections) * rays[ray_id]).sum(axis=1)
        amount = along + GAP / np.maximum(incidence, 0.25)
        amount[incidence < 0.25] = -np.inf
        nearest = int(np.argmax(amount))
        if amount[nearest] > adjustment:
            adjustment = float(amount[nearest])
            if len(targets) == 1:
                name, contact = support_name, intersections[nearest]
    result = piece.copy()
    result.vertices = placed - ray * adjustment
    projected_centre = (location - ray * adjustment)[None]
    errors = {
        a: round(
            float(np.linalg.norm(project(projected_centre, camera, camera["views"][a])[0][0] - target)), 2
        )
        for a, target in targets.items()
    }
    return result, {
        "sheet_roll_correction_degrees": round(float(np.degrees(correction)),2),
        "size_gain": round(size_gain,4),
        "roll_degrees": round(float(np.degrees(roll)),2),
        "slide_mm": round(1000 * float(np.linalg.norm(anchor - origin)), 3),
        "contact_error_px": {
            a: round(
                float(np.linalg.norm(project(anchor[None], camera, camera["views"][a])[0][0] - target)), 2
            )
            for a, target in targets.items()
        },
        "centre_error_px": errors,
        "review_views": [a for a, e in errors.items() if e > 6],
        "support": name,
        "point": contact.tolist(),
        "normal": normal.tolist(),
        "clearance_mm": GAP * 1000,
        "anchor_view": anchor_view,
        "anchor_pixel": pixel.tolist(),
        "normal_samples": int(nearby.sum()),
        "footprint_clearance_mm": round(adjustment * 1000, 2),
        "centre_shift_mm": round(float(np.linalg.norm(location - ray * adjustment - centre)) * 1000, 2),
    }


def first_hits(supports, camera, front, pixels):
    eye, rays = front_ray(camera, front, pixels)
    nearest = np.full(len(rays), np.inf)
    contacts = np.zeros_like(rays)
    normal_samples = np.zeros_like(rays)
    owners = np.full(len(rays), -1)
    origins = np.broadcast_to(eye, rays.shape).copy()
    for owner, support in enumerate(supports.values()):
        points, indices, faces = support.ray.intersects_location(origins, rays, multiple_hits=False)
        if not len(points):
            continue
        distance = np.linalg.norm(points - eye, axis=1)
        winner = distance < nearest[indices]
        active = indices[winner]
        nearest[active] = distance[winner]
        contacts[active] = points[winner]
        normals = surface_normals(support, points[winner], faces[winner])
        sign = np.where((normals * rays[active]).sum(axis=1) > 0.0, -1.0, 1.0)
        normal_samples[active] = normals * sign[:, None]
        owners[active] = owner
    return eye, rays, contacts, normal_samples, owners


def slide(supports, camera, targets, origin, eye, *, anchor_view=None):
    """Search the nearest visible surface, refining around the best contact."""
    anchor_view = next(iter(targets)) if anchor_view is None else anchor_view
    front = camera["views"][anchor_view]
    best = targets[anchor_view]
    radius = 0.025 * front["focal_pixels"] / np.linalg.norm(eye - origin)
    for scale in (radius, radius / 4, radius / 16):
        grid = np.linspace(-scale, scale, 9)
        pixels = best + np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
        _, _, points, _, owners = first_hits(supports, camera, front, pixels)
        ok = (owners >= 0) & (np.linalg.norm(points - origin, axis=1) <= 0.025)
        if not ok.any():
            break
        error = np.zeros(ok.sum())
        for angle, target in targets.items():
            uv, _ = project(points[ok], camera, camera["views"][angle])
            error += np.linalg.norm(uv - target, axis=1)
        best = pixels[ok][np.argmin(error)]
    return best
