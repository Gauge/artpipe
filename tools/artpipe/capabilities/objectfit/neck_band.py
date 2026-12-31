"""Drape a closed neck cloth on radial sections of the neck skin."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from capabilities.garmentextract.projection import project
from .skin_shell import close_rim


def neck_wrap(body, camera, mark, pictures, neck):
    front = camera["views"]["000"]
    mask = mark["masks"]["000"]
    rows, cols = np.nonzero(mask)
    if not len(rows):
        raise ValueError("The neck wrap has no registered front edge")
    mid = np.asarray(neck, dtype=float)
    uv, depth = project(mid[None], camera, front)
    scale = 1 / (depth[0] * front["focal_pixels"])
    # Continue the lower edge under the neckline. Shoulder hits which
    # are wider than the drawing stay under the tunic.
    width = scale * np.ptp(cols)
    top = mid[1] + scale * (uv[0, 1] - rows.min())
    low = mid[1] + scale * (uv[0, 1] - rows.max()) - 0.025
    count = 96
    angle = np.arange(count) * 2 * np.pi / count
    rays = np.c_[np.sin(angle), np.zeros(count), np.cos(angle)]
    ts = np.linspace(0, 1, 24)
    grid = np.broadcast_to(mid, (len(ts), count, 3)).copy()
    grid[:, :, 1] = low + (top - low) * ts[:, None]
    directions = np.broadcast_to(rays, grid.shape).reshape(-1, 3)
    origins = grid.reshape(-1, 3)
    def trace():
        radius = np.zeros(len(origins))
        for offset in range(0, len(radius), count):
            hits, ids, _ = body.ray.intersects_location(
                origins[offset:offset+count], directions[offset:offset+count], multiple_hits=False
            )
            radius[offset+ids] = np.linalg.norm(hits-origins[offset+ids],axis=1)
        if np.mean(radius <= 0) > .05:
            raise ValueError("The neck joint misses the body surface")
        # A ray from the neck can stop on an internal wall below the jaw.
        # Approach the front from outside instead, excluding distant limbs.
        forward = directions[:,2] > .25
        extent = 1.2 * width
        hits, ids, _ = body.ray.intersects_location(
            origins[forward]+extent*directions[forward], -directions[forward], multiple_hits=False)
        slots = np.flatnonzero(forward)[ids]
        radius[slots] = np.maximum(radius[slots], ((hits-origins[slots])*directions[slots]).sum(1))
        # Where the shoulder replaces the neck, tuck the lower rim inside the wrap.
        radius = gaussian_filter1d(np.minimum(radius,np.where(forward & (origins[:,1]>mid[1]),.83,.6)*width).reshape(-1,count),1,axis=1,mode="wrap")
        return origins+radius.ravel()[:,None]*directions

    anchors = trace()
    # On a sloping chest the outward normal lifts the lower lip back up.
    # Reserve extra overlap only where the chest slopes away from the neck.
    slope = (anchors[0,2]-anchors[2*count,2])/(origins[2*count,1]-origins[0,1])
    extra = .018 * np.clip(2*slope,0.,1.)
    grid[:, :, 1] -= extra * (1-ts[:, None]) * np.maximum(rays[:, 2], 0)**4
    i = np.arange(len(origins) - count)
    j = i // count * count + (i + 1) % count
    faces = np.vstack([np.c_[i, j, i + count], np.c_[j, j + count, i + count]])
    k = np.arange(count)
    edge = np.c_[k, (k + 1) % count]
    rim = np.vstack([edge, edge[:, ::-1] + len(i)])
    t = np.repeat(ts, count)
    gap = 0.0055 + 0.0006 * (1 + np.sin(t * 5 * np.pi + directions[:, 0]))
    outer = anchors + directions * (gap + 0.002)[:, None]
    targets, weights, swatches = [], [], []
    for angle_id, picture in pictures.items():
        if angle_id not in camera["views"]:
            continue
        key = picture.parent.name
        label = picture.parent.parent/"_work/00-dressed/labels"/angle_id/(key+".png")
        evidence = np.asarray(Image.open(label).convert("L"))>127 if label.exists() else mark["masks"].get(angle_id)
        if evidence is None or not evidence.any():
            continue
        with Image.open(picture) as src:
            pixels = np.asarray(src.convert("RGBA"))
        clean = evidence & (pixels[:,:,3]>127)
        if clean.any():
            swatches.extend([np.median(pixels[clean,:3],axis=0)]*(2 if angle_id=="000" else 1))
        view = camera["views"][angle_id]
        yaw = np.deg2rad(view["turn"])
        edge,depth = project(outer[-count:],camera,view)
        columns = np.flatnonzero(evidence.any(0))
        height = np.interp(edge[:,0],columns,evidence[:,columns].argmax(0))
        targets.append((edge[:,1]-height)/depth/view["focal_pixels"])
        weights.append(np.maximum(0.,rays @ [np.sin(yaw),0.,np.cos(yaw)])**4)
    shift = np.zeros(count)
    if targets:
        shift = np.sum(np.multiply(targets,weights),axis=0)/np.maximum(.001,np.sum(weights,axis=0))
    origins[:,1] += t*np.tile(gaussian_filter1d(shift,3,mode="wrap"),len(ts))
    anchors = trace()
    # Reproject the shifted rings onto skin before adding thickness. A purely
    # radial offset can cross a sloping jaw or disappear under the trapezius.
    donor, shifts, triangles = body.nearest.on_surface(anchors)
    normal = body.face_normals[triangles].copy()
    normal = gaussian_filter1d(normal.reshape(-1,count,3),1,axis=1,mode="wrap").reshape(-1,3)
    normal /= np.maximum(1e-9,np.linalg.norm(normal,axis=1,keepdims=True))
    # Follow the outer envelope across concave folds where neighbouring skin
    # would otherwise intersect a normal offset.
    anchors = donor.copy()
    for _ in range(8):
        inside = anchors+normal*(gap[:,None]+(.002 if _%2 else 0.))
        nearest, distances, _ = body.nearest.on_surface(inside)
        short = distances < .005
        if not short.any():
            continue
        away = inside[short]-nearest[short]
        away /= np.maximum(1e-8,distances[short,None])
        anchors[short] += away*(.0053-distances[short,None])
    with Image.open(pictures["000"]) as picture:
        rgba = np.asarray(picture.convert("RGBA"))
    x = cols.min() + np.ptp(cols) * (0.5 + 0.49 * directions[:, 0])
    y = rows.max() - t * np.ptp(rows)
    _, near = cKDTree(np.c_[cols, rows]).query(np.c_[x, y])
    colours = rgba[rows[near], cols[near]]
    if swatches:
        # Preserve the drawn folds without repeating the front throat shadow all around.
        rgb = colours[:,:3].astype(float)
        colours[:,:3] = np.clip(rgb-np.median(rgb,axis=0)+np.mean(swatches,axis=0),0,255)
    mesh, _ = close_rim(anchors, normal, faces, rim, np.full(len(t), 0.002), colours, gap=gap)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("The neck wrap has an unclosed edge")
    actual = body.nearest.on_surface(mesh.vertices)[1]*1000
    underlap = mid[1]+scale*(uv[0,1]-rows.max())-anchors[:count,1]
    return mesh, np.vstack([donor,donor]), dict(
        front_limit_px=round(float(project(mesh.vertices[len(t)-count:len(t)],camera,front)[0][:,1].min())),
        gap_mm=np.round(np.percentile(actual,[0,50,100]),2).tolist(),
        outside_5_to_9_mm=int(np.count_nonzero((actual<5)|(actual>9))),
        front_underlap_mm=round(float(1000*underlap[0]),2),
        max_anchor_correction_mm=round(float(shifts.max()) * 1000, 3),
    )
