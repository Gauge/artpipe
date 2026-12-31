"""Close-fitting shells from registered marks on the animated skin."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import trimesh

from capabilities.garmentextract.fit import signed_surface
from capabilities.garmentextract.marks import project
from garment_cut import marked_patch
from mannequin import _raster


def unit(vectors):
    return vectors / np.maximum(1e-12, np.linalg.norm(vectors, axis=-1, keepdims=True))


def observation(points, faces, normals, camera, view, mask, *, incidence_floor=.22):
    w, h = camera["image_size"]
    uv, inverse_depth = project(points, camera, view)
    # Crop the z-buffer to the marks, retaining triangles that occlude them.
    rows, cols = np.where(mask)
    left, top = np.maximum([0, 0], [cols.min()-32, rows.min()-32])
    right, bottom = np.minimum([w, h], [cols.max()+33, rows.max()+33])
    xy = uv - [left, top]
    live = (xy >= 0).all(1) & (xy < [right-left, bottom-top]).all(1)
    tri = xy[faces]
    near = (tri.max(1) >= 0).all(1) & (tri.min(1) < [right-left, bottom-top]).all(1)
    z, ids = _raster(xy, inverse_depth, faces[near], right-left, bottom-top)
    front = ndimage.maximum_filter(z, size=3)
    ij = np.floor(xy[live]).astype(int)
    depth = front[ij[:, 1], ij[:, 0]]
    visible = np.zeros(len(points), bool)
    visible[live] = np.isfinite(depth) & (np.abs(1/np.maximum(depth, 1e-9) - 1/inverse_depth[live]) < .006)
    yaw = np.deg2rad(view["turn"])
    eye = np.array([np.sin(yaw)*camera["distance_m"], camera["height_m"], np.cos(yaw)*camera["distance_m"]])
    facing = np.einsum("ij,ij->i", normals, unit(eye-points))
    field = mask[top:bottom, left:right]
    signed = ndimage.distance_transform_edt(field) - ndimage.distance_transform_edt(~field)
    pixels = ndimage.map_coordinates(signed, (xy[:, 1]-.5, xy[:, 0]-.5), order=1, mode="constant", cval=-16)
    metres_per_pixel = 1 / (view["focal_pixels"] * inverse_depth)
    protrusion = ndimage.distance_transform_edt(ids < 0)[field & (ids < 0)]
    thickness = None
    if min(abs((view["turn"]-side+180)%360-180) for side in (90, 270)) <= 35:
        proximate = protrusion[(protrusion >= 1.5) & (protrusion <= 12)]
        inside = visible & (pixels > 0)
        if len(proximate) >= 8 and inside.any():
            thickness = np.quantile(proximate, .75) * np.median(metres_per_pixel[inside])
    return pixels*metres_per_pixel, visible * np.maximum(0, facing-incidence_floor)**3, thickness, uv


def palette(sample):
    with Image.open(sample) as image:
        rgba = np.asarray(image.convert("RGBA"))
    colors = rgba[rgba[:, :, 3] >= 230, :3]
    if len(colors) < 12:
        raise ValueError("The close-hair colour sample needs at least twelve opaque pixels")
    order = np.argsort(colors @ [.2126, .7152, .0722])
    a, b, c, d = (round(len(order)*p) for p in (.2, .4, .6, .8))
    dark, light = np.median(colors[order[a:b]], axis=0), np.median(colors[order[c:d]], axis=0)
    luma = rgba[:, :, :3] @ [.2126, .7152, .0722]
    lo, hi = np.quantile(colors @ [.2126, .7152, .0722], [.12, .88])
    grain = np.clip((luma-lo)/max(1.,hi-lo), 0., 1.)
    grain[rgba[:, :, 3] < 230] = .5
    return dark, light, grain


def strands(points, growth, grain):
    along = points @ growth
    transverse = points - along[:, None]*growth
    phase = transverse @ [1., .61, 1.17] + .0008*np.sin(79*along)
    cross = phase / .00022
    length = along / .00062
    swatch = ndimage.map_coordinates(grain, (length, cross), order=1, mode="mirror")
    return .08 + .84*swatch


def refined_skin(body, camera, masks, levels):
    source = body.copy()
    # Close UV splits before clipping. Only positions determine a weld.
    source.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=7)
    points, faces, normals = source.vertices, source.faces, source.vertex_normals
    boxes = {}
    for angle, mask in masks.items():
        y,x = np.where(mask)
        boxes[angle] = np.array([x.min()-16,y.min()-16]), np.array([x.max()+16,y.max()+16])
    for _ in range(levels):
        region = np.zeros(len(faces), bool)
        for angle,(low,high) in boxes.items():
            uv, _ = project(points,camera,camera["views"][angle])
            tri = uv[faces]
            region |= (tri.max(1) >= low).all(1) & (tri.min(1) <= high).all(1)
        points, faces, attrs = trimesh.remesh.subdivide(points,faces,face_index=np.flatnonzero(region),
                                                        vertex_attributes={"normal":normals})
        normals = attrs["normal"]
    return trimesh.Trimesh(points,faces,vertex_normals=unit(normals),process=False)


def mark_pinholes(mask):
    labels,_ = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
    areas = np.bincount(labels.ravel()); areas[0] = 0
    return mask | ((labels > 0) & (areas[labels] <= 16))


def marked_skin(body, camera, masks, levels):
    source = refined_skin(body, camera, masks, levels)
    points, faces, normals = source.vertices, source.faces, source.vertex_normals
    score, weights, profile, views = np.zeros(len(points)), np.zeros(len(points)), {}, {}
    for angle, mask in masks.items():
        signed, w, depth, uv = observation(points, faces, normals, camera, camera["views"][angle], mask)
        score += np.clip(signed, -.009, .009)*w
        weights += w
        views[angle] = (signed, w, uv)
        if depth is not None:
            profile[angle] = depth
    mark_values = np.divide(score, weights, out=np.full(len(points), -.003), where=weights > 0)
    return source, mark_values, weights, profile, views


def close_rim(anchors, normals, faces, rim, height, colors, *, gap=.00028, rolled=None, rim_radius=.00065):
    inner = anchors + np.asarray(gap)[...,None]*normals
    exterior = inner + height[:, None]*normals
    n = len(inner)
    a, b = rim.T
    if rolled is None or not rolled.any():
        return trimesh.Trimesh(np.vstack((exterior,inner)),
                               np.vstack((faces, faces[:, ::-1]+n, np.c_[b,a,a+n], np.c_[b,a+n,b+n])),
                               vertex_colors=np.vstack((colors,colors)), process=False), np.vstack((anchors,anchors))
    # Half-round the wall at the marked cuff. At the finger edges retain the exact outline.
    tangent = unit(anchors[b]-anchors[a])
    previous = np.zeros(len(anchors), dtype=int)
    previous[b] = np.arange(len(a))
    outward = unit(np.cross(unit(tangent+tangent[previous[a]]), normals[a]))
    radii = rolled[a] * np.minimum(rim_radius, height[a]*.45)
    middle = (inner[a]+exterior[a])*.5 + outward*radii[:,None]
    middle_id = np.full(n, -1, dtype=int)
    middle_id[a] = 2*n + np.arange(len(a))
    edges = np.vstack((np.c_[b,a,middle_id[a]], np.c_[b,middle_id[a],middle_id[b]],
                       np.c_[middle_id[b],middle_id[a],a+n], np.c_[middle_id[b],a+n,b+n]))
    return trimesh.Trimesh(np.vstack((exterior,inner,middle)), np.vstack((faces, faces[:,::-1]+n,edges)),
                           vertex_colors=np.vstack((colors,colors,colors[a])), process=False), np.vstack((anchors,anchors,anchors[a]))


def verify_shell(mesh):
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
        raise ValueError("The outline did not produce a closed, consistently wound shell")


def guard_lip_folds(body, skin, marked, peak, gap):
    """Do not cover the opposite lip where the two sides meet in the neutral pose."""
    use = np.flatnonzero(marked > -.00065)
    if not len(use):
        return 0
    points = skin.vertices[use]
    normals = skin.vertex_normals[use]
    depth = np.clip((marked[use]+.00065)/max(.0035,1.55*peak),0.,1.)
    depth = .000025 + depth*depth*(3.-2.*depth)*peak
    distances = []
    for portion in (0.,.45,.9,1.):
        check = points+normals*(gap+depth[:,None]*portion)
        distance,_ = signed_surface(body,check,candidates=32)
        distances.append(distance)
    blocked = np.min(distances,axis=0) < -.00006
    if not blocked.any():
        return 0
    keep = np.zeros(len(skin.vertices),bool)
    keep[use[blocked]] = True
    distance,_ = skin_neighbours(skin, keep, .0014)
    clipped = np.isfinite(distance) & (marked > -.00065)
    marked[clipped] = -.0012
    return int(clipped.sum())


def fit_close_hair(body, camera, mark, sample, *, drawings=None):
    masks = {angle: mask for angle, mask in mark["masks"].items() if mask.any()}
    if "000" not in masks or not {"090", "270"} & masks.keys():
        raise ValueError("Close hair needs a marked front and at least one marked profile")
    masks = {angle:mark_pinholes(mask) for angle,mask in masks.items()}
    source, mark_values, measured, profile, observations = marked_skin(body,camera,masks,levels=2)
    implied = np.max([values[0] for values in observations.values()],axis=0)
    near = (measured < .001) & (implied > 0.)
    if near.any() and (measured >= .001).any():
        distance, nearest = skin_neighbours(source, measured >= .001, .006)
        across = near & np.isfinite(distance)
        fill = mark_values[nearest[across]]-.28*distance[across]
        mark_values[across] = np.maximum(mark_values[across],fill)
    peak = float(np.clip(np.median(list(profile.values())), .0004, .006)) if profile else .00065
    clipped = guard_lip_folds(body,source,mark_values,peak,.00045)
    values, outer, rim = marked_patch(np.c_[source.vertices, source.vertex_normals, mark_values], source.faces,
                                     mark_values + .00065, largest=False)
    anchors, normals = values[:, :3], unit(values[:, 3:6])
    if len(rim) == 0:
        raise ValueError("Close hair must have a bounded outline on the skin")
    # A 25 micron rim keeps the shell closed after float32 export.
    fade = np.clip((values[:, 6]+.00065) / max(.0035, 1.55*peak), 0., 1.)
    fade = fade*fade*(3.-2.*fade)
    dark, light, grain = palette(sample)
    measured_colours = []
    for angle,path in (drawings or {}).items():
        if angle not in masks:
            continue
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        interior = ndimage.binary_erosion(masks[angle],iterations=2)
        if rgb.shape[:2] == interior.shape and interior.sum()>=20:
            measured_colours.append(np.median(rgb[interior],axis=0))
    if measured_colours:
        center = np.median(measured_colours,axis=0)
        contrast = (light-dark)*.36
        dark,light = np.clip(center-contrast,0.,255.),np.clip(center+contrast,0.,255.)
    stroke = strands(anchors, np.array([0., -1., 0.]), grain)
    height = .000025 + fade*(peak + min(.00018, peak*.22)*(stroke-.5))
    fine_edge = np.clip((values[:,6]+.00034)/.00100 + (stroke-.55)*.82,0.,1.)
    colors = np.c_[np.rint(dark + (light-dark)*stroke[:, None]), np.rint(255*fine_edge)].astype(np.uint8)
    mesh, skin_anchors = close_rim(anchors, normals, outer, rim, height, colors, gap=.00045)
    verify_shell(mesh)
    return mesh, skin_anchors, {
        "profile_mm": {angle: round(float(depth)*1000, 3) for angle,depth in profile.items()},
        "thickness_mm": round(peak*1000,3), "thickness_source": "profile" if profile else "fine stubble",
        "rim_mm": .025, "alpha_edge_mm": 1., "surface_subdivision":2, "skin_gap_mm":.45, "crease_guard_vertices":clipped, "anchors": len(anchors), "strand_colour": [dark.tolist(), light.tolist()],
        "colour_reference_views": len(measured_colours),
    }


def cuff_field(points, camera, masks, cuffs, placed=None):
    edges = []
    for angle, coords in cuffs.items():
        segment = np.asarray(coords, dtype=float)
        if (angle not in masks or segment.shape != (2,2) or not np.isfinite(segment).all()
                or np.linalg.norm(segment[1]-segment[0]) < 3):
            raise ValueError("A cuff needs two distinct calibrated pixel endpoints in a marked view")
        tangent = unit(segment[1]-segment[0])
        inward = np.array([-tangent[1], tangent[0]])
        rows, cols = np.where(masks[angle])
        side = np.sign((np.array([cols.mean(),rows.mean()])-segment[0]) @ inward)
        uv, depth = project(points,camera,camera["views"][angle])
        edges.append(((uv-segment[0]) @ (side*inward))/(camera["views"][angle]["focal_pixels"]*depth))
    for angle, components in (placed or {}).items():
        view = camera["views"][angle]
        uv, depth = project(points,camera,view)
        for curve,component in components:
            y,x = np.where(component)
            low,high=np.array([x.min()-7,y.min()-7]),np.array([x.max()+7,y.max()+7])
            valid=(uv>=low).all(1)&(uv<=high).all(1)
            if not valid.any():
                continue
            segment=curve[1:]-curve[:-1]
            denominator=np.maximum(1e-9,np.einsum("ij,ij->i",segment,segment))
            q=uv[valid,None,:]-curve[None,:-1,:]
            parameter=np.clip(np.einsum("ijk,jk->ij",q,segment)/denominator,0,1)
            away=q-parameter[:,:,None]*segment
            distance=np.linalg.norm(away,axis=2)
            nearest=distance.argmin(1)
            unit_in=unit(np.c_[-segment[:,1],segment[:,0]])
            center=np.array([x.mean(),y.mean()])
            sign=np.sign(np.median(np.einsum("ij,ij->i",center-curve[:-1],unit_in)))
            offset=away[np.arange(len(nearest)),nearest]
            normal=unit_in[nearest]
            values=np.full(len(points),.1)
            values[valid]=np.einsum("ij,ij->i",offset,normal)*sign/(view["focal_pixels"]*depth[valid])
            edges.append(values)
    return np.min(edges, axis=0) if edges else np.full(len(points), .1)


def skin_graph(source):
    edges = source.edges_unique
    distances = np.linalg.norm(source.vertices[edges[:,0]]-source.vertices[edges[:,1]],axis=1)
    return coo_matrix((distances,edges.T),shape=(len(source.vertices),len(source.vertices))).tocsr()


def skin_neighbours(source, known, limit, topology=None):
    if topology is None:
        topology = skin_graph(source)
    distance, _, nearest = dijkstra(topology,indices=np.flatnonzero(known),directed=False,
                                    min_only=True,return_predecessors=True,limit=limit)
    return distance, nearest


def leather_pixels(rgba, mark=None):
    """Use the registered material interior, including black and cool leather."""
    solid = rgba[:, :, 3] >= 240
    if mark is not None and mark.is_file():
        with Image.open(mark) as image:
            leather = np.asarray(image.convert("L")) > 127
        if leather.shape != solid.shape:
            raise ValueError("Leather mark and glove drawing must use the same canvas")
        solid &= leather
    interior = ndimage.binary_erosion(solid, iterations=2)
    return interior if interior.any() else solid


def fit_close(body, camera, mark, pictures, cuffs, thickness, straight=None, joints=None, hand=None):
    masks = {angle: mask for angle, mask in mark["masks"].items() if mask.any()}
    if len(masks) < 2 or not pictures.keys() >= masks.keys():
        raise ValueError("A close shell needs at least two registered views with their cloth colours")
    source, signed, weights, _, views = marked_skin(body,camera,masks,levels=1)
    points = source.vertices
    if straight is not None:
        placed_colors, placed_cuffs, registration = register_glove(masks,pictures,straight,cuffs)
        cuff = cuff_field(points,camera,masks,{},placed_cuffs)
    else:
        placed_colors, registration = {}, {}
        cuff = cuff_field(points,camera,masks,cuffs)
    # The crease between the palm and back can be edge-on in both pictures.
    # Continue the nearest measured mark along the connected skin, never across a finger gap.
    topology = skin_graph(source)
    known = weights > .0001
    if not known.any():
        raise ValueError("Close-shell markings have no measured skin surface")
    distance, nearest = skin_neighbours(source,known,.014,topology)
    unseen = ~known & np.isfinite(distance)
    signed[unseen] = signed[nearest[unseen]] - .12*distance[unseen]
    if hand is not None:
        cuff = signed = hand(points)
    else:
        signed = np.minimum(signed, cuff)
    colors, paint_weight = np.zeros((len(points),3)), np.zeros(len(points))
    for angle, (image_signed, w, uv) in views.items():
        with Image.open(pictures[angle]) as image:
            rgba = np.asarray(image.convert("RGBA"))
        rgb = rgba[:,:,:3]
        if rgb.shape[:2] != masks[angle].shape:
            raise ValueError("Close-shell colours must use the same canvas as the outlines")
        if hand is not None:
            clean = leather_pixels(rgba, Path(pictures[angle]).with_name(f"material_leather_{angle}.png"))
            coords = (uv[:,1]-.5, uv[:,0]-.5)
            w = w * (ndimage.map_coordinates(clean,coords,order=0,mode="constant") & (image_signed > 0))
        else:
            if angle in placed_colors:
                rgb = placed_colors[angle][:,:,:3]
            w = w * (image_signed > 0)
        sample = ndimage.map_coordinates(rgb, np.broadcast_arrays(uv[:,1,None]-.5, uv[:,0,None]-.5, np.arange(3)), order=1)
        colors += sample*w[:,None]
        paint_weight += w
    painted = paint_weight > 0
    if not painted.any():
        raise ValueError("The coloured close-shell marks do not meet the donor surface")
    colors[painted] /= paint_weight[painted,None]
    _, donor = skin_neighbours(source,painted,np.inf,topology)
    linked = ~painted & (donor >= 0)
    colors[linked] = colors[donor[linked]]
    colors[~painted & ~linked] = np.median(colors[painted],axis=0)
    palm_vertices = 0
    if straight is not None and joints:
        palm_vertices = paint_hidden_palms(source,colors,signed,joints,straight,
                                          unobserved=~painted if hand is not None else None)
    if hand is not None:
        # A single leather sample covers palm and knuckles. Retain local
        # creases but suppress broad exposure jumps between donor views.
        middle = np.median(colors[painted & (signed>0)],axis=0) if (painted & (signed>0)).any() else np.median(colors[painted],axis=0)
        residual = colors-smooth_field(source,colors,10)
        colors = middle + np.clip(residual,-10.,10.) + .15*(colors-middle)
        colors = np.clip(smooth_field(source,colors,2),0,255)
    values, faces, rim = marked_patch(np.c_[points, source.vertex_normals, colors, cuff], source.faces,
                                      signed, largest=False)
    anchors, normals = values[:,:3], unit(values[:,3:6])
    near_cuff = np.clip(1.-np.abs(values[:,9])/.004,0,1)
    rgba = np.c_[np.rint(values[:,6:9]), np.full(len(values),255)].astype(np.uint8)
    height = thickness + .22*thickness*near_cuff
    mesh, skin_anchors = close_rim(anchors,normals,faces,rim,height,rgba,gap=.00075,rolled=near_cuff)
    verify_shell(mesh)
    mesh.metadata["stack_rim"] = mesh.vertices[np.unique(rim)]
    return mesh, skin_anchors, {"thickness_mm":round(thickness*1000,3), "anchors":len(anchors),
                                 "skin_gap_mm":.75, "surface_subdivision":1, "marked_cuff":bool(cuffs), "straight_registration":registration, "palm_vertices":palm_vertices, "views":list(masks)}


def moments(mask):
    y,x = np.where(mask)
    points = np.c_[x,y]
    center = points.mean(0)
    variance, axes = np.linalg.eigh(np.cov(points.T))
    return center,axes@np.diag(np.sqrt(np.maximum(variance,1e-6)))


def register_glove(masks, pictures, folder, cuffs):
    """Match straight palm/back art to its placed components for paint and cuff marks."""
    sources = {}
    for side in ("back","palm"):
        with Image.open(folder/f"{side}.png") as image, Image.open(folder/f"outline_{side}.png") as outline:
            rgba = np.asarray(image.convert("RGBA"))
            mark = np.asarray(outline.convert("RGBA"))[:,:,3]>=128
        if rgba.shape[:2] != mark.shape or mark.sum()<16:
            raise ValueError(f"The straight glove {side} needs a matching colour picture and outline")
        sources[side] = (Image.fromarray(rgba), Image.fromarray(mark.astype(np.uint8)*255), *moments(mark))
    colors, placed_cuffs, report = {}, {}, {}
    for angle, mask in masks.items():
        with Image.open(pictures[angle]) as image:
            rgba = np.asarray(image.convert("RGBA")).copy()
        if not mask.any():
            continue
        ids,count = ndimage.label(mask)
        sizes = np.bincount(ids.ravel()); sizes[0]=0
        for k in np.argsort(sizes)[-2:]:
            if sizes[k] < max(20,.15*sizes.max()):
                continue
            component = ids==k
            y,x = np.where(component)
            left,top,right,bottom = x.min(),y.min(),x.max()+1,y.max()+1
            region = component[top:bottom,left:right]
            target_center, target_axes = moments(region)
            placed = rgba[top:bottom,left:right]
            best = None
            for side,(image,outline,origin,axes) in sources.items():
                cuff = np.asarray(cuffs[side],dtype=float)
                if cuff.ndim!=2 or cuff.shape[1]!=2 or len(cuff)<2 or not np.isfinite(cuff).all():
                    raise ValueError("A straight cuff needs an ordered pixel line on each glove picture")
                for flip in ((1,1),(-1,1),(1,-1),(-1,-1)):
                    matrix = target_axes@np.diag(flip)@np.linalg.inv(axes)
                    reverse = np.linalg.inv(matrix)
                    bias = origin-reverse@target_center
                    affine = np.c_[reverse,bias].ravel()
                    dims = (right-left,bottom-top)
                    warped = np.asarray(outline.transform(dims,Image.Transform.AFFINE,affine,Image.Resampling.NEAREST))>127
                    intersection = warped&region
                    iou = intersection.sum()/max((warped|region).sum(),1)
                    if iou < .36:
                        continue
                    painted = np.asarray(image.transform(dims,Image.Transform.AFFINE,affine,Image.Resampling.BILINEAR))
                    line = (cuff-origin)@matrix.T+target_center
                    # Colour landmarks break ties between similarly shaped palms and backs.
                    delta = np.abs(painted[intersection,:3].astype(float)-placed[intersection,:3])
                    tone = np.quantile(delta,.50)/255
                    # In a standing place the wrist is ordinarily above the fingers.
                    forearm = (y.mean()-top-line[:,1].mean())/max(bottom-top,1)
                    score = iou - .10*tone + .08*np.clip(forearm,-.5,.5)
                    if best is None or score > best[0]:
                        best = score,side,iou,painted,intersection,line
            if best is None:
                report.setdefault(angle,[]).append({"reason":"Straight glove alignment did not match; kept calibrated paint"})
                continue
            _, side, iou, painted, intersection, line = best
            placed[intersection,:3] = painted[intersection,:3]
            placed_cuffs.setdefault(angle,[]).append((line+[left,top],component))
            report.setdefault(angle,[]).append({"view":side,"colour_overlap":round(float(iou),3)})
        colors[angle] = rgba
    return colors, placed_cuffs, report


def paint_hidden_palms(source, colors, signed, joints, folder, *, unobserved=None):
    """Use the palm drawing on skin turned inward from the registered dorsal view."""
    with Image.open(folder/"palm.png") as image:
        rgba = np.asarray(image.convert("RGBA"))
    y,x = np.where(rgba[:,:,3]>=128)
    if not len(x):
        return 0
    points = source.vertices
    clean = rgba[:,:,3]>=128 if unobserved is None else leather_pixels(rgba, folder/"material_leather_palm.png")
    total = 0
    for side,sign in (("left",1.),("right",-1.)):
        names = [side+suffix for suffix in ("Hand","MiddleDistal","IndexProximal","LittleProximal")]
        if any(name not in joints for name in names):
            raise ValueError(f"Missing palm joints for {side}: {sorted(set(names)-joints.keys())}")
        wrist, tip, index, little = [np.asarray(joints[name]) for name in names]
        longitudinal = unit(tip-wrist)
        transverse = index-little
        transverse = unit(transverse-(transverse@longitudinal)*longitudinal)
        palm = unit(np.cross(longitudinal,transverse))
        if palm[0]*sign > 0:
            palm = -palm
        p = points-wrist
        local = np.c_[p@transverse,p@longitudinal]
        near = np.linalg.norm(p,axis=1) < max(.12,1.5*np.linalg.norm(tip-wrist))
        valid = near & (signed > 0.)
        if valid.sum()<30:
            continue
        low,high = np.quantile(local[valid],[.01,.99],axis=0)
        coords = (local-low)/np.maximum(.001,high-low)
        # The thumb gives the lateral orientation in the supplied upright palm.
        row = np.quantile(y,.45)
        upper = x[y<row]
        thumb_right = len(upper) and np.quantile(upper,.90)-np.median(x) > np.median(x)-np.quantile(upper,.10)
        across = coords[:,0] if thumb_right else 1-coords[:,0]
        uv = np.c_[x.min()+across*np.ptp(x),y.min()+coords[:,1]*np.ptp(y)]
        ix,iy=np.rint(uv).astype(int).T
        ix=np.clip(ix,0,rgba.shape[1]-1); iy=np.clip(iy,0,rgba.shape[0]-1)
        normal = source.vertex_normals@palm
        weight = np.clip((normal-.08)/.55,0,1)*clean[iy,ix]*valid
        if unobserved is not None:
            weight *= unobserved
        colors[:] += (rgba[iy,ix,:3]-colors)*weight[:,None]
        total += int((weight>0).sum())
    return total


def smooth_field(mesh, values, rounds, mix=.5):
    topology = skin_graph(mesh)
    topology = topology + topology.T
    topology.data = 1 / np.maximum(.001, topology.data)
    total = np.maximum(1e-12, np.asarray(topology.sum(axis=1)).ravel())
    for _ in range(rounds):
        mean = topology @ values
        values = (1-mix)*values + mix*mean/total.reshape(-1, *([1]*(values.ndim-1)))
    return values


def outward_hits(raw, points, normals, ceiling, parts=None, membership=None, diagnostics=None):
    """Find the first outward-facing raw surface along each skin normal."""
    out = np.full(len(points), np.nan)
    caps = np.broadcast_to(ceiling,(len(points),))
    for begin in range(0, len(points), 900):
        origins = points[begin:begin+900]
        direction = normals[begin:begin+900]
        locations, ray, face = raw.ray.intersects_location(origins, direction, multiple_hits=True)
        if not len(ray):
            continue
        travel = ((locations-origins[ray])*direction[ray]).sum(axis=1)
        orientation = (raw.face_normals[face]*direction[ray]).sum(axis=1)
        keep = (travel >= -1e-7) & (travel <= caps[begin+ray]) & (orientation > .18)
        if parts is not None and keep.any():
            candidates = np.flatnonzero(keep)
            source = membership[begin+ray[candidates]]
            destination, hand = parts.at(locations[candidates],exact=True,with_hands=True)
            same = source.argmax(axis=1)==destination.argmax(axis=1)
            # Mixed weights only permit a neighbour near the joint seam.
            shared = np.max(np.minimum(source,destination),axis=1)>.32
            allowed = same | shared
            if diagnostics is not None:
                diagnostics["same_part_rejected_hits"] += int((~allowed).sum())
            if parts.coverage == "lower":
                if diagnostics is not None:
                    diagnostics["hand_rejected_hits"] = diagnostics.get("hand_rejected_hits",0)+int((allowed & (hand>.35)).sum())
                allowed &= hand <= .35
            keep[candidates] = allowed
        if not keep.any():
            continue
        selected = np.full(len(origins), np.inf)
        np.minimum.at(selected,ray[keep],travel[keep])
        out[begin:begin+len(origins)] = np.where(np.isfinite(selected),selected,np.nan)
    return out
