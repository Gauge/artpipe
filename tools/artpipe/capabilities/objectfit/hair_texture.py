"""Rasterise registered strand colour into padded, material UV charts."""
import numpy as np
from PIL import Image
from scipy import ndimage, sparse
from scipy.spatial import cKDTree
import trimesh

from capabilities.garmentextract.marks import FIGURE_PAGE_LIGHT
from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill, sample
from .hair_colour import lab, page_shade


def unit(vector):
    return vector/np.maximum(1e-12,np.linalg.norm(vector,axis=-1,keepdims=True))


def sources(camera, pictures, masks=None, sheets=None):
    """Use placed object pixels and the sheet only under a registered mark."""
    output = []
    for angle,view in camera["views"].items():
        path = (pictures or {}).get(angle)
        if path is not None:
            with Image.open(path) as image:
                rgba = np.array(image.convert("RGBA"))
            rgb,mask = rgba[...,:3],rgba[...,3]>=200
        elif (masks or {}).get(angle) is not None and (sheets or {}).get(angle) is not None:
            with Image.open(sheets[angle]) as image:
                rgb = np.array(image.convert("RGB"))
            mask = masks[angle].copy()
        else:
            continue
        if mask.shape!=tuple(camera["image_size"][::-1]):
            continue
        if masks and angle in masks:
            mask &= masks[angle]
        if mask.sum()<16:
            continue
        if masks and angle in masks and (sheets or {}).get(angle) is not None:
            with Image.open(sheets[angle]) as image:
                worn = np.array(image.convert("RGB"))
            if worn.shape==rgb.shape:
                rgb = np.rint(.76*worn+.24*rgb).astype("uint8")
        chroma = rgb.astype("f4")-rgb.mean(2,keepdims=True)
        typical = np.median(chroma[mask],axis=0)
        clean = mask&(np.linalg.norm(chroma-typical,axis=2)<25.)
        if clean.sum()>=.60*mask.sum():
            mask = clean
        confidence = np.minimum(1.,ndimage.distance_transform_edt(mask)/2.)
        fill_colour = rgb[tuple(ndimage.distance_transform_edt(~mask,return_distances=False,return_indices=True))]
        smooth = ndimage.gaussian_filter(fill_colour.astype(np.float32),(6.,6.,0.))
        delta = fill_colour-smooth
        median = np.median(rgb[mask],axis=0)
        contrast = 1.+.23*np.clip((median.mean()-140.)/55.,0.,1.)
        paint = np.clip(median+contrast*(.94*(smooth-median)+1.07*delta),0,244.)
        output.append((angle,view,confidence[...,None],paint.astype("f4")))
    return output


def exposed_samples(points, normals, flow, base, camera, artwork, relight=1.):
    total = np.zeros(len(points),np.float32)
    pigment = np.zeros((len(points),3),np.float32)
    for angle,view,opacity,paint in artwork:
        yaw,tilt = np.deg2rad([view["turn"],view.get("tilt_down_degrees",0.)])
        towards = [np.sin(yaw)*np.cos(tilt),np.sin(tilt),np.cos(yaw)*np.cos(tilt)]
        facing = np.maximum(0.,normals@towards)**4
        use = np.flatnonzero(facing>.008)
        if not len(use):
            continue
        point = points[use]
        step = flow[use]*.0019
        center = project(point,camera,view)[0]
        before = project(point-step,camera,view)[0]
        after = project(point+step,camera,view)[0]
        x,y = center.T
        safe = (x>=0)&(x<paint.shape[1])&(y>=0)&(y<paint.shape[0])
        weight = facing[use]*sample(opacity,x,y)[:,0]*safe
        if angle=="000":
            weight *= 1.3
        tone = (.72*sample(paint,x,y)+.14*sample(paint,*before.T)+.14*sample(paint,*after.T))
        lamp = unit(np.array([np.sin(yaw)*.83-np.cos(yaw)*.27,.48,np.cos(yaw)*.83+np.sin(yaw)*.27]))
        ambient,diffuse = FIGURE_PAGE_LIGHT
        shade = ambient+diffuse*np.clip(normals[use]@lamp,-.4,1.)
        # The registered picture is already lit. Undo the figure-page
        # light before writing diffuse colour, then shade at render time.
        tone /= shade[:,None]**relight
        pigment[use] += tone*weight[:,None]
        total[use] += weight
    # The existing tint anchors unobserved texels and keeps the palette
    # continuous across charts and beyond the edge of a visible drawing.
    fraction = .93*np.clip(total/.34,0.,1.)[:,None]
    rgb = base[:,:3]*(1.-fraction)+pigment/np.maximum(total[:,None],.02)*fraction
    return np.c_[np.clip(rgb,0,251),base[:,3]]


def lock_range(swatch):
    with Image.open(swatch) as image:
        pixels = np.asarray(image.convert("RGBA"))
    good = pixels[...,3]>=225
    values = pixels[good,:3] @ [.2126,.7152,.0722]
    return np.quantile(values,[.05,.50,.98]) if len(values)>=16 else None


def temper_lock_tone(rgb, normals, camera, levels):
    """Keep diffuse strand shadows inside the drawn lock range."""
    views = list(camera["views"].values())
    turns = np.deg2rad([view["turn"] for view in views])
    facing = normals[:,[0,2]]@np.stack((np.sin(turns),np.cos(turns)))
    shades = np.column_stack([page_shade(normals,view["turn"]) for view in views])
    eligible = (facing>.24)|(facing==facing.max(1,keepdims=True))
    low_shade = np.min(np.where(eligible,shades,np.inf),axis=1)
    average_shade = np.sum(shades*eligible,axis=1)/eligible.sum(1)
    low,center,high = levels
    luminance = rgb @ [.2126,.7152,.0722]
    difference = luminance*average_shade-center
    span = np.where(difference<0.,max(2.,center-low),max(2.,high-center))
    soft = center+span*np.tanh(difference/span)
    desired = np.maximum(soft/average_shade,low/low_shade)
    neutral = np.clip(rgb-luminance[:,None],-8.,8.)
    return np.clip(desired[:,None]+neutral*.56,0.,251.)


def ear_layers(body, ears, camera):
    """Rasterise the anatomical pinnae for the oblique and profile views."""
    if ears is None or not len(ears):
        return []
    distance = cKDTree(ears).query(body.vertices)[0]
    faces = body.faces[(distance[body.faces]<=.0012).sum(axis=1)>=2]
    if not len(faces):
        return []
    layers = []
    for angle in ("045","090","270","315"):
        view = camera["views"].get(angle)
        if view is None:
            continue
        uv,z = project(body.vertices,camera,view)
        lo = np.floor(uv[faces].min(axis=(0,1))).astype(int)-3
        hi = np.ceil(uv[faces].max(axis=(0,1))).astype(int)+3
        ids,_,_,depth = fill((uv-lo)[faces],hi-lo,-z[faces])
        hit = ids>=0
        if not hit.any():
            continue
        nearest = ndimage.distance_transform_edt(~hit,return_distances=False,return_indices=True)
        silhouette = ndimage.binary_closing(hit,iterations=1)
        alpha = ndimage.gaussian_filter(silhouette.astype("f4"),.58)
        layers.append((view,lo,alpha[...,None],-depth[tuple(nearest)][...,None]))
    return layers


def ear_opacity(points, distance, camera, layers):
    opacity = np.clip((distance-.0023)/.0027,0.,1.)
    opacity = opacity*opacity*(3.-2.*opacity)
    close = np.flatnonzero(distance<.018)
    for view,origin,alpha,depth in layers:
        coords,inv = project(points[close],camera,view)
        x,y = (coords-origin).T
        silhouette = sample(alpha,x,y)[:,0]
        ear_depth = sample(depth,x,y)[:,0]
        # Subtract only winning texels close to the ear. The rear hair and
        # lower nape stay continuous even when they project onto the ear.
        above = np.clip((inv-ear_depth+.0004)/.00055,0.,1.)
        local = np.clip((.018-distance[close])/.008,0.,1.)
        opacity[close] = np.minimum(opacity[close],1.-silhouette*above*local)
    return opacity


def bake(mesh, camera, artwork, *, flow=None, edge=None, ears=None, pinnae=(), lock_levels=None, resolution=384, relight=1.):
    """Write a six-chart diffuse image and preserve the source index of each UV seam.
    relight: how much of the drawn light is taken out, from 0 to 1. A drawing shades its edges less than a lamp does."""
    points,faces,normals = mesh.vertices,mesh.faces,mesh.vertex_normals
    colors = np.asarray(mesh.visual.vertex_colors)
    ear_tree = cKDTree(ears) if ears is not None and len(ears) else None
    if flow is None:
        direction = np.array([0.,-1.,-.14])
        flow = unit(direction-normals*(normals@direction)[:,None])
    major = np.abs(mesh.face_normals).argmax(1)
    signs = mesh.face_normals[np.arange(len(faces)),major]>=0
    charts = 2*major+signs
    corners = np.c_[np.repeat(charts,3),faces.ravel()]
    pairs,indices = np.unique(corners,axis=0,return_inverse=True)
    new_faces = indices.reshape(-1,3)
    source = pairs[:,1]
    uv = np.empty((len(pairs),2))
    full = np.zeros((2*resolution,3*resolution,4),np.uint8)
    for chart in np.unique(charts):
        here = np.flatnonzero(pairs[:,0]==chart)
        axis = chart//2
        sign = 1 if chart%2 else -1
        position = points[source[here]]
        xy = position[:,[i for i in range(3) if i!=axis]]
        lower,upper = xy.min(0),xy.max(0)
        span = max(1e-9,float((upper-lower).max()))
        tile_uv = (xy-.5*(lower+upper))*((resolution-14)/span)+.5*resolution
        x0,y0 = (chart%3)*resolution,(chart//3)*resolution
        uv[here] = (tile_uv+[x0,y0])/[3*resolution,2*resolution]
        uv[here,1] = 1.-uv[here,1]
        f = new_faces[charts==chart]-here[0]
        ids,bary,_,_ = fill(tile_uv[f],(resolution,resolution),-sign*position[f,axis])
        visible = ids>=0
        if not visible.any():
            full[y0:y0+resolution,x0:x0+resolution] = np.median(colors[source[here]],axis=0)
            continue
        vertices = source[here[f[ids[visible]]]]
        weights = bary[visible]
        tile = full[y0:y0+resolution,x0:x0+resolution]
        def at(values):
            return np.einsum("ij,ijk->ik",weights,values[vertices])
        rgba = at(colors)
        xyz = at(points)
        directions = unit(at(normals))
        if artwork:
            rgba = exposed_samples(xyz,directions,unit(at(flow)),rgba,camera,artwork,relight)
        if lock_levels is not None:
            rgba[:,:3] = temper_lock_tone(rgba[:,:3],directions,camera,lock_levels)
        if ear_tree is not None:
            distance = ear_tree.query(xyz)[0]
            rgba[:,3] *= ear_opacity(xyz,distance,camera,pinnae)
        if edge is not None:
            width = np.sum(weights*edge[vertices],axis=1)
            fade = np.clip(width/.0018,0.,1.)
            rgba[:,3] *= .23+.77*fade*fade*(3.-2.*fade)
        tile[visible] = np.rint(rgba).astype("uint8")
        nearest = ndimage.distance_transform_edt(~visible,return_distances=False,return_indices=True)
        tile[~visible] = tile[tuple(nearest[:,~visible])]
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(full),metallicFactor=0.,roughnessFactor=1.,
        alphaMode="BLEND" if edge is not None or ear_tree is not None or colors[:,3].min()<250 else "OPAQUE",
        doubleSided=False)
    out = trimesh.Trimesh(points[source],new_faces,vertex_normals=normals[source],
                          visual=trimesh.visual.TextureVisuals(uv=uv,material=material),process=False,
                          metadata=mesh.metadata.copy())
    return out,source


def feathered(artwork, share=.4):
    """Let each view fade towards the border of its drawing, where ink and shadow lie, so that another view takes over."""
    out = []
    for angle, view, opacity, paint in artwork:
        inside = ndimage.distance_transform_edt(opacity[..., 0] > 0)
        out.append((angle, view, np.clip(inside/max(2., share*inside.max()), 0, 1)[..., None].astype(np.float32), paint))
    return out


def continued(artwork, share=.3, strength=.35):
    """Let the strands run on beyond the border of a drawing, mirrored at its edge and weaker with the distance. It fills
    hair that no view shows, and counts little where another view does."""
    out = []
    for angle, view, opacity, paint in artwork:
        mask = opacity[..., 0] > 0
        if not mask.any():
            continue
        away, at = ndimage.distance_transform_edt(~mask, return_indices=True)
        reach = max(3., share*np.ptp(np.where(mask)[1]))
        inner = ndimage.binary_erosion(mask, iterations=2)
        edge = ndimage.distance_transform_edt(~(inner if inner.any() else mask), return_distances=False, return_indices=True)
        here = np.indices(mask.shape)
        beyond = ~mask & (away < reach)
        back = np.clip(2*edge-here, 0, np.array(mask.shape)[:, None, None]-1)
        back = np.where(mask[back[0], back[1]], back, edge)
        paint, opacity = paint.copy(), opacity.copy()
        paint[beyond] = paint[back[0][beyond], back[1][beyond]]
        opacity[beyond, 0] = strength*(1-away[beyond]/reach)
        out.append((angle, view, opacity, paint))
    return out


def even_light(artwork, mesh, camera, share=.85, rounds=10):
    """Take the light of the drawing out of each view: patches that change with the way a place looks and not with the place.

    The same hair is drawn from several sides, each in its own light. What all views agree on is its colour. What is left in
    one view and follows the direction of the surface is lamp, sky or shadow. Fine strands stay as they are drawn."""
    points, normals = mesh.vertices, unit(mesh.vertex_normals)
    links = mesh.edges_unique
    near = sparse.coo_matrix((np.ones(len(links)),links.T),(len(points),)*2)
    near = (near+near.T).tocsr()
    near = sparse.diags(1/np.maximum(near.sum(1).A1,1))@near

    def basis(n, view):
        a = np.deg2rad(view["turn"])
        x,y,z = n[:,0]*np.cos(a)-n[:,2]*np.sin(a),n[:,1],n[:,0]*np.sin(a)+n[:,2]*np.cos(a)
        return np.c_[np.ones(len(n)),x,y,z,x*y,x*z,y*z,x*x-y*y,3*z*z-1]

    rows = []
    for angle,view,opacity,paint in artwork:
        mask = opacity[...,0]>.5
        across = np.ptp(np.where(mask)[1]) if mask.any() else 0
        wide = max(3.,.06*across)
        cover = ndimage.gaussian_filter(mask.astype(float),wide)
        soft = np.log(paint+6.)
        soft = np.stack([ndimage.gaussian_filter(np.where(mask,soft[...,k],0),wide) for k in range(3)],2)
        soft = np.where(cover[...,None]>.02,soft/np.maximum(cover,.02)[...,None],np.nan)
        uv,z = project(points,camera,view)
        size = paint.shape[1::-1]
        ids,bary,_,depth = fill(uv[mesh.faces],size,-z[mesh.faces])
        ij = np.clip(np.floor(uv).astype(int),0,np.array(size)-1)
        seen = (-depth[ij[:,1],ij[:,0]]-z<2e-3*z)&(ids[ij[:,1],ij[:,0]]>=0)&mask[ij[:,1],ij[:,0]]
        a = np.deg2rad(view["turn"])
        weight = seen*np.clip(normals@[np.sin(a),0,np.cos(a)],0,1)**2
        value = np.nan_to_num(soft[ij[:,1],ij[:,0]])
        rows.append((view,ids,bary,soft,value,weight,basis(normals,view)))
    use = [row for row in rows if (row[5]>0).sum()>50]
    if len(use)<2:
        return artwork
    middle = np.median(np.vstack([row[4][row[5]>0] for row in use]),axis=0)
    colour = np.tile(middle,(len(points),1))
    keep = np.diag([1e-6]+[.02]*8)
    for _ in range(rounds):
        total,value = np.full(len(points),.05),.05*np.tile(middle,(len(points),1))
        for _,_,_,_,here,weight,B in use:
            A = (B*weight[:,None]).T@B/weight.sum()
            light = B@np.linalg.solve(A+keep,(B*weight[:,None]).T@(here-colour)/weight.sum())
            total += weight
            value += weight[:,None]*(here-light)
        colour = value/total[:,None]
        for _ in range(12):
            colour = .5*colour+.5*(near@colour)
    out = []
    for (angle,view,opacity,paint),(_,ids,bary,soft,*_) in zip(artwork,rows):
        hit = (ids>=0)&np.isfinite(soft[...,0])
        gain = np.zeros_like(paint)
        gain[hit] = np.einsum("ij,ijk->ik",bary[hit],colour[mesh.faces[ids[hit]]])-soft[hit]
        if hit.any():
            gain = gain[tuple(ndimage.distance_transform_edt(~hit,return_distances=False,return_indices=True))]
        out.append((angle,view,opacity,np.clip((paint+6.)*np.exp(share*np.clip(gain,-.7,.7))-6.,0,max(1.,np.quantile(paint[opacity[...,0]>0],.99))).astype(np.float32)))
    return out


def level(artwork, lit):
    """The views are drawn in different light. Bring each to its own drawn brightness."""
    gain = {a: np.clip(row["drawing_Lab"][0]/max(1., row["lit_Lab"][0]), .7, 1.4) for a, row in lit.items()}
    return [(a, view, opacity, np.clip(paint*gain.get(a, 1.), 0, 251)) for a, view, opacity, paint in artwork]


def page_colour(pieces, camera, targets, body, flat=False):
    """Measure the final UV texture at visible pixels in the registered cameras."""
    meshes = [mesh for name,mesh in pieces.items() if not name.endswith(" tie")]
    images = [np.asarray(mesh.visual.material.baseColorTexture) for mesh in meshes]
    results = {}
    for angle,target in targets.items():
        view = camera["views"].get(angle)
        if view is None:
            continue
        projection = [project(mesh.vertices,camera,view) for mesh in meshes]
        points = np.vstack([uv for uv,_ in projection])
        low = np.maximum(0,np.floor(points.min(0)).astype(int)-1)
        high = np.minimum(camera["image_size"],np.ceil(points.max(0)).astype(int)+2)
        size = high-low
        if (size<2).any():
            continue
        xy,z = project(body.vertices,camera,view)
        _,_,_,near = fill((xy-low)[body.faces],size,-z[body.faces])
        rgb = np.full((*size[::-1],3),np.nan)
        for mesh,image,(uv,depth) in zip(meshes,images,projection):
            ids,weights,_,distance = fill((uv-low)[mesh.faces],size,-depth[mesh.faces])
            live = (ids>=0)&(distance<=near+1e-7)
            faces = mesh.faces[ids[live]]
            weights = weights[live]
            coords = np.einsum("ij,ijk->ik",weights,mesh.visual.uv[faces])
            colour = sample(image,coords[:,0]*image.shape[1],(1.-coords[:,1])*image.shape[0])
            normals = unit(np.einsum("ij,ijk->ik",weights,mesh.vertex_normals[faces]))
            shade = 1. if flat else page_shade(normals,view["turn"])[:,None]
            row,col = np.where(live)
            keep = colour[:,3]>=128
            rgb[row[keep],col[keep]] = (colour[:,:3]*shade)[keep]
            near[row[keep],col[keep]] = distance[row[keep],col[keep]]
        visible = rgb[np.isfinite(rgb[...,0])]
        if len(visible)<20:
            continue
        median = np.median(lab(visible),axis=0)
        results[angle] = {"drawing_Lab":target.round(2).tolist(),"lit_Lab":median.round(2).tolist(),
                          "delta_Lab":(median-target).round(2).tolist(),"pixels":len(visible),
                          "lit_p99_channel":round(float(np.quantile(visible.max(1),.99)),2)}
    return results
