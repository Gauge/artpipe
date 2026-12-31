"""Calibrate static hair albedo against the registered lit drawings."""
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import least_squares
import trimesh

from capabilities.garmentextract.marks import FIGURE_PAGE_LIGHT, project
from capabilities.retexture.raster import fill
from .skin_shell import unit


def lab(rgb):
    srgb = np.clip(np.asarray(rgb,dtype=float)/255.,0.,1.)
    linear = np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
    xyz = linear @ np.array([[.4124564,.3575761,.1804375],
                             [.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]]).T
    xyz /= [.95047,1.,1.08883]
    f = np.where(xyz>(6./29.)**3,np.cbrt(xyz),xyz/(3*(6./29.)**2)+4./29.)
    return np.column_stack((116.*f[:,1]-16.,500.*(f[:,0]-f[:,1]),200.*(f[:,1]-f[:,2])))


def drawing_hair(pictures, masks, sheets):
    targets,strokes = {},{}
    sources = dict(pictures or {})
    if sheets and "045" in masks and "045" in sheets:
        sources.setdefault("045",sheets["045"])
    for angle,source in sources.items():
        with Image.open(source) as picture:
            sample = np.asarray(picture.convert("RGBA"))
        image = sample[:,:,:3]
        footprint = sample[:,:,3]>=225
        if sheets and angle in sheets and angle in masks:
            with Image.open(sheets[angle]) as picture:
                image = np.asarray(picture.convert("RGB"))
            if image.shape != sample.shape[:2]+(3,):
                raise ValueError(f"{angle}: hair and dressed drawing must share the same canvas")
        if not footprint.any():
            continue
        # Leave out silhouette ink and dark grooves, without discarding broad
        # material shadows. The cap establishes the colour of the hair when
        # an isolated lock lies in front of clothing in its placed picture.
        cap = masks.get(angle,footprint)
        interior = ndimage.binary_erosion(footprint&cap,iterations=2)
        neutral = ndimage.binary_erosion(footprint&cap,iterations=3)
        if not neutral.any():
            neutral = interior
        if not neutral.any():
            continue
        values = lab(image.reshape(-1,3)).reshape(image.shape)
        center = np.median(values[neutral],axis=0)
        light = values[:,:,0]
        ink = ndimage.grey_closing(light,size=(5,5))-light > 9.
        floor = max(12.,np.quantile(light[neutral],.18)-12.)
        chroma = np.linalg.norm(values[:,:,1:]-center[1:],axis=2)
        accepted = interior&~ink&(light>=floor)&(chroma<=12.)
        if accepted.sum()>=35:
            targets[angle] = np.median(values[accepted],axis=0)
        line_mask = ndimage.binary_erosion(cap&footprint,iterations=3)&ink
        labels,count = ndimage.label(line_mask,np.ones((3,3),bool))
        lengths = []
        for index,box in enumerate(ndimage.find_objects(labels),1):
            if box is None:
                continue
            height,width = [part.stop-part.start for part in box]
            region = labels[box]==index
            if max(height,width)>=7 and region.sum()>=8 and max(height,width)>=2.2*min(height,width):
                lengths.append(max(height,width))
        spread = np.quantile(light[accepted],[.5,.9]) if accepted.any() else [0.,100.]
        strokes[angle] = {"lines":len(lengths),"cap_pixels":int((cap&footprint).sum()),
                          "light_upper_spread":round(float(spread[1]-spread[0]),2)}
    return targets,strokes


def page_shade(normals, turn):
    yaw = np.deg2rad(turn)
    light = np.array([np.sin(yaw)*.83-np.cos(yaw)*.27,.48,np.cos(yaw)*.83+np.sin(yaw)*.27])
    return FIGURE_PAGE_LIGHT[0]+FIGURE_PAGE_LIGHT[1]*np.clip(normals@light,-.4,1.)


def feature_field(normals, cap, uniform_cap=False):
    horizontal = normals[:,[0,2]]
    yaw = np.deg2rad([0.,45.,90.,180.,270.])
    sector = np.maximum(0.,horizontal@np.stack((np.sin(yaw),np.cos(yaw))))**4
    if uniform_cap:
        sector[cap] = 0.
    return np.column_stack((np.ones(len(normals)),sector,cap,sector*cap[:,None]))


def tonemap(rgb, ceiling):
    # Keep the entire diffuse range. Flatten only the highlight shoulder.
    peak = np.maximum(1.,rgb.max(axis=1))
    knee = ceiling-5.
    excess = np.maximum(0.,peak-knee)
    top = np.minimum(peak,knee-5.*np.expm1(-excess/5.))
    return np.clip(rgb*(top/peak)[:,None],0.,255.)


def restrained_chroma(rgb, spread):
    # Several strongly overlapping views can constrain the same median while
    # leaving a region's hue free to drift. Keep the albedo near the observed
    # channel range for nearly neutral drawings.
    mean = rgb.mean(axis=1,keepdims=True)
    deviation = rgb-mean
    scale = np.minimum(1.,spread/np.maximum(1.,np.ptp(rgb,axis=1)))
    return mean+deviation*scale[:,None]


def raster_hair(mesh, camera, view, body=None, flat=False):
    uv,depth = project(mesh.vertices,camera,view)
    w,h = camera["image_size"]
    low = np.maximum(0,np.floor(uv.min(0)).astype(int)-1)
    high = np.minimum([w,h],np.ceil(uv.max(0)).astype(int)+2)
    if (high<=low).any():
        return None
    rgba = mesh.visual.vertex_colors
    ids,bary,_,near = fill((uv-low)[mesh.faces],high-low,-depth[mesh.faces],alpha=rgba[mesh.faces,3])
    visible = ids>=0
    if body is not None:
        body_uv,z = project(body.vertices,camera,view)
        _,_,_,body_near = fill((body_uv-low)[body.faces],high-low,-z[body.faces])
        visible &= near <= body_near+1e-7
    if visible.sum()<20:
        return None
    faces = mesh.faces[ids[visible]]
    weight = bary[visible]
    normal = unit(np.einsum("ij,ijk->ik",weight,mesh.vertex_normals[faces]))
    return faces,weight,np.ones(len(faces)) if flat else page_shade(normal,view["turn"])


def model_inputs(mesh, camera, targets, cap, body=None, flat=False, uniform_cap=False):
    normals = mesh.vertex_normals
    features = feature_field(normals,cap,uniform_cap)
    shades = np.ones((len(normals),1)) if flat else np.column_stack(
        [page_shade(normals,v["turn"]) for v in camera["views"].values()])
    exposure = np.zeros(len(normals))
    rows = {}
    for angle in sorted(set(targets)|{"045"}):
        if angle in camera["views"]:
            result = raster_hair(mesh,camera,camera["views"][angle],body,flat)
            if result is not None:
                face,_,shade = result
                np.maximum.at(exposure,face.ravel(),np.repeat(shade,3))
                if angle in targets:
                    rows[angle] = result
    ceiling = 244.4/np.maximum(.92,np.where(exposure>0.,exposure,shades.max(axis=1)))
    return features,ceiling,rows


def drawn_ink(mesh, camera, pictures, sheets):
    """Project interior pencil strokes from the calibrated drawings."""
    shade = np.zeros(len(mesh.vertices))
    total = shade.copy()
    colors = mesh.visual.vertex_colors
    normals = mesh.vertex_normals
    for angle,path in pictures.items():
        if angle not in camera["views"]:
            continue
        view = camera["views"][angle]
        with Image.open(path) as picture:
            mask = np.asarray(picture.convert("RGBA"))[:,:,3]>=225
        if not mask.any():
            continue
        with Image.open(sheets.get(angle,path)) as picture:
            source = np.asarray(picture.convert("L"),dtype=float)
        valid = ndimage.binary_erosion(mask,iterations=3)
        ink = np.clip((ndimage.grey_closing(source,size=(5,5))-source-20.)/140.,0.,1.)*valid
        labels,_ = ndimage.label(ink>.055)
        area = np.bincount(labels.ravel())
        area[0] = 0
        ink *= area[labels]>=8
        ink = ndimage.gaussian_filter(ink,.70)
        uv,depth = project(mesh.vertices,camera,view)
        lo = np.maximum(0,np.floor(uv.min(axis=0)).astype(int)-2)
        hi = np.minimum(camera["image_size"],np.ceil(uv.max(axis=0)).astype(int)+2)
        if np.any(hi<=lo):
            continue
        xy = uv-lo
        _,_,_,z = fill(xy[mesh.faces],hi-lo,-depth[mesh.faces],alpha=colors[mesh.faces,3])
        iy,ix = np.clip(xy[:,1].astype(int),0,z.shape[0]-1),np.clip(xy[:,0].astype(int),0,z.shape[1]-1)
        closest = -ndimage.minimum_filter(z,size=3)[iy,ix]
        visible = np.isfinite(closest)&(1./np.maximum(closest,1.e-7)-1./depth>=-.004)
        yaw = np.deg2rad(view["turn"])
        eye = np.array([np.sin(yaw)*camera["distance_m"],camera["height_m"],
                        np.cos(yaw)*camera["distance_m"]])
        facing = np.maximum(0.,np.einsum("ij,ij->i",normals,unit(eye-mesh.vertices))-.10)
        sample = (uv[:,1]-.5,uv[:,0]-.5)
        weight = facing**7*visible*ndimage.map_coordinates(valid.astype(float),sample,order=1)
        shade += ndimage.map_coordinates(ink,sample,order=1)*weight
        total += weight
    return np.divide(shade,total,out=np.zeros_like(shade),where=total>.014)


def part_ink(mesh, camera, line):
    if not line or "000" not in camera["views"]:
        return np.zeros(len(mesh.vertices))
    view = camera["views"]["000"]
    uv, _ = project(mesh.vertices,camera,view)
    points = np.asarray(line,dtype=float)
    delta = np.diff(points,axis=0)
    distance = uv[:,None,:]-points[:-1]
    at = np.clip((distance*delta).sum(axis=2)/np.maximum((delta*delta).sum(axis=1),1.e-6),0.,1.)
    offset = np.linalg.norm(distance-at[:,:,None]*delta,axis=2).min(axis=1)
    facing = np.clip((mesh.vertex_normals[:,2]-.12)/.55,0.,1.)
    return np.exp(-.5*(offset/1.6)**2)*facing


def fit_lit_hair(pieces, camera, targets, body=None, flat=False, ink_sources=None, ink_amount=.60, part=None):
    selected = [mesh for name,mesh in pieces.items() if not name.endswith(" tie")]
    if not targets:
        return {}
    mesh = trimesh.util.concatenate(selected)
    colors = np.vstack([m.visual.vertex_colors for m in selected])
    mesh.visual = trimesh.visual.ColorVisuals(mesh,vertex_colors=colors)
    cap = np.arange(len(mesh.vertices))<len(pieces["cap"].vertices)
    features,ceiling,rows = model_inputs(mesh,camera,targets,cap,body,flat,
                                         pieces["cap"].metadata.get("procedural_comb",False))
    raw = colors[:,:3].astype(float)
    target_chroma = np.linalg.norm(np.asarray(list(targets.values()))[:,1:],axis=1)
    spread = max(4.,4.4*target_chroma.max())
    if flat and cap.any():
        # The drawing's flat fills contain only a few pencil strokes. Retain
        # that contrast without inheriting broad patchiness from the swatch.
        center = np.median(raw[cap],axis=0)
        raw[cap] = center+.36*(raw[cap]-center)
    fit_rows = {}
    for angle,(face,weight,shade) in rows.items():
        step = max(1,len(face)//2400)
        face,weight,shade = face[::step],weight[::step],shade[::step]
        fit_rows[angle] = face,weight,shade

    def albedo(parameters):
        shifted = raw+features@parameters.reshape(features.shape[1],3)
        return tonemap(restrained_chroma(shifted,spread),ceiling)

    def error(parameters):
        tuned = albedo(parameters)
        residual = []
        for angle,(face,weight,shade) in fit_rows.items():
            actual = np.einsum("ij,ijk->ik",weight,tuned[face])*shade[:,None]
            delta = np.median(lab(actual),axis=0)-targets[angle]
            norm = np.linalg.norm(delta)
            if not flat and norm>2.45:
                delta *= 1.+.60*(norm-2.45)/norm
            residual.extend(delta*(np.sqrt(2.) if angle=="000" else 1.))
        return np.r_[residual,.007*parameters]

    if not fit_rows:
        return {}
    result = least_squares(error,np.zeros(features.shape[1]*3),bounds=(-90.,115.),max_nfev=40,ftol=1.e-5)
    tuned = albedo(result.x)
    for _ in range(2):
        limit = np.ones(len(tuned))
        for face,weight,shade in rows.values():
            rgb = np.einsum("ij,ijk->ik",weight,tuned[face])*shade[:,None]
            peak = rgb.max(axis=1)
            bright = peak>244.25
            if bright.any():
                np.minimum.at(limit,face[bright].ravel(),np.repeat(244.25/peak[bright],3))
        tuned *= limit[:,None]
    if ink_sources:
        ink = drawn_ink(mesh,camera,*ink_sources)
        ink = np.minimum(.78,ink_amount*ink)
        ink[:len(pieces["cap"].vertices)] = np.maximum(
            ink[:len(pieces["cap"].vertices)],.46*part_ink(pieces["cap"],camera,part))
        tuned *= 1.-ink[:,None]
    tuned = tuned.round().astype(np.uint8)
    start = 0
    for surface in selected:
        end = start+len(surface.vertices)
        rgba = surface.visual.vertex_colors.copy()
        rgba[:,:3] = tuned[start:end]
        surface.visual.vertex_colors = rgba
        start = end
    report = {}
    for angle,(face,weight,shade) in rows.items():
        rgb = np.einsum("ij,ijk->ik",weight,tuned[face])*shade[:,None]
        median = np.median(lab(rgb),axis=0)
        report[angle] = {"drawing_Lab":targets[angle].round(2).tolist(),"lit_Lab":median.round(2).tolist(),
                         "delta_Lab":(median-targets[angle]).round(2).tolist(),
                         "lit_p99_channel":round(float(np.quantile(rgb.max(axis=1),.99)),2),
                         "pixels":len(rgb)}
    return report
