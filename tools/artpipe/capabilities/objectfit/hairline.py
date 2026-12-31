"""Bake the soft hairline into the fitted copy of the scalp material."""
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill
from .hair_colour import lab


def pigment_field(points, signed):
    """Fade centred on the drawn curve, leaving the bare rig unchanged."""
    keep = signed>=-.016
    fade = np.clip((signed[keep]+.004)/.008,0.,1.)
    return {"points":np.asarray(points)[keep],"alpha":fade*fade*(3.-2.*fade)}



def label_hairline(head, camera, observations, skin_labels, prior, adjacency):
    """Use visible label boundaries without carving a margin around an ear."""
    from .skin_shell import observation

    hair = np.zeros(len(head.vertices))
    skin = hair.copy()
    hair_extent = hair.copy()
    for angle,(distance,confidence,_) in observations.items():
        weight = np.sqrt(confidence)
        if angle=="000":
            weight *= 1.38
        inside = np.clip((distance+.0003)/.0018,0.,1.)
        hair = np.maximum(hair,weight*inside)
        hair_extent = np.maximum(hair_extent,np.clip((distance+.012)/.012,0.,1.)*weight)
        skin = np.maximum(skin,.43*weight*np.clip((-distance-.002)/.011,0.,1.))
        for label in skin_labels.get(angle,()):
            if label.any():
                mark,visible,_,_ = observation(head.vertices,head.faces,head.vertex_normals,
                                               camera,camera["views"][angle],label)
                exclude = np.sqrt(visible)*np.clip(mark/.0015,0.,1.)
                skin = np.maximum(skin,exclude*(1.40 if angle=="000" else 1.))
    certainty = hair+skin
    balance = (hair-skin)/(certainty+.07)
    weight = np.clip(certainty/.18,0.,1.)
    field = prior*(1.-weight)+.014*balance*weight
    for _ in range(8):
        unknown = (1.-weight)*np.clip(hair_extent/.08+.45,0.,1.)
        field = field*(1.-.49*unknown)+.49*unknown*(adjacency@field)
    return field



def limit_shell_at_skin(anchors, exterior, faces, normals, camera, masks, skin_labels):
    """Retain cap fullness until its projection would cover a labeled face or ear."""
    from .skin_shell import observation

    factor = np.ones(len(anchors))
    for angle,labels in skin_labels.items():
        if not labels:
            continue
        protected = np.logical_or.reduce(labels)&~masks[angle]
        if not protected.any():
            continue
        view = camera["views"][angle]
        distance,visible,_,_ = observation(exterior,faces,normals,camera,view,protected)
        inspect = (distance>0.)&(visible>.0009)
        if not inspect.any():
            continue
        ids = np.flatnonzero(inspect)
        start = anchors[ids]
        thickness = exterior[ids]-start
        px = ndimage.distance_transform_edt(protected)-ndimage.distance_transform_edt(~protected)
        uv,_ = project(start,camera,view)
        free_start = ndimage.map_coordinates(px,(uv[:,1]-.5,uv[:,0]-.5),order=1,mode="constant",cval=-1.)<=0.
        low,high = np.zeros(len(ids)),np.ones(len(ids))
        for _ in range(8):
            middle = (low+high)*.5
            uv,_ = project(start+thickness*middle[:,None],camera,view)
            in_skin = ndimage.map_coordinates(px,(uv[:,1]-.5,uv[:,0]-.5),order=1,mode="constant",cval=-1.)>0.
            high = np.where(in_skin,middle,high)
            low = np.where(in_skin,low,middle)
        # Leave a thin material at the tapered edge. Anchors already on a
        # protected label remain a hairline classification error in the audit.
        factor[ids] = np.minimum(factor[ids],np.where(free_start,np.maximum(.10,low),1.))
    return anchors+(exterior-anchors)*factor[:,None],int(np.count_nonzero(factor<1.))


def oblique_hairline(head, signed, camera, drawing, angle="045"):
    """Trace the registered oblique drawing close to the established hairline."""
    view = camera["views"][angle]
    uv,depth = project(head.vertices,camera,view)
    covered = (signed>.001)
    low = np.maximum(0,np.floor(uv[covered].min(axis=0)).astype(int)-23)
    high = np.minimum(camera["image_size"],np.ceil(uv[covered].max(axis=0)).astype(int)+24)
    size = high-low
    if (size<12).any():
        return None
    xy = uv-low
    tri = xy[head.faces]
    near = ((tri.max(1)>=0)&(tri.min(1)<size)).all(1)
    ids,weights,_,_ = fill(tri[near],size,-depth[head.faces[near]])
    inside = ids>=0
    field = np.full(ids.shape,-.03)
    field[inside] = (weights[inside]*signed[head.faces[near][ids[inside]]]).sum(1)
    prior = (field>=0.)&inside
    if prior.sum()<40:
        return None
    with Image.open(drawing) as image:
        rgb = np.asarray(image.convert("RGB"))[low[1]:high[1],low[0]:high[0]]
    color = lab(rgb.reshape(-1,3)).reshape(rgb.shape)
    scale = view["focal_pixels"]/camera["distance_m"]
    ring = ndimage.distance_transform_edt(prior)-ndimage.distance_transform_edt(~prior)
    hair = inside&(field>.004)&(ring>3)
    skin = inside&(ring<-3)&(ring>-.028*scale)&(field<-.004)
    if min(hair.sum(),skin.sum())<18:
        return None
    a,b = np.median(color[hair],axis=0),np.median(color[skin],axis=0)
    # Ink drawings can use the same fill for hair and face. In that case snap
    # the lower contour toward a nearby continuous dark line instead of using
    # an unreliable colour separation.
    if np.linalg.norm(a-b)>8.:
        classify = np.linalg.norm(color-a,axis=2)<np.linalg.norm(color-b,axis=2)
        local = np.clip(abs(ring),0.,1.e6)<=.022*scale
        marked = (prior&~local)|(classify&local&inside)
        marked = ndimage.gaussian_filter(marked.astype(float),1.7)>.49
    else:
        ink = ndimage.grey_closing(color[:,:,0],size=(5,5))-color[:,:,0]
        marked = prior.copy()
        for col in np.flatnonzero(prior.any(0)):
            row = int(np.flatnonzero(prior[:,col])[-1])
            reach = max(2,int(.013*scale))
            region = np.arange(max(0,row-reach),min(len(marked),row+reach+1))
            score = ink[region,col] - np.abs(region-row)*1.7
            best = int(score.argmax())
            if score[best]>11.:
                edge = region[best]
                marked[min(edge,row):max(edge,row)+1,col] = edge>row
        marked = ndimage.gaussian_filter(marked.astype(float),1.4)>.5
    full = np.zeros(camera["image_size"][::-1],bool)
    full[low[1]:high[1],low[0]:high[0]] = marked
    return full if full.any() else None

def pigment_opacity(query, field):
    point = field["points"]
    if not len(point):
        return np.zeros(len(query))
    k = min(6,len(point))
    distance,index = cKDTree(point).query(query,k=k)
    distance,index = distance.reshape(len(query),k),index.reshape(len(query),k)
    weights = np.exp(-((distance-distance[:,:1])/.0034)**2)
    value = (field["alpha"][index]*weights).sum(axis=1)/weights.sum(axis=1)
    return value*np.clip(1.-(distance[:,0]-.005)/.005,0.,1.)


def skin_image(visual):
    return getattr(visual.material,"baseColorTexture",None) or getattr(visual.material,"image",None)


def scalp_texture(body, field, tint):
    visual = body.visual
    if not hasattr(visual,"uv") or visual.uv is None or not len(field["points"]):
        return None
    source = skin_image(visual)
    if source is None:
        return None
    color = np.array(source.convert("RGBA"))
    height,width = color.shape[:2]
    lo = field["points"].min(0)-.014
    hi = field["points"].max(0)+.014
    bound = body.vertices[body.faces]
    selected = body.faces[((bound.max(1)>=lo)&(bound.min(1)<=hi)).all(axis=1)]
    if not len(selected):
        return None
    uv = np.asarray(visual.uv)[selected]*[width,-height]+[0,height]
    # Work in small blocks so a high resolution atlas doesn't allocate several
    # full-frame depth and interpolation buffers for a patch above the eyes.
    min_uv = np.maximum(0,np.floor(uv.min((0,1))).astype(int))
    max_uv = np.minimum([width,height],np.ceil(uv.max((0,1))).astype(int)+1)
    low,high = uv.min(1),uv.max(1)
    for top in range(min_uv[1],max_uv[1],256):
        for left in range(min_uv[0],max_uv[0],256):
            origin = np.array([left,top])
            end = np.minimum(origin+256,max_uv)
            relevant = ((high>=origin)&(low<end)).all(axis=1)
            if not relevant.any():
                continue
            ids,bary,_ = fill(uv[relevant]-origin,end-origin)
            iy,ix = np.where(ids>=0)
            if not len(ix):
                continue
            face = selected[relevant][ids[iy,ix]]
            query = np.einsum("ij,ijk->ik",bary[iy,ix],body.vertices[face])
            opacity = pigment_opacity(query,field)
            rgb = color[iy+top,ix+left,:3]
            color[iy+top,ix+left,:3] = np.rint(rgb+(tint-rgb)*opacity[:,None]).astype(np.uint8)
    return Image.fromarray(color)
