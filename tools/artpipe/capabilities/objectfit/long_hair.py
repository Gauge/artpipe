"""Grow long hair on the fitted scalp and loft locks from registered drawings."""
import re

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from capabilities.garmentextract.finish import graph
import trimesh

from capabilities.garmentextract.fit import signed_surface
from capabilities.garmentextract.marks import FIGURE_PAGE_LIGHT, project
from garment_cut import marked_patch
from mannequin import _raster
from .hair_crown import crown_surface, register_crown_top, section_count
from .hair_forms import braid_lanes, curtain, front_drape, match_width, nearest_support, outer_hits, ray_back, side_sheet
from .hair_surface import behind_ear_candidates, low_rounded_crown, profile_measurement, rear_ear_clearance, vote_scalp
from .hair_comb import comb_field, comb_strands, labelled_palette, strand_field
from .hair_input import infer_topknot
from .hair_colour import drawing_hair, fit_lit_hair
from . import hair_texture
from .hair_volume import raised_cap
from .hair_knot import outline_polygons, rounded_knot
from .hairline import label_hairline, limit_shell_at_skin, oblique_hairline, pigment_field
from .skin_shell import close_rim, marked_skin, observation, palette, skin_neighbours, unit, verify_shell


def camera_planes(camera, view):
    yaw, tilt = np.deg2rad([view["turn"], view["tilt_down_degrees"]])
    s,c = np.sin(yaw), np.cos(yaw)
    st,ct = np.sin(tilt), np.cos(tilt)
    d,h = camera["distance_m"], camera["height_m"]
    return (np.array([c,0.,-s,0.]), np.array([-s*st,ct,-c*st,d*st-h*ct]),
            np.array([-s*ct,-st,-c*ct,d*ct+h*st]))


def pixel_planes(camera, view, x, y):
    right,lift,depth = camera_planes(camera,view)
    f = view["focal_pixels"]
    middle = view.get("middle_row",camera.get("middle_row"))
    return np.stack((right-depth*(x-view["axis_column"])/f,
                     lift-depth*(middle-y)/f))


def read_stations(views, camera, columns):
    if not isinstance(views,dict) or not views:
        raise ValueError("Hair lines need views keyed by calibrated angle")
    lines = {}
    for angle, values in views.items():
        if angle not in camera["views"] or not isinstance(values,list) or not 2 <= len(values) <= 64:
            raise ValueError(f"{angle}: supply 2 to 64 ordered hair stations in a calibrated view")
        rows = []
        for value in values:
            if value is None:
                rows.append([np.nan]*columns)
                continue
            p = np.asarray(value,dtype=float)
            if (p.shape != (columns,) or not np.isfinite(p).all() or (p[:2] < 0).any()
                    or (p[:2] >= camera["image_size"]).any() or columns==3 and not 0. <= p[2] <= 450.):
                raise ValueError(f"{angle}: use in-frame pixels and a nonnegative lock width")
            rows.append(p)
        lines[angle] = np.asarray(rows)
    if len({len(v) for v in lines.values()}) != 1:
        raise ValueError("Hair views must number the same stations, with null where hidden")
    return lines



def front_lock_rail(camera, stations, depth):
    """Initialize opposing-view locks on the head plane before seating on support."""
    view = camera["views"]["000"]
    points = []
    depths = np.broadcast_to(depth,(len(stations),))
    for (col,row,_),z in zip(stations,depths):
        planes = pixel_planes(camera,view,col,row)
        xy = np.linalg.solve(planes[:,:2],-planes[:,2]*z-planes[:,3])
        points.append([*xy,z])
    return np.asarray(points)


def two_angles(camera, angles):
    turns = np.deg2rad([camera["views"][a]["turn"] for a in angles])
    return len(turns) > 1 and np.max(np.abs(np.sin(turns[None,:]-turns[:,None]))) >= .45


def rail_from_views(camera, lines, height_view=None, inferred=(), profile_view=None):
    if not two_angles(camera,lines):
        raise ValueError("A lock needs views separated in yaw to measure its depth")
    if height_view is not None and height_view not in lines:
        raise ValueError("height_view must name one of the lock views")
    counts = len(next(iter(lines.values())))
    points = np.full((counts,3),np.nan)
    for row in range(counts):
        available = [a for a,p in lines.items() if np.isfinite(p[row,0])]
        if not two_angles(camera,available):
            continue
        planes = []
        for angle in available:
            horizontal,vertical = pixel_planes(camera,camera["views"][angle],*lines[angle][row,:2])
            # Let the named drawing set the vertical proportion when costumes differ by view.
            strength = 24. if angle==height_view else .22 if height_view in available else 1.
            trust = .32 if angle in inferred else 1.
            profile = 24. if angle == profile_view else 1.
            planes.extend((horizontal*profile*trust,vertical*strength*trust))
        a = np.asarray(planes)
        points[row] = np.linalg.lstsq(a[:,:3],-a[:,3],rcond=None)[0]
    live = np.isfinite(points[:,0])
    if live.sum()<2:
        raise ValueError("A lock needs depth at two or more numbered stations")
    t = np.arange(counts)
    stereo = t[live]
    for i in np.flatnonzero(~live):
        points[i] = [np.interp(i,stereo,points[live,axis]) for axis in range(3)]
        available = [a for a,p in lines.items() if np.isfinite(p[i,0])]
        if not available:
            if i in (0,counts-1):
                raise ValueError("Keep a visible view of the root and tip of each lock")
            continue
        if i<stereo[0] or i>stereo[-1]:
            one,two = stereo[:2] if i<stereo[0] else stereo[-2:][::-1]
            points[i] = points[one]+(points[two]-points[one])*np.clip((i-one)/(two-one),-.85,0.)
        single = height_view if height_view in available else next((a for a in available if a not in inferred),available[0])
        a = pixel_planes(camera,camera["views"][single],*lines[single][i,:2])
        points[i] -= a[:,:3].T @ np.linalg.solve(a[:,:3] @ a[:,:3].T,a @ np.r_[points[i],1.])
    return points, live


def median_tail_tip(points, lines, visible_tips, camera, inferred=()):
    """Use every visible endpoint to establish the hanging length."""
    rows = {angle:float(marks[-1,1]) for angle,marks in lines.items()
            if angle not in inferred and np.isfinite(marks[-1,1])}
    for angle,value in visible_tips.items():
        if (angle not in camera["views"] or isinstance(value,bool) or not isinstance(value,(int,float))
                or not 0 <= value < camera["image_size"][1]):
            raise ValueError(f"{angle}: supply a calibrated tip row in picture pixels")
        rows[angle] = float(value)
    if not rows:
        return None
    row = float(np.median(list(rows.values())))
    end = np.r_[points[-1],1.]
    planes = [pixel_planes(camera,camera["views"][a],camera["views"][a]["axis_column"],row)[1] for a in rows]
    shifts = [-plane@end/plane[1] for plane in planes]
    shift = float(np.median(shifts))
    reach = np.linspace(0.,1.,len(points))
    points[:,1] += shift*reach*reach*(3.-2.*reach)
    return {"source_rows":rows,"median_row":row,"height_m":round(float(points[-1,1]),5)}


def frames(points):
    tangent = unit(np.gradient(points,axis=0))
    seed = np.eye(3)[np.argmin(np.max(np.abs(tangent),axis=0))]
    axis = np.empty_like(tangent)
    axis[0] = unit(seed-tangent[0]*(seed@tangent[0]))
    for j in range(1,len(points)):
        axis[j] = unit(axis[j-1]-tangent[j]*(axis[j-1]@tangent[j]))
        if np.linalg.norm(axis[j]) < .5:
            axis[j] = unit(np.cross(tangent[j],np.cross(tangent[j-1],axis[j-1])))
    return tangent,axis,unit(np.cross(tangent,axis))


def section_sizes(camera, lines, points, run, cross, deep, inferred=()):
    use = []
    for i,p in enumerate(points):
        equation, radius, trust = [], [], []
        for angle, line in lines.items():
            width = line[i,2]
            if not np.isfinite(width):
                continue
            uv,_ = project(np.vstack((p,p+.005*run[i],p+.005*cross[i],p+.005*deep[i])),camera,camera["views"][angle])
            v = unit(uv[1]-uv[0])
            if np.linalg.norm(v) < .1:
                continue
            side = np.array([-v[1],v[0]])
            slope = ((uv[2:]-uv[0])@side)/.005
            if np.linalg.norm(slope) < 4.:
                continue
            equation.append((slope/np.linalg.norm(slope))**2)
            radius.append((max(.35,width)/2/np.linalg.norm(slope))**2)
            trust.append(.35 if angle in inferred else 1.)
        if not radius:
            use.append([np.nan,np.nan]); continue
        mean = np.median(radius)
        # The weak circular prior resolves a width seen from only one view.
        result,_ = nnls(np.vstack((np.array(equation)*np.array(trust)[:,None],np.eye(2)*.2)),
                        np.r_[np.array(radius)*trust,.2*mean,.2*mean])
        r = np.sqrt(np.maximum(result,.00032**2))
        use.append(np.maximum(r, r.max()*.31))
    radii = np.asarray(use)
    known = np.isfinite(radii[:,0])
    if known.sum()<2:
        raise ValueError("The lock needs widths at two or more stations")
    t = np.arange(len(points))
    return np.column_stack([np.interp(t,t[known],radii[known,i]) for i in range(2)])


def sample_rail(points, radius):
    distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    if distance[-1]<.007 or np.any(np.diff(distance)<.0002):
        raise ValueError("Hair stations must follow a nonzero, ordered centreline")
    t = distance/distance[-1]
    grid = np.linspace(0.,1.,int(np.clip(distance[-1]/.006,16,90)))
    center = PchipInterpolator(t,points,axis=0)(grid)
    widths = PchipInterpolator(t,radius,axis=0)(grid)
    widths[-1] = np.minimum(widths[-1],np.maximum(.00032,widths.max(0)*.12))
    return center,widths,grid


def cap_thickness(body, camera, masks, points, normals, *, registered=False):
    evidence, confidence = np.zeros(len(points)), np.zeros(len(points))
    measured = {}
    w,h = camera["image_size"]
    for angle,mask in masks.items():
        view = camera["views"][angle]
        uv, inv = project(points,camera,view)
        delta = project(points+.02*normals,camera,view)[0]-uv
        y,x = np.where(mask)
        padding = int(.13*view["focal_pixels"]/camera["distance_m"]) if registered else 22
        low = np.maximum([0,0],[x.min()-padding,y.min()-padding])
        high = np.minimum([w,h],[x.max()+padding+1,y.max()+padding+1])
        body_uv,z = project(body.vertices,camera,view)
        xy = body_uv-low
        tri = xy[body.faces]
        near = (tri.max(1)>=0).all(1)&(tri.min(1)<high-low).all(1)
        _, ids = _raster(xy,z,body.faces[near],*(high-low))
        limit = ndimage.distance_transform_edt(ids>=0)
        local = uv-low
        known = ndimage.map_coordinates(limit,(local[:,1]-.5,local[:,0]-.5),order=1,mode="constant")
        magnitude = np.linalg.norm(delta,axis=1)
        valid = (known>0.)&(known<(8. if registered else 5.5))&(magnitude>3.)
        if not valid.any():
            continue
        start = local[valid]-.5
        direction = unit(delta[valid])
        field = mask[low[1]:high[1],low[0]:high[0]]
        thickness = np.zeros(valid.sum())
        active = ndimage.map_coordinates(field,(start[:,1],start[:,0]),order=0,mode="constant")
        reach = float(np.ptp(points[:,1])*.85) if registered else .029
        for step in np.arange(.0015,reach,.0015):
            target = start + direction*(step*magnitude[valid]/.02)[:,None]
            active &= ndimage.map_coordinates(field,(target[:,1],target[:,0]),order=0,mode="constant")
            thickness[active] = step
        good = (thickness>=.0015) & ~active
        if not good.any():
            continue
        measured[angle] = round(float(np.median(thickness[good]))*1000,2)
        target_ids = np.flatnonzero(valid)[good]
        distance, nearest = cKDTree(points[target_ids]).query(points,k=min(6,len(target_ids)))
        distance, nearest = np.atleast_2d(distance).reshape(len(points),-1),np.atleast_2d(nearest).reshape(len(points),-1)
        local_weight = np.exp(-(distance/.046)**2)
        evidence += np.sum(local_weight*thickness[good][nearest],axis=1)
        confidence += local_weight.sum(1)
    fallback = np.median(list(measured.values()))/1000 if measured else .006
    if registered:
        fallback = np.clip(fallback,.006,.025)
    peak = np.divide(evidence,confidence,out=np.full(len(points),fallback),where=confidence>.04)
    peak = np.maximum(peak,.0006) if registered else np.clip(peak,.002,.023)
    return peak,measured


def part_points(body, camera, views):
    lines = read_stations(views,camera,2)
    if two_angles(camera,lines):
        return rail_from_views(camera,lines,"000" if "000" in lines else None)[0]
    angle,path = next(iter(lines.items())); view = camera["views"][angle]
    uv,depth = project(body.vertices,camera,view)
    norm = body.vertex_normals
    ry = np.deg2rad(view["turn"])
    face_on = norm @ np.array([np.sin(ry),0.,np.cos(ry)]) > .04
    ids = np.flatnonzero(face_on)
    found = []
    for pixel in path:
        distance = np.linalg.norm(uv[ids]-pixel,axis=1)
        near = ids[distance <= min(distance.min()+2.2,31.)]
        if not len(near):
            raise ValueError("The comb part misses the skull in its measured view")
        found.append(body.vertices[near[depth[near].argmax()]])
    return np.asarray(found)


def comb_coordinates(points, sphere, direction, roots, tie):
    if direction == "tie":
        axis = unit(roots[0]-sphere)
        initial = np.eye(3)[np.argmin(np.abs(axis))]
        x = unit(initial-(initial@axis)*axis)
        y = np.cross(axis,x)
        radial = unit(points-sphere)
        longitude = (np.arctan2(radial@y,radial@x)/(2*np.pi)) % 1.
        flow = np.arccos(np.clip(radial@axis,-1.,1.))/np.pi
        return longitude,flow
    d = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(roots,axis=0),axis=1))]
    if d[-1] < .004:
        raise ValueError("The scalp part needs a measured length")
    grid = np.linspace(0.,d[-1],80)
    guide = np.stack([np.interp(grid,d,roots[:,i]) for i in range(3)],axis=1)
    distance,nearest = cKDTree(guide).query(points)
    position = nearest/(len(guide)-1)
    flow = np.clip(distance/.19,0.,1.)
    if tie is not None and np.linalg.norm(tie-sphere) > .025:
        # Parted hair flows down the sides and converges again at the lower tie.
        # Use the tie chart on the back of the skull, where the visible part ends.
        back = unit(tie-sphere)
        blend = np.clip(((points-sphere)@back+.017)/.058,0.,1.)
        blend = blend*blend*(3.-2.*blend)
        along_tie,down_tie = comb_coordinates(points,sphere,"tie",tie[None,:],tie)
        circle = np.exp(2j*np.pi*position)*(1.-blend) + np.exp(2j*np.pi*along_tie)*blend
        position = (np.angle(circle)/(2*np.pi)) % 1.
        flow = flow*(1.-blend)+(1.-down_tie)*blend
    return position, flow


def fibre_swatch(u, v, grain):
    height,width = grain.shape
    coords = np.broadcast_arrays(v*(height-1),u*(width-1))
    base = ndimage.map_coordinates(grain,coords,order=1,mode="mirror")
    return np.clip(.59*base + .28*(.5+.5*np.cos(2*np.pi*(63*u+.055*np.sin(9*v)))) + .10,0.,1.)


def comb_colour(u, v, grain):
    """Put uneven values along the comb field, without lifting the surface."""
    rng = np.random.default_rng(68041)
    tone = ndimage.gaussian_filter1d(rng.random(91),.48,mode="wrap")
    groups = ndimage.gaussian_filter1d(rng.random(31),.44,mode="wrap")
    # The fine lines run with the combing direction. Vary their spacing and
    # value independently so a bright streak doesn't repeat around the scalp.
    drift = .006*np.sin(2*np.pi*(3*u+.8*v))+.004*np.sin(2*np.pi*(11*u-.44*v))
    fine = np.interp(((u+drift) % 1.)*len(tone),np.arange(len(tone)+1),np.r_[tone,tone[0]])
    broad = np.interp((u % 1.)*len(groups),np.arange(len(groups)+1),np.r_[groups,groups[0]])
    brush = ndimage.map_coordinates(grain,(v*(grain.shape[0]-1),
                                             (u % 1.)*(grain.shape[1]-1)),order=1,mode="mirror")
    return np.clip(.50+.87*(fine-.5)+.70*(broad-.5)+.16*(brush-.5),.1,.9)


def hairline_wisps(anchors, normal, rim, gap, colors):
    """Short tapered strands that soften the silhouette of the cap edge."""
    ids = np.unique(rim.ravel())
    _,keep = np.unique(np.floor(anchors[ids]/.00245),axis=0,return_index=True)
    ids = ids[keep]
    if not len(ids):
        return None
    roots = anchors[ids]+normal[ids]*(gap[ids]+.00006)[:,None]
    back = np.broadcast_to([0.,.12,-1.],roots.shape)
    along = unit(back-normal[ids]*np.sum(back*normal[ids],axis=1)[:,None])
    side = unit(np.cross(along,normal[ids]))
    good = np.linalg.norm(side,axis=1)>.5
    if not good.any():
        return None
    roots,along,side = roots[good],along[good],side[good]
    ids = ids[good]
    phase = np.sin(anchors[ids]@[2174.,1639.,2849.])
    length = .0065 + .00225*phase
    width = .000050 + .000018*phase
    start = roots - .78*length[:,None]*along
    tip = roots + .22*length[:,None]*along + .000085*normal[ids]
    xyz = np.stack((start+width[:,None]*side, start-width[:,None]*side,
                    start-.000060*normal[ids],tip),axis=1)
    faces = np.array([[0,1,2],[0,3,1],[1,3,2],[2,3,0]])
    faces = (faces[None]+4*np.arange(len(ids))[:,None,None]).reshape(-1,3)
    base = colors[ids].copy()
    # Keep the fine strands on the flanks. A partly opaque filament viewed
    # head-on becomes an isolated dark pixel in a masked preview.
    base[:,3] = np.where(normal[ids,2]>.30,119,151)
    tail = base.copy()
    tail[:,3] = 55
    rgba = np.stack((base,base,base,tail),axis=1).reshape(-1,4)
    mesh = trimesh.Trimesh(xyz.reshape(-1,3),faces,vertex_colors=rgba,process=False)
    mesh.fix_normals()
    mesh.vertex_normals = np.repeat(normal[ids],4,axis=0)
    return mesh


def scalp_paint(outer, faces, normals, camera, pictures):
    """Project visible drawn strands onto the cap before adding material relief."""
    rgb = np.zeros((len(outer),3))
    total = np.zeros(len(outer))
    for angle,source in (pictures or {}).items():
        if angle not in camera["views"]:
            continue
        view = camera["views"][angle]
        path,mask = source if isinstance(source,tuple) else (source,None)
        with Image.open(path) as image:
            rgba = np.asarray(image.convert("RGBA"))
        if mask is not None:
            rgba = rgba.copy()
            rgba[:,:,3] = 255*mask
        if rgba.shape[:2] != tuple(camera["image_size"][::-1]):
            raise ValueError(f"{angle}: the cap colour must use the calibrated outline canvas")
        yy,xx=np.where(rgba[:,:,3]>=128)
        if not len(xx):
            continue
        # A black-and-white outline can locate the cap without supplying paint.
        if np.max(np.ptp(rgba[yy,xx,:3],axis=0))<6:
            continue
        lo = np.maximum([0,0],[xx.min()-12,yy.min()-12])
        hi = np.minimum(camera["image_size"],[xx.max()+13,yy.max()+13])
        crop = rgba[lo[1]:hi[1],lo[0]:hi[0]].astype(float)/255.
        uv,depth = project(outer,camera,view)
        uv -= lo
        z,_ = _raster(uv,depth,faces,*(hi-lo))
        visible_depth = ndimage.maximum_filter(z,size=3)
        sample = (uv[:,1]-.5,uv[:,0]-.5)
        ix = np.clip(np.floor(uv[:,0]).astype(int),0,z.shape[1]-1)
        iy = np.clip(np.floor(uv[:,1]).astype(int),0,z.shape[0]-1)
        closest = visible_depth[iy,ix]
        visible = np.isfinite(closest)&(1/np.maximum(closest,1e-7)-1/depth > -.0045)
        yaw = np.deg2rad(view["turn"])
        eye = np.array([np.sin(yaw)*camera["distance_m"],camera["height_m"],np.cos(yaw)*camera["distance_m"]])
        facing = np.maximum(0.,np.einsum("ik,ik->i",normals,unit(eye-outer))-.12)
        alpha = ndimage.map_coordinates(crop[:,:,3],sample,order=1,mode="constant")
        confidence = facing**4 * alpha * visible
        values = np.column_stack([ndimage.map_coordinates(crop[:,:,channel]*crop[:,:,3],sample,order=1,mode="constant")
                                  for channel in range(3)])
        rgb += values * np.divide(confidence,alpha,out=np.zeros_like(alpha),where=alpha>.02)[:,None]
        total += confidence
    confidence = np.clip(total/.12,0.,1.)
    return 255.*np.divide(rgb,total[:,None],out=np.zeros_like(rgb),where=total[:,None]>.00001),confidence


def hairline_marks(camera, masks):
    """Close small gaps in the profile marks without moving a camera or mask."""
    cleaned = {}
    for angle,mask in masks.items():
        rows = np.nonzero(mask)[0]
        scale = camera["views"][angle]["focal_pixels"]/camera["distance_m"]
        r = max(2,int(np.ceil(.015*scale*1.06)))
        y,x = np.ogrid[-r:r+1,-r:r+1]
        disk = x*x+y*y<=r*r
        lower = int(rows.min()+.42*(rows.max()-rows.min()))
        rounded = ndimage.binary_opening(ndimage.binary_closing(mask,structure=disk),structure=disk)
        rounded = ndimage.gaussian_filter(rounded.astype(float),.36*r)>=.5
        mask = mask.copy()
        mask[lower:] = rounded[lower:]
        cleaned[angle] = mask
    return cleaned


def fitted_label_cap(body, camera, labels, ears, head_skin, swatch, sheets, tie, grain_strength):
    """Seat a scalp vote patch and fit its lifted outline in registered views."""
    head,field,report = vote_scalp(body,camera,labels,ears,head_skin,direct_nape=tie is None)
    values,faces,rim = marked_patch(np.c_[head.vertices,head.vertex_normals,field],head.faces,field,largest=True)
    anchors = values[:,:3]
    normal = unit(values[:,3:6])
    center = np.quantile(anchors,[.03,.97],axis=0).mean(0)
    edge = np.zeros(len(anchors),dtype=bool)
    edge[rim.ravel()] = True
    distance,_ = skin_neighbours(trimesh.Trimesh(anchors,faces,process=False),edge,.030)
    fade = np.clip(distance/.012,0.,1.)
    fade = fade*fade*(3.-2.*fade)
    adjacency = graph(faces,len(anchors))
    for _ in range(12):
        normal = unit(.84*normal+.16*(adjacency@normal))
    exterior,crown = low_rounded_crown(anchors,normal,fade,camera,labels,tie)
    if tie is None:
        lower,upper = np.quantile(anchors[:,1],[.05,.95])
        height = np.clip((anchors[:,1]-lower)/max(.001,upper-lower),0.,1.)
        rear = np.clip((-normal[:,2]-.17)/.53,0.,1.)
        follow = rear*np.clip((.66-height)/.30,0.,1.)
        nape = anchors+normal*(.001+.003*fade)[:,None]
        exterior += (nape-exterior)*follow[:,None]
    dome_normals = unit(exterior-center)
    for _ in range(6):
        exterior += .28*fade[:,None]*(adjacency@exterior-exterior)
        exterior -= .31*fade[:,None]*(adjacency@exterior-exterior)
    # Keep the measured lift out of the base and preserve the exact 1 mm rim.
    for _ in range(5):
        signed,gradient = signed_surface(body,exterior,candidates=40)
        safe = .00082+.00058*fade
        close = (signed<safe)&~edge
        if not close.any():
            break
        exterior[close] += gradient[close]*((safe[close]-signed[close])[:,None])
    exterior[edge] = anchors[edge]+.001*normal[edge]
    if ears is not None and len(ears):
        margin = rear_ear_clearance(exterior,ears)
        distance_to_ear = cKDTree(ears).query(exterior)[0]
        replace = (margin<0.)&(distance_to_ear<.012)
        offset = exterior-anchors
        # Limit only the lateral component that grew towards an ear.
        motion = np.minimum(np.abs(offset[:,0]),np.maximum(0.,-margin))
        outward = np.sign(exterior[:,0])*offset[:,0]>0.
        exterior[replace&outward,0] -= np.sign(exterior[replace&outward,0])*motion[replace&outward]
    profile = profile_measurement(exterior,anchors,faces,camera,labels,tie)
    cap_height = np.linalg.norm(exterior-anchors,axis=1)
    crown_range = ((1000*np.quantile(cap_height[crown],[0.,.5,1.])).round(2).tolist()
                   if crown.any() else None)
    outline = {}
    for angle in ("045","090","270"):
        if angle not in labels or not crown.any():
            continue
        view = camera["views"][angle]
        distance_px = ndimage.distance_transform_edt(~labels[angle])
        values = {}
        for name,points in (("cap",exterior),("scalp",anchors)):
            uv,depth = project(points[crown],camera,view)
            pixels = ndimage.map_coordinates(distance_px,(uv[:,1]-.5,uv[:,0]-.5),order=1,mode="nearest")
            values[name] = round(float(np.max(1000*pixels/(view["focal_pixels"]*depth))),2)
        outline[angle] = values
    outer = trimesh.Trimesh(exterior,faces,process=False)
    contour_normals = outer.vertex_normals.copy()
    for _ in range(9):
        contour_normals = unit(.62*contour_normals+.38*(adjacency@contour_normals))
    shaped = unit(.40*dome_normals+.60*contour_normals)
    outer_normals = unit(shaped*fade[:,None]+normal*(1.-fade[:,None]))
    # Subdivide the final plane facets without moving the silhouette. The
    # narrower tonal intervals need samples between the fitting vertices.
    exterior,faces,detail = trimesh.remesh.subdivide(
        exterior,faces,vertex_attributes={"rest":anchors,"normal":normal,"outer":outer_normals,
                                         "fade":fade,"distance":np.minimum(distance,.030)})
    anchors,normal,outer_normals = detail["rest"],unit(detail["normal"]),unit(detail["outer"])
    fade,distance = detail["fade"],detail["distance"]
    edges = np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    _,ids,count = np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    rim = edges[count[ids]==1]
    directional_normals = trimesh.Trimesh(exterior,faces,process=False).vertex_normals
    dark,light,_ = hair_palette(swatch)
    low,mid,high = labelled_palette(sheets,labels,(dark,light))
    if tie is None:
        longitude,latitude,flow = comb_field(exterior,outer_normals)
        strand,relief = strand_field(longitude,latitude)
    else:
        strand,relief,flow = comb_strands(exterior,faces,outer_normals,rim,tie)
        detail_graph = graph(faces,len(exterior))
        strand = .63*strand+.37*(detail_graph@strand)
        relief = .51*relief+.49*(detail_graph@relief)
    span = max(5.,float(np.max(high-low)))
    strength = np.clip(grain_strength,.12,1.)
    tones = np.clip(.56+(strand-.56)*strength,0.,1.)
    rgb = np.column_stack([np.interp(tones,[0.,.54,1.],[low[i],mid[i],high[i]]) for i in range(3)])
    lift_mm = min(.072,.025+span*.0018)*strength
    exterior += outer_normals*(relief*fade*lift_mm*.001)[:,None]
    ridge_normals = trimesh.Trimesh(exterior,faces,process=False).vertex_normals-directional_normals
    cross_slope = ridge_normals-flow*np.sum(ridge_normals*flow,axis=1)[:,None]
    outer_normals = unit(outer_normals+.46*cross_slope*fade[:,None])
    rgba = np.c_[rgb,np.full(len(rgb),255)].round().clip(0,255).astype(np.uint8)
    offset = exterior-anchors
    skin_direction = unit(offset)
    mesh,_ = close_rim(anchors,skin_direction,faces,rim,np.linalg.norm(offset,axis=1)-.00018,
                       rgba,gap=.00018)
    inside = np.where((distance<.003)[:,None],outer_normals,-normal)
    mesh.vertex_normals = np.vstack((outer_normals,inside))
    mesh.metadata["texture_flow"] = np.vstack((flow,flow))
    mesh.metadata["texture_edge"] = np.tile(distance,2)
    verify_shell(mesh)
    mesh.metadata["procedural_comb"] = True
    report.update({"guide_source":"visible scalp label votes","cap_thickness_mm":round(float(np.median(cap_height))*1000,2),
                   "crown_offset_mm":crown_range,"crown_outline_excess_mm":outline,"rim_outer_offset_max_mm":1.,
                   "strand_relief_mm":round(lift_mm,3),"paint":"procedural geodesic comb" if tie is not None else "procedural comb field",
                   "posterior_profile":profile,
                   "drawing_palette_rgb":[v.round(1).tolist() for v in (low,mid,high)]})
    return mesh,anchors,rim,report


def scalp(body, camera, masks, swatch, direction, roots, tie, head_skin=None, pivot=None, pictures=None,
          paint_field=None, line_strength=1., oblique=None, flat=False, compact_outline=False, ears=None,
          label_skin=None):
    marks = hairline_marks(camera,masks) if label_skin is None else masks
    head,signed,_,_,views = marked_skin(body,camera,marks,levels=2)
    if not np.any(signed>0.):
        raise ValueError("The calibrated cap outline does not reach the skull")
    points = head.vertices
    support = points[signed>0.]
    center=np.quantile(support,[.03,.97],axis=0).mean(0)
    # Preserve a bounded scalp patch. Very narrow gaps between cardinal marks can be weakly observed.
    observed = sum((weight>.001).astype(int) for _,weight,_ in views.values())
    favorable = np.max([s for s,_,_ in views.values()],axis=0) > .001
    signed[(observed==0)&favorable&(points[:,1]>np.quantile(support[:,1],.85))] = .008
    adjacency = graph(head.faces,len(points))
    for _ in range(10):
        signed = .67*signed+.33*(adjacency@signed)
    if compact_outline:
        values = np.stack([entry[0] for entry in views.values()])
        weights = np.stack([entry[1] for entry in views.values()])
        winning = np.argmax(weights,axis=0)
        direct = np.take_along_axis(values,winning[None,:],axis=0)[0]
        trust = .72*np.clip(weights.max(axis=0)/.22,0.,1.)
        signed += trust*(np.clip(direct,-.014,.014)-signed)
    front, front_weight, _ = views["000"]
    visible_front = np.clip(front_weight/.18,0.,1.)
    # Preserve exposed forehead from the front drawing while keeping the side
    # coverage around the ears where the front view has little authority.
    signed = signed*(1.-.83*visible_front)+.83*visible_front*np.clip(front,-.012,.009)
    oblique_pixels = 0
    if label_skin is None:
        for angle,drawing in (oblique or {}).items():
            outline = oblique_hairline(head,signed,camera,drawing,angle)
            if outline is None:
                continue
            rounded = hairline_marks(camera,{angle:outline})[angle]
            shift,weight,_,_ = observation(points,head.faces,head.vertex_normals,camera,camera["views"][angle],rounded)
            blend = .36 if compact_outline else .60
            use = blend*np.clip(weight/.26,0.,1.)*np.clip((.024-np.abs(signed))/.016,0.,1.)*(1.-.65*visible_front)
            signed = signed*(1.-use)+np.clip(shift,-.015,.015)*use
            oblique_pixels += int(rounded.sum())
            masks[angle] = rounded
            masks["045"] = rounded
    for _ in range(9 if compact_outline else 4):
        signed = .70*signed+.30*(adjacency@signed)
    head_share = np.ones(len(points))
    if head_skin is not None:
        xyz, weight = head_skin
        d, ids = cKDTree(xyz).query(points,k=5)
        influence = 1/np.maximum(d,1e-5)**2
        head_share = (influence*weight[ids]).sum(1)/influence.sum(1)
    else:
        # A drape visible behind the head can appear in the cap drawing of an
        # unrigged study. Keep the cap on the head, above the nape.
        if label_skin is None:
            height = float(np.ptp(support[:,1]))
            nape = (.60 if compact_outline else .28)*height
            signed = np.minimum(signed,.67*(points[:,1]-pivot[1]+nape))
    scalp_guard = np.maximum(0., .91-head_share)
    clipped = int(((signed > 0.) & (scalp_guard > .10)).sum())
    signed = np.minimum(signed, .015-.075*scalp_guard)
    if label_skin is not None:
        signed = label_hairline(head,camera,views,label_skin,signed,adjacency)
    for angle,ear in (ears or {}).items() if label_skin is None else ():
        # Keep a small clearance outside the drawn ear. Limit the cut to
        # visible, facing skin so a profile cannot cut the opposite temple.
        clearance = ndimage.binary_dilation(ear,iterations=3)
        over,confidence,_,_ = observation(points,head.faces,head.vertex_normals,camera,
                                          camera["views"][angle],clearance)
        trust = np.clip(confidence/.10,0.,1.)*np.clip((over+.007)/.005,0.,1.)
        signed -= trust*np.maximum(0.,signed+np.clip(over,-.009,.013)+.002)
        if angle in {"000","180"}:
            view = camera["views"][angle]
            # The outside of the cap can overhang the side of the skull.
            # Check its projected allowance too when an end view shows ears.
            uv,depth = project(points+.010*head.vertex_normals,camera,view)
            pixels = ndimage.distance_transform_edt(clearance)-ndimage.distance_transform_edt(~clearance)
            margin = ndimage.map_coordinates(pixels,(uv[:,1]-.5,uv[:,0]-.5),order=1,mode="constant",cval=-16.)
            projected = margin/(view["focal_pixels"]*depth)
            facing_sign = 1. if angle=="000" else -1.
            strength = np.clip((head.vertex_normals[:,2]*facing_sign+.13)/.20,0.,1.)
            signed -= strength*np.clip((projected+.004)/.007,0.,1.)*np.maximum(0.,signed+.004)
    if paint_field is not None:
        paint_field.update(pigment_field(points,signed))
    inset = (.0015 if label_skin is not None else .005) if paint_field is not None else -.00105
    signed = signed-inset
    values,faces,rim = marked_patch(np.c_[points,head.vertex_normals,signed,head_share],head.faces,
                                     signed,largest=True)
    # marked_patch keeps all extra vertex columns together with the selected component.
    anchors = values[:,:3]
    normal = unit(.73*unit(values[:,3:6])+.27*unit(anchors-center))
    gap = np.full(len(anchors),.00145)
    if head_skin is not None:
        gap += np.minimum(.011,.73*np.linalg.norm(anchors-pivot,axis=1)*(1.-values[:,7]))
    for _ in range(3):
        test = anchors+normal*gap[:,None]
        depth,gradient = signed_surface(body,test,candidates=32)
        bad = (depth < .0008) & ((normal*gradient).sum(1)>.32)
        if not bad.any():
            break
        gap[bad] += np.minimum(.004,.0009-depth[bad])
    peak,measure = cap_thickness(body,camera,masks,anchors,normal,registered=label_skin is not None)
    patch_graph = graph(faces,len(anchors))
    for _ in range(16):
        peak = .62*peak + .38*(patch_graph@peak)
        normal = unit(.82*normal+.18*(patch_graph@normal))
    u,v = comb_coordinates(anchors,center,direction,roots,tie)
    dark,light,grain = hair_palette(swatch)
    groove = .5+(comb_colour(u,v,grain)-.5)*line_strength
    edge_vertices = np.zeros(len(anchors),bool)
    edge_vertices[rim.ravel()] = True
    geodesic,_ = skin_neighbours(trimesh.Trimesh(anchors,faces,process=False),edge_vertices,.024)
    smoothed_distance = np.minimum(geodesic,.024)
    for _ in range(5):
        smoothed_distance = .65*smoothed_distance+.35*(patch_graph@smoothed_distance)
        smoothed_distance[edge_vertices] = 0.
    # On a flat drawing, extend the turn-under so that it reads as part of
    # the cap's silhouette, without a narrow raised band around the head.
    taper = .020 if flat else .012
    edge_in = np.clip(smoothed_distance/taper,0.,1.)
    edge_in = edge_in*edge_in*(3.-2.*edge_in)
    original = anchors+np.maximum(peak,gap+.0002)[:,None]*normal
    cameras = {a:camera_planes(camera,camera["views"][a]) for a in masks}
    tangent_in = np.clip((smoothed_distance-.005)/(taper+.001),0.,1.)
    tangent_in = tangent_in*tangent_in*(3.-2.*tangent_in)
    exterior, crown_faces, crown_proof = crown_surface(
        anchors,original,faces,values[:,6],camera,cameras,masks,tangent_in>=1.,registered=label_skin is not None)
    displacement = exterior-anchors
    normal_height = np.maximum(.00064,(displacement*normal).sum(1))
    normal_shift = normal*((displacement*normal).sum(1))[:,None]
    thickness = .00064+(normal_height-.00064)*edge_in
    exterior = anchors+normal*thickness[:,None]+(displacement-normal_shift)*tangent_in[:,None]
    if label_skin is not None:
        exterior, top_error = register_crown_top(exterior,tangent_in>=1.,camera,masks)
        crown_proof["registered_top_error_px"] = top_error
        exterior,limited = limit_shell_at_skin(anchors,exterior,crown_faces,normal,camera,masks,label_skin)
        crown_proof["vertices_limited_by_skin_labels"] = limited
        crown_proof["crown_complete_sections"] = section_count(
            exterior,crown_faces,crown_proof["crown_complete_sections_from_m"])
    tapered_triangles = crown_faces[(tangent_in[crown_faces]<1.).any(axis=1)]
    audit_start = max(crown_proof["crown_complete_sections_from_m"],
                      float(exterior[tapered_triangles,1].max(initial=-np.inf)))
    crown_proof["tapered_crown_sections"] = section_count(exterior,crown_faces,audit_start)
    crown_proof["tapered_crown_sections_from_m"] = round(float(audit_start),4)
    offset = exterior-anchors
    gap = np.minimum(.00022+(gap-.00022)*edge_in,.62*np.linalg.norm(offset,axis=1))
    outer_normal = unit(offset)
    # The lining follows the skull's topology. Retriangulate only the crown's
    # outer wall, retaining identical boundary vertices and oriented rim faces.
    height = np.maximum(.000075,np.linalg.norm(offset,axis=1)-gap)
    painted_normals = trimesh.Trimesh(exterior,crown_faces,process=False).vertex_normals
    rim_shading = .96*np.clip(1.-geodesic/.018,0.,1.)**.38
    shading_normals = unit(painted_normals*(1.-rim_shading[:,None])+normal*rim_shading[:,None])

    # A strand fringe extends slightly over the smooth marked curve without a hard wall.
    fringe = .0012+.00075*(groove-.5)
    alpha = (np.clip((geodesic-.00018)/.0012,0.,1.) if label_skin is not None else
             np.clip((geodesic+fringe-.00145)/.0029,0.,1.))
    rim_grain = .45+.55*np.clip(geodesic/.011,0.,1.)
    fibre = .5+(groove-.5)*rim_grain
    from_strands = (dark + (light-dark)*fibre[:,None])*(.85+.29*fibre[:,None])
    if pictures and label_skin is None:
        painted,confidence = scalp_paint(exterior,crown_faces,painted_normals,camera,pictures)
        substantial = confidence>.45
        if substantial.any():
            intensity = np.median(painted[substantial] @ [.2126,.7152,.0722])
            fallback = np.median(from_strands[substantial] @ [.2126,.7152,.0722])
            from_strands *= intensity/max(fallback,1.)
        # Registered colour sets the broad values. The fine values in the
        # strand field stay directional even when profile drawings differ.
        ink = painted*confidence[:,None]
        mixing = confidence.copy()
        for _ in range(7):
            ink = .52*ink+.48*(patch_graph@ink)
            mixing = .52*mixing+.48*(patch_graph@mixing)
        wash = np.divide(ink,mixing[:,None],out=from_strands.copy(),where=mixing[:,None]>.02)
        from_strands += (wash-from_strands)*(.38*mixing[:,None])
    else:
        confidence = np.zeros(len(anchors))
    # Continue the cap's base hue to the thin edge. Projection and swatch
    # samples are less reliable here and can make the edge look braided.
    edge_tone = np.clip(geodesic/.019,0.,1.)
    edge_tone = edge_tone*edge_tone*(3.-2.*edge_tone)
    root_tone = np.median(from_strands[geodesic>.019],axis=0) if (geodesic>.019).any() else (dark+light)*.5
    roots_rgb = root_tone*(.975+.033*groove[:,None])
    from_strands = roots_rgb+(from_strands-roots_rgb)*edge_tone[:,None]
    rgb = np.c_[from_strands,255*alpha].round().clip(0,255).astype(np.uint8)
    mesh,_ = close_rim(anchors,outer_normal,faces,rim,height,rgb,gap=gap)
    mesh.vertices[:len(anchors)] = exterior
    mesh.faces[:len(faces)] = crown_faces
    inside_normal = np.where((geodesic<.005)[:,None],shading_normals,-normal)
    mesh.vertex_normals = np.vstack((shading_normals,inside_normal))
    wisps = None if label_skin is not None else hairline_wisps(exterior,shading_normals,rim,np.zeros(len(anchors)),rgb)
    if wisps is not None:
        mesh = trimesh.util.concatenate((mesh,wisps))
    verify_shell(mesh)
    return mesh, anchors, rim, {"outline_depth_mm":measure,"cap_thickness_mm":round(float(np.median(peak))*1000,2),
                         "combing":direction,"vertices":len(mesh.vertices),"neck_transition_trim_vertices":clipped,
                         "max_under_cap_gap_mm":round(float(gap.max())*1000,2),
                         "projected_cap_colour_share":round(float(np.mean(confidence>0.3)),3),
                         **crown_proof,"rim_taper_mm":round(taper*1000.),
                         "rim_outer_offset_max_mm":round(float(np.linalg.norm(offset[edge_vertices],axis=1).max()*1000),3),
                         "cap_setback_mm":round(inset*1000.,2),"temple_rounding_radius_mm":15.,
                         "oblique_traced_pixels":oblique_pixels,
                         "hairline_wisps":0 if wisps is None else len(wisps.faces)//4}


def hair_palette(swatch):
    dark,light,grain = palette(swatch)
    # Reserve headroom for a highlight in bright hair, while retaining the sample hue.
    peak = float(light.max())
    scale = min(1.,211./max(1.,peak))
    white = np.clip((peak-146.)/90.,0.,1.)
    return dark*scale*(1.-.115*white),light*scale,grain


def page_hair_colour(pieces):
    """Retain strand contrast and leave headroom under the figure-page light."""
    peaks = np.concatenate([np.asarray(mesh.visual.vertex_colors)[:,:3].max(axis=1)
                            for mesh in pieces.values()])
    light_gain = sum(FIGURE_PAGE_LIGHT)
    limit = float(np.floor(244./light_gain))
    knee = limit-9.
    gain = min(1.,knee/max(1.,np.quantile(peaks,.98)))
    maximum = 0
    for mesh in pieces.values():
        colors = np.asarray(mesh.visual.vertex_colors).copy()
        rgb = colors[:,:3]*gain
        peak = rgb.max(axis=1)
        excess = np.maximum(0.,peak-knee)
        shoulder = knee+(limit-knee)*(-np.expm1(-excess/(limit-knee)))
        rgb *= (np.minimum(peak,shoulder)/np.maximum(peak,1.))[:,None]
        colors[:,:3] = rgb.round().astype(np.uint8)
        mesh.visual.vertex_colors = colors
        maximum = max(maximum,int(colors[:,:3].max()))
    return {"base_max_channel":maximum,"exposure_gain":round(float(gain),4),
            "figure_page_max_bound":round(maximum*light_gain,2)}


def twisted_axes(points, progress, twist):
    tangent,x,y = frames(points)
    angle = twist*progress + .14*np.sin(np.pi*progress)
    u = x*np.cos(angle)[:,None]+y*np.sin(angle)[:,None]
    return u,unit(np.cross(tangent,u))


def tube(points, r, progress, lane, count, dark, light, grain, twist, layout=None, smooth=False):
    u,v = twisted_axes(points,progress,twist)
    lateral, share = ((lane+.5)/count*2.-1.,1./count) if layout is None else layout
    center = points+u*(r[:,0]*lateral)[:,None]
    p = np.linspace(0.,2*np.pi,26 if smooth else 14,endpoint=False)
    brush = p[None,:]/(2*np.pi) + lane/count
    shade = fibre_swatch(brush,progress[:,None],grain)
    spring = 1. if smooth else 1.+.11*(shade-.5)
    local_radius = np.maximum(.00013,r[:,0]*1.15*share)
    depth = r[:,1]*np.sqrt(1.-lateral*lateral)
    xyz = center[:,None,:] + u[:,None,:]*(local_radius[:,None]*np.cos(p)*spring)[:,:,None]
    xyz += v[:,None,:]*(depth[:,None]*np.sin(p)*spring)[:,:,None]
    groove = np.clip(shade*.74 + (.5+.5*np.cos(2*np.pi*(13*brush+progress[:,None]*.12)))*.21,0.,1.)
    rgb = np.clip((dark*.90+(light-dark*.90)*groove[:,:,None])*
                  (.97+.06*progress[:,None,None]),0.,255.)
    opacity = np.clip(1.2-(progress[:,None]-.9).clip(0)*5+(shade-.4)*.4,0.,1.)
    cols = p.size
    rings = np.arange(xyz.shape[0]*cols).reshape(-1,cols)
    a,b = rings[:-1],rings[1:]
    an,bn = np.roll(a,-1,axis=1),np.roll(b,-1,axis=1)
    faces = np.vstack((np.stack((a, an, bn),axis=-1).reshape(-1,3),np.stack((a,bn,b),axis=-1).reshape(-1,3)))
    pos = xyz.reshape(-1,3)
    pin = np.arange(len(pos),len(pos)+2)
    faces = np.vstack((faces,np.c_[np.full(cols,pin[0]),np.roll(rings[0],-1),rings[0]],
                       np.c_[np.full(cols,pin[1]),rings[-1],np.roll(rings[-1],-1)]))
    colors = np.concatenate((rgb, 255*opacity[:,:,None]),axis=-1).reshape(-1,4)
    colors = np.vstack((colors, colors[:cols].mean(0), colors[-cols:].mean(0))).round().astype(np.uint8)
    mesh = trimesh.Trimesh(np.vstack((pos,center[0],center[-1])),faces,vertex_colors=colors,process=False)
    mesh.fix_normals()
    return mesh,np.r_[np.repeat(progress,cols),progress[0],progress[-1]]


def attach_rail(rail, scalp_outer, crown):
    distance,index = cKDTree(scalp_outer).query(rail[0])
    if distance > .07:
        raise ValueError(f"The traced lock root is {distance*1000:.0f} mm from the measured cap")
    root = scalp_outer[index]
    normal = unit(root-crown)
    # Start inside the hair surface and keep the contact in the head's frame.
    shift = root - normal*.0014 - rail[0]
    weights = (1-np.linspace(0.,1.,len(rail)))**4
    return rail+shift*weights[:,None], float(distance)


def compact_ball(rail, width, dark, light, grain, strength, wound=False):
    """Fit a single smooth knot envelope; strand detail remains in its colour."""
    axis = unit(rail[-1]-rail[0])
    along = (rail-rail[0])@axis
    seed = np.eye(3)[np.argmin(np.abs(axis))]
    cross = unit(seed-(seed@axis)*axis)
    depth = np.cross(axis,cross)
    bounds = np.maximum(.006,np.quantile(width,.87,axis=0))
    half = max(.009,.51*np.ptp(along))
    mesh = trimesh.creation.icosphere(subdivisions=4)
    local = np.asarray(mesh.vertices).copy()
    center = .5*(rail[0]+rail[-1])
    if wound:
        # A coiled rail can return to its root. Its envelope is set by the
        # widths of the wound hair, rather than by that short end-to-end chord.
        center = np.average(rail,axis=0,weights=np.square(width.max(axis=1)))
        axis = unit(center-rail[0])
        if np.linalg.norm(axis)<.5:
            axis = np.array([0.,1.,0.])
        seed = np.eye(3)[np.argmin(np.abs(axis))]
        cross = unit(seed-(seed@axis)*axis)
        depth = np.cross(axis,cross)
        half = .93*bounds.max()
    u = np.arctan2(local[:,1],local[:,0])/(2*np.pi)+.5
    v = (local[:,2]+1.)*.5
    if wound:
        ridge = .5+.5*np.cos(2*np.pi*(3.3*v-u+.14*np.sin(2*np.pi*u)))
        fullness = 1.+.17*(ridge-.42)*(1.-local[:,2]**2)
        fibre = comb_colour(u+2.8*v,v,grain)
        colour = .16+.44*ridge**2+.34*fibre
        rgb = np.clip(dark+(light-dark)*colour[:,None]+19.*ridge[:,None]**5,0.,255.)
    else:
        fullness = np.ones(len(local))
        colour = .5+(comb_colour(u,v,grain)-.5)*min(.45,strength)
        rgb = dark+(light-dark)*colour[:,None]
    mesh.vertices = center+(local[:,0]*bounds[0]*fullness)[:,None]*cross
    mesh.vertices += (local[:,1]*bounds[1]*fullness)[:,None]*depth+local[:,2,None]*half*axis
    mesh.visual.vertex_colors = np.c_[rgb,np.full(len(rgb),255)].round().astype(np.uint8)
    return mesh,v


def knot_parts(rail, radius, crown, dark, light, grain, compact):
    """A short converging wrap under a closed band. The first lock ring is buried in it."""
    root = rail[0]
    direction = unit(rail[min(4,len(rail)-1)]-root)
    radial = unit(root-crown)
    axis = unit(.82*direction+.18*radial)
    end = root+axis*.0033
    start = root + radial*(.0011 if compact else -.0007) - axis*.002
    knots = np.linspace(start,end,9)
    f = np.linspace(0.,1.,len(knots))
    neck = np.maximum(radius[0],.0035)
    size = neck[None,:]*(.87+.045*f[:,None])
    wrap,_ = tube(knots,size,f,0,1,dark,light,grain,.15)
    u,v = twisted_axes(rail,np.linspace(0.,1.,len(rail)),0.)
    across = unit(u[0]-axis*(u[0]@axis))
    up = unit(np.cross(axis,across))
    if np.linalg.norm(across)<.5:
        across = unit(np.cross(axis,v[0])); up = unit(np.cross(axis,across))
    band_center = root + axis*.0031
    sections = 40
    angle = np.arange(sections)*2*np.pi/sections
    round_pair = np.maximum(.0027,neck*.98)
    half = float(np.clip(neck.mean()*.34,.0022,.0045))
    coordinates = []
    for elevation,wall in ((-half,.0003),(-half,.00125),(half,.00125),(half,.0003)):
        coordinates.append(band_center + axis*elevation + across*(np.cos(angle)*(round_pair[0]+wall))[:,None]
                           + up*(np.sin(angle)*(round_pair[1]+wall))[:,None])
    grid = np.arange(4*sections).reshape(4,sections)
    parts=[]
    for ring,follow in zip(grid,np.roll(grid,-1,axis=0)):
        r=np.roll(ring,-1); fnext=np.roll(follow,-1)
        parts.extend((np.c_[ring,r,follow],np.c_[r,fnext,follow]))
    tone = np.clip(dark*.51,16.,108.)
    color = np.c_[tone*(.90+.18*np.cos(angle)[:,None]),np.full(sections,255)].round().astype(np.uint8)
    band = trimesh.Trimesh(np.vstack(coordinates),np.vstack(parts),vertex_colors=np.tile(color,(4,1)),process=False)
    band.fix_normals()
    verify_shell(wrap); verify_shell(band)
    return wrap,band


def strand_profile(count, strand, phase):
    widths = np.array([.08,.15,.22,.26,.18,.07,.04]) if count==7 else np.array([.22,.56,.22])
    share = widths[strand]
    center = (2*widths[:strand].sum()+share)-1.
    finish = np.array([.77,.96,.84,1.,.92,.79,.68]) if count==7 else np.array([.82,1.,.71])
    end = float(finish[strand])
    end_fade = .16+.84*np.clip((end-phase)/.19,0.,1.)
    return center,share,end,end_fade


def flat_strands(rail, radius, progress, dark, light, grain, lanes=21, *, hanging=False):
    """Build three interleaved layers of fine, closed, flattened strands."""
    across, deep = twisted_axes(rail,progress,0.)
    strands = []
    ring = np.array([[0.,1.],[-1.,0.],[0.,-1.],[1.,0.]])
    swatch_levels = np.quantile(grain,[.14,.5,.86])
    for layer in range(3):
        for lane in range(lanes):
            seed = lane+lanes*layer
            separation = ((lane+.5+.19*(layer-1))/lanes)*2.-1.
            stagger = .5+.5*np.sin(17.17*seed+1.8)
            if hanging:
                finish = 1. if seed==lanes+lanes//2 else .90+.10*stagger
            else:
                finish = 1. if seed==lanes+lanes//2 else 1.-.19*stagger-.085*abs(separation)
            end = np.searchsorted(progress,finish,side="right")
            s = progress[:end]
            root = np.clip(s/.14,0.,1.)
            sweep = ((.046*(stagger-.5)*s if hanging else
                      .052*np.sin(s*8.+seed*3.82)+.033*np.sin(s*3.+seed))*root)
            side = np.clip(separation*.96+sweep,-1.04,1.04)
            lift = .03*root*(stagger-.5) if hanging else .14*root*np.sin(12.*s+seed*2.17)
            depth = (.63*(layer-1)+.36*np.sin(2.35*separation+layer*.65)+lift)*np.sqrt(np.maximum(0.,1.-side*side))
            centers = rail[:end]+across[:end]*(radius[:end,0]*side)[:,None]
            centers += deep[:end]*(radius[:end,1]*depth)[:,None]
            taper = np.clip((finish-s)/(.19 if hanging else .10),.025,1.)**.7
            if hanging:
                taper[-1] *= .26
            width = np.maximum(.000024, radius[:end,0]*(.062+.079*stagger)*taper*21./lanes)
            thickness = width*(.17+.08*stagger)
            angle = 1.12*np.sin(1.44*separation+.35*(layer-1))
            angle += np.full_like(s,.07*(stagger-.5)) if hanging else .21*np.sin(seed*4.9+s*4.)
            wide = across[:end]*np.cos(angle)[:,None]+deep[:end]*np.sin(angle)[:,None]
            thin = deep[:end]*np.cos(angle)[:,None]-across[:end]*np.sin(angle)[:,None]
            xyz = centers[:,None,:]+wide[:,None,:]*(width[:,None]*ring[:,0])[...,None]
            xyz += thin[:,None,:]*(thickness[:,None]*ring[:,1])[...,None]
            brush = (seed*.61803398875) % 1.
            sample = fibre_swatch(brush,s,grain)
            broad = np.interp(stagger,[0.,.5,1.],swatch_levels)
            shade = (.48*sample+.52*broad)[:,None] + [.10,-.06,.025,-.045]
            rgb = dark + np.clip(shade,0.,1.)[...,None]*(light-dark)
            opacity = np.broadcast_to((232+23*np.clip((finish-s)/.04,0.,1.))[:,None],shade.shape)
            colors = np.dstack((rgb,opacity)).round().clip(0,255).astype(np.uint8)
            row = np.arange(end*4).reshape(end,4)
            a,b = row[:-1], row[1:]
            an,bn = np.roll(a,-1,axis=1), np.roll(b,-1,axis=1)
            tube_faces = np.vstack((np.stack((a,an,bn),axis=-1).reshape(-1,3),
                                    np.stack((a,bn,b),axis=-1).reshape(-1,3),
                                    [[0,2,1],[0,3,2]]))
            vertices = xyz.reshape(-1,3)
            paint = colors.reshape(-1,4)
            parameters = np.repeat(s,4)
            if hanging:
                advance = max(.00045,(finish-s[-1])*np.linalg.norm(centers[-1]-centers[-2])/(s[-1]-s[-2]))
                tip = centers[-1]+advance*unit(centers[-1]-centers[-2])
                cap_faces = np.c_[row[-1],np.roll(row[-1],-1),np.full(4,len(vertices))]
                vertices = np.vstack((vertices,tip))
                paint = np.vstack((paint,colors[-1].mean(0).round().astype(np.uint8)))
                parameters = np.r_[parameters,finish]
            else:
                cap_faces = row[-1][[[0,1,2],[0,2,3]]]
            mesh = trimesh.Trimesh(vertices,np.vstack((tube_faces,cap_faces)),vertex_colors=paint,process=False)
            mesh.fix_normals()
            strands.append((mesh,parameters))
    return strands


def liner_stations(rail, stations):
    """Only the last two centimetres may separate into free tips."""
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(rail,axis=0),axis=1))]
    end = arc[-1]-min(.020,.2*arc[-1])
    finish = np.interp(end,arc,stations)
    middle = np.r_[stations[stations<finish-1e-6],finish]
    distance = end-np.interp(middle,stations,arc)
    fade = np.clip(distance/min(.032,.15*arc[-1]),.08,1.)**.56
    return middle,fade


def tail_tip_width(bundle, strands, floor=.003):
    """Keep the last third of each strand rasterizable after silhouette fitting."""
    start = 0
    vertices = bundle.vertices.copy()
    spans = []
    for strand,phase in strands:
        stop = start+len(strand.vertices)
        rings = vertices[start:stop].reshape(-1,4,3)
        section = rings[phase[::4]>=2./3]
        if len(section):
            left,right = section[:,1,0].copy(),section[:,3,0].copy()
            width = abs(right-left)
            wider = .5*np.maximum(0.,floor-width)*np.where(right>=left,1.,-1.)
            section[:,1,0] -= wider
            section[:,3,0] += wider
            rings[phase[::4]>=2./3] = section
            spans.extend(np.maximum(width,floor))
        start = stop
    bundle.vertices = vertices
    return round(1000*float(min(spans)),2) if spans else None


def local_contact(surface, samples, clearance):
    """Distant open patches do not define an inside for the lock."""
    low,high = surface.bounds
    near = ((samples>=low-clearance)&(samples<=high+clearance)).all(axis=1)
    distances = np.full(len(samples),np.inf)
    normals = np.zeros_like(samples)
    if near.any():
        distances[near],normals[near] = signed_surface(surface,samples[near],candidates=24)
    return distances,normals


def clear_rail(surfaces, rail, radius, phase, compact):
    original = rail.copy()
    fixed = phase < .035
    collar_clearance = .007 if compact else .0022
    angles = np.linspace(0.,2*np.pi,12,endpoint=False)
    for _ in range(8):
        rotated = [twisted_axes(rail,phase,twist) for twist in ((-1.15,1.15) if compact else (-.23,.23))]
        sections = [rail[:,None,:]+x[:,None,:]*(radius[:,0,None]*np.cos(angles))[:,:,None]*1.05
                    + y[:,None,:]*(radius[:,1,None]*np.sin(angles))[:,:,None]*1.05 for x,y in rotated]
        checks = np.concatenate([rail[:,None,:],*sections],axis=1)
        count = checks.shape[1]
        push = np.zeros_like(rail)
        for surface in surfaces:
            distances,normals = local_contact(surface,checks.reshape(-1,3),collar_clearance)
            distances=distances.reshape(-1,count); normals=normals.reshape(-1,count,3)
            nearest=distances.argmin(1)
            row=np.arange(len(rail))
            force=np.clip(collar_clearance-distances[row,nearest],0.,.010)
            push += normals[row,nearest]*force[:,None]
        if not (np.linalg.norm(push[~fixed],axis=1)>.0001).any():
            break
        push=ndimage.gaussian_filter1d(push,1.1,axis=0,mode="nearest")
        push[fixed] = 0.
        change = rail+push-original
        change /= np.maximum(1.,np.linalg.norm(change,axis=1,keepdims=True)/.047)
        rail = original+change
    return rail,float(np.linalg.norm(rail-original,axis=1).max())


def bone_weights(points, t, bones, compact, follows_back=False):
    weights = np.zeros((len(points),3))
    if compact:
        weights[:,0]=1.
        return weights
    head,neck,chest = np.asarray(bones)
    descent = np.clip((head[1]-points[:,1])/max(.06,head[1]-chest[1]),0,1.3)
    step = np.clip((t-.12)/.56,0.,1.)
    step = step*step*(3.-2.*step)
    neck_mix = np.clip(descent*1.7+.20,0.,1.)*step
    below = np.clip((neck[1]-points[:,1])/max(.07,neck[1]-chest[1]),0.,1.)
    chest_mix=below*below*(3.-2.*below)*neck_mix
    if follows_back:
        transition = np.clip((t-.12)/.44,0.,1.)
        anchored = transition*transition*(3.-2.*transition)
        weights[:,0] = (1.-anchored)*(1.-neck_mix)
        weights[:,1] = (1.-anchored)*(neck_mix-chest_mix)
        weights[:,2] = chest_mix+(1.-chest_mix)*anchored
        return weights
    weights[:,0]=1.-neck_mix
    weights[:,1]=neck_mix-chest_mix
    weights[:,2]=chest_mix
    return weights


def back_gap(rail, radius, progress, surfaces):
    cross, deep = twisted_axes(rail,progress,0.)
    reach = np.hypot(cross[:,2]*radius[:,0],deep[:,2]*radius[:,1])
    return ray_back(rail,surfaces)-reach-rail[:,2]


def fitted_back(rail, radius, progress, surfaces):
    """Seat the underside of the bundle on its support where the trace reaches it."""
    proximity = back_gap(rail,radius,progress,surfaces)-.0018
    # Keep the drawn free tips, pulling in only sections already near the back.
    limit = .013+.011*np.sin(np.pi*progress)**1.6
    move = np.where(np.isfinite(proximity), np.minimum(proximity,limit), 0.)
    move *= np.clip((progress-.07)/.18,0.,1.)
    move = ndimage.gaussian_filter1d(move,2.9,mode="nearest")
    # Smoothing across a shoulder can overshoot its outline. Ease away from
    # that highest point before the strand bundle is lofted.
    overshoot = np.where(np.isfinite(proximity),np.maximum(move-proximity,0.),0.)
    overshoot *= np.clip((progress-.06)/.13,0.,1.)
    move -= ndimage.gaussian_filter1d(ndimage.maximum_filter1d(overshoot,5),2.8)
    fitted = rail.copy()
    fitted[:,2] += move
    return fitted


def drape_clearance(surfaces, rail, radius, phase, direction):
    """Give hanging hair one coherent escape direction at the contact surface."""
    direction = unit(direction)
    angles = np.linspace(0.,2*np.pi,16,endpoint=False)
    start = rail.copy()
    taper = np.clip(phase/.14,0.,1.)
    for _ in range(5):
        x,y = twisted_axes(rail,phase,0.)
        ring = rail[:,None,:]+x[:,None,:]*(radius[:,0,None]*np.cos(angles))[:,:,None]
        ring += y[:,None,:]*(radius[:,1,None]*np.sin(angles))[:,:,None]
        pressure = np.zeros(len(rail))
        for surface in surfaces:
            distance, _ = local_contact(surface,ring.reshape(-1,3),.0015)
            pressure = np.maximum(pressure,.0015-distance.reshape(len(rail),-1).min(axis=1))
        if pressure.max()<.00025:
            break
        pressure = ndimage.gaussian_filter1d(np.clip(pressure,0.,.008),2.2)*taper
        delta = np.clip((rail-start)@direction+pressure,0.,.026)
        rail = start+delta[:,None]*direction
    return rail,float(np.linalg.norm(rail-start,axis=1).max())


def trace_error(uv, marks):
    starts, runs = uv[:-1], np.diff(uv,axis=0)
    delta = marks[:,None,:]-starts[None,:,:]
    fraction = np.clip((delta*runs).sum(axis=2)/np.maximum(1.e-9,(runs*runs).sum(axis=1)),0.,1.)
    nearest = np.linalg.norm(delta-fraction[:,:,None]*runs,axis=2).min(axis=1)
    return round(float(np.median(nearest)),2)


def loose_bundle(guide, phase, thickness, dark, light, grain, *, hanging=False):
    normal = guide["normal"]
    width = guide["width"]
    depth = np.minimum(thickness,.49*width)
    if hanging:
        depth = np.minimum(.0055,.43*width)
    radius = np.column_stack((width,depth))
    outward = 0. if hanging else .88
    center = guide["rail"]+normal*(outward*depth)[:,None]*np.clip(phase/.14,0.,1.)[:,None]
    tangent = unit(np.gradient(center,axis=0))
    side = guide.get("across")
    if side is None:
        side = unit(np.cross(tangent,normal))
    source_u,source_v = twisted_axes(center,phase,0.)
    lanes = 5 if hanging else 7
    strands = flat_strands(center,radius,phase,dark,light,grain,lanes=lanes,hanging=hanging)
    stop = .96 if hanging else .90
    middle = np.r_[phase[phase<stop],stop]
    path = PchipInterpolator(phase,center)(middle)
    width = PchipInterpolator(phase,radius)(middle)
    fade = np.clip((stop-middle)/.15,.038,1.)**.62
    base,t = tube(path,width*[.90,.78]*fade[:,None],middle,0,1,dark,light,grain,0.,smooth=True)
    color = base.visual.vertex_colors.copy()
    color[:,3] = 255
    base.visual.vertex_colors = color
    strands.append((base,t))
    for mesh,t in strands:
        def sample(values):
            return np.column_stack([np.interp(t,phase,values[:,i]) for i in range(3)])
        middle = sample(center)
        offset = mesh.vertices-middle
        u = (offset*sample(source_u)).sum(1)
        v = (offset*sample(source_v)).sum(1)
        along = (offset*sample(tangent)).sum(1)
        mesh.vertices = middle+sample(side)*u[:,None]+sample(normal)*v[:,None]+sample(tangent)*along[:,None]
        mesh.fix_normals()
    return trimesh.util.concatenate([m for m,_ in strands]),np.concatenate([t for _,t in strands])


def seat_nape_tip(root, aim, neck, side, supports):
    """Choose an upper shoulder contact near the drawing's requested end."""
    x = np.linspace(max(abs(root[0])-.018,abs(aim[0])-.058),abs(aim[0])+.058,23)*side
    z = np.linspace(root[2]-.032,root[2]+.100,23)
    xx,zz = np.meshgrid(x,z,indexing="ij")
    target = np.c_[xx.ravel(),np.full(xx.size,neck[1]),zz.ravel()]
    up = np.tile([0.,1.,0.],(len(target),1))
    height = outer_hits(target,up,supports,.19)
    known = np.isfinite(height)
    target,up = target[known],up[known]
    if not len(target):
        return None
    target += height[known,None]*up
    stations = ((target[:,1]<root[1]-.068)&(target[:,1]>=aim[1]-.065))
    if not stations.any():
        return None
    # Prefer a continuation of the neck path while allowing the shoulder
    # to choose the end height and depth.
    cost = np.linalg.norm((target-aim)*[1.,.82,.62],axis=1)
    cost += .28*abs(target[:,0]-root[0])+.31*abs(target[:,2]-(root[2]+.039))
    chosen = np.argmin(np.where(stations,cost,np.inf))
    return target[chosen]+[0.,.006,0.]


def nape_lock(guide, cap, rim, ears, side, phase, camera, front, body, clothing, neck):
    """Read a hanging bundle from the front, using the shoulder to set its depth."""
    anchor = behind_ear_candidates(cap,rim,ears,side)
    root_source = "measured rim"
    if anchor is None:
        other_side = "right" if side=="left" else "left"
        opposite = behind_ear_candidates(cap,rim,ears,other_side)
        if opposite is not None:
            anchor = behind_ear_candidates(cap,rim,ears,side,mirror_from=opposite[0])
            root_source = "opposite rim mirrored and seated"
    if anchor is None:
        return False
    root,normal,bounds = anchor
    view = camera["views"]["000"]
    marks = front[np.isfinite(front).all(axis=1)]
    marks = marks[np.argsort(marks[:,1])]
    tip = marks[-1]
    aim = front_lock_rail(camera,tip[None],root[2]+.045)[0]
    shoulders = [mesh for mesh in clothing if mesh.extents[0]>=.27 and
                 mesh.bounds[1,1]>=root[1]-.19 and mesh.bounds[0,1]<root[1]-.06]
    support = shoulders[-1:] or clothing or [body]
    end = seat_nape_tip(root,aim,neck,1 if side=="left" else -1,support)
    if end is None and shoulders:
        end = seat_nape_tip(root,aim,neck,1 if side=="left" else -1,clothing)
    if end is None:
        return False
    root = root-.001*normal
    projected = project(np.vstack((root,end)),camera,view)[0]
    pixels = projected[0]+phase[:,None]*(projected[1]-projected[0])
    drawn = np.interp(pixels[:,1],marks[:,1],marks[:,0])
    bend = phase*(1.-phase)*(2.*phase-1.)
    deflection = bend@(drawn-pixels[:,0])/max(1.e-8,bend@bend)
    # Let the strand fall in a single soft S between its anchors.
    lateral = max(2.,.85*abs(projected[1,0]-projected[0,0]))
    pixels[:,0] += bend*np.clip(deflection,-lateral,lateral)
    ease = phase**1.55
    z = root[2]+(end[2]-root[2])*ease
    # The upper trace overlaps the cap. Start the independent bundle at
    # the identified narrow station, and measure the taper by drawn row.
    fraction = (marks[:,1]-marks[0,1])/max(1.e-8,tip[1]-marks[0,1])
    neck_stations = np.flatnonzero((fraction>=.15)&(fraction<=.50))
    first = (neck_stations[np.argmin(marks[neck_stations,2])]
             if neck_stations.size else 0)
    measured_row = marks[first,1]+phase*(tip[1]-marks[first,1])
    widths = np.interp(measured_row,marks[:,1],marks[:,2])
    span = np.median(widths[(phase>=.2)&(phase<=.8)])
    widths = np.clip(widths,.78*span,1.16*span)
    rail = front_lock_rail(camera,np.c_[pixels,widths],z)
    # A single broad bend leads the lock over the shoulder. Ignore folds
    # and the collar's small edges when determining the approach.
    forward = np.tile([0.,0.,1.],(len(rail),1))
    surface = outer_hits(rail,forward,support,.14)
    lower = (phase>.55)&(phase<.92)&np.isfinite(surface)
    if lower.any():
        lift = float(np.clip(np.quantile(surface[lower]+.006,.70),0.,.038))
        z += np.minimum(lift,.40*abs(end[2]-root[2]))*phase**2*(1.-phase)
        rail = front_lock_rail(camera,np.c_[pixels,widths],z)
    rail[0],rail[-1] = root,end
    tangent = unit(np.gradient(rail,axis=0))
    across = unit(np.array([1.,0.,0.])-tangent*tangent[:,0,None])
    outward = unit(np.cross(tangent,across))
    pixels,inv = project(rail,camera,view)
    span = np.abs(project(rail+.005*across,camera,view)[0][:,0]-
                  project(rail-.005*across,camera,view)[0][:,0])/.010
    width = .5*widths/np.maximum(span,.55*inv*view["focal_pixels"])
    width = ndimage.gaussian_filter1d(np.clip(width,.0008,.033),2.,mode="nearest")
    width *= (.64+.36*np.clip(phase/.18,0.,1.))*(.11+.89*np.clip((1.-phase)/.17,0.,1.))
    gap,_ = nearest_support([body,*clothing],rail,.065)
    finite = gap[np.isfinite(gap)]
    contact = (gap>=.003)&(gap<=.009)
    end_gap,_ = nearest_support(support,rail[-1:],.035)
    guide.update(rail=rail,normal=outward,across=across,width=width,trace=np.c_[pixels,2.*width*span],
                 drawn_end=tip,clothing_share=float(contact.mean()),root_source=root_source,
                 cloth_clearance_mm={"median":round(float(np.median(finite))*1000.,2) if len(finite) else None,
                                     "within_range_fraction":round(float(contact.mean()),3),
                                     "end_mm":round(float(end_gap[0])*1000.,2)},
                 ear_depth_mm=round(float((bounds[0,2]-root[2])*1000.),2),
                 below_lobe_mm=round(float((bounds[0,1]-root[1])*1000.),2),
                 end_shift_px=round(float(np.linalg.norm(pixels[-1]-tip[:2])),2))
    return True


def fit_long_hair(body, supports, camera, cap_masks, line, cap_swatch, lock_swatch, joint_points, head_skin=None,
                  cap_pictures=None, lock_pictures=None, sheets=None, scalp_output=None,
                  *, scalp_labels=None, ear_vertices=None):
    if scalp_labels:
        if "000" not in scalp_labels or not {"090","270"}&scalp_labels.keys():
            raise ValueError("Scalp votes need a front and a registered profile hair label")
        cap_masks = cap_masks or scalp_labels
    elif not {"000","090","270"} <= cap_masks.keys() or any(not mask.any() for mask in cap_masks.values()):
        raise ValueError("Hair needs separate calibrated cap outlines at the front and both profiles")
    inferred_line = line is None or isinstance(line,dict) and line.get("infer_topknot") is True
    cap_masks = dict(cap_masks)
    silhouettes = dict(cap_masks)
    if inferred_line:
        cap_masks,inferred = infer_topknot(cap_masks)
        line = {**inferred,**(line or {})}
    if not isinstance(line,dict) or line.get("combing") not in {"tie","part"}:
        raise ValueError("The cap needs combing from a tie or a measured part")
    authored = line.get("locks")
    if not isinstance(authored,dict) or len(authored)>16:
        raise ValueError("Name up to sixteen measured locks")
    if line["combing"] == "tie" and not authored:
        raise ValueError("An untied cap needs a measured part for the combing direction")
    panel = line.get("curtain",[])
    if not isinstance(panel,list) or any(not isinstance(name,str) or name not in authored for name in panel):
        raise ValueError("The curtain must list the measured locks that guide its rear shape")
    if panel and "curtain" in authored and "curtain" not in panel:
        raise ValueError("A lock named curtain must be included in the curtain guides")
    rails = {}
    tail_tips = {}
    knot_masks = {}
    ears = {}
    for angle,shapes in line.get("ear_outlines",{}).items():
        if not isinstance(shapes,list) or not shapes:
            raise ValueError(f"{angle}: ear_outlines needs one or more polygons")
        ears[angle] = np.logical_or.reduce([outline_polygons({angle:shape},camera)[angle] for shape in shapes])
    faces = {a:np.logical_or.reduce([outline_polygons({a:polygon},camera)[a] for polygon in shapes])
             for a,shapes in line.get("face_outlines",{}).items() if shapes}
    label_skin = ({a:[mask for mask in (faces.get(a),ears.get(a)) if mask is not None]
                   for a in cap_masks} if line.get("trace_kind") else None)
    for name,spec in authored.items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,36}",name) or not isinstance(spec,dict):
            raise ValueError("Use short separate names for the measured locks")
        if spec.get("style", "bundle") not in {"bundle", "braid", "ball", "coil", "drape", "loose"}:
            raise ValueError(f"{name}: use bundle, braid, ball, coil, drape or loose for the lock style")
        if spec.get("knot_outlines"):
            knot_masks[name] = outline_polygons(spec["knot_outlines"],camera)
        elif inferred_line and spec.get("style")=="ball":
            measured = {angle:silhouettes[angle]&~mask for angle,mask in cap_masks.items()
                        if angle in {"090","180","270"} and np.any(silhouettes[angle]&~mask)}
            if len(measured)==3:
                knot_masks[name] = measured
        for angle,mask in knot_masks.get(name,{}).items():
            if angle in cap_masks:
                cap = cap_masks[angle]&~mask
                # The bun hides part of the crown in rear and oblique views.
                # Keep a concealed allowance at that seam, and exclude the
                # outer knot from the cap's crown measurements.
                allowance = 2 if angle=="000" else 8
                cap_masks[angle] = cap|(mask&ndimage.binary_dilation(cap,iterations=allowance))
        views = spec.get("views")
        additional = spec.get("trace",{})
        inferred = spec.get("inferred_views",[])
        if not isinstance(views,dict) or not isinstance(additional,dict) or not isinstance(inferred,list):
            raise ValueError(f"{name}: views and trace must map angles, and inferred_views must list angles")
        lines = read_stations(views|additional,camera,3)
        height_view = spec.get("height_view")
        profile = None
        if spec.get("hang_on_back"):
            sides = [a for a in lines if abs(np.sin(np.deg2rad(camera["views"][a]["turn"]))) > .75]
            profile = height_view if height_view in sides else next(iter(sides),None)
        if spec.get("rear_contact") and {"000","180"}<=lines.keys():
            points = front_lock_rail(camera,lines["000"],np.asarray(joint_points[0])[2])
            known = np.isfinite(lines["180"][:,0])
        else:
            points,known = rail_from_views(camera,lines,height_view,inferred,profile_view=profile)
        if spec.get("hang_on_back"):
            visible_tips = spec.get("tip_rows",{})
            if not isinstance(visible_tips,dict):
                raise ValueError(f"{name}: tip_rows must map visible views to calibrated rows")
            tail_tips[name] = median_tail_tip(points,lines,visible_tips,camera,inferred)
        t,x,y = frames(points)
        radii=section_sizes(camera,lines,points,t,x,y,inferred)
        rails[name] = points,radii,lines,known
    targets,strokes = drawing_hair(lock_pictures,cap_masks,sheets)
    direction = line["combing"]
    roots = next(iter(rails.values()))[0][:1] if direction=="tie" else part_points(body,camera,line.get("part"))
    compact_styles = {"coil","ball"}
    tied = direction == "tie" or (authored and next(iter(authored.values())).get("style") in compact_styles)
    tie = next(iter(rails.values()))[0][0] if tied else None
    density = np.median([row["lines"]/(max(row["cap_pixels"],1)/1000.) for row in strokes.values()]) if strokes else 8.
    strength = float(np.clip(density/.85,.08,1.))
    flat = bool(strokes and np.median([row["light_upper_spread"] for row in strokes.values()])<5.5)
    drawn_compact = inferred_line and tied and flat
    obliques = {angle:sheets[angle] for angle in ("045","315")
                if sheets and angle in sheets and angle in camera["views"]}
    if scalp_labels and tie is None and ear_vertices is not None and len(ear_vertices):
        colour = hair_palette(cap_swatch)
        cap,anchors,rim,proof = raised_cap(body,camera,scalp_labels,ear_vertices,sheets,.5*(colour[0]+colour[1]))
        scalp_output = None
    elif scalp_labels:
        cap,anchors,rim,proof = fitted_label_cap(body,camera,scalp_labels,ear_vertices,head_skin,cap_swatch,
                                                 sheets,tie,strength)
        scalp_output = None
    else:
        cap,anchors,rim,proof = scalp(body,camera,cap_masks,cap_swatch,direction,roots,tie,head_skin,joint_points[0],
                                      cap_pictures,scalp_output,strength,obliques,flat,drawn_compact,ears,
                                      label_skin=label_skin)
    if "045" in cap_masks:
        targets,strokes = drawing_hair(lock_pictures,cap_masks,sheets)
    proof.setdefault("guide_source","automatic contour labels" if label_skin is not None else
                     "calibrated silhouettes" if inferred_line else "measured line")
    proof["drawn_cap_lines"] = strokes
    proof["procedural_strand_strength"] = round(strength,3)
    proof["lighting"] = "drawn flat colour" if flat else "figure-page light"
    proof.setdefault("strand_relief_mm",0.)
    proof["ear_guard_views"] = sorted(ears)
    high_key = bool(targets and np.median([value[0] for value in targets.values()])>93.)
    ink_sources = (lock_pictures,sheets or {}) if not scalp_labels and flat and lock_pictures and (high_key or drawn_compact) else None
    part = line.get("part",{}).get("000") if high_key and ink_sources else None
    ink_amount = 1.18 if high_key else .62
    proof["drawn_ink_views"] = sorted(lock_pictures) if ink_sources else []
    pieces = {"cap":cap}
    binds = {"cap":np.tile([1.,0.,0.],(len(cap.vertices),1))}
    if not rails:
        proof["page_colour"] = fit_lit_hair(pieces,camera,targets,body,flat,ink_sources,ink_amount,part) or page_hair_colour(pieces)
        if flat:
            cap.metadata["flat_hair"] = True
        if scalp_output:
            scalp_output["tint"] = np.median(cap.visual.vertex_colors[:len(anchors),:3],axis=0)
        texture_hair(pieces,binds,proof,body,camera,targets,flat,lock_pictures,scalp_labels or cap_masks,sheets,ear_vertices)
        return pieces,binds,{"cap":proof,"locks":{}}
    lock_swatch = lock_swatch or cap_swatch
    dark,light,grain = hair_palette(lock_swatch)
    sample_dark,sample_light,_ = palette(lock_swatch)
    lock_tone = .40*sample_dark+.60*sample_light
    diagnostics = {}
    crown = anchors.mean(0)
    hairline = cap.vertices[np.unique(rim.ravel())]
    primary = next(iter(rails))
    loose_limit = float(np.max(rails[primary][1]))/3.
    if panel:
        guides = [rails[name][:2] for name in panel]
        profiles = {}
        for angle in ("090","270"):
            if lock_pictures and angle in lock_pictures:
                with Image.open(lock_pictures[angle]) as image:
                    profiles[angle] = np.asarray(image.convert("RGBA"))[:,:,3]>=128
        shade,phase,depth = curtain(guides,cap,[body,*supports],dark,light,grain,camera,profiles)
        verify_shell(shade)
        pieces["curtain"] = shade
        binds["curtain"] = bone_weights(shade.vertices,phase,joint_points,False,True)
        diagnostics["curtain"] = {"style":"curtain","guides":panel,"closed":True,"profile_depth_mm":depth}
    for name,(points,radii,lines,known) in rails.items():
        if name in panel:
            continue
        drawn = {}
        for angle,pixels in lines.items():
            valid = np.isfinite(pixels[:,0])
            if valid.any():
                expected = project(points,camera,camera["views"][angle])[0][valid]
                error = np.mean(np.abs(expected-pixels[valid,:2]),axis=0)
                drawn[angle] = error.round(2).tolist()
        style = authored[name].get("style", "bundle")
        compact = style in compact_styles or np.linalg.norm(points[-1]-points[0]) < np.linalg.norm(np.diff(points,axis=0),axis=1).sum()*.7
        if name in knot_masks:
            wound = style=="coil"
            shape,phase,groove,azimuth,measurement = rounded_knot(
                points,radii,knot_masks[name],camera,wound,cap.bounds[1,1])
            fibre = comb_colour(azimuth/(2*np.pi)+2.6*phase,phase,grain)
            tone = .22+.45*groove**2+.28*fibre if wound else .53+.24*(groove-.75)
            rgb = dark+(light-dark)*tone[:,None]
            if wound:
                rgb = np.minimum(255.,rgb+20.*groove[:,None]**5)
            shape.visual.vertex_colors = np.c_[rgb,np.full(len(rgb),255)].round().astype(np.uint8)
            verify_shell(shape)
            pieces[name] = shape
            binds[name] = bone_weights(shape.vertices,phase,joint_points,True)
            front_mask = knot_masks[name].get("000")
            if front_mask is not None and "000" in camera["views"]:
                front = camera["views"]["000"]
                measurement["front_top_check"] = {
                    "drawing_row":int(np.where(front_mask)[0].min()),
                    "mesh_row":round(float(project(shape.vertices,camera,front)[0][:,1].min()),2),
                }
            diagnostics[name] = {"style":style,"knot_fit":measurement}
            # A ball inferred at the bound neck also has an independent band.
            if style=="ball":
                gather,band = knot_parts(*sample_rail(points,radii)[:2],crown,dark,light,grain,True)
                for label,piece in ((name+" gather",gather),(name+" tie",band)):
                    pieces[label] = piece
                    binds[label] = np.tile([1.,0.,0.],(len(piece.vertices),1))
            continue
        visible_cap = cap.visual.vertex_colors[:len(anchors),3] > 165
        if not visible_cap.any():
            raise ValueError("The cap has no solid surface at which to seat a lock")
        if style == "loose" and "000" in lines:
            rail,radius,s = sample_rail(points,radii)
            guide = {"rail":rail.copy(),"width":radius.max(axis=1)}
            rear_marks = lines.get("180") if authored[name].get("rear_contact") else None
            nape_side = authored[name].get("nape_side")
            hanging = bool(scalp_labels and rear_marks is not None and nape_side)
            if hanging:
                if ear_vertices is None or not len(ear_vertices) or not nape_lock(
                        guide,cap,rim,ear_vertices,nape_side,s,camera,lines["000"],body,supports,np.asarray(joint_points[1])):
                    diagnostics[name] = {"style":"loose","status":"retry","reason":"The rear lock did not seat behind an anatomical ear"}
                    continue
                support = guide["clothing_share"]
            else:
                support = front_drape(guide,rail,s,camera,[body,cap],lines["000"],supports,rear_marks=rear_marks)
            if "trace" in guide:
                mesh,progress = loose_bundle(guide,s,loose_limit,dark,light,grain,hanging=hanging)
                verify_shell(mesh)
                pieces[name] = mesh
                binds[name] = bone_weights(mesh.vertices,progress,joint_points,False)
                diagnostics[name] = {"style":"loose","source":"000","front_support_share":support,
                                     "strand_count":15 if hanging else 21,"closed_core_fraction":.96 if hanging else .9,
                                     "clothing_support_share":guide.get("clothing_share",0.),
                                     "supported_drop_fraction":guide.get("supported_drop_fraction"),
                                     "cloth_clearance_mm":guide.get("cloth_clearance_mm"),
                                     "drawing_start":guide["trace"][0].round(2).tolist(),
                                     "drawing_end":guide["drawn_end"].round(2).tolist(),
                                     "fitted_end":guide["trace"][-1].round(2).tolist(),
                                     "hem_offset_px":guide.get("hem_offset_px",0.),
                                     "rear_support":guide.get("rear_support"),
                                     "root_behind_ear_mm":guide.get("ear_depth_mm"),
                                     "root_source":guide.get("root_source"),
                                     "root_to_cap_mm":round(1000*float(cKDTree(cap.vertices).query(guide["rail"][0])[0]),2),
                                     "root_below_lobe_mm":guide.get("below_lobe_mm"),
                                     "front_width_px":round(float(guide["trace"][:,2].max()),2),
                                     "end_shift_px":guide.get("end_shift_px")}
                continue
        if style in {"drape","loose"}:
            rail, radius, s = sample_rail(points,radii)
            guide = {} if style=="loose" else None
            shape, drape_report = side_sheet(rail,radius,hairline,[body,*supports],dark,light,grain,guide=guide)
            if shape is not None:
                mesh,progress = shape
                if guide is not None:
                    mesh,progress = loose_bundle(guide,s,loose_limit,dark,light,grain)
                    drape_report.update(style="loose",strand_count=21,closed_core_fraction=.9,
                                        radius_limit_mm=round(loose_limit*1000,2))
                verify_shell(mesh)
                pieces[name] = mesh
                binds[name] = bone_weights(mesh.vertices,progress,joint_points,False)
            diagnostics[name] = drape_report
            continue
        points,root_shift = attach_rail(points,cap.vertices[:len(anchors)][visible_cap],crown)
        rail, radius, s = sample_rail(points,radii)
        braid = style == "braid"
        length = np.linalg.norm(np.diff(rail,axis=0),axis=1).sum()
        layered = not (braid or compact) and length >= .06
        follows = bool(authored[name].get("hang_on_back",False)) and not compact
        # Preserve the two measured axes. Reordering the radii alone swaps the
        # front and profile widths without moving their directions.
        if layered:
            root = .13 if follows else .48
            radius *= (1.-root*np.maximum(0.,1.-s/.19)**2)[:,None]
        else:
            if np.median(radius[:,0]) < np.median(radius[:,1]):
                radius = radius[:,::-1]
            radius *= (1.-.37*np.maximum(0.,1.-s/.15)**2)[:,None]
        if follows:
            rail = fitted_back(rail,radius,s,[body,*supports])
            rail, adjustment = drape_clearance([body,*supports],rail,radius,s,[0.,0.,-1.])
        else:
            rail, adjustment = clear_rail([body,*supports],rail,radius,s,compact)
        fitted_trace = {}
        for angle,line_pixels in lines.items():
            valid = np.isfinite(line_pixels[:,0])
            if valid.any():
                fit_uv,_ = project(rail,camera,camera["views"][angle])
                fitted_trace[angle] = trace_error(fit_uv,line_pixels[valid,:2])
        low,high = (np.minimum(sample_dark,.78*lock_tone),
                    np.minimum(np.maximum(sample_light,1.16*lock_tone),244.)) if follows else (dark,light)
        strand_positions = None
        tail_strands = ()
        feed_report = None
        coil_height = None
        if layered:
            strands = flat_strands(rail,radius,s,low,high,grain)
            if follows:
                # A closed liner gives the fine strands a continuous body.
                # Its end disappears into the bundle, leaving only the tips.
                middle,fade = liner_stations(rail,s)
                path = PchipInterpolator(s,rail)(middle)
                r = PchipInterpolator(s,radius)(middle)
                shape,t = tube(path,r*[.77,.66]*fade[:,None],middle,0,1,low,high,grain,0.)
                colors = shape.visual.vertex_colors.copy()
                colors[:,3] = 255
                shape.visual.vertex_colors = colors
                tail_strands = tuple(strands)
                strands.append((shape,t))
            strand_positions = np.concatenate([t for _,t in strands])
            threads = [mesh for mesh,_ in strands]
            weights = [bone_weights(mesh.vertices,t,joint_points,False,follows) for mesh,t in strands]
            count = len(strands)-int(follows)
        elif braid:
            count = 3
            grid = np.linspace(0.,1.,max(len(s),int(length/.0025)))
            path, width = PchipInterpolator(s,rail)(grid), PchipInterpolator(s,radius)(grid)
            width = ndimage.gaussian_filter1d(width,2.2,axis=0,mode="nearest")
            tangent = unit(np.gradient(path,axis=0))
            side = unit(np.array([1.,0.,0.])-tangent*tangent[:,0,None])
            outward = unit(np.cross(tangent,side))
            pitch = np.clip(2.5*np.median(width[:,0]),.018,.038)
            lanes = braid_lanes(grid,max(4,int(length/pitch)))
            strands = []
            for sideways,over in lanes.transpose(0,2,1):
                center = path + side*(.68*width[:,0]*sideways)[:,None]
                center += outward*(.46*width[:,1]*over)[:,None]
                strands.append(tube(center,width*[.42,.40],grid,0,1,low,high,grain,.035))
            threads = [mesh for mesh,_ in strands]
            weights = [bone_weights(mesh.vertices,t,joint_points,False,follows) for mesh,t in strands]
            start = np.searchsorted(grid,.18,side="right")
            feed,feed_report = side_sheet(path[:start],width[:start]*1.22,hairline,
                                         [body,*supports],dark,light,grain)
            if feed is not None:
                feed_mesh,progress = feed
                verify_shell(feed_mesh)
                pieces[name+" side sheet"] = feed_mesh
                binds[name+" side sheet"] = bone_weights(feed_mesh.vertices,progress*.25,joint_points,False)
        elif compact:
            shape,t = compact_ball(rail,radius,low,high,grain,strength,wound=style=="coil")
            top_view = authored[name].get("top_view")
            if style=="coil" and top_view is not None:
                if top_view not in camera["views"] or not lock_pictures or top_view not in lock_pictures:
                    raise ValueError(f"{name}: top_view needs a calibrated picture of the knot")
                with Image.open(lock_pictures[top_view]) as image:
                    rows = np.where(np.asarray(image.convert("RGBA"))[:,:,3]>127)[0]
                if len(rows):
                    uv,_ = project(shape.vertices,camera,camera["views"][top_view])
                    coil_height = {"view":top_view,"drawing_top_row":int(rows.min()),
                                   "fitted_top_row":round(float(uv[:,1].min()),2)}
            threads = [shape]
            weights = [bone_weights(shape.vertices,t,joint_points,True)]
            count = 1
        else:
            count = 3 if np.max(radius)<.007 else 7
            threads, weights = [], []
            for strand in range(count):
                side,share,finish,fade = strand_profile(count,strand,s)
                end = max(5,int(np.searchsorted(s,finish,side="right")))
                strand_radius = radius*fade[:,None]
                twist = .23*(-1 if strand%2 else 1)
                shape,t = tube(rail[:end],strand_radius[:end],s[:end],strand,count,low,high,grain,twist,(side,share))
                threads.append(shape)
                weights.append(bone_weights(shape.vertices,t,joint_points,compact,follows))
        bundle = trimesh.util.concatenate(threads)
        width_view = authored[name].get("width_view","180" if follows and "180" in lines else None)
        width_proof = None
        if strand_positions is not None and width_view is not None:
            if width_view not in lines or abs(np.cos(np.deg2rad(camera["views"][width_view]["turn"])))<.75:
                raise ValueError(f"{name}: width_view must name a measured front or back drawing")
            image_mask = None
            if lock_pictures and width_view in lock_pictures:
                with Image.open(lock_pictures[width_view]) as image:
                    image_mask = np.asarray(image.convert("RGBA"))[...,3]>=128
                if image_mask.shape != tuple(camera["image_size"][::-1]):
                    raise ValueError(f"{name}: the lock width picture must share the calibrated canvas")
            width_proof = match_width(bundle,strand_positions,rail,s,
                                      camera,camera["views"][width_view],lines[width_view],image_mask)
        tip_width = tail_tip_width(bundle,tail_strands) if tail_strands else None
        verify_shell(bundle)
        pieces[name],binds[name] = bundle,np.vstack(weights)
        if name == primary and (direction == "tie" or compact) and coil_height is None:
            gather_low = .88*low+.12*high if follows else low
            gather,band = knot_parts(rail,radius,crown,gather_low,high,grain,compact)
            for knot_label,knot in ((name+" gather",gather),(name+" tie",band)):
                pieces[knot_label] = knot
                binds[knot_label] = np.tile([1.,0.,0.],(len(knot.vertices),1))
        diagnostics[name] = {"strands":count,"strand_layers":3 if layered else 1,"style":style,"paint":"strand_swatch",
                             "length_mm":round(float(np.linalg.norm(np.diff(rail,axis=0),axis=1).sum())*1000,2),
                             "root_shift_mm":round(root_shift*1000,2),"clearance_adjustment_mm":round(adjustment*1000,2),
                             "measured_depth_stations":int(known.sum()),"inferred_depth_stations":int((~known).sum()),
                             "inferred_views":authored[name].get("inferred_views",[]),"drawn_centerline_error_px_xy":drawn,"fitted_trace_error_px":fitted_trace,
                             "height_view":authored[name].get("height_view"),"head_bound_coil":bool(compact)}
        if follows:
            diagnostics[name]["minimum_tip_strand_width_mm"] = tip_width
            diagnostics[name]["tip_check"] = {
                angle:{"drawing_row":round(float(pixels[-1,1]),1),
                       "rail_row":round(float(project(rail[-1:],camera,camera["views"][angle])[0][0,1]),1)}
                for angle,pixels in lines.items() if np.isfinite(pixels[-1,1])
            }
            diagnostics[name]["median_tip"] = tail_tips.get(name)
        if width_proof is not None:
            diagnostics[name]["width_check"] = {"view":width_view,**width_proof}
        if coil_height:
            diagnostics[name]["crown_height_check"] = coil_height
        if follows and layered:
            diagnostics[name]["closed_core_fraction"] = .8
        if feed_report is not None:
            diagnostics[name]["side_sheet"] = feed_report
        if follows:
            gap = back_gap(rail,radius,s,[body,*supports])
            measured = (s>=.21)&(s<=.86)&np.isfinite(gap)
            if measured.any():
                diagnostics[name]["back_gap_mm"] = (1000*np.quantile(gap[measured],[0.,.5,.9])).round(2).tolist()
    proof["page_colour"] = fit_lit_hair(pieces,camera,targets,body,flat,ink_sources,ink_amount,part) or page_hair_colour(pieces)
    if flat:
        for mesh in pieces.values():
            mesh.metadata["flat_hair"] = True
    if scalp_output:
        scalp_output["tint"] = np.median(cap.visual.vertex_colors[:len(anchors),:3],axis=0)
    texture_hair(pieces,binds,proof,body,camera,targets,flat,lock_pictures,scalp_labels or cap_masks,sheets,
                 ear_vertices,lock_swatch=lock_swatch,
                 lock_names={name for name,info in authored.items()
                             if info.get("hang_on_back") or info.get("style")=="loose"})
    return pieces,binds,{"cap":proof,"locks":diagnostics}


def texture_hair(pieces, binds, report, body, camera, targets, flat, pictures, masks, sheets, ears,
                 *, lock_swatch=None, lock_names=()):
    cap_art = hair_texture.sources(camera,pictures,masks,sheets)
    locks_art = hair_texture.sources(camera,pictures)
    if not cap_art and not locks_art:
        pieces["cap"].metadata.pop("texture_flow",None)
        pieces["cap"].metadata.pop("texture_edge",None)
        return
    levels = hair_texture.lock_range(lock_swatch) if lock_swatch is not None and lock_names else None
    pinnae = hair_texture.ear_layers(body,ears,camera)
    for name,mesh in pieces.items():
        flow = mesh.metadata.pop("texture_flow",None)
        edge = mesh.metadata.pop("texture_edge",None)
        art = cap_art if name=="cap" else [] if name.endswith(" tie") else locks_art
        drawn = name=="cap" and report.get("paint")=="the drawing"
        size = 768 if drawn else 512 if name=="cap" else 320
        relight = .4 if drawn else 1.
        art = hair_texture.continued(hair_texture.even_light(hair_texture.feathered(art),mesh,camera)) if drawn else art
        pieces[name],indices = hair_texture.bake(mesh,camera,art,flow=flow,edge=edge,
                                                 ears=ears if name=="cap" and not drawn else None,
                                                 pinnae=pinnae if name=="cap" else (),
                                                 lock_levels=levels if name in lock_names else None,resolution=size,
                                                 relight=relight)
        if drawn:
            for _ in range(5):
                lit = hair_texture.page_colour({"cap":pieces["cap"]},camera,targets,body,flat)
                if all(abs(row["delta_Lab"][0])<1.5 for row in lit.values()):
                    break
                art = hair_texture.level(art,lit)
                pieces[name],indices = hair_texture.bake(mesh,camera,art,flow=flow,edge=edge,resolution=size,
                                                         relight=relight)
        binds[name] = binds[name][indices]
    report["texture"] = {"method":"registered strand texture","cap_views":[view[0] for view in cap_art],
                         "lock_views":[view[0] for view in locks_art],"uv_sets":len(pieces)}
    if levels is not None:
        report["texture"]["drawn_lock_luma_p05_p50_p98"] = levels.round(2).tolist()
    report["page_colour"] = hair_texture.page_colour(pieces,camera,targets,body,flat)
