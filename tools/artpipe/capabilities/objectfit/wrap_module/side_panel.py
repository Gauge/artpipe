"""Register a tunic's flank artwork to the cloth between its two sewn edges."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

from capabilities.garmentextract.marks import project
from capabilities.retexture.raster import fill, sample
from .plate_paint import PanelDrawing
from .plate_panels import camera_axes
from ..skin_shell import unit


def smoothstep(value):
    level = np.clip(value,0.,1.)
    return level**2*(3.-2.*level)


def edge_at(stations, rows):
    points = np.asarray(stations,float)
    return np.interp(rows,points[:,0],points[:,1])


def panel_coordinates(points, camera, angle, marks, torso_centre):
    """Use the outline's height stations and its corresponding torso arc."""
    sign = 1. if angle=="090" else -1.
    side,_ = project(points,camera,camera["views"][angle])
    around = np.arctan2(sign*(points[:,0]-torso_centre[0]),points[:,2]-torso_centre[1])
    front,rear = np.deg2rad(marks["target_arc_degrees"])
    across = (around-front)/(rear-front)
    top,bottom = marks["height"]
    edge_fade = smoothstep(across/.060)*smoothstep((1.-across)/.060)
    height_fade = smoothstep((side[:,1]-top)/9.)*smoothstep((bottom-side[:,1])/7.)
    weight = edge_fade*height_fade
    if trace := marks.get("front_seam"):
        shot = "045" if angle=="090" else "315"
        oblique,_ = project(points,camera,camera["views"][shot])
        wall = edge_at(trace,oblique[:,1])
        side_of_line = sign*(oblique[:,0]-wall)
        weight *= smoothstep(side_of_line/4.)
    rows = np.clip(side[:,1],top,bottom)
    forward = edge_at(marks["front"],rows)
    backward = edge_at(marks["rear"],rows)
    artwork = np.c_[forward+np.clip(across,0.,1.)*(backward-forward),rows]
    return artwork,weight,across


def continue_panel(source, xy, across, initial, continuation):
    """Continue hidden cloth from intact stitches elsewhere on this panel."""
    start,end = continuation["arc"]
    top,bottom = continuation["height"]
    xmin,ymin,xmax,ymax = continuation["patch"]
    u = (across-start)/(end-start)
    v = (xy[:,1]-top)/(bottom-top)
    weight = smoothstep(u/.22)*smoothstep((1.-u)/.22)*smoothstep(v/.19)*smoothstep((1.-v)/.19)
    chosen = weight>.001
    # Let the drawn quilting fill the hidden span without stretching the
    # complete narrow side cutout onto the rounded flank.
    x = xmin+np.clip(u[chosen],0.,1.)*(xmax-xmin)
    y = ymin+np.clip(v[chosen],0.,1.)*(ymax-ymin)
    coordinates = source.native(np.c_[x,y])
    fill = source.colour(coordinates)
    if len(fill):
        # Continue the marked stitching, retaining the low-frequency colour
        # and folds of the neighbouring projected cloth.
        sigma = 4.*float(source.scale.mean())
        light = source.rgb.astype(np.float32).mean(axis=2)
        local_tone = gaussian_filter(light,sigma)
        clean_tone = sample(local_tone[:,:,None],coordinates[:,0],coordinates[:,1])[:,0]
        detail = np.clip(fill.mean(axis=1)-clean_tone,-32.,26.)
        original = initial[chosen]
        local = original.mean(axis=1)
        # The sleeve can cast a soft shadow across a valid part of the drawing.
        # Match that backing cloth to the intact patch before adding its stitch.
        light_floor = float(np.quantile(clean_tone,.60))
        shadow = np.clip(light_floor-local,0.,27.)
        initial[chosen] += (weight[chosen]*(shadow+1.65*detail))[:,None]
    return int(chosen.sum())


def visible_flank(points, faces, torso_faces, queries, camera, angle):
    """Keep drawing paint off texels behind the sleeve in the source view."""
    view = camera["views"][angle]
    projected, depth = project(points,camera,view)
    hit,_,_,nearest = fill(projected[faces],camera["image_size"],-depth[faces])
    occupied = hit>=0
    visible = np.zeros_like(occupied)
    visible[occupied] = torso_faces[hit[occupied]]
    margin = distance_transform_edt(visible)
    pixels, inverse_depth = project(queries,camera,view)
    x,y = np.floor(pixels).astype(int).T
    inside = (x>=0)&(x<visible.shape[1])&(y>=0)&(y<visible.shape[0])
    x = x.clip(0,visible.shape[1]-1)
    y = y.clip(0,visible.shape[0]-1)
    near = np.zeros(len(x))
    near[inside] = margin[y[inside],x[inside]]
    matches = visible[y,x]&(abs(nearest[y,x]+inverse_depth)<.003)
    return smoothstep(near/5.)*matches


def front_priority(points, normals, camera, angle, torso_centre):
    """Reserve cloth for the view whose camera sees it most squarely."""
    facing = {}
    for key in ("000","045","315",angle):
        eye = camera_axes(camera,camera["views"][key])[0]
        facing[key] = np.einsum("ij,ij->i",normals,unit(eye-points))
    contrast = facing[angle]-np.maximum.reduce([facing[key] for key in ("000","045","315")])
    radius = np.linalg.norm(points[:,[0,2]]-torso_centre,axis=1)
    return smoothstep(contrast*radius/.030)


def other_layer_marks(folder, angle, shape):
    """Find registered marks of pieces covering the side drawing."""
    mask = np.zeros(shape,bool)
    for layer in folder.parent.iterdir():
        if layer==folder or not layer.is_dir():
            continue
        path = layer/f"seen_{angle}.png"
        if not path.is_file():
            continue
        with Image.open(path) as image:
            alpha = np.asarray(image.convert("RGBA"))[:,:,3]>=128
        if alpha.shape==shape:
            mask |= alpha
    if not mask.any():
        return mask
    return distance_transform_edt(~mask)<=6.


def side_colours(source, xy, blocked, backing):
    """Remove marked overlaps and borrow nearby clean blue instead."""
    native = source.native(xy)
    colours = source.colour(native)
    if not blocked.any():
        return colours
    height,width = source.mask.shape
    x = np.floor((np.arange(width)+.5-source.offset[0])/source.scale[0]).astype(int).clip(0,blocked.shape[1]-1)
    y = np.floor((np.arange(height)+.5-source.offset[1])/source.scale[1]).astype(int).clip(0,blocked.shape[0]-1)
    tainted = blocked[y[:,None],x[None,:]]
    pixel = np.floor(native).astype(int).clip(0,[width-1,height-1])
    replacement = tainted[pixel[:,1],pixel[:,0]]
    if replacement.any():
        rgb = source.rgb.astype(np.float32)
        blue = (rgb[:,:,2]>=rgb[:,:,0]+2.)&(rgb[:,:,2]>=rgb[:,:,1])&(rgb.mean(axis=2)>22.)
        clean = source.mask&~tainted&blue
        colours[replacement] = backing[replacement]
        if clean.any():
            probe = native[replacement]
            sigma = 6.*float(source.scale.mean())
            density = gaussian_filter(clean.astype(np.float32),sigma)
            amount = sample(density[:,:,None],probe[:,0],probe[:,1])
            field = gaussian_filter(rgb*clean[:,:,None],(sigma,sigma,0.))
            clean_blue = sample(field,probe[:,0],probe[:,1])/np.maximum(.001,amount)
            local = backing[replacement]
            fill_weight = smoothstep(amount/.38)
            colours[replacement] = local+fill_weight*np.clip(clean_blue-local,-8.,8.)
    return colours


def paint_side_panels(image, face_uv, points, faces, torso_faces, camera, pictures, marks):
    """Resample the same authored panel across all of the flank, even behind the arm."""
    if not torso_faces.any():
        raise ValueError("Side panel transfer requires a fitted torso surface")
    if len(face_uv)!=len(faces) or len(torso_faces)!=len(faces):
        raise ValueError("Side panel transfer needs one UV triangle and ownership bit per face")
    original = np.asarray(image)
    height,width = original.shape[:2]
    zone = np.flatnonzero(torso_faces)
    chart = face_uv[zone]*[width,height]
    owner,bary,_ = fill(chart,(width,height))
    covered = owner>=0
    triangle = faces[zone[owner[covered]]]
    xyz = np.einsum("ij,ijk->ik",bary[covered],points[triangle])
    normals = None
    if marks.get("front_priority"):
        corners = points[faces]
        surface = np.cross(corners[:,1]-corners[:,0],corners[:,2]-corners[:,0])
        field = np.zeros_like(points)
        for corner in range(3):
            np.add.at(field,faces[:,corner],surface)
        normals = unit(np.einsum("ij,ijk->ik",bary[covered],unit(field)[triangle]))
    colours = original[covered,:3].astype(np.float32)
    diagnostics = {}
    for angle in ("090","270"):
        entry = marks.get(angle)
        if entry is None:
            continue
        path = Path(pictures[angle])
        folder = path.parent.parent if path.parent.name=="_large" else path.parent
        standard = folder/f"object_{angle}.png"
        with Image.open(standard if standard.is_file() else path) as artwork:
            registered = np.asarray(artwork.convert("RGBA"))[:,:,3]>=128
        native = folder/"_large"/f"{angle}.png"
        with Image.open(native if native.is_file() else path) as artwork:
            source = PanelDrawing(artwork,registered)
        xy,weight,across = panel_coordinates(xyz,camera,angle,entry,marks["torso_centre_xz"])
        if sections := entry.get("sections"):
            for section in sections:
                coordinates,ownership,position = panel_coordinates(
                    xyz,camera,angle,section,marks["torso_centre_xz"])
                use = ownership>weight
                xy[use],weight[use],across[use] = coordinates[use],ownership[use],position[use]
        if marks.get("visible_only"):
            weight *= visible_flank(points,faces,torso_faces,xyz,camera,angle)
        if normals is not None:
            weight *= front_priority(xyz,normals,camera,angle,marks["torso_centre_xz"])
        active = weight>.001
        if marks.get("exclude_other_layers"):
            blocked = other_layer_marks(folder,angle,registered.shape)
            next_colour = side_colours(source,xy[active],blocked,colours[active])
        else:
            next_colour = source.colour(source.native(xy[active]))
        continued = 0
        if not marks.get("visible_only") and (continuation := entry.get("continuation")):
            continued = continue_panel(source,xy[active],across[active],next_colour,continuation)
        if marks.get("visible_only") and active.any():
            # Match the registered strip to the accepted blue at its seams.
            # The unseen interior keeps the neighbouring, already laid cloth.
            backing = colours[active]
            overlap = (weight[active]<.60)&(backing.mean(axis=1)>26.)
            if overlap.any():
                shift = np.clip(np.median(backing[overlap]-next_colour[overlap],axis=0),-14.,14.)
                next_colour += shift
        span = weight[active,None]
        colours[active] = colours[active]*(1.-span)+next_colour*span
        skirt = entry.get("sections",[])
        below = int(np.count_nonzero(active&(xy[:,1]>=skirt[0]["height"][0]))) if skirt else 0
        diagnostics[angle] = {"texels":int(active.sum()),"skirt_texels":below,
                              "continued_texels":continued,"native_size":list(source.rgb.shape[1::-1])}
    result = original.copy()
    result[covered,:3] = np.rint(colours).clip(0,255).astype(np.uint8)
    return result,diagnostics
