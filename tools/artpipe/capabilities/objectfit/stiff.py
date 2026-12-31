"""Seat stiff, hollow limbs with whole-section transforms."""
import numpy as np
from scipy import ndimage
from PIL import Image
import trimesh

from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill
from .accessories import _physical_mesh
from .tuck import RIM_CLEARANCE
from .tuck_openings import distance_to_wall, open_tuck, radial_limits


def section(mesh, origin, axis, frame):
    lines = trimesh.intersections.mesh_plane(mesh, axis, origin)
    return (lines-origin) @ frame


def radii(lines, rays):
    value = radial_limits(lines,rays)
    return np.where(np.isfinite(value),value,np.inf)


def inner_centres(mesh, station):
    centres = []
    for y in station:
        lines = section(mesh,[0,y,0],[0,1,0],np.eye(3)[:,[0,2]])
        if not len(lines):
            raise ValueError("The stiff accessory has no complete shaft section")
        bounds = np.quantile(lines.reshape(-1,2),[.03,.97],axis=0)
        centres.append(bounds.mean(0))
    return np.asarray(centres)


def clearance_factor(mesh, skin, axis, origins, clearance=.003, limit=1.55):
    frame = trimesh.geometry.plane_transform([0,0,0],axis)[:2,:3].T
    angles = np.linspace(0,2*np.pi,48,endpoint=False)
    rays = np.c_[np.cos(angles),np.sin(angles)]
    ratios = []
    for origin in origins:
        tube = radii(section(mesh,origin,axis,frame),rays)
        body = radii(section(skin,origin,axis,frame),rays)
        good = np.isfinite(tube) & np.isfinite(body) & (body<.105) & (tube>.007)
        if good.any():
            ratios.extend((body[good]+clearance)/tube[good])
    if len(ratios)<2*len(rays):
        raise ValueError("The shaft opening misses the anatomical centre")
    factor = max(1.,float(np.quantile(ratios,.98)))
    return min(factor,limit), factor


def shaft_profile(piece, rim, axis, side, centreline=None, bore_centres=None):
    """Sample the inner shaft over the retained seam band."""
    frame = trimesh.geometry.plane_transform([0,0,0],axis)[:2,:3].T
    centre = (np.quantile(rim@frame,[.10,.90],axis=0).mean(axis=0) if centreline is None
              else np.asarray(centreline)@frame)
    rim_y = float(np.median(rim@axis))
    levels = rim_y+np.array([-.055,-.041,-.025,-.016,-.009,-.004])
    angles = np.linspace(0,2*np.pi,64,endpoint=False)
    rays = np.c_[np.cos(angles),np.sin(angles)]
    lateral = np.broadcast_to(centre,(len(levels),2))
    if bore_centres is not None:
        heights = bore_centres@axis
        positions = bore_centres@frame
        lateral = np.column_stack([np.interp(levels,heights,column) for column in positions.T])
    limits = []
    for height,position in zip(levels,lateral):
        origin = position@frame.T+height*axis
        limits.append(radii(section(piece,origin,axis,frame),rays))
    limits = np.asarray(limits)
    valid = np.isfinite(limits)&(limits>.012)&(limits<.13)
    if valid.sum()<limits.size*.56:
        raise ValueError(f"{side}: could not measure the inner wall near its opening")
    for i in range(len(angles)):
        known = np.flatnonzero(valid[:,i])
        if len(known):
            limits[:,i] = np.interp(levels,levels[known],limits[known,i])
        else:
            limits[:,i] = np.nan
    for i,row in enumerate(limits):
        good = np.isfinite(row)
        limits[i] = np.interp(angles,angles[good],row[good],period=2*np.pi)
    safe = np.maximum(.004,limits-RIM_CLEARANCE)
    ring_centres = lateral@frame.T+levels[:,None]*axis
    radial = rays@frame.T
    for _ in range(4):
        points = ring_centres[:,None]+safe[...,None]*radial
        gap = distance_to_wall(piece,points.reshape(-1,3)).reshape(safe.shape)
        short = np.maximum(0.,RIM_CLEARANCE+.00015-gap)
        if not short.any():
            break
        safe = np.maximum(.004,safe-1.5*short)
    return {"side":side,"rim":rim_y,"rim_low":float((rim@axis).min()),
            "centre":centre.tolist(),"axis":axis.tolist(),
            "frame":frame.tolist(),"levels":levels.tolist(),"radius":limits.tolist(),
            "clearance_radius":safe.tolist(),"centres":lateral.tolist()}


def open_shoe(source, triangles, height, shin):
    """A low shoe can have an open throat without a straight shaft bore."""
    from capabilities.openends.run import FREE
    import json

    if not source or height >= .5*shin:
        return False
    path = source.with_name("openends.json")
    if not path.is_file():
        return False
    data = json.loads(path.read_text())
    return (data.get("schema")=="artpipe.openends/1" and data.get("faces")==triangles
            and data.get("was_hollow") is True and data.get("changed") is False
            and "top" in data.get("ends",[]) and data.get("free",{}).get("top",0)>=FREE)


def seats(mesh, skin, joints, kind, *, tuck_cloth=False, opening=None, lining_supports=(), source=None):
    """Seat both limbs, opening a declared capped donor after placement."""
    pieces, report, axes, origins, profiles, paint = {}, {}, {}, {}, {}, {}
    centre = np.median(skin.vertices[:,0])
    on_left = mesh.vertices[mesh.faces,0] > centre
    if np.any(on_left.any(1) != on_left.all(1)):
        raise ValueError("The placed mirror pair crosses the body centre")
    for side,member in (("left",on_left.all(1)),("right",~on_left.any(1))):
        if not member.any():
            continue
        piece = mesh.submesh([member],append=True,repair=False)
        original = piece.vertices.copy()
        source_triangles = len(piece.faces)
        physical = _physical_mesh(piece)
        if not physical.is_volume:
            raise ValueError(f"{side}: supply a consistently wound accessory solid")
        bottom,top = np.quantile(physical.vertices[:,1],[.006,.994])
        span = top-bottom
        ys = bottom+span*np.array([.18,.86])
        centre_xz = inner_centres(physical,ys)
        centres = np.column_stack((centre_xz[:,0],ys,centre_xz[:,1]))
        centreline = None
        measured_open = low_shoe = False
        if kind=="forearm":
            wrist,elbow = [np.asarray(joints[side+key]) for key in ("Hand","LowerArm")]
            axis = elbow-wrist
            length = np.linalg.norm(axis)
            axis /= length
            src = physical.vertices
            old_axis = centres[1]-centres[0]
            old_axis /= np.linalg.norm(old_axis)
            bounds = np.quantile((src-centres[0])@old_axis,[.015,.985])
            target_bottom = wrist-.005*axis
            target_length = length-.005
            rotate = trimesh.geometry.align_vectors(old_axis,axis)[:3,:3]
            relative = (piece.vertices-centres[0])@rotate.T
            longitudinal = relative@axis
            radial = relative-longitudinal[:,None]*axis
            scale = target_length/np.ptp(bounds)
            stations = (longitudinal-bounds[0])*scale
            radial *= scale
            piece.vertices = target_bottom+stations[:,None]*axis+radial
            sections = target_bottom + (target_length*np.linspace(.13,.87,9))[:,None]*axis
            factor, required = clearance_factor(_physical_mesh(piece),skin,axis,sections)
            piece.vertices = target_bottom+factor*(stations[:,None]*axis+radial)
            centreline = elbow
            title = side+" bracer"
        else:
            ankle,knee = [np.asarray(joints[side+key]) for key in ("Foot","LowerLeg")]
            measured_open = opening=="shaft" and open_shoe(source,source_triangles,span,np.linalg.norm(knee-ankle))
            axis = np.array([0.,1.,0.])
            low_shoe = measured_open or top<=ankle[1]
            if low_shoe:
                # A low throat is already seated by the calibrated pair
                # transform. Moving its top independently crushes the toe.
                factor = required = 1.
            else:
                points = piece.vertices.copy()
                levels = bottom+span*np.linspace(.41,.91,10)
                centres_xz = inner_centres(physical,levels)
                desired = ankle+(levels[:,None]-ankle[1])*(knee-ankle)/(knee[1]-ankle[1])
                # A single smooth station curve moves the shaft as a section. The
                # sole, instep and all topology are retained without Boolean cuts.
                y = points[:,1]
                native = np.column_stack([np.interp(y,levels,centres_xz[:,i]) for i in (0,1)])
                shift = np.column_stack([np.interp(y,levels,desired[:,a]-centres_xz[:,i])
                                         for i,a in enumerate((0,2))])
                taper = np.clip((y-(bottom+span*.18))/(span*.26),0.,1.)
                taper = taper*taper*(3.-2.*taper)
                piece.vertices[:,[0,2]] = points[:,[0,2]]+shift*taper[:,None]
                factor, required = clearance_factor(_physical_mesh(piece),skin,axis,desired,limit=1.12)
                centre_shaft = native+shift*taper[:,None]
                piece.vertices[:,[0,2]] = centre_shaft+(piece.vertices[:,[0,2]]-centre_shaft)*(1.+(factor-1.)*taper[:,None])
            title = side+" boot"
        # Imported UV duplicates are legal. Test the welded physical copy.
        fitted = _physical_mesh(piece)
        if not fitted.is_volume:
            raise ValueError(f"{side}: seating the source did not retain a closed outward shell")
        projection = piece.vertices@axis
        rim = projection >= np.quantile(projection,.98)-.004
        rim_points = piece.vertices[rim].copy()
        opening_report = {}
        bore_centres = None
        if measured_open:
            opening_report = {"openings":{"top":"open"},"verified_by":"openends","exterior_moved_mm":0.}
        elif opening and not low_shoe:
            bore_centre = centreline
            if bore_centre is None:
                bore_centre = np.quantile(rim_points,[.10,.90],axis=0).mean(axis=0)
            fitted_piece, lining, opening_report = open_tuck(
                piece,skin,lining_supports,axis,bore_centre,opening)
            if lining is not None:
                paint[title] = piece,lining,rim_points
                piece = fitted_piece
                bore_centres = piece.metadata.pop("bore_centres")
                fitted = _physical_mesh(piece)
                # Keep the sampled rest rim attached to its original exterior.
                from scipy.spatial import cKDTree

                _,nearest = cKDTree(piece.vertices).query(rim_points)
                rim_points = piece.vertices[np.unique(nearest)]
        piece.metadata["stack_rim"] = rim_points
        pieces[title] = piece
        axes[title] = axis
        origins[title] = original
        if tuck_cloth and not low_shoe:
            profiles[title] = shaft_profile(fitted,rim_points,axis,side,centreline,bore_centres)
        report[title] = {"low_shoe":low_shoe,"radial_scale":round(factor,4),"requested_scale":round(required,4),
                         "source_triangles":source_triangles,"fitted_triangles":len(piece.faces),
                         "target_clearance_mm":3., "capped_clearance":required>factor,
                         **opening_report}
    return pieces, report, axes, origins, profiles, paint


def image_observations(path):
    with Image.open(path) as image:
        rgba = np.asarray(image.convert("RGBA"))
    interior = ndimage.binary_erosion(rgba[...,3]>=240,iterations=2)
    return rgba[...,:3],interior


def paint_proof(parts, camera, sources, proof, material_marks):
    """Compare final image pixels to the same drawn zones instead of mesh-wide colour."""
    from .stack import lightness

    mesh = trimesh.util.concatenate(list(parts.values()))
    results = {}
    for path in sources:
        angle = path.stem.removeprefix("object_")
        image_path = proof/f"turn_{angle}.png"
        if angle not in camera["views"] or not image_path.is_file():
            continue
        drawing, safe = image_observations(path)
        if not safe.any():
            continue
        views = {name.rsplit("_",1)[0]:mark for name,mark in material_marks.items()
                 if name.endswith("_"+angle)}
        uv,depth = project(mesh.vertices,camera,camera["views"][angle])
        silhouette = fill(uv[mesh.faces],camera["image_size"],-depth[mesh.faces])[0]>=0
        with Image.open(image_path) as image:
            rendered = np.asarray(image.convert("RGB"))
        for material,mark in (views or {"whole":None}).items():
            reference = safe.copy()
            if mark:
                with Image.open(mark) as image:
                    reference &= np.asarray(image.convert("L"))>=128
            chosen = reference & silhouette
            if not chosen.any():
                continue
            before, after = lightness(drawing[chosen]), lightness(rendered[chosen])
            difference = abs(float(np.median(after)-np.median(before)))
            results.setdefault(material,{})[angle] = {
                "pixels":int(chosen.sum()), "reference_pixels":int(reference.sum()),
                "drawing_L":round(float(np.median(before)),2), "rendered_L":round(float(np.median(after)),2),
                "difference_L":round(difference,2), "median_pixel_error_L":round(float(np.median(np.abs(after-before))),2),
                "status":"pass" if difference<=6 else "retry",
            }
    return results


def boot_binding(vertices, side, joints):
    """Keep the sole rigid and blend foot to shin across the ankle, uniformly per row."""
    from .regions import anatomical_joints

    aliases = anatomical_joints({k:k for k in joints})
    foot, shin = [aliases[side+part] for part in ("Foot", "LowerLeg")]
    y = vertices[:,1] - vertices[:,1].min()
    ankle = joints[foot][1] - vertices[:,1].min()
    if ankle <= 0:
        raise ValueError("The foot joint must be above the sole")
    # Below the ankle the tread belongs to the foot. Short shoes have no shaft.
    rise = np.clip((y / ankle - .6) / 1.7, 0., 1.)
    if y.max() < 1.5 * ankle:
        rise.fill(0.)
    calf = rise * rise * (3. - 2. * rise)
    return dict(points=vertices, weights=np.column_stack((1.-calf, calf)), names=[foot, shin])
