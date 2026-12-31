"""Re-seat recorded mounts on their fitted supports after pressing."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import trimesh

from ..skin_shell import unit
from .stiff_collar import closest_support


@dataclass
class Seat:
    mesh: trimesh.Trimesh
    rail: np.ndarray | None
    report: dict


def support_coordinates(points, surfaces):
    """Find the recorded support and corresponding point on its pressed surface."""
    old = np.zeros_like(points)
    new = np.zeros_like(points)
    before_normal = np.zeros_like(points)
    after_normal = np.zeros_like(points)
    best = np.full(len(points),np.inf)
    contact_names = np.full(len(points),"",dtype=object)
    for name,(before,after) in surfaces.items():
        origin,distance,faces = closest_support(before,points)
        use = distance<best
        if not use.any():
            continue
        nearest = origin[use]
        face = faces[use]
        if np.array_equal(before.faces,after.faces):
            weights = trimesh.triangles.points_to_barycentric(before.triangles[face],nearest)
            target = (after.triangles[face]*weights[:,:,None]).sum(axis=1)
            new_normal = after.face_normals[face]
        else:
            target,_,new_faces = closest_support(after,nearest)
            new_normal = after.face_normals[new_faces]
        old[use],new[use] = nearest,target
        before_normal[use],after_normal[use] = before.face_normals[face],new_normal
        best[use],contact_names[use] = distance[use],name
    return old,new,before_normal,after_normal,contact_names


def reseat_rigid(mesh, surfaces, record):
    points = np.asarray(mesh.vertices)
    anchor = np.asarray(record.get("anchor",points.mean(axis=0)))[None]
    before,after,old_normal,normal,names = support_coordinates(anchor,surfaces)
    old_normal,normal = old_normal[0],normal[0]
    if (anchor[0]-before[0])@old_normal<0.:
        old_normal,normal = -old_normal,-normal
    rotation = trimesh.geometry.align_vectors(old_normal,normal)[:3,:3]
    if record.get("upright"):
        up = np.array([0.,1.,0.])
        before_horizontal = old_normal-up*(old_normal@up)
        after_horizontal = normal-up*(normal@up)
        if min(np.linalg.norm(before_horizontal),np.linalg.norm(after_horizontal))>.1:
            heading = np.arctan2(np.cross(before_horizontal,after_horizontal)@up,
                                 before_horizontal@after_horizontal)
            yaw = trimesh.transformations.rotation_matrix(heading,up)[:3,:3]
            pitch_axis = unit(np.cross(after_horizontal,up))
            before_pitch = np.arcsin(np.clip(old_normal@up,-1.,1.))
            after_pitch = np.arcsin(np.clip(normal@up,-1.,1.))
            pitch = trimesh.transformations.rotation_matrix(after_pitch-before_pitch,pitch_axis)[:3,:3]
            rotation = pitch@yaw
        else:
            rotation = np.eye(3)
    relative = (points-anchor[0])@rotation.T
    contact_depth = (relative@normal).min()
    clearance = record.get("clearance",.0025)
    target = after[0]+(clearance-contact_depth)*normal
    # Check the real mounting patch after the orientation change. Use the
    # back vertices so thick decorative relief cannot choose the contact.
    back = relative[(relative@normal)-contact_depth<.010]
    patch = surfaces[names[0]][1]
    for _ in range(2):
        points = target+back
        contact,_,face = closest_support(patch,points)
        normals = patch.face_normals[face]
        rate = normals@normal
        suitable = abs(rate)>.45
        if not suitable.any():
            break
        normal_gap = np.einsum("ij,ij->i",points-contact,normals)*np.sign(rate)
        correction = np.max((clearance-normal_gap[suitable])/abs(rate[suitable]))
        if abs(correction)<.00015:
            break
        target += normal*np.clip(correction,-.008,.008)
    mounted = mesh.copy()
    mounted.vertices = target+relative
    offset = target-rotation@anchor[0]
    return Seat(mounted,None,{"supports":[str(names[0])],"rotation":rotation.tolist(),
                              "translation":offset.tolist(),
                              "mount_shift_mm":round(float(np.linalg.norm(target-anchor[0]))*1000.,2)})


def reseat_band(mesh, surfaces, record):
    """Move transverse sections along the support without changing their height."""
    rail = np.asarray(record["rail"],dtype=float)
    points = np.asarray(mesh.vertices)
    _,stations = cKDTree(rail).query(points)
    before,after,old_normal,normal,names = support_coordinates(rail,surfaces)
    bounds = np.vstack([surface[0].bounds for surface in surfaces.values()])
    axis = np.asarray(record.get("axis",(bounds.min(axis=0)+bounds.max(axis=0))*.5))
    radial = rail-axis
    radial[:,1] = 0.
    winding = np.einsum("ij,ij->i",unit(radial),old_normal)
    above = np.einsum("ij,ij->i",rail-before,old_normal)
    signs = np.where(np.where(abs(winding)>.20,winding,above)<0.,-1.,1.)
    old_normal *= signs[:,None]
    normal *= signs[:,None]
    horizontal = normal.copy()
    horizontal[:,1] = 0.
    horizontal = unit(horizontal)
    direction = np.einsum("ij,ij->i",horizontal,normal)
    section_depth = np.einsum("ij,ij->i",points-rail[stations],normal[stations])
    inner = np.full(len(rail),np.inf)
    np.minimum.at(inner,stations,section_depth)
    occupied = np.isfinite(inner)
    inner = np.interp(np.arange(len(inner)),np.flatnonzero(occupied),inner[occupied])
    gap = np.einsum("ij,ij->i",rail-after,normal)+inner
    clearance = record.get("clearance",.003)
    # Elastic sections for a horizontal rail cannot resolve a near-vertical
    # contact without changing height. Leave those stations at their height.
    active = (direction>.35)&np.isin(names,record.get("seating_supports",list(surfaces)))
    move = np.divide(clearance-gap,direction,out=np.zeros_like(gap),where=active)
    limit = record.get("max_travel",.060)
    move = np.clip(move,-limit,limit)
    # Smooth distance along each strip, preserving the required lower bound.
    median_step = max(.001,float(np.median(np.linalg.norm(np.diff(rail,axis=0),axis=1))))
    fair = gaussian_filter1d(move,.007/median_step,mode="nearest")
    move = np.where(active,np.maximum(move,fair),0.)
    shift = move[:,None]*horizontal
    mounted = mesh.copy()
    mounted.vertices = points+shift[stations]
    fitted_rail = rail+shift
    return Seat(mounted,fitted_rail,{"supports":sorted(set(names.tolist())),
                                    "maximum_shift_mm":round(float(abs(move).max(initial=0.))*1000.,2),
                                    "steep_stations":int((~active).sum())})


def order_band_gap(mesh, support, rail, stations, *, axis, clearance=.003, reach=.045):
    """Separate an overlapping band from its support at the existing rail heights."""
    vertices = np.asarray(mesh.vertices)
    rail = np.asarray(rail)
    _, nearest = cKDTree(rail).query(vertices)
    use = np.flatnonzero(np.asarray(stations)[nearest])
    axis = np.asarray(axis,dtype=float)
    direction = rail-axis
    direction[:,1] = 0.
    direction = unit(direction)
    accumulated = np.zeros(len(rail))
    for start in range(0,len(use),96):
        ids = use[start:start+96]
        outward = direction[nearest[ids]]
        origins = vertices[ids]-reach*outward
        locations,rays,triangles = support.ray.intersects_location(origins,outward,multiple_hits=True)
        if not len(rays):
            continue
        station = np.einsum("ij,ij->i",locations-vertices[ids[rays]],outward[rays])
        facing = np.einsum("ij,ij->i",support.face_normals[triangles],outward[rays])
        valid = (abs(station)<=reach)&(facing>.30)
        distance = np.maximum(0.,station[valid]+clearance/np.maximum(.35,facing[valid]))
        np.maximum.at(accumulated,nearest[ids[rays[valid]]],distance)
    width = max(.001,float(np.median(np.linalg.norm(np.diff(rail,axis=0),axis=1))))
    fair = gaussian_filter1d(accumulated,.009/width,mode="nearest")
    move = np.maximum(accumulated,fair)[:,None]*direction
    fitted = mesh.copy()
    fitted.vertices = vertices+move[nearest]
    return Seat(fitted,rail+move,{"maximum_ordering_move_mm":round(float(np.linalg.norm(move,axis=1).max(initial=0.))*1000.,2),
                                 "clearance_mm":round(clearance*1000.,2)})


def reseat_supported(pieces, supports, records):
    """Seat rigid mounts and bands from their recorded support graph.

    Support meshes are pairs of original and pressed surfaces. A supported
    piece can itself support another record, such as a fitting on a band.
    """
    available = dict(supports)
    pending = dict(records)
    results = {}
    while pending:
        ready = [name for name,record in pending.items()
                 if all(s in available and s not in pending for s in record["supports"])]
        if not ready:
            raise ValueError("The recorded supports contain a cycle or an unavailable surface")
        for name in ready:
            record = pending.pop(name)
            under = {s:available[s] for s in record["supports"]}
            if not under:
                raise ValueError("A seated piece needs a recorded support")
            if record["kind"]=="rigid":
                seat = reseat_rigid(pieces[name],under,record)
            elif record["kind"]=="band":
                ordered = record.get("ordered_support")
                if ordered:
                    surface = under[ordered][1]
                    rail = record["rail"]
                    stations = record.get("ordered_stations",np.ones(len(rail),dtype=bool))
                    axis = record.get("axis",surface.bounds.mean(axis=0))
                    seat = order_band_gap(pieces[name],surface,rail,stations,axis=axis,
                                          clearance=record.get("clearance",.003))
                    seat.report["supports"] = [ordered]
                else:
                    seat = reseat_band(pieces[name],under,record)
            else:
                raise ValueError("A seated piece must be rigid or a band")
            available[name] = pieces[name],seat.mesh
            results[name] = seat
    return results
