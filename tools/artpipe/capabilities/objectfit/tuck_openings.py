"""Open capped limb accessories without remeshing the painted exterior."""
import numpy as np
from scipy.ndimage import gaussian_filter
import trimesh

from .accessories import _physical_mesh, _solid, manifold
from .tuck import ENTRY_MARGIN, RIM_CLEARANCE

MIN_WALL = .0025
END_EXTENSION = .018


def opening_states(mesh, origin, axis, start, end, mode):
    """Probe the opening from the air through the retained seam reserve."""
    offsets = np.linspace(-.003,ENTRY_MARGIN,12)
    openings = {"entry":end-offsets}
    if mode=="wrist":
        openings["exit"] = start+offsets
    return {name:"closed" if mesh.contains(origin+levels[:,None]*axis).any() else "open"
            for name,levels in openings.items()}


def radial_limits(lines, rays, *, outer=False, sleeve=False):
    """Intersect radial samples with a planar section."""
    if not len(lines):
        return np.full(len(rays),np.nan)
    start,end = lines.transpose(1,0,2)
    edge = end-start
    denominator = rays[:,None,0]*edge[None,:,1]-rays[:,None,1]*edge[None,:,0]
    valid = np.abs(denominator)>1.e-9
    denominator = np.where(valid,denominator,1.)
    distance = (start[:,0]*edge[:,1]-start[:,1]*edge[:,0])/denominator
    fraction = (start[None,:,0]*rays[:,None,1]-start[None,:,1]*rays[:,None,0])/denominator
    valid &= (distance>0.) & (fraction>=0.) & (fraction<=1.)
    fill = -np.inf if outer else np.inf
    reduce = np.max if outer else np.min
    radius = reduce(np.where(valid,distance,fill),axis=1)
    if sleeve:
        # The source may be a turned shell. Its second nearby crossing is
        # the sleeve exterior; the far flank or other limb is unrelated.
        near = valid & (distance<=radius[:,None]+.010)
        radius = np.max(np.where(near,distance,-np.inf),axis=1)
    return np.where(np.isfinite(radius),radius,np.nan)


def sections(mesh, centres, axis, frame, rays, *, outer=False, sleeve=False):
    rings = []
    for centre in centres:
        line = trimesh.intersections.mesh_plane(mesh,axis,centre)
        rings.append(radial_limits((line-centre)@frame,rays,outer=outer,sleeve=sleeve))
    return np.asarray(rings)


def bore_centre(lines):
    """Find an anatomical-axis-near point with room for a wall and a bore."""
    bounds = np.array([lines.min(axis=(0,1)),lines.max(axis=(0,1))])
    rows = np.linspace(bounds[0],bounds[1],21)
    x,y = np.meshgrid(rows[:,0],rows[:,1])
    grid = np.vstack((np.zeros((1,2)),np.c_[x.ravel(),y.ravel()]))
    start,end = lines.transpose(1,0,2)
    edge = end-start
    relative = grid[:,None]-start
    fraction = np.einsum("nki,ki->nk",relative,edge)/np.maximum((edge**2).sum(axis=1),1.e-16)
    distance = np.linalg.norm(relative-np.clip(fraction,0.,1.)[...,None]*edge,axis=2).min(axis=1)
    crosses = ((start[:,1]>grid[:,None,1])!=(end[:,1]>grid[:,None,1]))
    u = (grid[:,None,1]-start[:,1])/np.where(np.abs(edge[:,1])>1.e-10,edge[:,1],1.)
    inside = np.count_nonzero(crosses & (start[:,0]+edge[:,0]*u>grid[:,None,0]),axis=1)%2==1
    safe = np.flatnonzero(inside & (distance>=.011))
    if len(safe):
        return grid[safe[np.linalg.norm(grid[safe],axis=1).argmin()]]
    best = np.argmax(np.where(inside,distance,0.))
    return grid[best] if distance[best]>.005 else None


def seat_cutter(centres, frame, rays, radius):
    points = centres[:,None]+(radius[...,None]*rays)@frame.T
    columns = len(rays)
    grid = np.arange(radius.size).reshape(radius.shape)
    next_column = np.roll(grid,-1,axis=1)
    a,b,c,d = grid[:-1].ravel(),next_column[:-1].ravel(),grid[1:].ravel(),next_column[1:].ravel()
    points = np.vstack((points.reshape(-1,3),points[[0,-1]].mean(axis=1)))
    faces = np.vstack((np.c_[a,b,c],np.c_[b,d,c],
                       np.c_[grid[0],next_column[0],np.full(columns,len(points)-2)],
                       np.c_[next_column[-1],grid[-1],np.full(columns,len(points)-1)]))
    cutter = trimesh.Trimesh(points,faces,process=False)
    cutter.fix_normals()
    return cutter


def local_support(mesh, bounds):
    """Keep all support triangles that can affect a section near the accessory."""
    triangles = mesh.triangles
    use = ((triangles.max(axis=1)>=bounds[0]) & (triangles.min(axis=1)<=bounds[1])).all(axis=1)
    return mesh.submesh([use],append=True,repair=False) if use.any() else None


def distance_to_wall(mesh, points):
    return np.concatenate([trimesh.proximity.closest_point(mesh,points[first:first+384])[1]
                           for first in range(0,len(points),384)])


def open_tuck(piece, skin, clothing, axis, centreline, mode):
    """Cut a shaft/cuff bore from the placed solid; leave open donors as supplied."""
    physical = _physical_mesh(piece)
    frame = trimesh.geometry.plane_transform([0,0,0],axis)[:2,:3].T
    origin = (centreline@frame)@frame.T
    along = physical.vertices@axis
    start,end = along.min(),along.max()
    original = opening_states(physical,origin,axis,start,end,mode)
    if all(state=="open" for state in original.values()):
        return piece, None, {"openings":original,"exterior_moved_mm":0.}

    angles = np.linspace(0.,2*np.pi,72,endpoint=False)
    rays = np.c_[np.cos(angles),np.sin(angles)]
    # Take the side wall from just inside both ends; a cap belongs to the
    # material being removed and must not narrow the tunnel at the mouth.
    wall_start = start+min(.014,.12*(end-start))
    wall_end = end-min(ENTRY_MARGIN+.005,.18*(end-start))
    stations = np.linspace(wall_start,wall_end,max(12,round((wall_end-wall_start)/.005)))
    centres, outer, used = [], [], []
    for station in stations:
        centre = origin+axis*station
        section = (trimesh.intersections.mesh_plane(physical,axis,centre)-centre)@frame
        if not len(section):
            continue
        shifted = bore_centre(section)
        if shifted is None:
            continue
        rim = radial_limits(section-shifted,rays)
        if not np.isfinite(rim).all() or np.min(rim)<MIN_WALL+.004:
            continue
        centres.append(centre+shifted@frame.T)
        outer.append(rim)
        used.append(station)
    if len(used)<.65*len(stations):
        raise ValueError("The declared opening cannot carry a bore with a 2.5 mm wall")
    centres,outer,stations = map(np.asarray,(centres,outer,used))
    bounds = physical.bounds+np.array([[-.045],[.045]])
    support = local_support(skin,bounds)
    if support is None:
        raise ValueError("The declared axis misses the dressed limb")
    desired = sections(support,centres,axis,frame,rays)
    nearby = np.minimum(outer+.045,.125)
    desired = np.where(desired<=nearby,desired,np.nan)
    for garment in clothing:
        support = local_support(garment,bounds)
        if support is not None:
            sleeve = sections(support,centres,axis,frame,rays,sleeve=True)
            desired = np.fmax(desired,np.where(sleeve<=nearby,sleeve,np.nan))
    if not np.isfinite(desired).any():
        raise ValueError("The declared axis misses the dressed limb")
    wall = outer-MIN_WALL
    requested = np.where(np.isfinite(desired),desired+RIM_CLEARANCE,wall)
    radius = np.minimum(requested,wall)
    radius = np.minimum(gaussian_filter(radius,(1.1,1.4),mode=("nearest","wrap")),wall)

    # The cap is precisely the material that will be removed. Exclude its
    # end-facing facets from the wall-thickness check, preserving the flare.
    face_station = physical.triangles_center@axis
    normal_axis = physical.face_normals@axis
    entry_cap = (normal_axis>.50) & (face_station>end-.24*(end-start))
    exit_cap = (normal_axis<-.50) & (face_station<start+.16*(end-start))
    side_wall = physical.submesh([~(entry_cap|exit_cap)],append=True,repair=False)
    # Protect the real side wall in 3D as well as in the sampled radial section.
    radial = rays@frame.T
    probes = centres[:,None]+radius[...,None]*radial
    gap = distance_to_wall(side_wall,probes.reshape(-1,3)).reshape(radius.shape)
    for _ in range(6):
        short = np.maximum(0.,MIN_WALL+.00085-gap)
        if not short.any():
            break
        radius = np.minimum(radius-short*1.45,wall)
        if radius.min()<.004:
            raise ValueError("Opening the piece would violate the minimum side wall")
        probes = centres[:,None]+radius[...,None]*radial
        gap = distance_to_wall(side_wall,probes.reshape(-1,3)).reshape(radius.shape)
    if (gap<MIN_WALL).any():
        raise ValueError("The side wall at the sampled cuff sections is thinner than 2.5 mm")

    first = start-END_EXTENSION if mode=="wrist" else start+max(.009,(end-start)*.19)
    if first>=stations[0] and mode=="shaft":
        use = stations>first
        stations,radius,centres,requested = stations[use],radius[use],centres[use],requested[use]
    bottom = centres[0]+(first-stations[0])*axis
    top = centres[-1]+(end+END_EXTENSION-stations[-1])*axis
    cutter = seat_cutter(np.vstack((bottom,centres,top)),frame,rays,
                         np.vstack((radius[0],radius,radius[-1])))
    engine = manifold()
    donor = _solid(engine,physical,"Limb accessory")
    cavity = _solid(engine,cutter,"Dressed limb envelope")
    raw = (donor-cavity).to_mesh64()
    result = trimesh.Trimesh(raw.vert_properties[:,:3].copy(),raw.tri_verts.copy(),process=False)
    if not result.is_volume:
        raise ValueError("Opening the piece did not produce a closed wall")
    lining = np.zeros(len(result.faces),bool)
    for left,right,owner in zip(raw.run_index,raw.run_index[1:],raw.run_original_id):
        lining[left//3:right//3] = owner != donor.original_id()
    entry = centres[-1]+(end-stations[-1])*axis
    entry_probe = entry+np.linspace(-ENTRY_MARGIN,.004,16)[:,None]*axis
    if mode=="wrist":
        exit = centres[0]+(start-stations[0])*axis
        exit_probe = exit+np.linspace(-.004,ENTRY_MARGIN,16)[:,None]*axis
    else:
        exit_probe = np.empty((0,3))
    if result.contains(np.vstack((entry_probe,centres,exit_probe))).any():
        raise ValueError("The fitted limb cavity did not reach its declared opening")
    lining_samples = result.triangles_center[lining]
    h = lining_samples@axis
    core = lining_samples[(h>stations[0]+.003)&(h<stations[-1]-.003)]
    thickness = min(gap.min(),distance_to_wall(side_wall,core).min()) if len(core) else gap.min()
    if thickness<MIN_WALL-.00002:
        raise ValueError(f"The sampled side wall after cutting is only {1000*thickness:.2f} mm")
    neighbours = result.face_adjacency
    at_join = neighbours[lining[neighbours[:,0]]!=lining[neighbours[:,1]]].ravel()
    outer_ring = at_join[~lining[at_join]]
    outward = result.face_normals[outer_ring]@axis
    collar_at = result.triangles_center[outer_ring]@axis
    rim_top = (outward>.45) & (collar_at>end-.020)
    if mode=="wrist":
        rim_top |= (outward<-.45) & (collar_at<start+.020)
    lining[outer_ring[rim_top]] = True
    report = {"openings":{key:"opened" if state=="closed" else "open" for key,state in original.items()},
              "exterior_moved_mm":0., "minimum_sampled_side_wall_mm":round(1000*thickness,3),
              "lining_faces":int(lining.sum()),
              "radial_sleeve_inset_max_mm":round(1000*float(np.max(np.maximum(0.,requested-radius))),2)}
    result.metadata["bore_centres"] = centres
    return result,lining,report


def write_tuck_appearance(path, mesh, exterior, lining, rim):
    """Retain the original corner paint on cut exterior triangles."""
    from PIL import Image
    from scipy.spatial import cKDTree

    path.parent.mkdir(parents=True,exist_ok=True)
    old_triangles = exterior.triangles
    old_centres = old_triangles.mean(axis=1)
    surface = mesh.triangles[~lining]
    distance,face = cKDTree(old_centres).query(surface.mean(axis=1))
    missing = np.flatnonzero(distance>.0000002)
    for first in range(0,len(missing),750):
        rows = missing[first:first+750]
        _,distance,indices = trimesh.proximity.closest_point(exterior,surface[rows].mean(axis=1))
        if distance.max(initial=0.)>.00001:
            raise ValueError("The opening changed a painted exterior triangle")
        face[rows] = indices

    corners = surface.reshape(-1,3)
    indices = np.repeat(face,3)
    weights = trimesh.triangles.points_to_barycentric(old_triangles[indices],corners)
    painted = trimesh.Trimesh(corners,np.arange(len(corners)).reshape(-1,3),process=False)
    appearance = exterior.visual
    uv = getattr(appearance,"uv",None)
    colours = appearance.to_color() if hasattr(appearance,"to_color") else appearance
    if uv is not None:
        mapped = (uv[exterior.faces[indices]]*weights[...,None]).sum(axis=1)
        painted.visual = trimesh.visual.TextureVisuals(uv=mapped,material=appearance.material.copy())
    elif colours.defined:
        field = colours.vertex_colors[exterior.faces[indices]]
        painted.visual.vertex_colors = np.rint((field*weights[...,None]).sum(axis=1)).clip(0,255).astype(np.uint8)
    inside = mesh.submesh([lining],append=True,repair=False)
    if colours.defined:
        ids = cKDTree(exterior.vertices).query(rim)[1]
        rgb = np.median(colours.vertex_colors[ids,:3],axis=0)
    else:
        rgb = np.full(3,128.)
    tile = Image.new("RGB",(4,4),tuple(np.rint(rgb*.75).astype(int)))
    material = trimesh.visual.material.PBRMaterial(name="Opening lining",baseColorTexture=tile,
                                                 roughnessFactor=.9,metallicFactor=0.)
    inside.visual = trimesh.visual.TextureVisuals(
        uv=np.full((len(inside.vertices),2),.5),material=material)
    scene = trimesh.Scene()
    scene.add_geometry(painted,node_name="Opening exterior")
    scene.add_geometry(inside,node_name="Opening lining")
    scene.export(path)
