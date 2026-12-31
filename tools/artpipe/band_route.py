"""Route constant-width open bands between registered attachment marks."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import trimesh

from band_surface import project, unit


def anchor(mesh, camera, mark, misses=None):
    """Pick the closest visible triangle at a measured image position."""
    xy, depth, scale = project(mesh.vertices, camera, mark["view"])
    target = np.asarray(mark["xy"],float)
    if target.shape != (2,) or not np.isfinite(target).all():
        raise ValueError("Record a two-coordinate band end on its support and rerun.")
    tri = xy[mesh.faces]
    candidates = np.flatnonzero(((tri.min(1)<=target)&(target<=tri.max(1))).all(1))
    if len(candidates):
        ids = mesh.faces[candidates]
        projected = np.dstack((tri[candidates],np.zeros((len(ids),3))))
        valid = np.abs(trimesh.triangles.normals(projected)[1])
        ids = ids[valid]
        if len(ids):
            bary = trimesh.triangles.points_to_barycentric(projected[valid],np.tile([*target,0.],(len(ids),1)))
            hits = (bary>=-1e-6).all(1)
            if hits.any():
                ids = ids[hits]
                weights = bary[hits]/depth[ids]
                best = weights.sum(1).argmax()
                w = weights[best]/weights[best].sum()
                return w@mesh.vertices[ids[best]],float(w@scale[ids[best]])
    # A mark at the very edge can fall between the last face and the pixel centre.
    distance = np.linalg.norm(xy-target,axis=1)
    if distance.min()>1.5 and misses is not None:
        misses.append(dict(view=mark["view"],xy=mark["xy"],offset_px=round(float(distance.min()),2)))
    elif distance.min()>1.5:
        raise ValueError(f"Band end misses its support by {distance.min():.1f} px. Register the endpoint and rerun.")
    picked = int(distance.argmin())
    return mesh.vertices[picked].copy(),float(scale[picked])


class Surface:
    """A path travels on the selected connected component, including limbs."""
    def __init__(self, mesh):
        self.mesh = mesh.copy()
        self.mesh.merge_vertices(merge_tex=True,merge_norm=True)
        self.tree = cKDTree(self.mesh.vertices)
        edges = self.mesh.edges_unique
        self.graph = csr_matrix((self.mesh.edges_unique_length,edges.T),shape=(len(self.mesh.vertices),)*2)

    def between(self, start, stop):
        a,b = self.tree.query([start,stop])[1]
        if a==b:
            return np.stack([start,stop])
        distance,previous = dijkstra(self.graph,directed=False,indices=a,return_predecessors=True)
        if not np.isfinite(distance[b]):
            raise ValueError("The two band marks are disconnected. Select one continuous support and rerun.")
        path = [b]
        while path[-1]!=a:
            path.append(previous[path[-1]])
        return self.mesh.vertices[path[::-1]]

    def sample(self, path):
        distance, ids = self.tree.query(path,k=min(8,len(self.mesh.vertices)))
        normals = self.mesh.vertex_normals[ids]
        weights = 1/np.maximum(distance,1.e-8)**2
        weights /= weights.sum(-1,keepdims=True)
        normal = unit((weights[...,None]*normals).sum(-2))
        delta = path-(weights[...,None]*self.mesh.vertices[ids]).sum(-2)
        return (delta*normal).sum(-1),normal

    def snap(self,path):
        d,n = self.sample(path)
        # Leave 1 mm for the woven face to clear the supporting triangles.
        return path+(.001-d)[...,None]*n

    def conform(self,sites,regular=False):
        return sites


def route(surface, marks, width, overlaps):
    if len(marks)<2 or not np.isfinite(width) or width<=0:
        raise ValueError("Supply two band ends and a positive measured width, then rerun.")
    if len(overlaps)!=2 or not np.isfinite(overlaps).all() or min(overlaps)<0:
        raise ValueError("Record a nonnegative overlap at each end and rerun.")
    chain = np.vstack([surface.between(a,b) for a,b in zip(marks,marks[1:])])
    length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(chain,axis=0),axis=1))]
    if length[-1]<1e-6:
        raise ValueError("The two ends coincide. Add an intermediate mark for the course and rerun.")
    count = max(8,int(np.ceil(length[-1]*5/width))+1) | 1
    stations = np.linspace(0,length[-1],count)
    path = np.stack([np.interp(stations,length,axis) for axis in chain.T],axis=1)
    # Average the triangle-edge detours across one band width, then follow
    # the support normal rather than the jagged walk on individual edges.
    sigma = max(1.,width/(stations[1]-stations[0])*.65)
    path = surface.snap(gaussian_filter1d(path,sigma,axis=0,mode="nearest"))
    path = gaussian_filter1d(path,.45*sigma,axis=0,mode="nearest")
    for way,mark,overlap in [(1,marks[0],overlaps[0]),(-1,marks[-1],overlaps[1])]:
        strip = path[::way]
        tip = mark+overlap*unit(strip[0]-strip[1])
        mix = np.clip(1-stations/min(2*width,length[-1]/2),0,1)
        strip += (tip-strip[0])*(mix**2*(3-2*mix))[:,None]
    return path


def ring(surface,point,width):
    """Trace a horizontal cross section through the rear mark, excluding separate limbs."""
    loops = surface.mesh.section(plane_origin=point,plane_normal=[0,1,0])
    if loops is None:
        raise ValueError("The measured ring misses the support. Check the support view and rerun.")
    candidates = [path for path in loops.discrete if len(path)>3 and np.allclose(path[0],path[-1])]
    if not candidates:
        raise ValueError("No closed section at this height. Supply the continuous support and rerun.")
    loop = min(candidates,key=lambda p:np.linalg.norm(p-point,axis=1).min())
    from scipy.spatial import ConvexHull
    hull = ConvexHull(loop[:,[0,2]])
    loop = loop[np.r_[hull.vertices,hull.vertices[0]]]
    distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(loop,axis=0),axis=1))]
    count = max(72,int(np.ceil(distance[-1]*4/width))) | 1
    path = np.column_stack([np.interp(np.arange(count)*distance[-1]/count,distance,v) for v in loop.T])
    normal = unit(np.cross(np.roll(path,-1,0)-np.roll(path,1,0),[0.,1.,0.]))
    normal *= np.sign(np.median(((path-path.mean(0))*normal).sum(1)))
    return gaussian_filter1d(path,1.5,axis=0,mode="wrap")+.0015*normal


def solid(surface, path, width, over=None, *, closed=False):
    from band_build import ribbon
    mesh, uv, _ = ribbon(surface,path,width,closed,over,trim_loop=False)
    # Tangent-plane snapping can shorten a cross section. Preserve the drawn
    # width and both end centres, including a sewn overlap on another mesh.
    rows = mesh.vertices.reshape(len(path),28,3)
    for row in (rows[:,:14],rows[:,14:]):
        axis = row[:,-1]-row[:,0]
        span = np.linalg.norm(axis,axis=1)
        if np.any(span<1.e-8):
            raise ValueError("Band width collapsed. Move the guide clear of the surface fold and rerun.")
        row += ((width/span-1)[:,None]*axis)[:,None]*np.linspace(-.5,.5,14)[None,:,None]
    for way in (() if closed else (1,-1)):
        offset = path[::way][0]-rows[::way][0].mean(0)
        distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[::way],axis=0),axis=1))]
        mix = np.clip(1-distance/min(2*width,distance[-1]/2),0,1)
        rows[::way] += offset*(mix**2*(3-2*mix))[:,None,None]
    if not closed:
        uv[:,0] = np.repeat(np.linspace(0,1,len(path)),28)
    return mesh,uv
