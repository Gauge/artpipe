"""Rest-shape relief for skin enclosed by rigid card solids. All inputs are metres."""
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from capabilities.garmentextract.fit import signed_surface
from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill

AIR = .001
MAX_PRESS = .005
RIM = .030


def covered(points, mesh, camera):
    """Only vertices under the solid's silhouette in every view can move."""
    keep = np.ones(len(points), bool)
    views = camera.get("views", {})
    if not all(str(a) in views or f"{a:03}" in views for a in (0,90,180,270)):
        return np.zeros_like(keep)
    for view in views.values():
        xy = project(mesh.vertices, camera, view)[0]
        origin = np.floor(xy.min(0)).astype(int) - 1
        xy -= origin
        size = np.ceil(xy.max(0)).astype(int) + 2
        if size.max() > 4096:
            return np.zeros_like(keep)
        face = fill(xy[mesh.faces], tuple(size))[0]
        uv = np.rint(project(points, camera, view)[0] - origin).astype(int)
        valid = ((uv >= 0) & (uv < size)).all(1)
        keep &= valid
        keep[valid] &= face[uv[valid,1], uv[valid,0]] >= 0
    return keep


def _contacts(skin, samples, faces):
    triangles = skin.triangles[faces].reshape(-1,3,3)
    nearest = trimesh.triangles.closest_point(triangles, np.repeat(samples,faces.shape[1],0))
    vectors = samples[:,None] - nearest.reshape(len(samples),-1,3)
    distances = np.linalg.norm(vectors,axis=2)
    k = distances.argmin(1)
    rows = np.arange(len(samples))
    face = faces[rows,k]
    gap = distances[rows,k] * np.sign((vectors[rows,k]*skin.face_normals[face]).sum(1))
    return face, gap


def relief(body, pieces, camera, protected=None):
    """Return source positions and deltas. Never alter the rig or move a visible rim."""
    source = np.asarray(body.vertices)
    normals = body.vertex_normals.copy()
    push = np.zeros(len(source))
    report = {}
    for label, (mesh, axis, lower_open) in pieces.items():
        axis = np.asarray(axis, float)
        axis = axis / np.linalg.norm(axis)
        height = mesh.vertices @ axis
        level = source @ axis
        inside = ((source >= mesh.bounds[0]) & (source <= mesh.bounds[1])).all(1)
        inside &= level <= height.max() - RIM
        if lower_open:
            inside &= level >= height.min() + RIM
        if protected is not None:
            inside &= ~protected
        selected = np.flatnonzero(inside)
        if not len(selected):
            continue
        selected = selected[covered(source[selected], mesh, camera)]
        allowed = np.zeros(len(source), bool)
        allowed[selected] = True
        # Sample the solid against the body, including contacts inside large
        # skin triangles. A hollow wall is not a signed volume of the wearer.
        samples = np.vstack((mesh.vertices, mesh.triangles_center))
        before = push.copy()
        skin = trimesh.Trimesh(source - normals * push[:,None], body.faces, process=False)
        gaps, _ = signed_surface(skin, samples)
        samples = samples[gaps < AIR]
        if not len(samples):
            continue
        tree = cKDTree(skin.triangles_center)
        faces = tree.query(samples, k=min(24,len(skin.faces)))[1].reshape(len(samples),-1)
        gap = gaps[gaps < AIR]
        for iteration in range(12):
            if iteration:
                skin = trimesh.Trimesh(source - normals * push[:,None], body.faces, process=False)
            contacts = [_contacts(skin, samples[k:k+2048], faces[k:k+2048])
                        for k in range(0, len(samples), 2048)]
            face, gap = (np.concatenate(values) for values in zip(*contacts))
            ids = skin.faces[face]
            need = AIR + .00002 - gap
            if iteration == 0:
                report[label] = {"max_penetration_mm":float(max(0,-gap.min())*1000),
                                 "body_review":bool(gap.min() < -MAX_PRESS)}
            if iteration == 11 or (iteration >= 3 and report[label]["body_review"]) or need.max() <= .00001:
                break
            # Overlapping pieces share one budget. Never sum multiple hits.
            change = np.zeros_like(push)
            np.maximum.at(change,ids,need[:,None])
            # Accumulate corrections along contact normals. At corners
            # a purely radial push can miss the target even at the cap.
            if iteration:
                rows, cols = np.where((change[ids] == need[:,None]) & (need[:,None] > 0))
                vertices = ids[rows,cols]
                active = allowed[vertices]
                v = vertices[active]
                delta = (normals[v] * push[v,None] +
                         skin.face_normals[face[rows[active]]] * need[rows[active],None]*2)
                normals[v] = trimesh.util.unitize(delta)
            push[allowed] = np.minimum(MAX_PRESS, push[allowed]+change[allowed])
            if not np.any(allowed & (change > 0)):
                break
        if len(samples):
            report[label].update(moved=int(np.sum(push>before)), minimum_gap_mm=float(gap.min()*1000),
                                 residual_mm=float(max(0,-gap.min())*1000),
                                 max_move_mm=float(push.max()*1000))
    moved = push > 0
    return np.c_[source[moved], -normals[moved]*push[moved,None]], report


def prepare(body, marks, objects, results, baked, delta, excluded):
    """Collect independent card transforms only after all layers have seats."""
    camera = marks["camera"]
    pieces = {}
    for item in objects:
        if not item.get("card_solid") or item.get("surface_mount") or item.get("body_press_mm") is not None:
            continue
        row = results[item["name"]]
        transforms = row.get("transform")
        for label in row.get("rigid_checks", {}):
            hand = label.rsplit(" ",1)[-1]
            matrix = transforms.get(hand) if isinstance(transforms,dict) else transforms
            if matrix is not None and label in baked:
                pieces[label] = baked[label], np.asarray(matrix)[:3,1], item["kind"] != "foot"
    if not pieces or not camera.get("views"):
        return {}
    protected = excluded.copy()
    for angle, keep in marks.get("body_keep", {}).items():
        xy = project(body.vertices, camera, camera["views"][angle])[0]
        x,y = np.floor(xy).astype(int).T
        valid = (x>=0)&(y>=0)&(x<keep.shape[1])&(y<keep.shape[0])
        protected[valid] |= keep[y[valid], x[valid]]
    moves, summary = relief(body, pieces, camera, protected)
    if len(moves):
        # Reuse the stack's bind-space press, including shape keys and UV duplicates.
        distance, index = cKDTree(moves[:,:3]).query(body.vertices)
        use = distance < 1e-7
        use &= np.linalg.norm(delta,axis=1) < np.linalg.norm(moves[index,3:],axis=1)
        delta[use] = moves[index[use],3:]
    return summary
