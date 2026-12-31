"""Read a band that is already seated on the dressed figure."""
import numpy as np
from scipy.spatial import cKDTree
import trimesh



def fitted_band(path, name, line, *, distances=None):
    """Load an already seated band, retaining its named pieces and authored skin."""
    import glbcheck
    from .inpaint import donor

    document, blob, _ = glbcheck._parse_glb_container(path)
    scene = trimesh.load(path,force="scene",process=False)
    skinned = {n.get("name") for n in document["nodes"] if "skin" in n}
    pieces, weights = {}, {}
    for node in scene.graph.nodes_geometry:
        transform, geometry = scene.graph[node]
        label = node if node==name or node.startswith((name+" ",name+".")) else name+" "+node
        mesh = scene.geometry[geometry].copy()
        mesh.apply_transform(transform)
        pieces[label] = mesh
        if node in skinned:
            body, influence, joints = donor(document,blob,node)
            weights[label] = (body.vertices,influence,joints)
    if not pieces:
        raise ValueError(f"{name}: the seated object has no named mesh")
    rails = {}
    for trace in sorted(line.get("surface_paths",[]),key=lambda row:row["order"]):
        points = np.asarray(trace["points"],dtype=float)
        candidates = {label:mesh for label,mesh in pieces.items() if label not in rails}
        if not candidates or points.ndim != 2 or points.shape[1] != 3 or len(points)<3:
            raise ValueError(f"{name}: invalid route for a seated strip")
        label = min(candidates,key=lambda k:np.median(cKDTree(candidates[k].vertices).query(points)[0]))
        # Paths describe the centre of a solid, not its outer vertices.
        # Record real skin samples before checking export and posed lengths.
        vertices = pieces[label].vertices
        distance, indices = cKDTree(vertices).query(points)
        if distances is not None:
            distances[label] = dict(max_mm=round(float(distance.max())*1000,3),
                                    station=int(distance.argmax()), limit_mm=15,
                                    passes=bool(distance.max() <= .015))
        rails[label] = (vertices[indices],bool(trace["closed"]))
    mounts = {}
    for label, mesh in pieces.items():
        if label in rails or label in weights:
            continue
        if not rails:
            raise ValueError(f"{name}: an unbound seated band needs its surface routes")
        centre = np.asarray(mesh.centroid)
        rail = min(rails,key=lambda k:np.linalg.norm(rails[k][0]-centre,axis=1).min())
        points = rails[rail][0]
        mounts[label] = {"band":rail,"point":points[np.linalg.norm(points-centre,axis=1).argmin()].tolist()}
    return pieces, rails, weights, mounts
