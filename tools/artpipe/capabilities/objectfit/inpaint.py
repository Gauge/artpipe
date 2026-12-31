"""Sparse weight inpainting on a position-welded garment mesh.

Independent implementation of the confidence and inpainting stages in
Abdrashitov et al., SIGGRAPH Asia 2023, doi:10.1145/3610543.3626180.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import trimesh

import glbcheck

from .regions import JointNames


def donor(document, blob, name):
    nodes = document["nodes"]
    selected = [(i, n) for i, n in enumerate(nodes) if "skin" in n and n.get("name") == name]
    if len(selected) != 1:
        raise ValueError("Select one skinned body node before inpainting clothing weights")
    index, node = selected[0]
    joint_ids = document["skins"][node["skin"]]["joints"]
    parents = {child: i for i, parent in enumerate(nodes) for child in parent.get("children", [])}
    names = JointNames([nodes[i]["name"] for i in joint_ids],
                       {nodes[child]["name"]: nodes[parent]["name"] for child,parent in parents.items()
                        if nodes[child].get("name") and nodes[parent].get("name")})
    chain = [index]
    while chain[-1] in parents:
        chain.append(parents[chain[-1]])
    transform = np.eye(4)
    for i in reversed(chain):
        transform = transform @ glbcheck._node_local_matrix(nodes[i], i, [])
    accessors = document["accessors"]

    def read(i):
        array = glbcheck._read_accessor_array(i, accessors, document["bufferViews"], [blob])
        if array is None:
            raise ValueError("Skin-weight inpainting needs readable vertex arrays in its source GLB")
        return array

    points, faces, weights = [], [], []
    offset = 0
    for primitive in document["meshes"][node["mesh"]]["primitives"]:
        fields = primitive["attributes"]
        xyz = trimesh.transform_points(read(fields["POSITION"]), transform)
        raw = read(primitive["indices"]) if "indices" in primitive else np.arange(len(xyz))
        tri = glbcheck._triangle_indices(primitive.get("mode", 4), raw)
        if np.linalg.det(transform[:3,:3]) < 0:
            tri = tri[:, ::-1]
        values = np.zeros((len(xyz),len(names)))
        for field in sorted(fields):
            if not field.startswith("JOINTS_"):
                continue
            joints = read(fields[field])
            share = read(fields[field.replace("JOINTS_","WEIGHTS_")])
            if np.issubdtype(share.dtype,np.integer):
                share = share / np.iinfo(share.dtype).max
            np.add.at(values,(np.arange(len(xyz))[:,None],joints),share)
        points.append(xyz)
        faces.append(tri+offset)
        weights.append(values)
        offset += len(xyz)
    return trimesh.Trimesh(np.vstack(points),np.vstack(faces),process=False), np.vstack(weights), names


def weld(points, faces, tolerance=1e-6):
    """Weld coincident UV and material seams in the solve only."""
    cells = np.rint(points/tolerance).astype(np.int64)
    _, first, inverse = np.unique(cells,axis=0,return_index=True,return_inverse=True)
    faces = inverse[faces]
    valid = (faces[:,0]!=faces[:,1]) & (faces[:,1]!=faces[:,2]) & (faces[:,0]!=faces[:,2])
    faces = faces[valid]
    _, unique = np.unique(np.sort(faces,axis=1),axis=0,return_index=True)
    return points[first], faces[np.sort(unique)], first, inverse


def closest(mesh, points, limit):
    """Exact closest triangles within the distance limit without an R-tree."""
    centers = mesh.triangles_center
    triangles = mesh.triangles
    if not len(triangles):
        raise ValueError("Skin-weight inpainting needs a triangulated body surface")
    radius = np.linalg.norm(triangles-centers[:,None],axis=2).max(axis=1)
    tree = cKDTree(centers)
    cells = np.full(len(points),-1,dtype=int)
    hits = np.zeros_like(points)
    distance = np.full(len(points),np.inf)
    for start in range(0,len(points),800):
        queries = points[start:start+800]
        nearby = tree.query_ball_point(queries,limit+radius.max())
        sizes = np.asarray([len(indices) for indices in nearby])
        rows = np.repeat(np.arange(len(queries)),sizes)
        if not len(rows):
            continue
        ids = np.concatenate([ids for ids in nearby if len(ids)]).astype(int)
        possible = np.linalg.norm(centers[ids]-queries[rows],axis=1) <= limit+radius[ids]
        rows,ids = rows[possible],ids[possible]
        if not len(rows):
            continue
        matched = trimesh.triangles.closest_point(triangles[ids], queries[rows])
        gaps = np.linalg.norm(matched-queries[rows],axis=1)
        order = np.lexsort((gaps,rows))
        valid = np.r_[True,np.diff(rows[order])!=0] & (gaps[order]<=limit)
        best = order[valid]
        chosen = start+rows[best]
        cells[chosen],hits[chosen],distance[chosen] = ids[best],matched[best],gaps[best]
    return cells,hits,distance


def dirichlet(points, faces, fixed, values):
    edges = np.unique(np.sort(np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1),axis=0)
    lengths = np.linalg.norm(points[edges[:,0]]-points[edges[:,1]],axis=1)
    a,b = np.vstack((edges,edges[:,::-1])).T
    graph = coo_matrix((np.tile(1/np.maximum(lengths,1e-6),2),(a,b)),shape=(len(points),len(points))).tocsr()
    groups, membership = connected_components(graph,directed=False)
    count = np.bincount(membership[fixed],minlength=groups)
    if np.any(count==0):
        sizes = np.bincount(membership,minlength=groups)[count==0]
        raise ValueError(f"No close normal-aligned skin seed on {len(sizes)} garment components "
                         f"({int(sizes.sum())} vertices). Check placement and separated pieces.")
    result = values.copy()
    free = ~fixed
    if free.any():
        lap = diags(np.asarray(graph.sum(axis=1)).ravel()) - graph
        xyz = points[faces]
        area = np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)/2
        mass = np.bincount(faces.ravel(),weights=np.repeat(area/3,3),minlength=len(points))
        typical_mass = np.median(mass[mass>0])
        # Balance the discrete Dirichlet and squared-Laplacian terms in
        # units of the sampled garment, independent of the mesh's scale.
        inverse_mass = typical_mass / np.maximum(mass, typical_mass/12)
        coefficient = .4 / np.median(lap.diagonal()[lap.diagonal()>0])
        energy = lap + coefficient * (lap @ diags(inverse_mass) @ lap)
        system = splu(energy[free][:,free].tocsc())
        active = result[fixed].sum(axis=0)>0
        rhs = -(energy[free][:,fixed] @ result[fixed][:,active])
        result[np.ix_(free,active)] = system.solve(rhs)
    return result,groups


def solve(garment, source, skin, names, limit=4):
    points, faces, first, inverse = weld(garment.vertices,garment.faces)
    mesh = trimesh.Trimesh(points,faces,process=False)
    threshold = .05 * np.linalg.norm(mesh.extents)
    nearby, contacts, distance = closest(source,points,threshold)
    candidates = np.flatnonzero(nearby>=0)
    triangles = source.faces[nearby[candidates]]
    bary = trimesh.triangles.points_to_barycentric(source.vertices[triangles],contacts[candidates])
    bary = np.clip(bary,0.,1.)
    bary /= np.maximum(bary.sum(axis=1,keepdims=True),1e-15)
    normal = np.einsum("ni,nij->nj",bary,source.vertex_normals[triangles])
    similarity = (mesh.vertex_normals[candidates]*normal).sum(axis=1) / np.maximum(
        np.linalg.norm(normal,axis=1),1e-15)
    copied = np.einsum("ni,nij->nj",bary,skin[triangles])
    accepted = similarity >= np.cos(np.deg2rad(30))
    seed = candidates[accepted]
    weights = np.zeros((len(points),len(names)))
    weights[seed] = copied[accepted]
    fixed = np.zeros(len(points),bool)
    fixed[seed] = True
    result,groups = dirichlet(points,faces,fixed,weights)
    result = np.maximum(result,0.)
    if limit < len(names):
        rows = np.arange(len(result))[:,None]
        keep = np.argsort(result,axis=1,kind="stable")[:,-limit:]
        reduced = np.zeros_like(result)
        reduced[rows,keep] = result[rows,keep]
        result = reduced
    sums = result.sum(axis=1)
    if not np.all(np.isfinite(sums) & (sums>0)):
        raise ValueError("Skin-weight inpainting did not produce a normalized row for every welded vertex")
    result /= sums[:,None]
    return result[inverse], {"vertices":len(garment.vertices), "welded_vertices":len(points),
                              "components":groups, "seeds":int(fixed.sum()),
                              "inpainted":int((~fixed).sum()),
                              "energy":"Dirichlet plus squared Laplacian",
                              "seed_bones":{names[i]:int(n) for i,n in enumerate(np.bincount(
                                  weights[seed].argmax(axis=1),minlength=len(names))) if n},
                              "distance_mm":round(threshold*1000,2),"normal_limit_degrees":30,
                              "furthest_seed_mm":round(float(distance[seed].max()*1000),2)}
