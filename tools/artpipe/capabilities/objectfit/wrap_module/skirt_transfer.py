"""Bind overlapping wraps to the same uncut lower-layer triangles."""
import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point, points_to_barycentric


def horizontal_donors(points, vertices, faces):
    """Project onto a nearby triangle with a strong preference for the same height."""
    axis = np.array([1.,12.,1.])
    triangles = vertices[faces]*axis
    tree = cKDTree(triangles.mean(axis=1))
    chosen, shares = [], []
    count = min(24,len(triangles))
    for start in range(0,len(points),2048):
        query = points[start:start+2048]*axis
        candidate = tree.query(query,k=np.arange(1,count+1))[1]
        patches = triangles[candidate]
        near = closest_point(patches.reshape(-1,3,3),np.repeat(query,count,axis=0)).reshape(-1,count,3)
        best = np.linalg.norm(near-query[:,None],axis=2).argmin(axis=1)
        which = candidate[np.arange(len(best)),best]
        selected = near[np.arange(len(best)),best]
        bary = np.clip(points_to_barycentric(triangles[which],selected),0.,1.)
        bary /= bary.sum(axis=1,keepdims=True)
        chosen.append(faces[which])
        shares.append(bary)
    return np.concatenate(chosen),np.concatenate(shares)


def trouser_donors(skirt, trousers, faces, centre):
    """Share the lower wrap's triangle samples for both weights and shape deltas."""
    old = skirt[:,3:].reshape(len(skirt),3,4)
    distinct = np.linalg.norm(old[:,:,:3]-old[:,:1,:3],axis=2).max(axis=1)>1e-6
    active = np.flatnonzero(distinct & (old[:,:2,3].sum(axis=1)>1e-6))
    if not len(active):
        return skirt, {"samples":0}, None
    points = skirt[active,:3]
    left = np.clip(.5+(points[:,0]-centre)/.04,0.,1.)
    left = left**2*(3.-2.*left)
    pelvis = old[active,2,3]
    anchors = np.zeros((len(skirt),7,4))
    anchors[:,:3] = old
    anchors[active] = 0.
    anchors[active,6] = old[active,2]
    lower_positions = trousers[:,:3]
    triangles = lower_positions[faces]
    midpoints = triangles.mean(axis=1)
    sampled, weights = [], []
    distances = []
    for column,side_mix,side in ((0,1.-left,-1.),(3,left,1.)):
        part_faces = faces[(midpoints[:,0]-centre)*side>=0]
        if not len(part_faces):
            raise ValueError("The uncut trousers must cover both legs")
        indices,bary = horizontal_donors(points,lower_positions,part_faces)
        anchors[active,column:column+3,:3] = trousers[indices,3:6]
        anchors[active,column:column+3,3] = bary*((1.-pelvis)*side_mix)[:,None]
        directors = np.einsum("ij,ijk->ik",bary,lower_positions[indices])
        sampled.append(indices)
        weights.append(bary*side_mix[:,None])
        distances.extend(abs(directors[side_mix>.001,1]-points[side_mix>.001,1]))
    paired = np.concatenate(sampled,axis=1)
    blend = np.concatenate(weights,axis=1)
    # Audit samples span the rendered skirt and use the actual uncut
    # triangle vertices, including the same skin anchors as the trousers.
    selection = np.unique(np.linspace(0,len(active)-1,min(768,len(active))).astype(int))
    sample_indices = paired[selection]
    unique,inverse = np.unique(sample_indices,return_inverse=True)
    audit = dict(skirt=skirt[active[selection],:3], donors=trousers[unique],
                 triangles=inverse.reshape(sample_indices.shape), barycentric=blend[selection],
                 thigh_share=1.-pelvis[selection])
    return np.c_[skirt[:,:3],anchors.reshape(len(skirt),-1)], {
        "samples":len(active),"midline_blend_mm":40,
        "height_error_p95_mm":round(float(np.quantile(distances,.95))*1000,2)}, audit
