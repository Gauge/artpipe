"""Paint a geodesic shoulder binding and expose its rim for layered fitting."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from capabilities.retexture.raster import fill
from garment_cut import _boundary


def paint_binding(vertices, faces, outside, corner_uv, rgb, views, project):
    """Sample the grain and edge line of the drawn binding in a 15 mm strip."""
    triangles = faces[outside]
    edges = np.unique(np.sort(np.concatenate((triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]])),axis=1),axis=0)
    length = np.linalg.norm(vertices[edges[:,0]]-vertices[edges[:,1]],axis=1)
    graph = csr_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),
                       shape=(len(vertices),len(vertices)))
    distance = dijkstra(graph,indices=np.unique(_boundary(triangles)),min_only=True,directed=False)
    _, _, nearest = dijkstra(graph,indices=np.unique(_boundary(triangles)),min_only=True,
                             directed=False,return_predecessors=True)
    h,w = rgb.shape[:2]
    identity,bary,_ = fill(corner_uv[outside]*[w,h],(w,h))
    mapped = identity>=0
    facet = triangles[identity[mapped]]
    shares = bary[mapped]
    margin = np.einsum("ni,ni->n",shares,distance[facet])
    samples = np.einsum("ni,nij->nj",shares,vertices[facet])
    colour = rgb[mapped].astype(float)
    eligible = (margin>.024)&(margin<.065)
    clear = (margin>.015)&(margin<.029)
    if eligible.any() and clear.any():
        nearby = cKDTree(samples[eligible]).query(samples[clear])[1]
        blend = np.clip((.029-margin[clear])/.014,0.,1.)
        colour[clear] = colour[clear]*(1.-blend[:,None])+colour[eligible][nearby]*blend[:,None]
    band = np.clip((.0155-margin)/.001,0.,1.)
    active = np.flatnonzero(band>0.)
    if not len(active):
        return rgb
    edge = vertices[nearest[facet[active,np.argmax(shares[active],axis=1)]]]
    best = np.full(len(active),np.inf)
    pigment = colour[active].copy()
    for angle,camera,view,rgba in views:
        if angle in {"090","270"}:
            continue
        mask = rgba[:,:,3]>200
        if not mask.any():
            continue
        height,width = mask.shape
        distance_to_edge = distance_transform_edt(mask)
        scale_points = np.stack((edge.mean(axis=0),edge.mean(axis=0)+[0.,.015,0.]))
        scale = abs(np.diff(project(scale_points,camera,view)[0][:,1]))[0]
        border = np.argwhere((distance_to_edge>0)&(distance_to_edge<=max(2.,scale)))
        if not len(border):
            continue
        uv,_ = project(edge,camera,view)
        target = .5+np.clip(margin[active]/.015,0.,1.)*max(1.,scale-.5)
        coordinates = np.c_[border,2.5*distance_to_edge[tuple(border.T)]]
        metric,index = cKDTree(coordinates).query(np.c_[uv[:,1],uv[:,0],2.5*target])
        # Prefer the drawing on the same face of the yoke.
        front = samples[active,2]>=np.median(vertices[:,2])
        metric += np.where(front==(angle=="000"),0.,.055*height)
        update = (metric<best)&(metric<.16*height)
        best[update] = metric[update]
        source = border[index[update]]
        pigment[update] = rgba[source[:,0],source[:,1],:3]
    colour[active] = colour[active]*(1.-band[active,None])+pigment*band[active,None]
    result = rgb.copy()
    result[mapped] = colour.round().clip(0,255).astype(np.uint8)
    return result
