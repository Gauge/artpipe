"""Straight leg openings for loose trousers over low footwear."""
import numpy as np

from capabilities.garmentextract.marks import project


def drawn_hems(camera,masks,joints,opening):
    if opening is None or any(a not in masks for a in ("000","090")):
        return {}
    if opening>np.mean([joints[s+"Foot"][1] for s in ("left","right")]):
        return {}
    hems = {}
    for side,sign in (("left",1),("right",-1)):
        foot = joints[side+"Foot"]
        radii = []
        edges = []
        for angle in ("000","090"):
            view = camera["views"][angle]
            y,x = np.nonzero(masks[angle])
            if angle=="000":
                half = (x-view["axis_column"])*sign>0
                y,x = y[half],x[half]
            if len(y)<32:
                return {}
            bottom = np.percentile(y,99.8)
            edges.append(bottom)
            sample = (y>bottom-28)&(y<bottom-8)
            if sample.sum()<32:
                return {}
            _,scale = project(foot[None],camera,view)
            radius = np.ptp(np.percentile(x[sample],[1,99]))/(2*view["focal_pixels"]*scale[0])
            if angle=="000":
                radius = min(radius,abs(foot[0]-joints["hips"][0])*.94)
            radii.append(radius)
        view = camera["views"]["000"]
        centre = foot+[0.,0.,radii[1]]
        screen,_ = project(np.stack((centre,centre+[0.,.01,0.])),camera,view)
        level = foot[1]+.01*(edges[0]-screen[0,1])/(screen[1,1]-screen[0,1])
        if min(radii)<.025 or max(radii)>.18:
            return {}
        hems[side] = (float(level),*map(float,radii))
    return hems


def straighten(fine,inner,normals,wall,joints,hems):
    """Map an ankle section onto an ellipse, with a continuous join to the calf."""
    from .leg_sections import leg_frame

    for side,sign in (("left",1),("right",-1)):
        level,width,depth = hems[side]
        cut = joints[side+"Foot"][1]+.028
        local = ((fine[:,0]-joints["hips"][0])*sign>0)&(fine[:,1]<cut+.19)
        pos = fine[local]
        centre = leg_frame(pos[:,1],joints,side)[0]
        radial = (pos-centre)[:,[0,2]]
        radial /= np.maximum(1.e-6,np.linalg.norm(radial,axis=1,keepdims=True))
        t = np.clip((pos[:,1]-cut-.062)/.128,0.,1.)
        mix = (1.-t*t*(3.-2.*t))[:,None]
        target = centre.copy()
        target[:,[0,2]] += radial*[width,depth]
        target[:,1] += (level-cut)*np.clip(1.-(pos[:,1]-cut)/.19,0.,1.)
        outer = inner[local]+normals[local]*wall[local,None]
        outer += mix*(target-outer)
        norm = normals[local]*(1.-mix)+mix*np.c_[radial[:,0],np.zeros(len(pos)),radial[:,1]]
        normals[local] = norm/np.maximum(1.e-8,np.linalg.norm(norm,axis=1,keepdims=True))
        wall[local] += mix[:,0]*(.003-wall[local])
        inner[local] = outer-normals[local]*wall[local,None]
