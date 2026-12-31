"""Align the sleeve-head line to the calibrated front drawing."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from capabilities.garmentextract.marks import project


def smooth_shoulder_offsets(points, offsets, joints):
    """Blend trunk and sleeve offsets through the 60 mm band around each joint."""
    result = offsets.copy()
    support = .060
    for side in ("left", "right"):
        joint = joints[side+"UpperArm"]
        distance = np.linalg.norm(points-joint,axis=1)
        local = np.flatnonzero(distance<2*support)
        active = np.flatnonzero(distance<support)
        if not len(active) or len(local)<2:
            continue
        tree = cKDTree(points[local])
        radii,index = tree.query(points[active],k=min(96,len(local)))
        weights = np.exp(-.5*(radii/.026)**2)
        filtered = (weights*offsets[local[index]]).sum(axis=1)/weights.sum(axis=1)
        blend = np.clip(1.-distance[active]/support,0.,1.)
        result[active] += (filtered-offsets[active])*blend**2*(3.-2.*blend)
    return result


def shoulder_lift(points, normals, offsets, camera, front, joints):
    """Use one drawn slope from the neck to the sleeve head on each side."""
    view = camera["views"]["000"]
    _,depth = project(points,camera,view)
    outer,_ = project(points+normals*offsets[:,None],camera,view)
    visible = front.any(axis=0)
    columns = np.flatnonzero(visible)
    if len(columns)<12:
        return np.zeros(len(points))
    upper = np.argmax(front,axis=0)
    contour = np.interp(np.arange(front.shape[1]),columns,upper[columns])
    contour = gaussian_filter1d(contour,4.)
    neck = joints["neck"]
    vertex = np.arange(len(contour))
    shift = np.zeros(len(points))
    for side,side_name in ((1,"left"),(-1,"right")):
        shoulder = joints[side_name+"UpperArm"]
        span = abs(shoulder[0]-neck[0])
        if span<.08:
            continue
        inner = neck.copy()
        inner[0] += side*.34*span
        ends,_ = project(np.stack((inner,shoulder)),camera,view)
        near,far = ends[:,0]
        low,high = sorted((near,far))
        selected = (outer[:,0]>=low-9)&(outer[:,0]<=high+9)
        selected &= (points[:,1]>shoulder[1]-.085)&(points[:,1]<neck[1]+.065)
        if not selected.any():
            continue
        line = np.linspace(np.interp(near,vertex,contour),np.interp(far,vertex,contour),13)
        at = np.linspace(near,far,13)
        distance = np.abs(outer[selected,0,None]-at[None,:])
        local = np.where(distance<11.,outer[selected,1,None],np.inf)
        actual = local.min(axis=0)
        good = np.isfinite(actual)
        if not good.any():
            continue
        delta = gaussian_filter1d(np.interp(np.arange(len(actual)),np.flatnonzero(good),
                                           (actual-line)[good]),1.1)
        order = at.argsort()
        lift = np.interp(outer[selected,0],at[order],delta[order])/(view["focal_pixels"]*depth[selected])
        lateral = np.clip((side*(points[selected,0]-neck[0])-.24*span)/(.22*span),0.,1.)
        height = np.clip((points[selected,1]-shoulder[1]+.081)/.075,0.,1.)
        mix = lateral*height*np.clip((1.13*span-side*(points[selected,0]-neck[0]))/(.15*span),0.,1.)
        lift = np.clip(lift,-.018,.035)*mix
        inward = np.maximum(0.,-lift*normals[selected,1])
        safe = np.minimum(1.,np.maximum(0.,offsets[selected]-.004)/np.maximum(.00001,inward))
        shift[selected] = lift*safe
    return shift
