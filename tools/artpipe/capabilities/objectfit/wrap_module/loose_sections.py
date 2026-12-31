"""Fit loose limb sections to calibrated drawings before rolling the openings."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from capabilities.garmentextract.marks import project
from ..skin_shell import unit


def gathered_opening(camera, mark, joints):
    """Read the fitted shaft opening height from its front drawing."""
    mask = mark["masks"].get("000")
    if mask is None or not mask.any():
        raise ValueError("A gathered leg needs the receiving shaft in the front drawing")
    view = camera["views"]["000"]
    foot = .5*(joints["leftFoot"]+joints["rightFoot"])
    screen,_ = project(np.stack((foot,foot+[0.,.01,0.])),camera,view)
    outline = int(np.quantile(np.nonzero(mask)[0],.025))
    return float(foot[1]+.01*(outline-screen[0,1])/(screen[1,1]-screen[0,1]))


def loose_trousers(points, normals, offsets, membership, joints, camera, masks, gather_height=None, hem_height=None):
    """Grow each leg normal to its own axis, using two isolated profile drawings."""
    from .leg_sections import SIDES, STEP, drawing_sections, leg_frame

    heights = np.arange(points[:,1].min(),points[:,1].max()+STEP,STEP)
    profiles = drawing_sections(heights,joints,camera,masks)
    baseline = points+normals*offsets[:,None]
    shift = np.zeros_like(points)
    gather = (sum(joints[side+"Foot"][1] for side in SIDES)/2+.12
              if gather_height is None else gather_height)
    for leg,side in enumerate(SIDES):
        side_weight = membership[:,leg+3]
        fit = side_weight>.15
        if not fit.any():
            continue
        pos = points[fit]
        y = pos[:,1]
        centre,tangent,width_axis,depth_axis = leg_frame(y,joints,side)
        local = pos-centre
        x = np.einsum("ij,ij->i",local,width_axis)
        z = np.einsum("ij,ij->i",local,depth_axis)
        # Keep the rolling bone frame, but center it on the occupied limb.
        # Hip and knee joint origins need not be centered in the skin.
        available = [abs(y-h)<.024 for h in heights]
        observed = np.array([np.quantile(z[selected],[.04,.96]).mean()
                             if selected.sum()>=8 else np.nan for selected in available])
        known = np.isfinite(observed)
        centre_depth = np.zeros(len(pos))
        if known.any():
            across = np.interp(heights,heights[known],observed[known])
            across = gaussian_filter1d(across,.036/STEP,mode="nearest")
            centre_depth = np.clip(np.interp(y,heights,across),-.035,.035)
        centre += centre_depth[:,None]*depth_axis
        unit_x,unit_z = unit(np.c_[x,z-centre_depth]).T
        width = np.interp(y,heights,profiles.widths[leg])/2
        depth = np.interp(y,heights,profiles.depths[leg])/2
        radius = 1./np.maximum(1e-8,np.hypot(unit_x/width,unit_z/depth))
        radial = unit_x[:,None]*width_axis+unit_z[:,None]*depth_axis
        drift = np.einsum("ij,ij->i",baseline[fit]-pos,tangent)
        desired = centre+radius[:,None]*radial+drift[:,None]*tangent
        # At the cuff taper into the measured boot opening. Near the crotch
        # blend into the joined upper section using each leg's skin membership.
        cuff = np.clip((y-gather+.022)/.035,0.,1.)
        cuff = cuff**2*(3.-2.*cuff)
        desired = desired*cuff[:,None]+(pos+normals[fit]*.0048)*(1.-cuff[:,None])
        mix = np.clip((side_weight[fit]-.15)/.70,0.,1.)
        mix = mix**2*(3.-2.*mix)
        if hem_height is not None:
            front = camera["views"]["000"]
            _,inverse_depth = project(pos,camera,front)
            overlap = 8./(front["focal_pixels"]*inverse_depth)
            hidden = np.clip((y-hem_height+overlap)/.040,0.,1.)
            hidden = hidden**2*(3.-2.*hidden)
            desired = desired*(1.-hidden[:,None])+(pos+normals[fit]*.0048)*hidden[:,None]
        change = desired-baseline[fit]
        permitted = np.maximum(0.,np.einsum("ij,ij->i",-change,normals[fit]))
        fraction = np.minimum(1.,np.maximum(0.,offsets[fit]-.004)/np.maximum(.00001,permitted))
        shift[fit] += change*(mix*fraction)[:,None]
    return shift,profiles,gather


def match_front(points, normals, offsets, shift, faces, camera, mask, membership):
    """Fit lateral edges in the registered front view, keeping the depth fit."""
    from capabilities.retexture.raster import fill

    view = camera["views"]["000"]
    outside = points+normals*offsets[:,None]+shift
    screen,inverse_depth = project(outside,camera,view)
    size = camera["image_size"]
    shown,*_ = fill(screen[faces],size,-inverse_depth[faces])
    model = shown>=0
    axis = view["axis_column"]
    row,cols = np.indices(mask.shape)
    correction = np.zeros(len(points))

    def limits(area):
        left = np.where(area,cols,size[0]).min(axis=1)
        right = np.where(area,cols,-1).max(axis=1)
        return left,right

    for leg in range(2):
        side = 1 if leg==0 else -1
        half = side*(cols-axis)>0.
        model_l,model_r = limits(model&half)
        target_l,target_r = limits(mask&half)
        valid = np.flatnonzero((model_r-model_l>15)&(target_r-target_l>15))
        pick = membership[:,leg+3]>.55
        if len(valid)<6 or not pick.any():
            continue
        y = screen[pick,1]
        current_l = np.interp(y,valid,model_l[valid])
        current_r = np.interp(y,valid,model_r[valid])
        shares = np.clip((screen[pick,0]-current_l)/np.maximum(1.,current_r-current_l),0.,1.)
        deltas = np.stack((target_l[valid]-model_l[valid],target_r[valid]-model_r[valid]),axis=1)
        deltas = gaussian_filter1d(deltas.astype(float),12.,axis=0,mode="nearest")
        edges = np.column_stack([np.interp(y,valid,edge) for edge in deltas.T])
        px = (1.-shares)*edges[:,0]+shares*edges[:,1]
        gate = np.clip((y-valid[0]+14)/24,0.,1.)*np.clip((valid[-1]-y+14)/24,0.,1.)
        correction[pick] = np.clip(px/(view["focal_pixels"]*inverse_depth[pick]),-.025,.025)*gate
    direction = np.c_[correction,np.zeros((len(points),2))]
    existing = np.einsum("ij,ij->i",outside-points,normals)
    inward = np.maximum(0.,-correction*normals[:,0])
    safe = np.minimum(1.,np.maximum(0.,existing-.0035)/np.maximum(1e-6,inward))
    return shift+direction*safe[:,None]


def close_depth_residual(points, normals, offsets, shift, faces, labels, joints, sections, gather, hem):
    """Fill underdrawn sections gently once, without pushing the cloth inward."""
    import trimesh
    from .leg_sections import SIDES, intersect_extent, leg_frame

    surface = trimesh.Trimesh(points+normals*offsets[:,None]+shift,faces,process=False)
    edges = surface.edges_unique
    delta = np.zeros_like(points)
    for i,side in enumerate(SIDES):
        which = labels==i+3
        limb = surface.vertices[edges[(labels[edges]==i+3).all(axis=1)]]
        centres,axes,_,depth = leg_frame(sections.heights,joints,side)
        limit = joints[side+"UpperLeg"][1]-.13 if hem is None else hem
        relevant = (sections.heights>=gather)&(sections.heights<=limit)
        residual = np.zeros(len(centres))
        for j in np.flatnonzero(relevant):
            measured = intersect_extent(limb,centres[j],axes[j],depth[j])
            expected = sections.depths[i,j]
            if measured is not None and measured<.96*expected:
                residual[j] = min(.009,.60*(expected-measured))
        if not residual.any():
            continue
        refined = np.maximum(gaussian_filter1d(residual,.85,mode="nearest"),.65*residual)
        current = points[which]
        centre,_,_,direction = leg_frame(current[:,1],joints,side)
        lay = np.einsum("ij,ij->i",surface.vertices[which]-centre,direction)
        radius = np.interp(current[:,1],sections.heights,sections.depths[i])/2.
        spread = np.clip(lay/np.maximum(.025,radius),-1.,1.)
        distance = np.interp(current[:,1],sections.heights,refined)
        delta[which] = (distance*spread*abs(spread))[:,None]*direction
    return shift+delta
