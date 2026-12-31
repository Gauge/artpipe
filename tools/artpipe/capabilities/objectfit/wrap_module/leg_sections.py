"""Measure each drawing leg in its own frame, independent of drawing stance."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from capabilities.garmentextract.marks import project
from ..skin_shell import unit


SIDES = ("left", "right")
STEP = .018


def leg_frame(heights, joints, side):
    """Return the axis centres and a smoothly turning cross-section frame."""
    stations = np.array([joints[side+key] for key in ("Foot","LowerLeg","UpperLeg")])
    y = stations[:,1]
    centre = np.c_[np.interp(heights,y,stations[:,0]),heights,
                   np.interp(heights,y,stations[:,2])]
    below,above = np.diff(stations,axis=0)/np.diff(y)[:,None]
    mix = np.clip(.5+(heights-y[1])/.12,0.,1.)
    mix = mix**2*(3.-2.*mix)
    tangent = unit(below+(above-below)*mix[:,None])
    width = unit(np.cross(tangent,[0.,0.,1.]))
    depth = unit(np.cross(width,tangent))
    return centre,tangent,width,depth


def leg_half(mask, column, right):
    """Separate front and rear views at their projected sagittal plane."""
    x = np.arange(mask.shape[1])
    return mask & (x>=column if right else x<column)


def normal_spans(mask, rows):
    """Measure only the continuous run enclosing the independently fitted axis."""
    low = np.full(len(mask),np.inf)
    high = np.full(len(mask),-np.inf)
    y,x = np.nonzero(mask)
    np.minimum.at(low,y,x)
    np.maximum.at(high,y,x)
    valid = np.flatnonzero(high-low>=4.)
    if len(valid)<12:
        raise ValueError("A labelled drawing leg needs at least twelve occupied rows")
    centre = (low[valid]+high[valid])/2
    centre = gaussian_filter1d(np.interp(np.arange(len(mask)),valid,centre),12.)
    tangent = np.gradient(centre)
    valid_rows = (rows>=valid[0]+1)&(rows<=valid[-1]-1)
    result = np.full(len(rows),np.nan)
    limit = int(np.ceil((high[valid]-low[valid]).max()))+4
    sweep = np.arange(-limit,limit+.5,.5)
    pivot = 2*limit
    samples = mask.astype(np.float32)
    for i in np.flatnonzero(valid_rows):
        row = rows[i]
        slope = np.interp(row,np.arange(len(mask)),tangent)
        norm = np.array([1.,-slope])/np.hypot(1.,slope)
        column = np.interp(row,np.arange(len(mask)),centre)
        hit = map_coordinates(samples,
                              [row+norm[1]*sweep,column+norm[0]*sweep],
                              order=1,mode="constant") >= .5
        left = np.flatnonzero(~hit[:pivot])
        right = np.flatnonzero(~hit[pivot:])
        if hit[pivot] and left.size and right.size:
            result[i] = (pivot+right[0]-left[-1]-1)*.5
    return result


def intersect_extent(edges, centre, tangent, direction):
    delta = edges-centre
    location = delta@tangent
    cross = (location[:,0]>0)!=(location[:,1]>0)
    interval = location[cross]
    if not len(interval):
        return None
    blend = interval[:,0]/(interval[:,0]-interval[:,1])
    points = delta[cross,0]+blend[:,None]*(delta[cross,1]-delta[cross,0])
    return float(np.ptp(points@direction))


@dataclass
class LegSections:
    heights: np.ndarray
    widths: np.ndarray
    depths: np.ndarray
    profile_difference: dict
    depth_sources: np.ndarray

    def report(self, exterior, joints, gather, labels, body, skin_labels, hem=None):
        """Intersect the garment and skin with corresponding rig section planes."""
        garment_edges = exterior.edges_unique
        skin_edges = body.edges_unique
        rows = {}
        for i,side in enumerate(SIDES):
            centre,tangent,_,depth = leg_frame(self.heights,joints,side)
            above = np.asarray(joints[side+"UpperLeg"])[1]-.13 if hem is None else hem
            limb = exterior.vertices[garment_edges[(labels[garment_edges]==i+3).all(axis=1)]]
            skin_limb = body.vertices[skin_edges[(skin_labels[skin_edges]==i+3).all(axis=1)]]
            samples = []
            for j in np.flatnonzero((self.heights>=gather)&(self.heights<=above)):
                fitted = intersect_extent(limb,centre[j],tangent[j],depth[j])
                if fitted is None:
                    continue
                drawn = self.depths[i,j]
                error = 100*abs(fitted-drawn)/drawn
                row = {"height_mm":round(float(self.heights[j]*1000),1),"drawn_mm":round(float(drawn*1000),2),
                       "fitted_mm":round(fitted*1000,2),"error_percent":round(float(error),2),
                       "reference_profile":self.depth_sources[i,j]}
                actual_skin = intersect_extent(skin_limb,centre[j],tangent[j],depth[j])
                if actual_skin is not None:
                    row.update(skin_mm=round(actual_skin*1000,2),
                               skin_exceeds_drawing_limit=bool(actual_skin>1.05*drawn))
                samples.append(row)
            errors = [sample["error_percent"] for sample in samples]
            rows[side] = {"sections":samples,"maximum_error_percent":max(errors,default=None),
                          "skin_exceeds_drawing_stations":sum(row.get("skin_exceeds_drawing_limit",False)
                                                              for row in samples),
                          "passes":bool(errors) and max(errors)<=5.}
        return {"limit_percent":5.,"near_leg_by_view":{"090":"left","270":"right"},
                "side_view_difference":self.profile_difference,"legs":rows,
                "passes":all(row["passes"] for row in rows.values())}


def drawing_sections(heights, joints, camera, masks):
    """Measure two widths in front/back and the isolated near leg in each profile."""
    widths = []
    profiles = []
    for i,side in enumerate(SIDES):
        centre,_,_,_ = leg_frame(heights,joints,side)
        front_back = []
        for angle in ("000","180"):
            if angle not in masks:
                continue
            view = camera["views"][angle]
            direction = project(centre,camera,view)[0][:,0].mean()>view["axis_column"]
            mask = leg_half(masks[angle],view["axis_column"],direction)
            screen,distance = project(centre,camera,view)
            front_back.append(normal_spans(mask,screen[:,1])/(view["focal_pixels"]*distance))
        if not front_back:
            raise ValueError("Use a front or back drawing to measure each leg's width")
        widths.append(front_back)
        angle = ("090","270")[i]
        if angle not in masks:
            continue
        view = camera["views"][angle]
        screen,distance = project(centre,camera,view)
        profiles.append(normal_spans(masks[angle],screen[:,1])/(view["focal_pixels"]*distance))
    if len(profiles)!=2:
        raise ValueError("Use isolated near-leg drawings at 090 and 270 for loose legs")

    def mean(values):
        values = np.vstack(values)
        finite = np.isfinite(values)
        count = finite.sum(axis=0)
        return np.divide(np.nansum(values,axis=0),count,out=np.full(len(heights),np.nan),where=count>0)

    def smooth(values):
        known = np.isfinite(values)
        if not known.any():
            raise ValueError("The labelled leg drawing does not overlap the rig heights")
        filled = np.interp(heights,heights[known],values[known])
        return gaussian_filter1d(filled,.028/STEP,mode="nearest")

    common = np.isfinite(profiles[0])&np.isfinite(profiles[1])
    delta = abs(profiles[0][common]-profiles[1][common])
    difference = dict(samples=int(common.sum()),
                      mean_absolute_mm=round(float(delta.mean()*1000),2) if delta.size else None,
                      maximum_absolute_mm=round(float(delta.max()*1000),2) if delta.size else None)
    width_observations = widths
    widths = np.array([smooth(mean(w)) for w in width_observations])
    candidates = np.array([smooth(profile) for profile in profiles])
    # Each isolated profile shows its own near leg. Choosing the one
    # closest to the front width systematically discards loose fabric.
    source = np.broadcast_to(np.arange(2)[:,None], candidates.shape)
    depths = candidates
    depths = gaussian_filter1d(depths,.020/STEP,axis=1,mode="nearest")
    return LegSections(heights,widths,depths,difference,np.array(["090","270"])[source])
