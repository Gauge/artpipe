"""Calibrate finish from the change between recorded lights, independent of diffuse tint."""
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from workbench.fitviews_detail import dielectric_glints, log_luma


# Roughness brackets keep authored wear. The optional dielectric lobe represents
# a varnished finish and is only adopted when several pairs agree.
BRACKETS = (
    (1.,0.,.10),
    (.68,0.,.10),(.85,0.,.10),(1.22,0.,.10),(1.43,0.,.10),
    (1.,.55,.10),(1.,1.,.10),(.85,1.,.06),(1.22,.8,.16),
)
SIZE = 448


def gloss_parameter(roughness):
    """Match glTF's GGX clearcoat width to Mitsuba's GTR1 lobe."""
    return float(np.clip((.1 - roughness**2) / .099,0.,1.))


def _response(first, second):
    return log_luma(first)-log_luma(second)


def _cost(reference, candidate, mask, weight):
    residual = candidate-reference
    slow = cv2.GaussianBlur(residual,(0,0),2.)
    point = (.65*np.abs(slow)+.35*np.abs(residual))[mask]
    border = np.abs(np.quantile(reference[mask],[.05,.95])-np.quantile(candidate[mask],[.05,.95])).mean()
    return float(np.average(point,weights=weight[mask]) + .36*border)


def choose(costs, metallic, known_coat):
    """Require repeated support before changing an unresolved highlight lobe."""
    if not costs:
        return 0
    scores = np.array([entry["costs"] for entry in costs],np.float32)
    weighted = np.average(scores,axis=0,weights=[np.sqrt(entry["pixels"]) for entry in costs])
    narrow = any(entry.get("unresolved_glint_pixels",0) >= max(18,.008*entry["pixels"]) for entry in costs)
    for best in np.argsort(weighted):
        if best == 0:
            return 0
        factor,coat,_ = BRACKETS[best]
        if (coat and (metallic > .20 or known_coat)) or ((metallic > .75 or narrow) and factor > 1.):
            continue
        absolute = [np.array(entry["absolute_error"]) for entry in costs if "absolute_error" in entry]
        if coat and any(np.max(error[best]-error[0]) > .035 for error in absolute):
            continue
        gain = scores[:,0] - scores[:,best]
        needed = 2 if coat or metallic > .75 else 1
        if (gain > np.maximum(.012,.045*scores[:,0])).sum() < needed or weighted[0]-weighted[best] < .012:
            continue
        # One intense glint can be model-shape error. Do not accept an
        # improvement there if it sacrifices another recorded close-up.
        if np.min(gain) < -.085:
            continue
        return int(best)
    return 0


def fit(renderer, regions, views, texture_maps, classes, read_picture, clearcoat, mi):
    pairs = defaultdict(dict)
    for view in views:
        if view.pair is not None:
            pairs[view.pair][view.low_side] = view
    pairs = {name:pair for name,pair in pairs.items() if pair.keys() == {True,False}}
    if not pairs:
        return {}
    costs = [[] for _ in regions]
    authored_coats = [clearcoat(region.material) for region in regions]
    denoise = renderer.denoiser()
    initial = [np.asarray(renderer.params[key["roughness"]]).copy() for key in renderer.material_keys]
    for name,pair in pairs.items():
        cameras = [pair[False],pair[True]]
        reference = [read_picture(v,renderer.size) for v in cameras]
        renderer.pose(cameras[0])
        owner,_,facing,_ = renderer.hits(sample_uv=True)
        same = ndimage.minimum_filter(owner,3) == ndimage.maximum_filter(owner,3)
        area = ndimage.binary_erosion((owner>=0) & same & (facing > .26),iterations=2)
        for _,alpha in reference:
            if alpha is not None:
                area &= alpha > .99
        ref = _response(*(rgb for rgb,_ in reference))
        peak = np.maximum.reduce([rgb.max(2) for rgb,_ in reference])
        weight = .25+np.clip(np.abs(ref),0.,1.)+1.1*(peak > .5)
        predictions,absolute = [],[]
        unresolved = None
        for factor,coat,width in BRACKETS:
            changes = {}
            for j,keys in enumerate(renderer.material_keys):
                changes[keys["roughness"]] = mi.TensorXf(np.clip(initial[j]*factor,.035,1.))
                old,strength_width = authored_coats[j]
                possible = classes[j]["metallic"] <= .20 and not old
                changes[keys["clearcoat"]] = mi.Float(coat if possible else old)
                changes[keys["clearcoat_gloss"]] = mi.Float(gloss_parameter(width if possible else strength_width))
            renderer.params.update(changes)
            frames = []
            for view in cameras:
                renderer.pose(view)
                frames.append(np.asarray(renderer.photograph(12,denoise)).copy()*renderer.light.exposure)
            if not predictions:
                unresolved = np.logical_or.reduce(dielectric_glints(
                    reference[0][0],reference[1][0],frames[0],frames[1],area))
            predictions.append(_response(*frames))
            absolute.append([np.abs(log_luma(frame)-log_luma(target[0]))
                             for frame,target in zip(frames,reference)])
        sensitivity = np.ptp(np.stack(predictions),axis=0)
        for j,region in enumerate(regions):
            visible = area & np.isin(owner,region.indices)
            mask = visible & (sensitivity > .075)
            if mask.sum() < 96:
                continue
            costs[j].append({"pair":name,"pixels":int(mask.sum()),
                             "unresolved_glint_pixels":int((visible & unresolved).sum()),
                             "costs":[round(_cost(ref,image,mask,weight),5) for image in predictions],
                             "absolute_error":[[round(float(error[mask].mean()),5) for error in pair]
                                               for pair in absolute]})

    outcomes = {}
    for j,region in enumerate(regions):
        best = choose(costs[j],classes[j]["metallic"],authored_coats[j][0])
        factor,coat,width = BRACKETS[best]
        if best:
            orm = np.array(texture_maps[j]["orm"],dtype=np.uint8)
            orm[...,1] = np.rint(np.clip(orm[...,1]*factor,.035*255,255)).astype(np.uint8)
            texture_maps[j]["orm"] = Image.fromarray(orm)
            if coat:
                classes[j]["paired_coat"] = {"clearcoatFactor":coat,"clearcoatRoughnessFactor":width}
        outcomes[region.name] = {
            "status":"paired response selected" if best else "material fit retained",
            "roughness_scale":factor,"secondary_lobe":classes[j].get("paired_coat"),
            "brackets":BRACKETS,"pairs":costs[j],
        }
    return outcomes
