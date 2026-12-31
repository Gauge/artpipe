"""Continue the adjacent sleeve colour across the tucked return down to the cuff."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from capabilities.retexture.raster import fill


def finish(image, triangles, uv, profiles):
    out = image.copy()
    height,width = image.shape[:2]
    for profile in profiles:
        axis = np.array(profile["axis"])
        frame = np.array(profile["frame"])
        centre = np.array(profile["centre"])
        h = triangles.mean(axis=1)@axis-profile["rim"]
        local = (h>-.05)&(h<.105)&(np.linalg.norm(triangles.mean(axis=1)@frame-centre,axis=1)<.115)
        if not local.any():
            continue
        xy = uv[local]*[width,-height]+[0,height]
        start = np.maximum(0,np.floor(xy.min(axis=(0,1))).astype(int))
        end = np.minimum([width,height],np.ceil(xy.max(axis=(0,1))).astype(int))
        if np.any(end<=start):
            continue
        ids,weights,_ = fill(xy-start,end-start)
        y,x = np.where(ids>=0)
        points = (triangles[local][ids[y,x]]*weights[y,x,:,None]).sum(axis=1)
        y,x = y+start[1],x+start[0]
        distance = points@axis-profile["rim"]
        u,v = (points@frame-centre).T
        angle = (np.arctan2(u,v)*36/np.pi).astype(int)%72
        donor = (distance>.042)&(distance<.076)
        if donor.sum()<72:
            continue
        mass = gaussian_filter(np.bincount(angle[donor],minlength=72).astype(float),2,mode="wrap")
        colours = np.stack([gaussian_filter(np.bincount(angle[donor],channel,minlength=72),2,mode="wrap")
                            for channel in image[y[donor],x[donor]].T],axis=1)
        target = colours[angle]/np.maximum(mass[angle,None],1e-6)
        mix = np.clip((.043-distance)/.030,0,1)*(mass[angle]>0)
        out[y,x] = np.rint(image[y,x]+mix[:,None]*(target-image[y,x]))
    return out


def run(directory, snapshot, mapping):
    job = json.loads((directory/"binding.json").read_text())
    with np.load(snapshot) as raw:
        data = dict(raw)
    for key,name in mapping.items():
        profiles = [job["shaft_profiles"][upper] for upper,lower in job["trim"].items()
                    if lower.get(name)=="wrist" and upper in job["shaft_profiles"]]
        mask = data["native_face_owner"]==int(key)
        image = np.load(directory/f"native-colour-{int(key):03}.npy")
        updated = finish(image,data["points"][data["faces"][mask]],data["face_uv"][mask],profiles)
        if not np.array_equal(updated,image):
            Image.fromarray(updated).save(directory/f"tone-colour-{int(key):03}.png")


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],json.loads(sys.argv[3]))
