"""Separate broad lacquer lighting from texture in accepted layer drawings."""

import json
import math

import cv2 as cv
import numpy as np

import item_detail
import item_materials


ANGLES = ("000","090","180","270")
LACQUER = {"ceramic","enamel","glass"}


def lighting(image, mask):
    """Measure the broad light field without including an outline or transparent pixels."""
    x,y,w,h = cv.boundingRect(mask.astype(np.uint8))
    if min(w,h)<12 or mask.sum()<150:
        return None
    box = np.s_[y:y+h,x:x+w]
    mask = mask[box]
    lab = cv.cvtColor(image[box][...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)
    sigma = max(2.,.025*min(w,h))
    depth = cv.distanceTransform(mask.astype(np.uint8),cv.DIST_L2,5)
    core = depth>=max(2.,.75*sigma)
    if core.sum()<100:
        return None
    centre = np.median(lab[core],axis=0)
    chroma_delta = np.linalg.norm(lab[...,1:]-centre[1:],axis=2)
    chroma = np.linalg.norm(lab[...,1:],axis=2)
    pale_reflection = (lab[...,0]>centre[0]+10.) & (chroma<=np.linalg.norm(centre[1:])+5.)
    trust = np.clip((30.-chroma_delta)/12.,0.,1.)
    trust = np.where(pale_reflection,1.,trust)
    trust *= np.clip((lab[...,0]-centre[0]+42.)/13.,0.,1.)*mask
    weight = trust.astype(np.float32)
    smooth = cv.GaussianBlur(lab*weight[...,None],(0,0),sigma)
    smooth /= np.maximum(cv.GaussianBlur(weight,(0,0),sigma),1.e-5)[...,None]
    clean_core = core & (trust>.7)
    if clean_core.sum()<100:
        return None
    centre = np.median(smooth[clean_core],axis=0)
    delta = smooth-centre
    # A broad brightness change is a highlight or shadow candidate.
    # The hue gate protects a distinct pigment within the same material.
    neutral = np.linalg.norm(delta[...,1:],axis=2)<10.
    pale = np.linalg.norm(smooth[...,1:],axis=2)<=np.linalg.norm(centre[1:])+4.
    broad = np.zeros(mask.shape,np.int8)
    marks = np.zeros_like(broad)
    fine = abs(lab[...,0]-cv.GaussianBlur(lab[...,0],(0,0),max(1.,sigma*.20)))>=4.
    tint_tolerance = max(5.,min(11.,.08*centre[0]+4.))
    for sign in (-1,1):
        common_colour = (neutral|pale) if sign>0 else neutral
        find = (sign*delta[...,0]>=tint_tolerance)&common_colour&clean_core
        _,regions,stats,_ = cv.connectedComponentsWithStats(find.astype(np.uint8))
        area = stats[:,cv.CC_STAT_AREA]
        for index in np.flatnonzero(area[1:]>=max(8,.0008*mask.sum()))+1:
            region = regions==index
            broad[region] = sign
            rim = region & ~(cv.erode(region.astype(np.uint8),np.ones((5,5),np.uint8))>0)
            if rim.any() and fine[rim].mean()>=.28:
                marks[region] = sign
    glint = broad==1
    strength = float(np.percentile(delta[...,0][glint],95)) if glint.any() else 0.
    width = float(cv.distanceTransform(glint.astype(np.uint8),cv.DIST_L2,5).max())
    rough = float(np.clip(.35+.7*width/math.sqrt(mask.sum())-2.55*strength/930,.25,.40))
    return box,mask,lab,delta,broad,marks,depth,trust,sigma,strength,rough


def take_light_out(images, kinds):
    """Leave fine scratches in paint and corroborate broad marks across neighboring views."""
    output = {a:im.copy() for a,im in images.items()}
    detail = {a:{} for a in images}
    for kind in sorted(LACQUER.intersection(kinds)):
        fields = {a:field for a,im in images.items()
                  if (field:=lighting(im,item_materials.split(im,kinds)[kind])) is not None}
        for i,angle in enumerate(ANGLES):
            if angle not in fields:
                continue
            box,mask,lab,delta,broad,marks,depth,trust,sigma,strength,roughness = fields[angle]
            neighbors = [fields[a][5] for a in (ANGLES[i-1],ANGLES[(i+1)%len(ANGLES)]) if a in fields]
            removed = np.zeros(mask.shape,bool)
            for sign in (-1,1):
                supported = np.zeros(mask.shape,bool)
                for neighbor in neighbors:
                    seen = cv.resize((neighbor==sign).astype(np.uint8),mask.shape[::-1],
                                     interpolation=cv.INTER_NEAREST)
                    supported |= cv.dilate(seen,np.ones((7,7),np.uint8))>0
                _,regions,stats,_ = cv.connectedComponentsWithStats((broad==sign).astype(np.uint8))
                agreement = np.bincount(regions[supported&(marks==sign)],minlength=len(stats))
                uncorroborated = agreement<.72*np.maximum(1,stats[:,cv.CC_STAT_AREA])
                removed |= (regions>0)&uncorroborated[regions]
            fade = cv.GaussianBlur(removed.astype(np.float32),(0,0),.65*sigma)
            fade *= np.clip(depth/(2.*sigma),0.,1.)*trust
            edited = lab.copy()
            edited[...,0] -= .90*fade*delta[...,0]
            edited[...,1:] -= .60*fade[...,None]*delta[...,1:]
            rgb = cv.cvtColor(edited,cv.COLOR_Lab2BGR)
            output[angle][box][mask,:3] = np.rint(255*rgb[mask].clip(0.,1.)).astype(np.uint8)
            detail[angle][kind] = {"highlight_L":round(strength,2),"roughness":round(roughness,3),
                                   "metallicFactor":0.,"paint_pixels":int(mask.sum()),
                                   "lighting_pixels":int(removed.sum())}
    return output,detail


def soften_collar_shadow(image, target=None):
    """Raise the low-frequency collar shadow while retaining the seam detail."""
    mask = image[...,3]>=128
    x,y,w,h = cv.boundingRect(mask.astype(np.uint8))
    if min(w,h)<20:
        return image,{"lightened_pixels":0}
    yy,xx = np.indices(mask.shape)
    top = mask & (yy<y+.11*h)
    centre = float(np.median(xx[top]))
    core = item_detail.distance(~mask)>5.
    body = core & (yy>=y+.35*h) & (yy<=y+.68*h) & (abs(xx-centre)<.25*w)
    lab,low = item_detail.low_lab(image)
    if target is None:
        choose = body if body.sum()>=80 else core
        if not choose.any():
            return image,{"lightened_pixels":0}
        target = float(np.median(low[choose,0]))
    fade = np.minimum(np.clip((y+.32*h-yy)/(.06*h),0.,1.),
                      np.clip((.37*w-abs(xx-centre))/(.09*w),0.,1.))
    selected = mask & (fade>0.)
    floor = target-14.
    # A single lift is averaged back into the adjacent unpainted shadows by
    # the low-pass filter. Recheck the blurred field while retaining detail.
    weight = mask.astype(np.float32)
    divisor = np.maximum(cv.GaussianBlur(weight,(0,0),10.),1.e-6)
    original = lab[...,0].copy()
    limit = selected & core & (fade>=.99)
    broad = low[...,0]
    for _ in range(12):
        if limit.any() and float(broad[limit].min())>=floor+.15:
            break
        lift = 1.15*fade*np.maximum(0.,floor+.45-broad)
        lab[selected,0] += lift[selected]
        broad = cv.GaussianBlur(lab[...,0]*weight,(0,0),10.)/divisor
    output = image.copy()
    changed = selected & (lab[...,0]-original>.04)
    rgb = cv.cvtColor(lab,cv.COLOR_Lab2BGR)
    output[changed,:3] = np.rint(rgb[changed].clip(0.,1.)*255).astype(np.uint8)
    return output,{"reference_L":round(target,2),"shadow_floor_L":round(floor,2),
                   "measured_minimum_L":round(float(broad[limit].min()),2) if limit.any() else None,
                   "lightened_pixels":int(changed.sum())}


def prepare(root, key, destination, *, collar_shadow=False):
    """Publish four paint cards from an existing, approved isolation."""
    from pathlib import Path
    from owned_paths import unlinked, unused, destination as checked
    unlinked(destination)
    root,destination = root.resolve(),destination.resolve()
    if root==destination:
        raise ValueError("Paint cards need an output folder separate from the accepted drawings")
    if not key or key in (".","..") or "/" in key or "\\" in key:
        raise ValueError("Invalid layer id")
    folder = root/"2-layers"/key
    study = "" if collar_shadow else "_straight" if (folder/"_straight").is_dir() else "_large"
    source = folder/study
    names = {a:f"object_{a}.png" if collar_shadow else f"{a}.png" for a in ANGLES}
    cards = {a:cv.imread(str(source/name),-1) for a,name in names.items() if (source/name).is_file()}
    missing = [a for a in ANGLES
               if a not in cards or cards[a] is None or cards[a].ndim!=3 or cards[a].shape[2]!=4]
    if missing:
        raise ValueError(f"Accepted isolated drawings missing transparent views {', '.join(missing)} in {source}")
    if collar_shadow:
        audit = folder/"_work/material-tone.json"
        checks = json.loads(audit.read_text()) if audit.is_file() else {}
        corrected = {a:soften_collar_shadow(image,(checks.get(a,{}).get("tone",{}).get("sheet_lab") or [None])[0])
                     if a in ("090","270") else (image,{"lightened_pixels":0})
                     for a,image in cards.items()}
        output = {a:im for a,(im,info) in corrected.items()}
        views = {a:info for a,(im,info) in corrected.items()}
    else:
        inventory = json.loads((root/"character.json").read_text())
        row = next((r for r in inventory["layers"] if r["id"]==key),None)
        if row is None:
            raise ValueError(f"The accepted inventory has no layer {key}")
        output,views = take_light_out(cards,item_materials.palette(row))
    out = checked(destination, Path("2-layers") / key / study)
    unused(destination / "2-layers" / key / "paint.json", *(out / names[a] for a in output))
    out.mkdir(parents=True,exist_ok=True)
    files = []
    for a,image in output.items():
        path = out/names[a]
        if not cv.imwrite(str(path),image):
            raise OSError(f"Cannot save {path}")
        files.append(str(path))
    info = {"ok":True,"source":str(source),"drawings":str(out),"files":files,"views":views}
    (destination/"2-layers"/key/"paint.json").write_text(json.dumps(info,indent=2)+"\n")
    return info
