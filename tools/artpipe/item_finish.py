"""Verify unseen artwork against observed colours, linework, and construction."""
import hashlib
import json

import cv2 as cv
import numpy as np


def sample(image, side=320):
    """Normalise scale by the longest side, retaining the original proportions."""
    mask = (image[...,3]>=128).astype("uint8")
    x,y,w,h = cv.boundingRect(mask)
    if min(w,h)<2:
        raise ValueError("Reference has no visible surface")
    size = tuple(max(2,round(length*side/max(w,h))) for length in (w,h))
    return cv.resize(image[y:y+h,x:x+w],size,interpolation=cv.INTER_AREA if max(w,h)>side else cv.INTER_CUBIC)


def appearance(image):
    patch = sample(image)
    surface = patch[...,3]>=128
    core = cv.erode(surface.astype("uint8"),np.ones((5,5),np.uint8))>0
    if core.sum()<64:
        core = surface
    if core.sum()<64:
        raise ValueError("Drawing has too little surface to verify")
    rgb = patch[...,:3]
    lab = cv.cvtColor(rgb,cv.COLOR_BGR2Lab)[core].astype(float)*[100/255,1,1]
    colour = np.median(lab,axis=0)
    gray = cv.cvtColor(rgb,cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray,26,64,L2gradient=True)
    density = float((edges[core]>0).mean())
    return colour,density


def style_check(candidate, reference):
    drawn,edges = appearance(candidate)
    observed,baseline = appearance(reference)
    distance = float(np.linalg.norm(drawn-observed))
    # A small floor keeps two genuinely plain materials comparable.
    ratio = (edges+.006)/(baseline+.006)
    if distance>19.:
        raise ValueError(f"Colour differs from the sheet crop by {distance:.1f} Lab units")
    if not .5<=ratio<=2.:
        raise ValueError(f"Edge density is {ratio:.2f} times the sheet crop")
    return {"colour_delta":round(distance,2),"edge_ratio":round(ratio,3)}


def bordering_colours(colours, seen, region):
    """Interpolate opposing measured edges across a hidden span."""
    _,nearest = cv.distanceTransformWithLabels((~seen).astype("uint8"),cv.DIST_L2,5,
                                               labelType=cv.DIST_LABEL_PIXEL)
    values = colours[seen][nearest[region]-1].astype(float)
    y,x = np.indices(seen.shape)
    left = np.maximum.accumulate(np.where(seen,x,-1),axis=1)
    right = np.minimum.accumulate(np.where(seen,x,seen.shape[1])[:,::-1],axis=1)[:,::-1]
    above = np.maximum.accumulate(np.where(seen,y,-1),axis=0)
    below = np.minimum.accumulate(np.where(seen,y,len(seen))[::-1],axis=0)[::-1]
    crossed = (left>=0)&(right<seen.shape[1])
    vertical = (above>=0)&(below<len(seen))
    across = crossed&(~vertical|((right-left)<.88*(below-above)))
    along = vertical&~across
    horizontal = across[region]
    if horizontal.any():
        rows,cols = y[region][horizontal],x[region][horizontal]
        lo,hi = left[rows,cols],right[rows,cols]
        fraction = ((cols-lo)/(hi-lo))[:,None]
        values[horizontal] = colours[rows,lo]*(1.-fraction)+colours[rows,hi]*fraction
    upright = along[region]
    if upright.any():
        rows,cols = y[region][upright],x[region][upright]
        lo,hi = above[rows,cols],below[rows,cols]
        fraction = ((rows-lo)/(hi-lo))[:,None]
        values[upright] = colours[lo,cols]*(1.-fraction)+colours[hi,cols]*fraction
    return values


def continue_surface(observed, hidden):
    """Continue the measured colour and a small amount of its local grain."""
    seen = observed[...,3]>=128
    region = hidden&~seen
    result = observed.copy()
    if not region.any():
        return result
    rgb = observed[...,:3].astype(np.float32)
    values = bordering_colours(rgb,seen,region)
    weight = cv.GaussianBlur(seen.astype(np.float32),(0,0),1.6)
    low = cv.GaussianBlur(rgb*seen[...,None],(0,0),1.6)/np.maximum(weight[...,None],1e-6)
    _,nearest = cv.distanceTransformWithLabels((~seen).astype("uint8"),cv.DIST_L2,5,
                                               labelType=cv.DIST_LABEL_PIXEL)
    grain = (rgb-low)[seen][nearest[region]-1]
    colour = np.zeros_like(rgb)
    colour[region] = values
    smooth_mask = (seen|region).astype(np.float32)
    colour[seen] = rgb[seen]
    softness = np.clip(np.sqrt(region.sum())/12.,1.1,4.)
    base = cv.GaussianBlur(colour*smooth_mask[...,None],(0,0),softness)
    base /= np.maximum(cv.GaussianBlur(smooth_mask,(0,0),softness)[...,None],1e-6)
    values = .35*values+.65*base[region]
    result[region,:3] = np.rint(np.clip(values+.35*np.clip(grain,-15.,15.),0.,255.)).astype(np.uint8)
    result[region,3] = 255
    return result


def continue_cloth(image, seen, region):
    """Extend nearby cloth colour and reflect its interior grain into the gap."""
    result = image.copy()
    if not region.any() or not seen.any():
        return result
    rgb = image[...,:3].astype(np.float32)
    source = rgb*seen[...,None]
    colour = np.zeros((int(region.sum()),3),np.float32)
    answered = np.zeros(len(colour),bool)
    for sigma in (2.,5.,10.,20.,40.):
        weight = cv.GaussianBlur(seen.astype(np.float32),(0,0),sigma)
        good = ~answered&(weight[region]>.002)
        if good.any():
            field = cv.GaussianBlur(source,(0,0),sigma)
            colour[good] = field[region][good]/weight[region][good,None]
            answered |= good
        if answered.all():
            break
    colour[~answered] = np.median(rgb[seen],axis=0)
    fine_weight = cv.GaussianBlur(seen.astype(np.float32),(0,0),1.5)
    fine_base = cv.GaussianBlur(source,(0,0),1.5)/np.maximum(fine_weight[...,None],1.e-6)
    _,labels = cv.distanceTransformWithLabels((~seen).astype(np.uint8),cv.DIST_L2,5,
                                              labelType=cv.DIST_LABEL_PIXEL)
    ys,xs = np.nonzero(seen)
    ny,nx = np.nonzero(region)
    nearest = labels[region]-1
    dy,dx = ys[nearest],xs[nearest]
    ry,rx = (2*dy-ny).clip(0,len(image)-1),(2*dx-nx).clip(0,image.shape[1]-1)
    usable = seen[ry,rx]&((ry!=dy)|(rx!=dx))
    colour[usable] += .65*(rgb-fine_base)[ry[usable],rx[usable]].clip(-6.,6.)
    result[region,:3] = np.rint(colour.clip(0.,255.)).astype(np.uint8)
    return result


class SkinShown(ValueError):
    """A filled patch shows skin where the garment goes on."""


def fill_check(candidate, observed, hidden, skin=(), *, lines=True):
    """Check each edit against the original material directly beside it.

    A whole drawing may carry seams the picture does not show, so its linework is not compared (lines=False)."""
    seen = observed[...,3]>=128
    edit = hidden&~seen&(candidate[...,3]>=128)
    if edit.sum()<12:
        return {"fill_mismatch_fraction":0.,"fill_skin_fraction":0.}
    lab = cv.cvtColor(candidate[...,:3],cv.COLOR_BGR2Lab).astype(np.float32)*[100./255.,1.,1.]
    bordering = np.zeros_like(lab)
    bordering[edit] = bordering_colours(lab,seen,edit)
    count,groups,stats,_ = cv.connectedComponentsWithStats(edit.astype("uint8"))
    worst,skin_worst = 0.,0.
    has_skin_patch = False
    edge_ratios = []
    gray = cv.cvtColor(candidate[...,:3],cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray,26,64,L2gradient=True)>0
    kernel = np.ones((3,3),np.uint8)
    swatches = np.asarray(skin)
    for index in range(1,count):
        if stats[index,cv.CC_STAT_AREA]<12:
            continue
        match = groups==index
        filled,border = lab[match],bordering[match]
        colour_error = np.linalg.norm((filled-border)*[.70,1.,1.],axis=1)
        wrong = float((colour_error>25.).mean())
        skin_share = 0.
        if len(swatches):
            skin_distance = np.linalg.norm((filled[:,None]-swatches)*[.32,1.,1.],axis=2).min(1)
            cloth_distance = np.linalg.norm((filled-border)*[.32,1.,1.],axis=1)
            resembles_skin = (skin_distance<12.)&(cloth_distance>10.)&(skin_distance+2.<cloth_distance)
            skin_share = float(resembles_skin.mean())
            suspect = np.zeros(seen.shape,dtype=np.uint8)
            suspect[match] = resembles_skin
            _,_,areas,_ = cv.connectedComponentsWithStats(suspect)
            if len(areas)>1:
                has_skin_patch |= areas[1:,cv.CC_STAT_AREA].max()>=max(16,.006*match.sum())
        worst,skin_worst = max(worst,wrong),max(skin_worst,skin_share)
        interior = cv.erode(match.astype("uint8"),kernel)>0
        if interior.sum()>=64:
            # Compare with nearby material of the same tone, including
            # lining on either side of a gap in an outer garment.
            rim = cv.dilate(match.astype("uint8"),kernel,iterations=12)>0
            donor = rim&(cv.erode(seen.astype("uint8"),kernel)>0)
            reference = np.median(bordering[interior],axis=0)
            same_material = donor&(np.linalg.norm((lab-reference)*[.85,1.,1.],axis=2)<22.)
            if same_material.sum()>=64:
                ratio = (edges[interior].mean()+.012)/(edges[same_material].mean()+.012)
                edge_ratios.append(float(ratio))
    if has_skin_patch or skin_worst>.013:
        raise SkinShown(f"Skin colour appears in {skin_worst:.0%} of a filled patch")
    if worst>.28:
        raise ValueError(f"{worst:.0%} of a filled patch differs from its bordering material")
    if lines and any(not .5<=ratio<=2. for ratio in edge_ratios):
        raise ValueError("Filled linework differs from its bordering material")
    return {"fill_mismatch_fraction":round(worst,3),"fill_skin_fraction":round(skin_worst,3),
            "fill_edge_ratios":[round(ratio,3) for ratio in edge_ratios]}



class ReviewUnavailable(ValueError):
    """A drawing has no completed construction check."""



def construction_prompt(row, angle, views):
    same_view = bool(views) and all(view==angle for view in views)
    comparison = (
        "The observed panel is a partial crop from this same camera. Both panels have been clipped to the "
        "same jointly observed area. Count only parts the reference clearly shows. A candidate may continue "
        "its surface through those gaps. A blank region alone cannot establish a missing part or wrong camera."
        if same_view else
        "Use the stated cameras for the panels. Visibility and apparent position can change with the turn. "
        "Compare the physical attachment of each feature that can be seen."
    )
    return (
        f"Inspect this drawing of {row['name']} for its {int(angle)} degree turn. "
        "The first panel is the candidate and the other panels are measured views of the same object. "
        f"The measured views, in order, are {', '.join(str(int(k))+' degrees' for k in views)}. "
        f"{comparison} "
        "Compare the number and kind of physical parts, including straps, hanging ends, "
        "cuffs, openings, slits, flaps, buckles and fastenings. Ignore styling, tiny decoration, "
        "foreshortening and parts genuinely hidden at this angle. A change in which parts are "
        "visible is expected. Reject an added, duplicated, substituted or wrongly missing part. "
        'Return JSON only {"passes": true, "reason": "short observation"}. '
        "Use false only when you can identify a specific visible feature and explain its disagreement."
    )


def construction_check(work, row, angle, candidate, guides, *, retry=0, views=()):
    """Count distinct physical parts even where they join in the silhouette."""
    import art_config
    import vlm_client

    work.mkdir(parents=True,exist_ok=True)
    prompt = construction_prompt(row,angle,views)
    images = [sample(item,512) for item in (candidate,*guides)]
    digest = hashlib.sha256(prompt.encode()+b"".join(
        i.tobytes()+str(i.shape).encode() for i in images)).hexdigest()
    record = work/f"construction-{angle}-{retry}.json"
    if record.is_file():
        cached = json.loads(record.read_text())
        if cached.get("input")==digest:
            return cached["answer"]
    local = vlm_client.configured("gate") and art_config.resolve("gate")["type"]=="local"
    if not local and not vlm_client.configured("vision"):
        raise ReviewUnavailable("Part counts and kinds could not be checked because no vision model is named.")
    files = []
    for index,image in enumerate(images):
        path = work/f"construction-{angle}-{retry}-{index}.png"
        alpha = image[...,3,None].astype(float)/255
        flat = np.rint(image[...,:3]*alpha+255*(1-alpha)).astype("uint8")
        if not cv.imwrite(str(path),flat):
            raise OSError(f"Could not write {path}")
        files.append(path)
    try:
        if local:
            from PIL import Image, ImageDraw
            from capabilities.lookreview.run import read_image
            from picture_gate import _read
            from vision_findings import parse_any

            width = 288
            plate = Image.new("RGB",(width*len(files),width+28),"white")
            note = ImageDraw.Draw(plate)
            labels = (f"Candidate {angle}",*(f"Observed {view}" for view in views))
            for i,path in enumerate(files):
                picture = read_image(path).convert("RGB")
                picture.thumbnail((width-10,width-10))
                plate.paste(picture,(i*width+(width-picture.width)//2,28+(width-picture.height)//2))
                label = labels[i] if i<len(labels) else "Observed"
                note.text((i*width+8,6),label,fill="black")
            answer = parse_any(_read([([plate],0)],question=prompt,max_tokens=220)[0])
        else:
            with vlm_client.use_role("vision",within=100):
                answer = vlm_client.ask_json(prompt,files,max_tokens=450,seed=0)
    except (OSError,RuntimeError,ValueError) as exc:
        raise ReviewUnavailable("The construction review did not finish on its configured device.") from exc
    if not isinstance(answer,dict) or not isinstance(answer.get("passes"),bool):
        raise ReviewUnavailable("The construction reviewer did not return a usable verdict.")
    answer = {"passes":answer["passes"],"reason":str(answer.get("reason",""))[:280]}
    record.write_text(json.dumps({"input":digest,"answer":answer},indent=2)+"\n")
    return answer
