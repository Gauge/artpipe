"""Fit and audit a placed drawing against independent wrap evidence."""
import cv2 as cv
import numpy as np

import item_detail


SIDE_LIMIT = 4.
HEIGHT_LIMIT = 6.
TONE_LIMIT = np.array([4.,3.,3.])
SCALE_LIMIT = .15
# Byte levels per channel between a delivered patch and its tone-matched cut.
# One for the Lab round trip of the tone step, one for rounding to bytes.
COLOUR_LIMIT = 2
RIM_INSET = 4.
TURN = ("000","090","180","270")


def bounds(mask):
    return np.array(cv.boundingRect(mask.astype(np.uint8)))


def span(mask):
    return np.column_stack((np.argmax(mask,axis=1),
                            mask.shape[1]-1-np.argmax(mask[:,::-1],axis=1)))


def smooth_mask(mask):
    """Keep substantial parts and soften one-pixel notches in their outline."""
    if not mask.any():
        return mask
    openings = np.zeros_like(mask)
    hcount, hids, hstats, _ = cv.connectedComponentsWithStats((~mask).astype(np.uint8))
    if hcount > 1:
        exterior = np.unique(np.r_[hids[0], hids[-1], hids[:, 0], hids[:, -1]])
        genuine = hstats[:, cv.CC_STAT_AREA] >= 16
        genuine[exterior] = False
        genuine[0] = False
        openings = genuine[hids]
    area = mask.sum()
    radius = max(1,round(.025*min(bounds(mask)[2:])))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    opened = cv.morphologyEx(mask.astype(np.uint8),cv.MORPH_OPEN,kernel)>0
    if opened.sum()>=.94*area:
        mask = opened
    count,ids,stats,_ = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    if count<2:
        return mask
    keep = stats[:,cv.CC_STAT_AREA]>=.005*area
    keep[0] = False
    mask = keep[ids]
    field = item_detail.distance(~mask)-item_detail.distance(mask)
    return (cv.GaussianBlur(field,(7,7),1.15)>0.) & ~openings


def scale_needed(image, target):
    source = bounds(image[...,3]>=128)
    destination = bounds(target)
    if min(*source[2:],*destination[2:])<2:
        raise ValueError("The drawing or registered mask is empty")
    return destination[2:]/source[2:]


def take_score(image,target,unknown,*,support=None):
    """Score a whole take on measured pixels before contour continuation."""
    if image.shape[:2]!=target.shape:
        raise ValueError("The take does not use the registered camera")
    has_support = support is not None and bool(support.any())
    effective = (target | support) if has_support else target
    scale = scale_needed(image,effective)
    error = float(np.max(abs(scale-1.)))
    if error>SCALE_LIMIT:
        raise ValueError(f"Registered redraw required for scale {scale[0]:.3f} by {scale[1]:.3f}")
    source = bounds(image[...,3]>=128)
    dest = bounds(effective)
    dx,dy = dest[:2]-source[:2]*scale
    affine = np.float32([[scale[0],0.,dx],[0.,scale[1],dy]])
    mask = cv.warpAffine(image[...,3],affine,(target.shape[1],target.shape[0]),flags=cv.INTER_NEAREST)>=128
    measured = (~unknown | support) if has_support else ~unknown
    overlap = (mask&effective&measured).sum()/max(1,((mask|effective)&measured).sum())
    return float(1.-overlap),error


def fit(image, target, unknown, *, support=None, preserve=None):
    """Align the whole drawing, then gradually adjust widths outside its centre."""
    has_support = support is not None and bool(support.any())
    effective = (target | support) if has_support else target
    sx,sy = scale_needed(image,effective)
    if max(abs(sx-1.),abs(sy-1.))>SCALE_LIMIT:
        raise ValueError(f"Registered redraw required for scale {sx:.3f} by {sy:.3f}")
    source = bounds(image[...,3]>=128)
    destination = bounds(effective)
    dx,dy = destination[:2]-source[:2]*[sx,sy]
    matrix = np.float32([[sx,0.,dx],[0.,sy,dy]])
    h,w = target.shape
    # A cut kept from this camera's own sheet is registered already. A smoothed
    # outline one pixel wider must not resample its paint across trim edges.
    registered = preserve is not None
    identity = registered or (abs(sx-1.)<1.e-6 and abs(sy-1.)<1.e-6 and abs(dx)<1.e-6 and abs(dy)<1.e-6)
    # Premultiply to keep transparent paper out of the interpolated cloth.
    paint = image.astype(np.float32)/255.
    paint[...,:3] *= paint[...,3:]
    moved = paint.copy() if identity else cv.warpAffine(paint,matrix,(w,h))
    warped = not identity
    mask = moved[...,3]>=.5
    a,b = span(mask),span(effective)
    usable = mask.any(1)&effective.any(1)
    rows = np.flatnonzero(usable)
    if rows.size and not registered:
        difference = b[rows]-a[rows]
        # Partly hidden rows and rows crossing a cuff or hem are weak
        # guides for the deformation. Keep the nearest stable cloth width.
        source_width = np.maximum(1,a[rows,1]-a[rows,0])
        supported = (effective[rows].sum(1)>=.46*source_width)&(source_width>=8)
        if supported.any():
            delta = np.column_stack([np.interp(np.arange(h),rows[supported],difference[supported,i])
                                     for i in (0,1)]).astype(np.float32)
            limit = .11*destination[2]
            delta = cv.GaussianBlur(delta.clip(-limit,limit),(1,0),max(4.,.024*destination[3]))
            if float(np.max(np.abs(delta)))>=1.e-3:
                grid_y,grid_x = np.indices(target.shape,dtype=np.float32)
                source_left,source_right = a.T
                center = (source_left+source_right)*.5
                width = np.maximum(1,source_right-source_left)
                x = (grid_x-center[:,None])/width[:,None]
                left = np.clip((-x-.22)/.28,0.,1.)
                right = np.clip((x-.22)/.28,0.,1.)
                cx = (grid_x-left*delta[:,0,None]-right*delta[:,1,None]).astype(np.float32)
                moved = cv.remap(moved,cx,grid_y,cv.INTER_LINEAR)
                warped = True
    moved[...,:3] /= np.maximum(moved[...,3:],1.e-6)
    result = image.copy() if not warped else np.rint(255*moved.clip(0.,1.)).astype(np.uint8)
    painted = result[...,3]>=128
    missing = effective & ~painted
    if missing.any():
        from item_finish import continue_cloth

        reach = item_detail.distance(painted)[missing]
        if np.percentile(reach,95)>.11*min(destination[2:]) or missing.sum()>.14*effective.sum():
            raise ValueError("The measured outline would require inventing cloth beyond the drawing")
        join = painted & (item_detail.distance(~painted)<=4.) & (item_detail.distance(missing)<=4.)
        result = continue_cloth(result,painted&~join,missing|join)
    columns = np.arange(w)[None,:]
    interior = effective.any(1)[:,None]&(columns>=b[:,0,None])&(columns<=b[:,1,None])
    alpha = effective | (painted & unknown & interior)
    if (unknown&~alpha).any():
        count,holes,sizes,_ = cv.connectedComponentsWithStats((~alpha).astype(np.uint8))
        exterior = np.unique(np.r_[holes[0],holes[-1],holes[:,0],holes[:,-1]])
        covered = np.bincount(holes[unknown],minlength=count)
        area = sizes[:,cv.CC_STAT_AREA]
        fill = ((area<=.005*effective.sum())&(covered>=.65*np.maximum(1,area)))|(area<=.0005*effective.sum())
        fill[exterior] = False
        fill[0] = False
        repair = fill[holes]
        if repair.any():
            from item_finish import continue_cloth

            result = continue_cloth(result,alpha,repair)
            alpha |= repair
    if preserve is not None and not warped:
        preserve_alpha = preserve[...,3]
        partial = (preserve_alpha>0)&(preserve_alpha<255)
        keep_opaque = alpha&(preserve_alpha==255)
        extra = alpha&(preserve_alpha==0)
        if extra.any():
            result[~alpha] = 0
            result[...,3] = alpha.astype(np.uint8)*255
            result = item_detail.smooth_alpha(result)
            result[...,3] = np.where(alpha,np.maximum(result[...,3],128),np.minimum(result[...,3],127))
            near_extra = cv.dilate(extra.astype(np.uint8),np.ones((5,5),np.uint8))>0
            result[~alpha & ~partial & ~near_extra] = 0
            result[keep_opaque,3] = 255
        else:
            result[~alpha & ~partial] = 0
            result[keep_opaque,3] = 255
        if has_support:
            result[support] = image[support]
            result[support,3] = 255
        # Filling a missing outline pixel blends into its painted neighbours.
        result[keep_opaque,:3] = image[keep_opaque,:3]
        if partial.any():
            result[partial] = preserve[partial]
    else:
        result[~alpha] = 0
        result[...,3] = alpha.astype(np.uint8)*255
        result = item_detail.smooth_alpha(result)
        result[...,3] = np.where(alpha,np.maximum(result[...,3],128),np.minimum(result[...,3],127))
        if has_support:
            result[support,3] = 255
    inside = item_detail.distance(~alpha)>4.
    if inside.sum()>=64:
        from item_finish import continue_cloth

        light = cv.cvtColor(result[...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)[...,0]
        bright = inside & (light>np.percentile(light[inside],95)+16.)
        _,ids,sizes,_ = cv.connectedComponentsWithStats(bright.astype(np.uint8))
        dust = bright & (sizes[ids,cv.CC_STAT_AREA]<=.0005*effective.sum())
        if has_support:
            dust &= ~support
        if dust.any():
            result = continue_cloth(result,alpha&~dust,dust)
    return result


def opposite_profile(image, source, target):
    """Mirror only when the two independently measured side masks agree."""
    if source.shape!=target.shape or not source.any() or not target.any():
        raise ValueError("The opposite side has no independent mask in this camera")
    source = source[:,::-1].copy()
    sx,sy,sw,sh = bounds(source)
    tx,ty,tw,th = bounds(target)
    matrix = np.float32([[1,0,tx+(tw-sw)*.5-sx],[0,1,ty+(th-sh)*.5-sy]])
    size = target.shape[1],target.shape[0]
    moved = cv.warpAffine(source.astype(np.uint8),matrix,size,flags=cv.INTER_NEAREST)>0
    overlap = (moved&target).sum()/max(1,(moved|target).sum())
    if overlap<.90:
        raise ValueError(f"Mirrored side masks overlap by {overlap:.1%}; need 90%")
    flipped = cv.warpAffine(image[:,::-1],matrix,size,flags=cv.INTER_NEAREST)
    return flipped,float(overlap)


def rim_map(image):
    mask = image[...,3]>=128
    depth = item_detail.distance(~mask)
    core = mask & (depth>=RIM_INSET)
    rim = (image[...,3]>0)&~core
    if not rim.any() or not core.any():
        return None
    # Paper can already contaminate the nominal donor strip. Refuse a
    # bright halo only where it connects back to the edge of the cutout.
    deeper = core & (depth>=2.5*RIM_INSET)
    if deeper.sum()>=64:
        light = cv.cvtColor(image[...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)[...,0]
        limit = np.percentile(light[deeper],90)+12.
        width = min(bounds(mask)[2:])
        bright = mask & (depth<max(3.*RIM_INSET,.10*width)) & (light>limit)
        _,groups,_,_ = cv.connectedComponentsWithStats(bright.astype(np.uint8))
        fringe = bright & np.isin(groups,np.unique(groups[bright&(depth<=RIM_INSET+3.)]))
        rim |= fringe
        core &= ~fringe
    return rim,core


def rim_check(image, known=None):
    """Measure rim lightness mismatch against nearby interior cloth.

    `known` marks edge paint that the picture itself shows as a band of the
    piece, like a border or a stripe. That is no halo."""
    rim = rim_map(image)
    if rim is None:
        return {"status":"unmeasured"}
    from item_finish import continue_cloth

    zone,core = rim
    expected = continue_cloth(image,core,zone)
    light = cv.cvtColor(image[...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)[...,0]
    reference = cv.cvtColor(expected[...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)[...,0]
    error = np.abs(light-reference)
    if known is not None:
        error[known] = 0.
    error = error[zone]
    q95 = float(np.percentile(error,95))
    return {"status":"pass" if q95<=4. else "fail","delta_l_p95":round(q95,2),
            "lightness_p95":round(float(np.percentile(light[zone],95)),2)}


def clean_rim(image, *, protect=None):
    """Continue nearby cloth into the rim while leaving alpha untouched."""
    from item_finish import continue_cloth

    donors = rim_map(image)
    if donors is None:
        return image
    rim,core = donors
    if protect is not None and protect.any():
        rim = rim & ~protect
        if not rim.any():
            return image
    return continue_cloth(image,core,rim)


def sheet_tone(image, style, adjust=False):
    if style is None or style.shape!=image.shape:
        return image,{"status":"unmeasured","reason":"No registered dressed-sheet crop"}
    mask = image[...,3]>=128
    exposed = style[...,3]>=128
    measured = (item_detail.distance(~mask)>3.)&(item_detail.distance(~exposed)>3.)
    if measured.sum()<64:
        return image,{"status":"unmeasured","reason":"Fewer than 64 comparable dressed pixels"}
    _,reference = item_detail.low_lab(style)
    lab,low = item_detail.low_lab(image)
    target = np.median(reference[measured],axis=0)
    candidate = np.median(low[measured],axis=0)
    if adjust:
        corrected = cv.cvtColor(lab+target-candidate,cv.COLOR_Lab2BGR)
        image = image.copy()
        alpha = image[...,3]>0
        image[alpha,:3] = np.rint(255*corrected[alpha].clip(0.,1.)).astype(np.uint8)
        _,low = item_detail.low_lab(image)
        candidate = np.median(low[measured],axis=0)
    delta = candidate-target
    return image,{"status":"pass" if np.all(np.abs(delta)<=TONE_LIMIT) else "fail",
                  "sheet_lab":target.round(2).tolist(),"drawing_lab":candidate.round(2).tolist(),
                  "delta_lab":delta.round(2).tolist(),"pixels":int(measured.sum())}


def material_reference(styles):
    """Give each dressed view equal total weight, regardless of visible area."""
    samples = {}
    for angle,style in styles.items():
        core = item_detail.distance(~(style[...,3]>=128))>3.
        if core.sum()>=64:
            lab = cv.cvtColor(style[...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)
            samples[angle] = lab[core]
    if not samples:
        return None,{}
    pixels = np.concatenate(list(samples.values()))
    weights = np.concatenate([np.full(len(p),1./len(p)) for p in samples.values()])
    median = []
    for column in pixels.T:
        order = np.argsort(column)
        half = np.searchsorted(np.cumsum(weights[order]),.5*len(samples))
        median.append(column[order[half]])
    return np.asarray(median),{angle:len(p) for angle,p in samples.items()}


def _edge_bands(mask):
    x = np.arange(mask.shape[1])[None,:]
    sides = span(mask)
    width = np.maximum(1,sides[:,1]-sides[:,0])[:,None]
    depth = item_detail.distance(~mask)>3.
    result = []
    for edge in (x-sides[:,0,None],sides[:,1,None]-x):
        inward = edge/width
        band = depth&(inward>=.06)&(inward<=.18)&(width>=25)
        result.append((band,np.clip((.40-inward)/.22,0,1)*mask))
    return result


def balance_material(images,styles,*,adjust=True,fields=None):
    """Balance material medians and the two shared flank samples of each view.

    `fields` receives the Lab offset per pixel given to each changed view."""
    target,counts = material_reference(styles)
    if target is None:
        return {a:{"status":"unmeasured","reason":"No comparable dressed cloth in any view"}
                for a in images}
    data = {}
    original_lab = {}
    for angle,image in images.items():
        mask = image[...,3]>=128
        core = item_detail.distance(~mask)>3.
        if core.sum()<64:
            continue
        lab = cv.cvtColor(image[...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)
        original_lab[angle] = lab.copy()
        if adjust:
            shift = target-np.median(lab[core],axis=0)
            if float(np.max(np.abs(shift)))>=1.e-3:
                lab += shift
        data[angle] = lab,core,_edge_bands(mask)
    seams = [(a,b) for a,b in zip(TURN,TURN[1:]+TURN[:1]) if a in data and b in data]

    def shared(a,b):
        lab_a,_,edge_a = data[a]
        lab_b,_,edge_b = data[b]
        mask_a,fade_a = edge_a[1]
        mask_b,fade_b = edge_b[0]
        if len(mask_a)!=len(mask_b):
            return None
        rows = mask_a.any(1)&mask_b.any(1)
        mask_a,mask_b = mask_a&rows[:,None],mask_b&rows[:,None]
        if min(mask_a.sum(),mask_b.sum())<64:
            return None
        delta = np.median(lab_b[mask_b],axis=0)-np.median(lab_a[mask_a],axis=0)
        return delta,fade_a,fade_b,int(rows.sum())

    for _ in range(3 if adjust else 0):
        corrections = {a: np.zeros_like(lab) for a,(lab,_,_) in data.items()}
        for a,b in seams:
            match = shared(a,b)
            if match is None:
                continue
            delta,fade_a,fade_b,_ = match
            corrections[a] += .5*fade_a[...,None]*delta
            corrections[b] -= .5*fade_b[...,None]*delta
        for a,(lab,core,_) in data.items():
            lab += corrections[a]
            lab += target-np.median(lab[core],axis=0)
    report = {}
    for angle,(lab,core,bands) in data.items():
        image = images[angle]
        if adjust and float(np.max(np.abs(lab-original_lab[angle])))>=1.e-3:
            if fields is not None:
                fields[angle] = lab-original_lab[angle]
            visible = image[...,3]>0
            rgb = cv.cvtColor(lab,cv.COLOR_Lab2BGR)
            image[visible,:3] = np.rint(255*rgb[visible].clip(0.,1.)).astype(np.uint8)
            lab = cv.cvtColor(image[...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)
            data[angle] = lab,core,bands
        median = np.median(lab[core],axis=0)
        delta = median-target
        report[angle] = {"status":"pass" if np.all(abs(delta)<=TONE_LIMIT) else "fail",
                         "sheet_lab":target.round(2).tolist(),"drawing_lab":median.round(2).tolist(),
                         "delta_lab":delta.round(2).tolist(),"reference_views":counts,"neighbours":{}}
    for a,b in seams:
        match = shared(a,b)
        if match is not None:
            delta,_,_,rows = match
            status = "pass" if np.all(abs(delta)<=TONE_LIMIT) else "fail"
            for view,neighbour,sign in ((a,b,1),(b,a,-1)):
                report[view]["neighbours"][neighbour] = {
                    "status":status,"delta_lab":(sign*delta).round(2).tolist(),"rows":rows}
                if status=="fail":
                    report[view]["status"] = "fail"
    for angle in images.keys()-report.keys():
        report[angle] = {"status":"unmeasured","reason":"Fewer than 64 painted interior pixels",
                         "reference_views":counts}
    return report


def tone_matched(cut, field):
    """Give a local cut the same Lab offsets as the view it was delivered in."""
    if field is None:
        return cut
    lab = cv.cvtColor(cut[...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)+field
    result = cut.copy()
    result[...,:3] = np.rint(255*cv.cvtColor(lab,cv.COLOR_Lab2BGR).clip(0.,1.)).astype(np.uint8)
    return result


def colour_audit(image, support, cut, expected):
    """Compare delivered paint with the tone-matched cut it came from.

    Opacity alone would accept any colour. `expected` is the cut after the rim
    step, so the rim may only carry the paint that step gives it. What the
    step changed against `cut` is counted separately."""
    def change(reference):
        return np.abs(image[...,:3].astype(int)-reference[...,:3]).max(axis=2)
    delta = change(expected)
    changed = delta>COLOUR_LIMIT
    observed = (cut[...,3]==255)&(image[...,3]>=128)&~support
    generated,visible = int((changed&support).sum()),int((changed&observed).sum())
    rim = change(cut)[observed&~changed]
    return {"status":"fail" if generated or visible else "pass","limit":COLOUR_LIMIT,
            "generated_recoloured_pixels":generated,"generated_max_change":int(delta[support].max()),
            "observed_recoloured_pixels":visible,
            "rim_repainted_pixels":int((rim>COLOUR_LIMIT).sum()),"rim_max_change":int(rim.max(initial=0))}


def support_audit(image, support, skin=None):
    """Verify every declared generated pixel survived fitting as opaque support."""
    if support is None or not support.any():
        return None
    declared = int(support.sum())
    conflict = int((support&skin).sum()) if skin is not None else 0
    alpha = image[...,3]
    supported = int((alpha[support]>=128).sum())
    opaque = int((alpha[support]==255).sum())
    dropped = declared-supported
    non_opaque = declared-opaque
    if conflict:
        return {"status":"uncertain","declared_pixels":declared,"supported_pixels":supported,
                "opaque_pixels":opaque,"dropped_pixels":dropped,"non_opaque_pixels":non_opaque,
                "skin_conflict_pixels":conflict,
                "reason":f"Declared generated support overlaps {conflict} exposed skin pixels"}
    ok = dropped==0 and non_opaque==0
    report = {"status":"pass" if ok else "fail","declared_pixels":declared,
              "supported_pixels":supported,"opaque_pixels":opaque,
              "dropped_pixels":dropped,"non_opaque_pixels":non_opaque}
    if not ok:
        soft = non_opaque-dropped
        report["reason"] = f"Fitting dropped {dropped} and softened {soft} declared generated pixels"
    return report


def audit(image, target, unknown, style, skin=None, tone=None, *, support=None, reference=None, known=None):
    """Measure both envelope sides on each known row, plus tone and rim."""
    if tone is None:
        _,tone = sheet_tone(image,style)
    leak = int((target&skin).sum()) if skin is not None else None
    skin_report = {"status":("unmeasured" if leak is None else "fail" if leak else "pass"),
                   "visible_pixels":leak}
    rim_report = rim_check(image,known)
    has_support = support is not None and bool(support.any())
    gen_report = support_audit(image,support,skin) if has_support else None
    if gen_report is not None and gen_report["status"]=="pass" and reference is not None:
        colour = colour_audit(image,support,*reference)
        gen_report["colour"] = colour
        if colour["status"]=="fail":
            gen_report.update(status="fail",reason=(
                f"Fitting changed the colour of {colour['generated_recoloured_pixels']} generated and "
                f"{colour['observed_recoloured_pixels']} observed pixels"))
    honorable = (support&~skin) if (has_support and skin is not None) else support
    effective = (target|honorable) if (has_support and honorable.any() and gen_report["status"]!="uncertain") else target
    known_mask = (~unknown|honorable) if (has_support and honorable.any() and gen_report["status"]!="uncertain") else ~unknown
    placed = image[...,3]>=128
    if not effective.any() or not placed.any():
        out = {"status":"unmeasured","reason":"Missing drawn or registered silhouette",
               "tone":tone,"rim":rim_report,"skin":skin_report}
        if gen_report is not None:
            out["generated_support"] = gen_report
        return out
    common = placed.any(1)&effective.any(1)
    rows = np.flatnonzero(common)
    a,b = span(placed),span(effective)
    known = np.pad(np.cumsum(known_mask,axis=1,dtype=np.int32),((0,0),(1,0)))
    errs = np.abs(known[rows[:,None],a[rows]]-known[rows[:,None],b[rows]])
    ty,by = np.flatnonzero(effective.any(1))[[0,-1]]
    py,ey = np.flatnonzero((placed&known_mask).any(1))[[0,-1]] if (placed&known_mask).any() else (-1,-1)
    top,bottom = int(abs(ty-py)),int(abs(by-ey))
    missing = int((effective.any(1)&~placed.any(1))[ty+int(HEIGHT_LIMIT):by-int(HEIGHT_LIMIT)+1].sum())
    # Matching row extrema does not detect an interior hole. Apply the
    # existing fit tolerance at the edges of the known target only.
    tolerance = np.ones((2*int(HEIGHT_LIMIT)+1, 2*int(SIDE_LIMIT)+1), np.uint8)
    core = cv.erode((effective & known_mask).astype(np.uint8), tolerance) > 0
    missing_core = int((core & ~placed).sum())
    left,right = errs.max(axis=0).tolist() if len(rows) else [None,None]
    edge = {"left_px":left,"right_px":right,"top_px":top,"bottom_px":bottom,
            "rows":int(len(rows)),"missing_internal_rows":missing,"missing_core_pixels":missing_core,
            "scale_xy":scale_needed(image,effective).round(4).tolist()}
    edge["status"] = ("pass" if len(rows) and not missing and not missing_core and max(left,right)<=SIDE_LIMIT
                      and max(top,bottom)<=HEIGHT_LIMIT else "fail")
    checks = [edge["status"],tone["status"],rim_report["status"],skin_report["status"]]
    if gen_report is not None:
        checks.append(gen_report["status"])
    status = ("fail" if "fail" in checks else "uncertain" if "uncertain" in checks
              else "unmeasured" if "unmeasured" in checks else "pass")
    result = {"status":status,"edge":edge,"tone":tone,"rim":rim_report,"skin":skin_report}
    if gen_report is not None:
        result["generated_support"] = gen_report
    return result


def redraw_guide(image, target, style):
    """Mark the measured shape as a guide, before asking for new artwork."""
    x,y,w,h = bounds(target)
    a,b,c,d = bounds(image[...,3]>=128)
    crop = image[b:b+d,a:a+c]
    solid = crop[...,3]>=128
    _,nearest = cv.distanceTransformWithLabels((~solid).astype(np.uint8),cv.DIST_L2,5,
                                               labelType=cv.DIST_LABEL_PIXEL)
    filled = crop[solid,:3][nearest-1]
    rgb = np.zeros_like(image[...,:3])
    rgb[y:y+h,x:x+w] = cv.resize(filled,(w,h),interpolation=cv.INTER_LINEAR)
    return sheet_tone(item_detail.layer_image(rgb,target),style,adjust=True)[0]


def place_new(crop,target,span=842):
    """Undo the guide's uniform study enlargement, without fitting its axes."""
    x,y,w,h = bounds(target)
    ratio = max(w,h)/span
    patch = cv.resize(crop,None,fx=ratio,fy=ratio,interpolation=cv.INTER_AREA)
    ph,pw = patch.shape[:2]
    matrix = np.float32([[1.,0.,x+(w-pw)*.5],[0.,1.,y+(h-ph)*.5]])
    return cv.warpAffine(patch,matrix,(target.shape[1],target.shape[0]))
