"""Transfer supported pigment and paired-light relief on the registered surface."""
from collections import defaultdict
from dataclasses import dataclass
import math

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from capabilities.retexture import mesh, raster
from workbench import fitviews_paint
from workbench.sight import from_glb, to_glb

LUMA = np.float32([.2126, .7152, .0722])
TILT = .065
BLOCK = 500_000               # texels worked on at once
RELIEF_LIMIT = .16
GLINT_LIMIT = .32


def blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)


def log_luma(rgb):
    return np.log(np.maximum(rgb @ LUMA, .012))


def band(a, small=1., large=4.):
    return blur(a, small) - blur(a, large)


def fine_score(reference, render, core):
    """Same-position Lab band error and energy at two native pixel scales."""
    # Remove silhouette and hard joint transitions from the material-detail metric.
    mask = ndimage.binary_erosion(core, iterations=6)
    if mask.sum() < 100:
        return None
    a, b = (cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2Lab) for x in (reference, render))
    ref = [band(a, r, 2.3*r)[mask] for r in (.65, 1.6)]
    got = [band(b, r, 2.3*r)[mask] for r in (.65, 1.6)]
    energy = sum(float(np.square(v).mean()) for v in ref)
    if energy < .003:
        return None
    err = sum(float(np.square(u-v).mean()) for u, v in zip(ref, got))
    amp = sum(float(np.square(v).mean()) for v in got)
    registered = sum(float(np.multiply(u,v).mean()) for u,v in zip(ref,got))
    return {"band_error": round(100*math.sqrt(err/energy), 3),
            "relative_energy": round(100*math.sqrt(amp/energy), 3),
            "registered_contrast": round(100*registered/energy, 3),
            "reference_band_rms_lab": round(math.sqrt(energy), 3), "pixels": int(mask.sum())}


def pattern_score(reference, render, core, sigma=2.):
    """How much of the placed colour variation wider than the fine bands arrives."""
    mask = ndimage.binary_erosion(core, iterations=4)
    if mask.sum() < 400:
        return None
    a, b = (cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2Lab) for x in (reference, render))
    weight = blur(mask.astype(np.float32), sigma)
    a, b = (blur(x*mask[..., None], sigma)/np.maximum(weight[..., None], .01) for x in (a, b))
    a, b = (x[mask]-x[mask].mean(0) for x in (a, b))
    spread = [float(np.sqrt(np.square(x[:, 1:]).sum(1).mean())) for x in (a, b)]
    if spread[0] < .8:
        return None
    return {"placed_colour": round(100*float((a[:, 1:]*b[:, 1:]).sum()/np.square(a[:, 1:]).sum()), 3),
            "colour_spread": round(100*spread[1]/spread[0], 3), "reference_colour_spread_lab": round(spread[0], 3)}


def relief_evidence(a, b, matched_a, matched_b, usable):
    """Find a localized edge in each light and a coherent change in its shading."""
    x, y = band(log_luma(a)), band(log_luma(b))
    xx, yy = blur(x*x, 2.), blur(y*y, 2.)
    corr = np.abs(blur(x*y, 2.)) / np.sqrt(xx*yy + 1e-9)
    delta = (log_luma(a) - log_luma(b)) - (log_luma(matched_a) - log_luma(matched_b))
    pattern = band(delta, .8, 5.)
    amplitude = np.sqrt(blur(pattern*pattern, 1.4))
    log_a = np.log(np.maximum(a,.016))
    log_b = np.log(np.maximum(b,.016))
    pigment_chroma = band(.5*(log_a+log_b))
    pigment_chroma -= (pigment_chroma@LUMA)[...,None]
    chroma_structure = np.sqrt(blur(np.square(pigment_chroma).mean(2), 1.5))
    fine = ((xx > .010**2) & (yy > .010**2) & (corr >= .55)
            & (amplitude >= .013 + .27*np.sqrt(np.minimum(xx, yy)) + .60*chroma_structure))
    stable = np.abs(blur(delta, 6.)) < .22
    local = usable & fine & stable
    confined = ndimage.binary_opening(local, structure=np.ones((2, 2)))
    return np.where(confined, pattern, 0).astype(np.float32), confined


def dielectric_glints(a,b,matched_a,matched_b,usable):
    """Find unresolved neutral reflections on coloured paint that move with the light."""
    def chroma(image):
        return (image.max(2)-image.min(2))/np.maximum(image.max(2),.025)

    a_l,b_l = log_luma(a),log_luma(b)
    change = (a_l-b_l) - (log_luma(matched_a)-log_luma(matched_b))
    masks = []
    for active,other,bright,expected,delta in (
            (a,b,a_l,matched_a,change),(b,a,b_l,matched_b,-change)):
        fine = band(bright,.6,5.)
        # An achromatic bright edge is only a glint when the same paint
        # shows its own chroma from the identical camera in the other light.
        muted = chroma(other)-chroma(active)
        level = active@LUMA
        excess = bright-log_luma(expected)
        coloured = chroma(other) > .32
        reflected = (coloured & (muted > .14) & (level > .29) & (active.max(2) < .997)
                     & (excess > .17) & (delta > .23) & (fine > .055))
        seeds = ndimage.binary_opening(usable & reflected,structure=np.ones((2,2)))
        if seeds.any():
            # A clipped core only locates the reflection. Include it when
            # adjacent unsaturated pixels identify the same moving glint.
            shoulder = (coloured & (muted > .085) & (level > .22)
                        & (excess > .105) & (delta > .12))
            local = ndimage.binary_dilation(seeds,iterations=8)
            seeds = ndimage.binary_propagation(seeds,mask=local & usable & (shoulder | seeds))
        masks.append(seeds)
    return masks


def glint_gain(observed, predicted):
    """Move toward the peak direction in proportion to the measured radiance excess."""
    target,base = observed@LUMA,predicted@LUMA
    headroom = np.clip((target-base)/np.maximum(1.-base,.15),0.,1.)
    return .56+.42*np.sqrt(headroom)


def pigment_wear(a,b,matched_a,matched_b,usable):
    """Recover fine pigment breaks that stay in place and keep their chroma in both lights."""
    def signal(rgb):
        return band(np.log(np.maximum(rgb,.018)),.8,5.)

    def chroma(log_rgb):
        return log_rgb-(log_rgb@LUMA)[...,None]

    p,q,r,s = (signal(img) for img in (a,b,matched_a,matched_b))
    pc,qc,rc,sc = (chroma(img) for img in (p,q,r,s))
    amplitude = np.minimum(np.linalg.norm(pc,axis=2),np.linalg.norm(qc,axis=2))
    stable = np.linalg.norm(pc-qc,axis=2) < .045+.30*amplitude
    # An already drawn pigment edge can be a few pixels off in the model.
    # Recover new small marks only, away from the existing boundary itself.
    authored = np.maximum(np.linalg.norm(rc,axis=2),np.linalg.norm(sc,axis=2))
    authored = ndimage.maximum_filter(authored,5)
    residual = .5*((p-r)+(q-s))
    novel = np.linalg.norm(chroma(residual),axis=2) > .065
    supported = usable & (amplitude > .085) & stable & (authored < .04) & novel
    supported &= np.abs((p-q-r+s)@LUMA) < .092
    supported = ndimage.binary_opening(supported,np.ones((2,2),bool))
    return np.clip(residual,-.48,.48).astype(np.float32),supported


@dataclass
class Photo:
    view: object
    owner: np.ndarray
    depth: np.ndarray
    okay: np.ndarray
    signal: np.ndarray
    baseline: np.ndarray
    feature: np.ndarray
    sharpness: np.ndarray
    scale: float
    relief: np.ndarray | None = None
    evidence: np.ndarray | None = None
    glints: np.ndarray | None = None
    wear: np.ndarray | None = None


def capture(views, renderer_for, read_picture, *, pair_relief, light, spp, pair_glints=None):
    """Record native images and compatible surface hits without rescaling the crops."""
    records, pairs = [], defaultdict(dict)
    for view in views:
        size = view.camera.size[0]
        renderer = renderer_for(size)
        renderer.pose(view)
        owner, _, facing, diffuse, points, shadow = renderer.hits(geometry=True)
        denoiser = renderer_for.denoisers[size]
        predicted = np.asarray(renderer.photograph(spp, denoiser)).copy() * light.exposure
        ref, alpha = read_picture(view, size)
        fg = (alpha > .99) if alpha is not None else owner >= 0
        yes = (owner >= 0) & fg
        same = ndimage.minimum_filter(owner, size=5) == ndimage.maximum_filter(owner, size=5)
        # Reject occlusion steps and predicted cast shadows, including their margins.
        raw = (points - to_glb(view.camera.at)) @ view.frame()[0][2]
        depth = np.where(owner >= 0, raw, -1000).astype(np.float32)
        pixel = 1 / (1000 * view.camera.scale)
        stepped = (ndimage.maximum_filter(depth, 3) - ndimage.minimum_filter(depth, 3)) > 6*pixel
        geom = ndimage.binary_erosion(yes & same & ~stepped, iterations=2)
        unshadowed = ~ndimage.binary_dilation(shadow, iterations=3)
        visible = geom & (facing > .28) & unshadowed
        safe = visible & (ref.max(axis=2) < .94) & (ref.max(axis=2) > .028)
        residual = (np.log(np.maximum(ref, .016)) - np.log(np.maximum(predicted, .016))).astype(np.float32)
        # Keep pigment deviations at texture scale. A large low-frequency residual can
        # be missing shape, incorrect pose or reflectance that the data cannot separate.
        weight = geom.astype(np.float32)
        ambient_residual = blur((residual @ LUMA)*weight, 7.) / np.maximum(blur(weight,7.),.01)
        # Close photos retain somewhat broader marks.
        large = 12. if view.pair else 6.
        local_weight = np.maximum(blur(weight,large)[...,None],.01)
        pigment = residual - blur(residual*weight[...,None], large) / local_weight
        baseline = np.log(np.maximum(predicted,.016)).astype(np.float32)
        baseline -= blur(baseline*weight[...,None],large) / local_weight
        okay = safe & (np.abs(ambient_residual) < .48)
        # The fitted shape-frame half vector and the recorded second light guard specular patches.
        okay &= diffuse | (np.abs(pigment @ LUMA) < .045)
        okay &= fitviews_paint.compatible(predicted, ref)
        sharp = np.sqrt(blur(np.square(band(log_luma(ref), .7, 3.)), 2.))
        signal = np.clip(pigment, -.72, .72).astype(np.float16)
        photo = Photo(view, owner.astype(np.int32), depth, okay, signal, baseline.astype(np.float16),
                      band(log_luma(ref),.9,4.5).astype(np.float16),
                      np.clip(sharp, 0, .25).astype(np.float16), view.camera.scale)
        if view.pair is not None:
            pairs[view.pair][view.low_side] = (photo, ref, predicted, safe, visible, diffuse)
        if not view.low_side:
            records.append(photo)

    for pair in pairs.values():
        if set(pair) != {False, True}:
            continue
        first, a, ra, good_a, shown_a, matte_a = pair[False]
        second, b, rb, good_b, shown_b, matte_b = pair[True]
        both = good_a & good_b
        delta, evidence = relief_evidence(a, b, ra, rb, both)
        wear,marked = pigment_wear(a,b,ra,rb,both & matte_a & matte_b)
        if marked.any():
            first.wear = np.dstack((wear*marked[...,None],marked))
            first.okay &= ~marked
            evidence &= ~marked
        # Suppress view-dependent fine intensity changes in the pigment pass.
        change = band((log_luma(a) - log_luma(b)) - (log_luma(ra) - log_luma(rb)), .8, 5.)
        first.okay &= ~((np.abs(change) > .10) & both)
        # The native low-side photo can corroborate detail even though its light
        # cannot by itself separate relief from surface colour.
        shared = first.okay & second.okay & both & (np.abs(change) <= .045)
        first.signal[shared] = .75*first.signal[shared] + .25*second.signal[shared]
        side_source = ~first.okay & second.okay & both & ~marked & (np.abs(change) <= .045)
        first.signal[side_source] = second.signal[side_source]
        first.okay |= side_source
        if pair_relief and np.count_nonzero(evidence) >= 40:
            n = pair_relief(first.view, second.view, delta, evidence)
            if n is not None:
                first.relief, first.evidence = n, evidence
        if pair_glints:
            glints = dielectric_glints(a,b,ra,rb,shown_a & shown_b)
            if sum(np.count_nonzero(mask) for mask in glints) >= 28:
                gains = (glint_gain(a,ra),glint_gain(b,rb))
                tilt,support = pair_glints(first.view,second.view,glints,gains)
                if support.any():
                    first.glints = np.dstack((tilt,support))
                    first.okay &= ~support
    return records


@dataclass
class Chart:
    region: int
    box: tuple
    row: np.ndarray
    col: np.ndarray
    part: np.ndarray
    point: np.ndarray
    normal: np.ndarray
    sign: np.ndarray

    @property
    def shape(self):
        left, top, right, bottom = self.box
        return bottom-top, right-left


def atlas_chart(model, region, number, size, copies):
    triangles, pos, norm, owner, sign = [], [], [], [], []
    for i in region.indices:
        part = model.parts[i]
        uv = part.uv[part.tris]
        p = part.pos[part.tris]
        n = part.normal[part.tris]
        e, f = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        handed = np.sign(e[:, 0]*f[:, 1] - e[:, 1]*f[:, 0])
        signed = (np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]) * n[:, 0]).sum(1)
        handed *= np.where(signed < 0, -1, 1)
        for tile, take in copies(uv, region.wrap):
            if len(tile):
                triangles.append(tile*size)
                pos.append(p[take])
                norm.append(n[take])
                owner.append(np.full(len(take), i, np.int32))
                sign.append(handed[take])
    uv = np.concatenate(triangles)
    left, top = np.maximum(0, np.floor(uv.min((0,1))).astype(int)-4)
    right, bottom = np.minimum(size, np.ceil(uv.max((0,1))).astype(int)+4)
    if right <= left or bottom <= top:
        return None
    faces, bary, _ = raster.fill(uv-[left,top], (right-left,bottom-top))
    rows, cols = np.where(faces >= 0)
    ids, w = faces[rows, cols], bary[rows, cols]
    if not rows.size:
        return None
    pos, norm = np.concatenate(pos), np.concatenate(norm)
    points, normals = (np.empty((len(ids), 3), np.float32) for _ in range(2))
    for start in range(0, len(ids), BLOCK):
        part = slice(start, start+BLOCK)
        points[part] = (pos[ids[part]] * w[part, :, None]).sum(1)
        normals[part] = mesh.unit((norm[ids[part]] * w[part, :, None]).sum(1))
    return Chart(number, (left,top,right,bottom), rows.astype(np.int32), cols.astype(np.int32),
                 np.concatenate(owner)[ids], points, normals, np.concatenate(sign)[ids].astype(np.float32))


@dataclass
class Candidate:
    rgb: np.ndarray
    baseline: np.ndarray
    feature: np.ndarray
    weight: np.ndarray
    pixel_scale: float
    relief: np.ndarray | None
    evidence: np.ndarray | None
    blend_weight: np.ndarray | None = None
    glints: np.ndarray | None = None
    wear: np.ndarray | None = None


def chart_signal(values, at, iy, ix, shape, facing):
    """Sample a masked camera signal without interpolating unsupported neighbors."""
    if values is None:
        return None
    sampled = raster.sample(values,at[:,0],at[:,1])
    supported = sampled[:,-1] > .6
    if not supported.any():
        return None
    anchors = sampled[supported,-1]
    out = np.zeros((*shape,sampled.shape[1]),np.float32)
    r,c = iy[supported],ix[supported]
    out[r,c,:-1] = sampled[supported,:-1]/anchors[:,None]
    out[r,c,-1] = anchors*facing[supported]**4
    return out


def project(chart, photo):
    camera = photo.view.camera
    axes, center, half = photo.view.frame()
    if camera.distance:
        xy, _ = camera.project(from_glb(chart.point))
        eye = to_glb(camera.at) + axes[2]*(camera.distance/1000)
        vdir = mesh.unit(eye-chart.point)
        facing = (chart.normal*vdir).sum(1)
    else:
        xy = ((chart.point-center) @ axes[:2].T) * [1,-1] / (2*half) + .5
        xy *= camera.size
        facing = chart.normal @ axes[2]
    z = (chart.point - to_glb(camera.at)) @ axes[2]
    col, row = np.floor(xy).astype(np.int32).T
    h,w = photo.owner.shape
    inside = (row >= 0) & (row < h) & (col >= 0) & (col < w) & (facing > .30)
    col, row = np.clip(col,0,w-1), np.clip(row,0,h-1)
    front = (np.abs(z-photo.depth[row,col]) < (.85 + 1./np.maximum(facing,.25))/(1000*photo.scale))
    valid = photo.okay[row,col].copy()
    if photo.evidence is not None:
        valid |= photo.evidence[row,col]
    if photo.glints is not None:
        valid |= photo.glints[row,col,2] > 0
    if photo.wear is not None:
        valid |= photo.wear[row,col,3] > 0
    keep = np.flatnonzero(inside & front & (chart.part == photo.owner[row,col]) & valid)
    if keep.size < 12:
        return None
    # Store on exactly one texel per ray hit so both views express detail on
    # the same existing surface before correspondence and source selection.
    iy, ix = chart.row[keep], chart.col[keep]
    at = xy[keep]
    ok = photo.okay[row[keep],col[keep]]
    closest = np.where(ok, facing[keep], 0)
    sharp = photo.sharpness[row[keep],col[keep]].astype(np.float32)
    score = closest**4 * (photo.scale*1000)**.73 * (.76 + np.clip(sharp*11.,0, .78))
    weight = np.zeros(chart.shape,np.float32)
    weight[iy,ix] = score
    colour = np.zeros((*chart.shape,3),np.float32)
    colour[iy,ix] = raster.sample(photo.signal, at[:,0],at[:,1])
    baseline = np.zeros_like(colour)
    baseline[iy,ix] = raster.sample(photo.baseline,at[:,0],at[:,1])
    feature = np.zeros(chart.shape,np.float32)
    feature[iy,ix] = raster.sample(photo.feature[...,None],at[:,0],at[:,1])[:,0]
    # Translate a bound in native photo pixels to the local atlas texel scale.
    px_field = np.full((*chart.shape,2), np.nan, np.float32)
    px_field[iy,ix] = at
    v = np.concatenate([np.linalg.norm(np.diff(px_field,axis=k),axis=2).ravel() for k in (0,1)])
    finite = v[np.isfinite(v) & (v > 0)]
    scale = float(np.median(finite)) if len(finite) else 1.
    knots, evidence = None, None
    if photo.relief is not None:
        supported = photo.evidence[row[keep],col[keep]]
        r, c = iy[supported], ix[supported]
        values = raster.sample(photo.relief,at[supported,0],at[supported,1])
        values[:,1] *= chart.sign[keep[supported]]
        knots = np.zeros((*chart.shape,2),np.float32)
        evidence = np.zeros(chart.shape,np.float32)
        knots[r,c] = values
        evidence[r,c] = facing[keep[supported]]**4
    glints = chart_signal(photo.glints,at,iy,ix,chart.shape,facing[keep])
    if glints is not None:
        glints[iy,ix,1] *= chart.sign[keep]
    wear = chart_signal(photo.wear,at,iy,ix,chart.shape,facing[keep])
    return Candidate(colour,baseline,feature,weight,scale,knots,evidence,glints=glints,wear=wear)


def translate(at, dx, dy, interpolation=cv2.INTER_LINEAR):
    rows, cols = np.indices(at.shape[:2], dtype=np.float32)
    return cv2.remap(at, cols+dx, rows+dy, interpolation, borderMode=cv2.BORDER_CONSTANT)


def patch_shift(anchor, other, mask, limit):
    """Find and cross-check a small displacement on a shared UV patch."""
    mask = ndimage.binary_erosion(mask, iterations=2)
    if mask.sum() < max(75, mask.size*.12):
        return None
    norm = np.sqrt(np.mean(anchor[mask]**2) * np.mean(other[mask]**2))
    if norm < .00010:
        return None
    a = np.where(mask, anchor-anchor[mask].mean(), 0).astype(np.float32)
    b = np.where(mask, other-other[mask].mean(), 0).astype(np.float32)
    window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (x,y), peak = cv2.phaseCorrelate(a.copy(), b.copy(), window)
    if peak < .14 or not .17 <= math.hypot(x,y) <= limit:
        return None
    aligned = translate(b,x,y)
    same = mask & (translate(mask.astype(np.float32),x,y) > .95)
    if same.sum() < 60:
        return None
    def correlation(u,v):
        return float((u@v)/(np.linalg.norm(u)*np.linalg.norm(v)+1e-8))
    if correlation(a[same],aligned[same]) < max(.27, correlation(a[same],b[same])+.07):
        return None
    return x,y


def register(candidate, anchor, reliable):
    """Align chart features in overlapping windows, interpolating only supported shifts."""
    h,w = anchor.shape
    if min(h,w) < 28:
        return candidate, []
    limit = min(12., 5./max(candidate.pixel_scale, .24))
    other = candidate.feature
    gy, gx = math.ceil(h/40), math.ceil(w/40)
    motion = np.zeros((gy,gx,2),np.float32)
    votes = np.zeros((gy,gx),np.float32)
    shifts = []
    for i,j in np.ndindex(gy,gx):
        y,x = int((i+.5)*h/gy),int((j+.5)*w/gx)
        win = np.s_[max(0,y-32):min(h,y+32),max(0,x-32):min(w,x+32)]
        if min(anchor[win].shape) < 18:
            continue
        valid = reliable[win] & (candidate.weight[win] > 0)
        move = patch_shift(anchor[win],other[win],valid,limit)
        if move:
            motion[i,j],votes[i,j] = move,1.
            shifts.append(math.hypot(*move)*candidate.pixel_scale)
    if not shifts:
        return candidate, shifts
    flow = cv2.resize(motion,(w,h),interpolation=cv2.INTER_LINEAR)
    confidence = cv2.resize(votes,(w,h),interpolation=cv2.INTER_LINEAR)
    flow /= np.maximum(confidence[...,None],.3)
    dx,dy = flow.transpose(2,0,1)
    weight = translate(candidate.weight,dx,dy) * (translate((candidate.weight>0).astype(np.float32),dx,dy)>.98)
    relief = translate(candidate.relief,dx,dy) if candidate.relief is not None else None
    evidence = (translate(candidate.evidence,dx,dy) * (translate((candidate.evidence>0).astype(np.float32),dx,dy)>.98)
                if candidate.evidence is not None else None)
    pigment = translate(candidate.rgb+candidate.baseline,dx,dy) - candidate.baseline
    return Candidate(np.clip(pigment,-.72,.72),candidate.baseline,translate(other,dx,dy),
                     weight,candidate.pixel_scale,relief,evidence,glints=candidate.glints,wear=candidate.wear), shifts


def anchor_features(candidates):
    """Choose a dominant observation by area, rather than matching residual ghosts."""
    best = np.zeros_like(candidates[0].weight)
    anchor = np.zeros_like(best)
    for c in candidates:
        priority = blur(c.weight,10.)
        take = (c.weight > 0) & (priority > best)
        anchor[take], best[take] = c.feature[take], priority[take]
    return anchor, best > 0


def join(candidates, *, average=False):
    if not candidates:
        return None
    shape = candidates[0].weight.shape
    total = np.zeros(shape,np.float32)
    best = np.zeros_like(total)
    votes = np.zeros_like(total,dtype=np.uint8)
    rgb = np.zeros((*shape,3),np.float32)
    mixed = np.zeros_like(rgb)
    normals = np.zeros((*shape,2),np.float32)
    evidence = np.zeros_like(total)
    for c in candidates:
        # Feather weight near the edges of view coverage, without reading across charts.
        if c.blend_weight is None:
            c.blend_weight = c.weight * np.clip(ndimage.distance_transform_edt(c.weight>0)/4.,.15,1.)
        weight = c.blend_weight
        take = weight > best
        rgb[take],best[take] = c.rgb[take],weight[take]
        total += weight
        votes += weight>0
        mixed += weight[...,None]*c.rgb
        if c.evidence is not None:
            gain = c.evidence > evidence
            evidence[gain] = c.evidence[gain]
            normals[gain] = c.relief[gain]
    mixed /= np.maximum(total[...,None],1.e-10)
    if average:
        rgb = mixed
    else:
        # One observation supplies the detail. Mix a little on coverage seams.
        # A strong, achromatic correction that disagrees with other angles is
        # more likely to be illumination or misregistration than pigment.
        lum = rgb@LUMA
        neutral = np.max(np.abs(rgb-lum[...,None]),axis=2) < .07
        unstable = (votes>=2) & neutral & (np.abs(lum)> .12) & (np.abs(lum-mixed@LUMA)> .105)
        rgb[unstable] = .65*rgb[unstable] + .35*mixed[unstable]
        rgb = .88*rgb + .12*mixed
    return rgb, best>0, normals, evidence>0


def local_signal(candidates, field, shape, channels):
    winner = np.zeros(shape,np.float32)
    signal = np.zeros((*shape,channels),np.float32)
    for candidate in candidates:
        values = getattr(candidate,field)
        if values is not None:
            take = values[...,-1] > winner
            signal[take] = values[take,:-1]
            winner[take] = values[take,-1]
    return signal,winner>0


def merge_normals(slope, relief, candidates):
    """Feather a light-derived direction in place, keeping it tied to its surface point."""
    strength = np.minimum(ndimage.distance_transform_edt(relief),1.5)/1.5
    result = np.clip(slope,-RELIEF_LIMIT,RELIEF_LIMIT)*strength[...,None]
    directions,supported = local_signal(candidates,"glints",relief.shape,2)
    if supported.any():
        feather = np.minimum(ndimage.distance_transform_edt(supported)/1.6,1.)
        net = blur(supported.astype(np.float32),.75)
        directions = blur(directions,.75)/np.maximum(net[...,None],.005)
        amplitude = np.linalg.norm(directions,axis=2)
        directions *= np.minimum(GLINT_LIMIT/np.maximum(amplitude,.001),1.)[...,None]
        result += (feather*net)[...,None]*(directions-result)
    return result, supported


def directions(model, regions, photos, size, copies):
    """Normal pictures for the regions where paired lights show relief or a moving glint."""
    photos = [photo for photo in photos if photo.relief is not None or photo.glints is not None]
    out = {}
    for j, region in enumerate(regions):
        near = [photo for photo in photos if np.isin(photo.owner, region.indices).sum() > 60]
        chart = atlas_chart(model, region, j, size, copies) if near else None
        if chart is None:
            continue
        candidates = [seen for photo in near if (seen := project(chart, photo)) is not None]
        if not candidates:
            continue
        _, _, slope, relief = join(candidates)
        slope, glints = merge_normals(slope, relief, candidates)
        valid = np.zeros(chart.shape, bool)
        valid[chart.row, chart.col] = True
        supported = (relief | glints) & valid
        if not supported.any():
            continue
        normal = np.empty((size, size, 4), np.uint8)
        normal[:] = [128, 128, 255, 0]
        left, top, right, bottom = chart.box
        patch = normal[top:bottom, left:right]
        unit = mesh.unit(np.dstack((slope, np.ones(chart.shape, np.float32))))
        patch[supported, :3] = np.rint((unit[supported]*.5+.5)*255).astype(np.uint8)
        patch[supported, 3] = 255
        out[j] = Image.fromarray(normal)
    return out


def continue_grain(base, rgb, seen, chart, seed, bank):
    """Carry low-contrast, isotropic same-material grain into unsupported flat/striped patches."""
    missing = chart & ~seen
    if seen.sum() < 128 and not bank:
        return rgb,0
    gray = np.log(np.maximum(base @ LUMA,.018))
    grain = band(gray + rgb @ LUMA,.6,2.6)
    gradient_x = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
    gradient_y = cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    gx,gy = blur(gradient_x**2,3.),blur(gradient_y**2,3.)
    cross = blur(gradient_x*gradient_y,3.)
    anis = np.sqrt((gx-gy)**2+4*cross**2)/(gx+gy+1.e-6)
    rms = np.sqrt(blur(grain**2,4.))
    eligible = ndimage.binary_erosion(seen,iterations=10) & (rms>.010) & (rms<.076) & (anis<.80)
    sites = np.argwhere(eligible)
    rng = np.random.default_rng(seed)
    patch, step = 24, 12
    if len(sites):
        samples = sites[rng.choice(len(sites),size=min(14,len(sites)),replace=False)]
        for sy,sx in samples:
            yy = np.clip(np.arange(sy-patch//2,sy+patch//2),0,len(gray)-1)
            xx = np.clip(np.arange(sx-patch//2,sx+patch//2),0,gray.shape[1]-1)
            sample = np.clip(grain[np.ix_(yy,xx)],-.042,.042)
            bank.append(sample-sample.mean())
    destabilized = missing & ((rms < .014) | (anis>.91))
    if not bank or not destabilized.any():
        return rgb,0
    windows = np.outer(np.hanning(patch).astype(np.float32),np.hanning(patch).astype(np.float32))
    texture = np.zeros(gray.shape,np.float32)
    cover = np.zeros(gray.shape,np.float32)
    for y in range(0,gray.shape[0],step):
        for x in range(0,gray.shape[1],step):
            h,w = min(patch,gray.shape[0]-y),min(patch,gray.shape[1]-x)
            if not destabilized[y:y+h,x:x+w].any():
                continue
            sample = bank[rng.integers(len(bank))][:h,:w]
            weights = windows[:h,:w]
            texture[y:y+h,x:x+w] += sample*weights
            cover[y:y+h,x:x+w] += weights
    # Keep the part's tone. The source's stripe-scale detail is suppressed only
    # where it has the signature of one-axis extrapolation.
    replace = destabilized & (cover > .15)
    correction = texture/np.maximum(cover,.15) - np.where(anis>.91,.75*grain,0)
    rgb[replace] += correction[replace,None]
    return rgb,int(replace.sum())


def image(rgb):
    return Image.fromarray(np.uint8(np.rint(np.clip(rgb,0,1)*255)))


def transfer(model, regions, textures, photos, size, copies, *, ablations=False, paint_parts=()):
    grouped = defaultdict(list)
    for j, region in enumerate(regions):
        source = region.maps.get("base_color")
        pbr = region.material.get("pbrMetallicRoughness", {})
        split = j if source is None else id(source)
        grouped[split,tuple(pbr.get("baseColorFactor",[1]*4)),region.wrap,id(textures[j]["base_color"])].append(j)
    names = ("full", "unaligned", "average", "unaligned_average", "512px", "1024px") if ablations else ("full",)
    outputs = {key:[None]*len(regions) for key in names}
    diagnostics = []
    banks = defaultdict(list)
    glimpses = np.zeros(len(model.parts),np.int64)
    for photo in photos:
        glimpses += np.bincount(photo.owner[photo.okay],minlength=len(model.parts))
    for _, region_ids in grouped.items():
        occupied = np.full((size,size),-1,np.int32)
        # Treat deliberately repeated UVs as one source; independent colour at
        # overlapped addresses would put one part's details on the other.
        order = sorted(region_ids,key=lambda j: -int(glimpses[regions[j].indices].sum()))
        for j in order:
            for i in regions[j].indices:
                p = model.parts[i]
                for tile,_ in copies(p.uv[p.tris],regions[j].wrap):
                    low = np.maximum(0,np.floor(tile.min((0,1))*size).astype(int))
                    high = np.minimum(size,np.ceil(tile.max((0,1))*size).astype(int))
                    if np.any(high<=low):
                        continue
                    x,y = low
                    w,h = high-low
                    mask = raster.silhouette(tile*size-low,(w,h))
                    buf = occupied[y:y+h,x:x+w]
                    buf[mask] = np.where((buf[mask]==-1)|(buf[mask]==j),j,-2)
        first = textures[region_ids[0]]["base_color"]
        backing = np.asarray(first.resize((size,size),Image.Resampling.LANCZOS)).copy()
        colors = {key:backing.copy() for key in names if key not in {"512px","1024px"}}
        normal = np.empty((size,size,4),np.uint8)
        normal[:] = [128,128,255,0]
        alternates = set()
        for j in order:
            region = regions[j]
            chart = atlas_chart(model,region,j,size,copies)
            if chart is None:
                continue
            left,top,right,bottom = chart.box
            valid = occupied[top:bottom,left:right]==j
            candidates = [cand for photo in photos if (cand:=project(chart,photo)) is not None]
            if candidates:
                raw, seen, _, _ = join(candidates)
                anchor, support = anchor_features(candidates)
                registered = [register(c,anchor,support) for c in candidates]
                aligned = [c for c,_ in registered]
                shifts = [v for _,values in registered for v in values]
                pigment, seen, slope, relief = join(aligned)
                levels = {"full":pigment}
                if ablations:
                    levels["unaligned"] = raw
                    levels["average"] = join(aligned,average=True)[0]
                    levels["unaligned_average"] = join(candidates,average=True)[0]
            else:
                seen = np.zeros(chart.shape,bool)
                relief = np.zeros_like(seen)
                slope = np.zeros((*chart.shape,2),np.float32)
                shifts = []
                levels = {key:np.zeros((*chart.shape,3),np.float32) for key in colors}
            original = textures[j]["base_color"]
            box = (left*original.width/size,top*original.height/size,right*original.width/size,bottom*original.height/size)
            base = mesh.to_linear(np.asarray(original.resize((right-left,bottom-top),Image.Resampling.LANCZOS,box=box))
                                  .astype(np.float32)/255.)
            # A gentle fade at seams exchanges sketchy corrections for the part's
            # own texture. Pads are filled from this chart, never another material.
            opacity = np.clip(ndimage.distance_transform_edt(seen)/3.,0,1)
            wear,marked = local_signal(candidates,"wear",chart.shape,3)
            if marked.any():
                wear *= np.clip(ndimage.distance_transform_edt(marked)/1.6,0,1)[...,None]
            grown = 0
            for key,rgb in levels.items():
                rgb *= opacity[...,None]
                rgb, filled = continue_grain(base,rgb,seen,valid,17+j,banks[id(region.material),key])
                if j in paint_parts:
                    rgb = fitviews_paint.bound_detail(rgb)
                rgb = np.where(marked[...,None],wear,rgb)
                if key=="full":
                    grown = filled
                output = np.rint(mesh.to_srgb(base*np.exp(np.clip(rgb,-.7,.7)))*255).astype(np.uint8)
                colors[key][top:bottom,left:right][valid] = output[valid]
            slope, glints = merge_normals(slope,relief,candidates)
            supported = (relief | glints) & valid
            if supported.any():
                normal_tex = mesh.unit(np.dstack((slope,np.ones(chart.shape,np.float32))))
                patch = normal[top:bottom,left:right]
                patch[supported,:3] = np.rint((normal_tex[supported]*.5+.5)*255).astype(np.uint8)
                patch[supported,3] = 255
                alternates.add(j)
            diagnostics.append({"part":region.name,"atlas_texels":int(valid.sum()),"observed_texels":int((seen&valid).sum()),
                                "continued_grain_texels": grown,
                                "relief_texels":int((relief&valid).sum()),
                                "paired_wear_texels":int((marked&valid).sum()),
                                "glint_texels":int((glints&valid).sum()),"accepted_registration_patches":len(shifts),
                                "median_registration_native_px":round(float(np.median(shifts)),3) if shifts else 0.})
        # Extend charts into unused padding to prevent sampling a gap at UV seams.
        if np.any(occupied>=0):
            distance, nearest = ndimage.distance_transform_edt(occupied<0,return_indices=True)
            padding = (occupied==-1) & (distance<=6.)
            for buf in [*colors.values(),normal]:
                buf[padding] = buf[nearest[0][padding],nearest[1][padding]]
        normal_px = min(size,2048)
        normal_image = Image.fromarray(normal).resize((normal_px,normal_px),Image.Resampling.BOX) if alternates else None
        images = {name:Image.fromarray(data) for name,data in colors.items()}
        if ablations:
            for length in (512,1024):
                images[f"{length}px"] = images["full"].resize((length,length),Image.Resampling.LANCZOS)
        for j in region_ids:
            for name in names:
                outputs[name][j] = {"base_color":images[name],"orm":textures[j]["orm"]}
                if j in alternates:
                    outputs[name][j]["normal"] = normal_image
    return outputs,diagnostics
