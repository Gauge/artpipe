"""Paint each fitted ribbon once, in the station order of its surface."""
import cv2 as cv
import numpy as np
from scipy import ndimage as nd


def unit(a):
    return a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def projection(xyz, camera, key):
    v = camera["views"].get(key) or camera["views"][str(int(key))]
    angle = np.deg2rad(v["turn"])
    c, s = np.cos(angle), np.sin(angle)
    t = np.deg2rad(v.get("tilt_down_degrees", 0))
    eye = np.array([s*camera["distance_m"], camera["height_m"], c*camera["distance_m"]])
    x, y, z = np.moveaxis(xyz-eye, -1, 0)
    away = -s*x-c*z
    scale = v["focal_pixels"]/(away*np.cos(t)-y*np.sin(t))
    u = v["axis_column"]+(c*x-s*z)*scale
    row = v.get("middle_row", camera.get("middle_row"))
    return np.stack([u, row-(y*np.cos(t)+away*np.sin(t))*scale], -1).astype("float32"), eye


def ribbon(path, width, edges, closed):
    line = np.asarray(path, float)
    if width <= 0 or len(line) < 2 or line.shape[1:] != (3,):
        raise ValueError("Need a positive width and a fitted path")
    tangent = unit(np.roll(line, -1, 0)-np.roll(line, 1, 0) if closed else np.gradient(line, axis=0))
    if edges is None:
        outward = unit(line*[1, 0, 1])
        span = unit(np.cross(tangent, outward))*width/2
        edges = np.stack([line+span, line-span], 1)
    edges = np.asarray(edges, float)
    if edges.shape != (len(line), 2, 3):
        raise ValueError("Expected two outer edge positions per station")
    normals = unit(np.cross(edges[:, 0]-edges[:, 1], tangent))
    length = np.linalg.norm(np.diff(np.vstack((line, line[:1])) if closed else line, axis=0), axis=1).sum()
    if length <= 0:
        raise ValueError("Empty fitted path")
    count = int(np.clip(round(length*2000), 64, 4096))
    height = int(np.clip(round(width*2000), 24, 192))
    u = np.linspace(0, len(line) if closed else len(line)-1, count, endpoint=not closed)
    i = u.astype(int)
    j = (i+1)%len(line)
    f = (u-i)[:, None]
    normal = unit(normals[i]*(1-f)+normals[j]*f)
    edge = edges[i]*(1-f[:, :, None])+edges[j]*f[:, :, None]
    return edge, normal, height, length/count


def continue_grain(pixels, seen, step, closed, donor=None):
    """Extend the cross section intact, including its edge lines, through occlusions."""
    h, w = seen.shape
    if not seen.any() and donor is None:
        raise ValueError("No visible material on this path")
    # Choose runs with matched leather, not the buckle or a repeated stud.
    distance, nearest = nd.distance_transform_edt(~seen, return_indices=True)
    filled = pixels[tuple(nearest)]
    median = np.median(pixels[seen], axis=0) if seen.any() else 0
    if donor is not None:
        reference = cv.resize(donor, (max(w//2, round(donor.shape[1]*h/donor.shape[0])), h))
        filled = np.concatenate([filled, reference], axis=1)
        distance = np.concatenate([distance, np.full(reference.shape[:2], 1.)], axis=1)
        if not seen.any():
            distance[:, :w] = 1e4
        median = np.median(reference.reshape(-1, 3), axis=0)
    error = np.linalg.norm(filled-median, axis=2)
    cost = np.mean(np.minimum(error, 120)+distance*2, axis=0)
    # Crosswise strokes have large differences between adjacent stations.
    longitudinal = np.abs(np.gradient(filled, axis=1)).mean((0, 2))
    cost += 5*longitudinal+np.maximum(0, error.max(0)-38)
    # Quilting uses complete swatches with feathered ends, rather than
    # stretching the colour of a single visible column through the gap.
    span = min(w//2, max(12, round(.035/step)))
    scores = np.convolve(cost, np.ones(span)/span, 'valid')
    order = np.argsort(scores)
    candidates = order[scores[order] < scores.min()+5]
    rng = np.random.default_rng(0)
    out = np.zeros_like(pixels)
    total = np.zeros(w)
    fade = np.hanning(span+2)[1:-1]
    # Remove swatch-wide shadows. Keep the lines following the band edges.
    residual = np.clip(filled-median, -16, 16)
    residual -= np.median(residual, axis=0, keepdims=True)
    grain = nd.gaussian_filter1d(residual, max(1, .004/step), axis=1)
    for start in range(-span//2, w, span//2):
        x = np.arange(start, start+span)
        valid = (x >= 0) & (x < w)
        offset = rng.choice(candidates)
        piece = median+np.clip(grain[:, offset:offset+span], -11, 11)
        out[:, x[valid]] += piece[:, valid]*fade[None, valid, None]
        total[x[valid]] += fade[valid]
    out /= total[None, :, None]
    mode = "wrap" if closed else "nearest"
    known = nd.gaussian_filter1d(seen.astype(float), .004/step, axis=1, mode=mode)
    mean = nd.gaussian_filter1d(pixels*seen[...,None], .004/step, axis=1, mode=mode)
    fade = np.clip(1-2*known, 0, 1)[...,None]
    out = out*fade+(1-fade)*mean/np.maximum(known[...,None], 1e-6)
    # A shared donor supplies grain and light, but the local hide sets
    # the chroma. Leave headroom for the RGB byte round trip.
    if not seen.all():
        source = pixels[seen] if seen.any() else np.asarray(donor).reshape(-1, 3)
        lab = cv.cvtColor(np.clip(out, 0, 255).astype(np.float32)/255, cv.COLOR_RGB2Lab)
        reference = cv.cvtColor(np.clip(source.reshape(-1, 1, 3), 0, 255).astype(
            np.float32)/255, cv.COLOR_RGB2Lab)
        ab = np.median(reference[:, 0, 1:], axis=0)
        lab[..., 1:] = np.clip(lab[..., 1:], ab-2, ab+2)
        out = cv.cvtColor(lab, cv.COLOR_Lab2RGB)*255
        # Deep shadows can clip at the RGB gamut boundary. Use the
        # material's diffuse light only for those hidden samples.
        actual = cv.cvtColor(out.astype(np.uint8).astype(np.float32)/255, cv.COLOR_RGB2Lab)
        clipped = (~seen) & (np.abs(actual[..., 1:]-ab).max(2) > 3)
        if clipped.any():
            diffuse = np.median(reference, axis=0, keepdims=True)
            out[clipped] = cv.cvtColor(diffuse, cv.COLOR_Lab2RGB)[0, 0]*255
    out[seen] = pixels[seen]
    return out


def project_strip(path, width, camera, images, masks, closed=False, edges=None, covers=None, donor=None):
    """RGB in, RGB out. Edge zero maps to the top of the texture."""
    edge, normal, h, step = ribbon(path, width, edges, closed)
    center = edge.mean(1)
    samples, weights = [], []
    for key, rgb in images.items():
        if key not in masks:
            continue
        visible = np.asarray(masks[key], bool).copy()
        if covers is not None and key in covers:
            visible &= ~np.asarray(covers[key], bool)
        if not visible.any():
            continue
        uv, eye = projection(edge, camera, key)
        facing = np.sum(normal*unit(eye-center), axis=1)
        delta = uv[:, 1]-uv[:, 0]
        extent = np.linalg.norm(delta, axis=1)
        inset = np.minimum(.48, 2/np.maximum(extent, 1))
        t = np.linspace(0, 1, h)[:, None]*(1-2*inset)+inset
        xy = (uv[:, 0]+delta*t[..., None]).astype("float32")
        core = cv.erode(visible.astype("uint8"), np.ones((5,5), np.uint8))
        valid = cv.remap(core, xy, None, cv.INTER_NEAREST) > 0
        # Correct small projection drift by fitting the span to the visible
        # cross section. Never extend it past the model or over an occluder.
        rows = np.arange(h)[:, None]
        lo, hi = valid.argmax(0), h-1-valid[::-1].argmax(0)
        use = (hi-lo > h*.35) & (valid.sum(0) > h*.35)
        scan = (lo+(hi-lo)*rows/(h-1)).astype(np.float32)
        cols = np.broadcast_to(np.arange(len(center), dtype=np.float32), scan.shape)
        xy = cv.remap(xy, cols, scan, cv.INTER_LINEAR)
        valid = cv.remap(core, xy, None, cv.INTER_NEAREST) > 0
        valid &= (extent > 4) & (facing > .25) & use
        color = cv.remap(rgb, xy, None, cv.INTER_LINEAR).astype("float32")
        rgbf = color.astype(float)
        # Reject cool cloth and neutral mail when the visible band is warm.
        if valid.any():
            chroma = (rgbf.max(2)-rgbf.min(2))/np.maximum(rgbf.max(2),1)
            warm = rgbf[..., 0]-rgbf[..., 2]
            if np.median(warm[valid]) > 6 or (donor is not None and
                    np.median(donor[..., 0].astype(float)-donor[..., 2]) > 6):
                valid &= (warm > 3) & (chroma > .075)
        samples.append(color)
        weights.append(valid*facing.clip(0, 1))
    if donor is not None and (not weights or not np.any(weights)):
        empty = np.zeros((h, len(center)), bool)
        return np.clip(continue_grain(np.zeros((*empty.shape, 3), np.float32), empty, step, closed, donor), 0, 255).astype(np.uint8)
    if not weights or not np.any(weights):
        raise ValueError("No visible material on this path")
    # One reference light for all views, using median diffuse colour.
    weight = np.array(weights)
    medians = [np.median(a[w > 0], axis=0) if w.any() else None for a,w in zip(samples, weights)]
    target = np.median(np.vstack([a[w > 0] for a, w in zip(samples, weights)]), axis=0)
    if donor is not None:
        target = np.median(donor.reshape(-1, 3), axis=0)
    for color, median in zip(samples, medians):
        if median is not None:
            color += target-median
    # Bring the diffuse field of each visible run to the same light.
    # A 10 mm Gaussian has about 40 mm of support across a change of view.
    mode = "wrap" if closed else "nearest"
    sigma = max(1., .010/step)
    for color, confidence in zip(samples, weights):
        lit = confidence > 0
        delta = np.clip(color-target, -55, 55)
        total = nd.gaussian_filter1d(lit.sum(0).astype(float), sigma, mode=mode)
        bias = nd.gaussian_filter1d((delta*lit[...,None]).sum(0), sigma, axis=0, mode=mode)
        color -= .85*bias/np.maximum(total[:,None], 1)
    best = weight.argmax(0)
    seen = weight.max(0)>0
    mix = nd.gaussian_filter1d(np.arange(len(samples))[:, None, None] == best,
                               sigma, axis=2, mode=mode, output=np.float32)
    mix *= weight
    pixels = np.einsum("mij,mijk->ijk", mix, np.array(samples))/np.maximum(1e-8, mix.sum(0)[...,None])
    return np.clip(continue_grain(pixels, seen, step, closed, donor), 0, 255).astype(np.uint8)
