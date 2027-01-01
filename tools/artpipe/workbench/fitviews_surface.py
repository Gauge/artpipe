"""Recover pigment, roughness and metalness per surface point from pictures under known light.

Each picture is divided by the light that the model receives in the same camera. Reflections are
subtracted first, so the base colour holds pigment only. The pictures are aligned on the surface,
broad colour comes from all of them and fine marks from the closest one.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from functools import cache
import math
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from capabilities.retexture import mesh
from workbench.fitviews_detail import atlas_chart
from workbench.sight import from_glb, to_glb

if TYPE_CHECKING:
    import torch

LUMA = (.2126, .7152, .0722)
ROUGH = (.12, .22, .35, .5, .7, .95)
FLOOR = .004
PROBE = .3
LOW, HIGH = .2, .8
SEARCH = 5
CLASSES = 4
SEEN = .0008
ANGLES = 128         # steps of the tables that sort what a camera sees by angle
PIXEL = .2                  # spread in pixels of a renderer's or camera's own pixel filter
CLEAR = .04                 # trust above which a texel stands on its own pictures alone
TOLD = 5e-4                 # picture errors below this differ by noise only
BARE = .05                  # bare metal reflects at least this share of the light
PROOF = .05                 # share of a part that must be seen before its hidden rest takes that colour
DEFAULT_DTYPE = object()


@cache
def load_torch():
    import torch

    torch.set_num_threads(1)
    return torch


def tensor(a, device, dtype=DEFAULT_DTYPE):
    torch = load_torch()
    if dtype is DEFAULT_DTYPE:
        dtype = torch.float32
    return torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=dtype)


def gauss(image, sigma):
    """Separable blur of an (C, H, W) tensor with replicated borders."""
    if sigma <= .05:
        return image
    torch = load_torch()
    nnf = torch.nn.functional
    reach = max(1, int(math.ceil(3*sigma)))
    x = torch.arange(-reach, reach+1, device=image.device, dtype=image.dtype)
    kernel = torch.exp(-.5*(x/sigma)**2)
    kernel = kernel/kernel.sum()
    c = image.shape[0]
    out = image[None]
    for shape, pad in (((1, 1, 1, -1), (reach, reach, 0, 0)), ((1, 1, -1, 1), (0, 0, reach, reach))):
        out = nnf.conv2d(nnf.pad(out, pad, mode="replicate"), kernel.view(shape).expand(c, -1, -1, -1), groups=c)
    return out[0]


def blur(image, weight, sigma):
    """Mean of the supported neighbours. Wide blurs run on a smaller copy."""
    step = max(1, min(8, int(sigma/3)))
    if step > 1:
        nnf = load_torch().nn.functional
        h, w = image.shape[1:]
        size = (max(8, h//step), max(8, w//step))
        top = nnf.interpolate((image*weight)[None], size=size, mode="area")[0]
        base = nnf.interpolate(weight[None], size=size, mode="area")[0]
        out = gauss(top, sigma/step)/gauss(base, sigma/step).clamp_min(1e-5)
        return nnf.interpolate(out[None], size=(h, w), mode="bilinear", align_corners=False)[0]
    return gauss(image*weight, sigma)/gauss(weight, sigma).clamp_min(1e-5)


def sample(image, xy):
    """Bilinear values of a (C, H, W) tensor at pixel positions (N, 2), as (N, C)."""
    nnf = load_torch().nn.functional
    h, w = image.shape[1:]
    grid = xy/xy.new_tensor([w, h])*2-1
    return nnf.grid_sample(image[None].float(), grid[None, None].float(), mode="bilinear",
                           padding_mode="border", align_corners=False)[0, :, 0].T


@dataclass
class Shot:
    """One picture with the light its camera receives from the present geometry."""
    view: object
    owner: torch.Tensor          # (H, W) part index, -1 outside
    uv: torch.Tensor             # (2, H, W)
    depth: torch.Tensor          # (H, W) metres towards the camera
    ref: torch.Tensor            # (3, H, W) linear picture divided by the exposure
    trust: torch.Tensor          # (1, H, W)
    solid: torch.Tensor          # (1, H, W) same part and no depth step nearby
    diffuse: torch.Tensor        # (3, H, W) light returned by a white matte surface
    basis: torch.Tensor          # (R, 9, h, w) gloss of plastic, slope and offset of metal
    grain: float                 # pixels of this picture per pixel of a whole view
    flow: torch.Tensor | None = None
    white: float = 1.       # light that the picture shows as full white

    def on(self, device):
        torch = load_torch()
        return replace(self, **{f.name: v.to(device) for f in fields(self)
                                if isinstance(v := getattr(self, f.name), torch.Tensor)})


class Album(list):
    """Measured pictures. On a crowded card they wait in main memory and visit it one at a time."""

    def __init__(self, shots, device, home=None):
        torch = load_torch()
        self.device, self.home = torch.device(device), torch.device(home or device)
        super().__init__(shot.on(self.home) for shot in shots)

    def __iter__(self):
        for shot in super().__iter__():
            yield shot.on(self.device)
            spread_out(self.device, self.home)

    def get(self, i):
        return self[i].on(self.device)


def broken(depth, limit):
    """Where the surface jumps in depth. A steady slope is no jump, however steep."""
    bend = [np.abs(ndimage.convolve1d(depth, (1, -2, 1), axis=axis, mode="nearest")) for axis in (0, 1)]
    return np.maximum(*bend) > limit


class Probe:
    """Render the recorded light on neutral materials of a few roughness values."""

    def __init__(self, renderer_type, model, regions, light, mi, spp=8):
        self.make = lambda size: renderer_type(model, regions, light, size, 128, neutral_normals=True)
        self.regions, self.light, self.mi, self.spp = regions, light, mi, spp
        self.renderers = {}

    def at(self, size):
        if size not in self.renderers:
            renderer = self.make(size)
            self.renderers[size] = (renderer, renderer.denoiser())
        return self.renderers[size]

    def material(self, renderer, base, metal, rough):
        mi, changes = self.mi, {}

        def flat(value, channels):
            return mi.TensorXf(np.full((2, 2, channels), value, np.float32))

        for keys in renderer.material_keys:
            changes[keys["base_color"]] = flat(base, 3)
            changes[keys["roughness"]] = flat(rough, 1)
            old = renderer.params[keys["metallic"]]
            changes[keys["metallic"]] = flat(metal, 1) if isinstance(old, mi.TensorXf) else mi.Float(metal)
        renderer.params.update(changes)

    def frame(self, renderer, denoiser, base, metal, rough):
        self.material(renderer, base, metal, rough)
        return np.asarray(renderer.photograph(self.spp, denoiser)).astype(np.float32)

    def shot(self, view, picture, scale, device):
        torch = load_torch()
        size = view.camera.size[0]
        half = max(256, size//2)
        # A renderer for a large picture fills a good part of the card, so other sizes make room.
        self.renderers = {k: v for k, v in self.renderers.items() if k in (size, half)}
        renderer, denoiser = self.at(size)
        renderer.pose(view)
        owner, uv, facing, _, points, shadow = renderer.hits(geometry=True)
        matte = self.frame(renderer, denoiser, PROBE, 0., .7)
        black = self.frame(renderer, denoiser, 0., 0., .7)
        diffuse = np.maximum((matte-black)/PROBE, .01)
        ref, alpha = picture(view, size)
        depth = (points-to_glb(view.camera.at)) @ view.frame()[0][2]
        depth = np.where(owner >= 0, depth, -1000.).astype(np.float32)
        pixel = 1/(1000*view.camera.scale)
        same = ndimage.minimum_filter(owner, 3) == ndimage.maximum_filter(owner, 3)
        step = broken(depth, 4*pixel)
        visible = (owner >= 0) & (alpha > .99 if alpha is not None else True)
        solid = visible & same & ~step
        # Corrections fade out next to outlines, where a small shape error shows another surface.
        margin = np.clip(ndimage.distance_transform_edt(solid)/3., 0, 1)
        edge = ndimage.uniform_filter(shadow.astype(np.float32), 9)
        steady = 1-.75*np.clip(4*edge*(1-edge), 0, 1)
        whole = ref.max(2)
        clipped = np.clip((.985-whole)/.05, .02, 1)
        # Little light divides into a large error.
        level = diffuse @ np.float32(LUMA)
        typical = np.percentile(level[solid], 75) if solid.any() else 1.
        lit = np.clip(level/(.25*typical), .05, 1)**2
        trust = solid*margin*steady*clipped*lit*np.clip((facing-.12)/.25, 0, 1)*np.maximum(facing, 0)**2
        small, quick = self.at(half)
        small.pose(view)
        rows = []
        for rough in ROUGH:
            gloss = self.frame(small, quick, 0., 0., rough)
            a, b = (self.frame(small, quick, tone, 1., rough) for tone in (LOW, HIGH))
            slope = np.maximum((b-a)/(HIGH-LOW), .01)
            rows.append(np.concatenate((gloss, slope, np.maximum(a-LOW*slope, 0)), axis=2))
        basis = tensor(np.stack(rows).transpose(0, 3, 1, 2), device, torch.float16)

        def chw(a):
            return tensor(np.moveaxis(np.atleast_3d(a), 2, 0), device)

        return Shot(view, tensor(owner, device, torch.int64), chw(uv), tensor(depth, device),
                    chw(ref/self.light.exposure), chw(trust), chw(solid.astype(np.float32)), chw(diffuse),
                    basis, view.camera.scale/scale, white=1/self.light.exposure)


def solve(ref, diffuse, gloss, slope, offset, metal):
    """Base colour that makes a surface of this metalness return the pictured light."""
    top = ref-(1-metal)*gloss-metal*offset
    return (top/((1-metal)*diffuse+metal*slope).clamp_min(.01)).clamp(FLOOR, 1.)


def predict(base, diffuse, gloss, slope, offset, metal):
    return (1-metal)*(base*diffuse+gloss)+metal*(base*slope+offset)


def at_roughness(basis, rough):
    """Interpolate basis rows (N, R, 9) at a roughness per point."""
    torch = load_torch()
    knots = rough.new_tensor(ROUGH)
    k = torch.searchsorted(knots, rough.contiguous()).clamp(1, len(ROUGH)-1)
    f = ((rough-knots[k-1])/(knots[k]-knots[k-1])).clamp(0, 1)[:, None]
    n = torch.arange(len(rough), device=rough.device)
    row = basis[n, k-1]*(1-f)+basis[n, k]*f
    return row[:, :3], row[:, 3:6], row[:, 6:]


class Sheet:
    """Texels of one named part and how every picture sees them."""

    def __init__(self, model, region, number, size, copies, device, shots, home=None):
        self.region, self.size, self.number = region, size, number
        self.chart = atlas_chart(model, region, number, size, copies)
        if self.chart is None:
            return
        torch = load_torch()
        self.point = tensor(self.chart.point, device)
        self.normal = tensor(self.chart.normal, device)
        self.part = tensor(self.chart.part, device, torch.int64)
        left, top = self.chart.box[:2]
        self.row = tensor(self.chart.row+top, device, torch.int64)
        self.col = tensor(self.chart.col+left, device, torch.int64)
        self.parts = torch.tensor(region.indices, device=device)
        self.track = [tuple(v.to(home or device) for v in self.seen_by(shot)) for shot in list.__iter__(shots)]

    def seen_by(self, shot):
        camera = shot.view.camera
        axes, center, half = shot.view.frame()
        ax = tensor(axes, self.point.device)
        if camera.distance:
            nnf = load_torch().nn.functional
            xy, _ = camera.project(from_glb(self.chart.point))
            xy = tensor(xy, self.point.device)
            eye = tensor(to_glb(camera.at)+axes[2]*(camera.distance/1000), self.point.device)
            facing = (self.normal*nnf.normalize(eye-self.point, dim=1)).sum(1)
        else:
            xy = ((self.point-tensor(center, self.point.device)) @ ax[:2].T)*self.point.new_tensor([1, -1])/(2*half)+.5
            xy = xy*self.point.new_tensor(camera.size)
            facing = self.normal @ ax[2]
        z = (self.point-tensor(to_glb(camera.at), self.point.device)) @ ax[2]
        owner, depth = shot.owner.to(ax.device), shot.depth.to(ax.device)
        h, w = owner.shape
        col, row = xy[:, 0].floor().long(), xy[:, 1].floor().long()
        inside = (col >= 0) & (col < w) & (row >= 0) & (row < h) & (facing > .12)
        col, row = col.clamp(0, w-1), row.clamp(0, h-1)
        slack = (.85+1./facing.clamp_min(.25))/(1000*camera.scale)
        good = inside & (owner[row, col] == self.part) & ((z-depth[row, col]).abs() < slack)
        keep = good.nonzero()[:, 0]
        return keep, xy[keep]

    def seen(self, i):
        """Texels that picture i shows, and where."""
        return tuple(v.to(self.point.device) for v in self.track[i])

    def image(self, values, fill=0.):
        out = values.new_full((values.shape[1], self.size, self.size), fill)
        out[:, self.row, self.col] = values.T
        return out


def sharpened(image, weight, wide):
    """Undo the known blur on the way from a picture to the texture and back into a picture.

    The picture was filtered once over its pixels. Reading it between its pixels and the texture between
    its texels, `wide` pixels apart, each add the blur of a linear interpolation."""
    sigma = math.sqrt(PIXEL**2+(1+wide**2)/6)
    return image+(image-gauss(image*weight, sigma)/gauss(weight, sigma).clamp_min(.05))*weight


def moved(shot, xy):
    return xy if shot.flow is None else xy+sample(shot.flow, xy)


def log(x):
    return load_torch().log(x.clamp_min(FLOOR))


def lum(x, dim=1):
    return (x*x.new_tensor(LUMA).view([-1 if d == dim else 1 for d in range(x.dim())])).sum(dim, keepdim=True)


def appearance(shot, metal, rough):
    """Base colour picture of this view for one gloss and metalness picture."""
    nnf = load_torch().nn.functional
    size = shot.ref.shape[1:]
    k = min(range(len(ROUGH)), key=lambda i: abs(ROUGH[i]-rough)) if isinstance(rough, float) else None
    full = nnf.interpolate(shot.basis[k][None].float(), size=size, mode="bilinear", align_corners=False)[0]
    return solve(shot.ref, shot.diffuse, full[:3], full[3:6], full[6:], metal)


def evidence(sheet, shots, albedo):
    """Weighted colour that each picture puts on the surface."""
    rows = []
    for i in range(len(shots)):
        keep, xy = sheet.seen(i)
        if shots[i].view.low_side or not len(keep):
            rows.append(None)
            continue
        shot = shots.get(i)
        xy = moved(shot, xy)
        w = sample(shot.trust, xy)*min(shot.grain, 12.)
        rows.append((keep, w, w*log(sample(albedo[i].to(xy.device), xy))))
    return rows


def consensus(sheet, rows, leave=None):
    """Weighted mean colour on the surface, optionally without one picture."""
    total = sheet.point.new_zeros(len(sheet.point), 1)
    colour = sheet.point.new_zeros(len(sheet.point), 3)
    for i, row in enumerate(rows):
        if row is not None and i != leave:
            keep, w, value = row
            total[keep] += w
            colour[keep] += value
    return colour/total.clamp_min(1e-6), total


def reproject(sheets, shot, fields):
    """Bring surface values back into a picture through the model's UV layout."""
    torch = load_torch()
    n = shot.owner.shape
    channels = fields[0][0].shape[1]
    out = shot.ref.new_zeros(channels, *n)
    known = shot.ref.new_zeros(1, *n)
    for sheet, (values, weight) in zip(sheets, fields):
        inside = torch.isin(shot.owner, sheet.parts)
        if not inside.any():
            continue
        valid = (weight > 1e-4).float()
        image = sheet.image(torch.cat((values*valid, valid), 1))
        uv = shot.uv[:, inside].T
        if sheet.region.wrap == "clamp":
            uv = uv.clamp(0, 1.)
        elif sheet.region.wrap == "mirror":
            uv = 1. - (uv.remainder(2.) - 1.).abs()
        else:
            uv = uv.remainder(1.)
        got = sample(image, uv*sheet.size)
        ok = got[:, -1:] > .6
        out[:, inside] = torch.where(ok, got[:, :-1]/got[:, -1:].clamp_min(.05), 0.).T
        known[:, inside] = ok.float().T
    return out, known


def displacement(fixed, moving, mask, texture=.035):
    """Smooth offset from `fixed` to `moving`, only where shifting clearly improves the match."""
    torch = load_torch()
    c, h, w = fixed.shape
    def band(x):
        return (gauss(x*mask, .8)/gauss(mask, .8).clamp_min(.05)-blur(x, mask, 6.))*mask
    a, b = band(fixed), band(moving)
    window = 9.
    span = range(-SEARCH, SEARCH+1)
    base = gauss((a*a).sum(0, keepdim=True)*mask, window)
    scores = []
    for dy in span:
        for dx in span:
            shifted = torch.roll(b, (-dy, -dx), (1, 2))
            alive = torch.roll(mask, (-dy, -dx), (1, 2))*mask
            cross = gauss((a*shifted).sum(0, keepdim=True)*alive, window)
            power = gauss((shifted*shifted).sum(0, keepdim=True)*alive, window)
            scores.append((cross/(base*power).sqrt().clamp_min(1e-7))[0])
    cost = torch.stack(scores)
    best, index = cost.max(0)
    n = len(span)
    y, x = index//n, index % n
    zero = cost[(n*n)//2]
    amount = gauss(mask, window)[0]
    strong = (base[0]/amount.clamp_min(.02)).sqrt() > texture
    ok = (best > .4) & (best-zero > .04) & strong & (amount > .25)
    steady = (best > .4) & (best-zero <= .04) & strong
    # A peak on the border of the search range is no measured offset.
    ok &= (x > 0) & (x < n-1) & (y > 0) & (y < n-1)
    grid = cost.view(n, n, h, w)
    def value(yy, xx):
        yy, xx = yy.clamp(0, n-1), xx.clamp(0, n-1)
        rows, cols = torch.meshgrid(torch.arange(h, device=a.device), torch.arange(w, device=a.device), indexing="ij")
        return grid[yy, xx, rows, cols]
    def peak(lo, mid, hi):
        return (.5*(lo-hi)/(lo-2*mid+hi).clamp_max(-1e-5)).clamp(-.5, .5)
    fx = x+peak(value(y, x-1), best, value(y, x+1))-SEARCH
    fy = y+peak(value(y-1, x), best, value(y+1, x))-SEARCH
    vote = (ok.float()*(best-zero+.05)+steady.float()*.08)[None]*mask
    flow = torch.stack((fx, fy))*ok
    smooth = gauss(flow*vote, 7.)/gauss(vote, 7.).clamp_min(1e-4)
    known = (gauss(vote, 7.)/.01).clamp(0, 1)
    return smooth*known, float(ok.float().sum()/mask.sum().clamp_min(1)), smooth.norm(dim=0)[ok]


def shrunk(image, side):
    nnf = load_torch().nn.functional
    return nnf.interpolate(image[None], size=(side, side), mode="area")[0]


def register(sheets, shots, albedo, rounds=2):
    """Remove offsets of a few pixels between the pictures, measured on their colour marks.

    Close-ups stay in place: they show the model's own edges most precisely and face the surface."""
    nnf = load_torch().nn.functional
    report = {}
    for turn in range(rounds):
        rows = [evidence(sheet, shots, albedo) for sheet in sheets]
        flows = []
        for i, shot in enumerate(shots):
            if shot.view.pair is not None:
                flows.append(None)
                continue
            own = [consensus(sheet, row, leave=i) for sheet, row in zip(sheets, rows)]
            target, known = reproject(sheets, shot, own)
            h = shot.ref.shape[1]
            side = min(h, 512)
            mask = (shrunk(known*shot.solid, side) > .7).float()
            if mask.sum() < 400:
                flows.append(None)
                continue
            tone = log(albedo[i].to(shot.ref.device))
            flow, share, sizes = displacement(shrunk(target, side), shrunk(tone, side), mask)
            flow = nnf.interpolate(flow[None], size=(h, h), mode="bilinear", align_corners=False)[0]*(h/side)
            flows.append(flow)
            report[shot.view.name] = {"moved_share_percent": round(100*share, 1),
                                      "median_shift_px": round(float(sizes.median())*h/side, 2) if len(sizes) else 0.}
        for shot, flow in zip(list.__iter__(shots), flows):      # the kept pictures, not their copies
            shot.flow = flow.to(shots.home) if flow is not None else None
    return report


def to_srgb(colour):
    torch = load_torch()
    x = colour.detach().clamp(0, 1)
    return torch.where(x <= .0031308, x*12.92, 1.055*x**(1/2.4)-.055)


def lab(colour):
    x = to_srgb(colour).cpu().numpy()
    return cv2.cvtColor(x[None].astype(np.float32), cv2.COLOR_RGB2Lab)[0]


def linear(centres, device):
    return tensor(mesh.to_linear(cv2.cvtColor(np.float32(centres)[None], cv2.COLOR_LAB2RGB)[0]), device).clamp(FLOOR, 1.)


def groups(values, weight, limit=CLASSES, apart=11.):
    """Few distinct colours of one part: k-means, then join what looks alike or is rare."""
    rng = np.random.default_rng(17)
    pick = rng.choice(len(values), min(len(values), 20000), p=weight/weight.sum())
    x = values[pick].astype(np.float32)*np.float32([.6, 1.4, 1.4])
    cv2.setRNGSeed(17)
    _, tags, centres = cv2.kmeans(x, min(limit, len(x)), None,
                                  (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 40, .05), 3, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(tags.ravel(), minlength=len(centres))/len(x)
    centres = [(c, s) for c, s in zip(centres, share) if s > 0]
    while len(centres) > 1:
        pairs = [(np.linalg.norm(a[0]-b[0]), i, k) for i, a in enumerate(centres) for k, b in enumerate(centres[:i])]
        rare = min(range(len(centres)), key=lambda i: centres[i][1])
        gap, i, k = min(pairs)
        if gap >= apart:
            if centres[rare][1] >= .02:
                break
            gap, i, k = min(p for p in pairs if rare in p[1:])
        a, b = centres[i], centres[k]
        merged = ((a[0]*a[1]+b[0]*b[1])/(a[1]+b[1]), a[1]+b[1])
        centres = [c for n, c in enumerate(centres) if n not in (i, k)]+[merged]
    return np.stack([c for c, _ in centres])/np.float32([.6, 1.4, 1.4])


def membership(values, centres, width=6.):
    torch = load_torch()
    gap = values[:, None]-values.new_tensor(centres)[None]
    gap = (gap*gap.new_tensor([.6, 1.4, 1.4])).norm(dim=2)
    return torch.softmax(-(gap/width)**2, dim=1)


def finest(row):
    """Roughness at the lowest error, between the tested values."""
    k = int(np.argmin(row))
    if not 0 < k < len(ROUGH)-1:
        return float(ROUGH[k])
    low, mid, high = row[k-1:k+2]
    shift = float(np.clip(.5*(low-high)/max(low-2*mid+high, 1e-9), -.5, .5))
    return float(ROUGH[k]+abs(shift)*(ROUGH[k+int(np.sign(shift))]-ROUGH[k]))


def hues(centres):
    rgb = np.maximum(mesh.to_linear(cv2.cvtColor(np.float32(centres)[None], cv2.COLOR_LAB2RGB)[0]), .002)
    return np.log(rgb[:, ::2]/rgb[:, 1:2]), np.log(rgb @ np.float32(LUMA))


def shades(centres):
    """For each colour all colours that are lighter or darker shades of it, itself among them."""
    hue, light = hues(centres)

    def apart(c, k):
        """Hue distance. Metal that mirrors itself darkens towards the square of its own colour.

        Two colours of nearly one brightness can stand in either order, as their light is not known that exactly."""
        order = [(c, k), (k, c)] if abs(light[c]-light[k]) < .2 else [(c, k) if light[c] < light[k] else (k, c)]
        return min(np.linalg.norm(hue[dark]-t*hue[pale]) for dark, pale in order for t in np.linspace(1, 2, 6))

    # The hue of a very dark colour is uncertain, and a much darker one may be another material.
    return [[k for k in range(len(centres)) if abs(light[c]-light[k]) < 1.5
             and apart(c, k) < .4*max(1., 12/max(min(centres[c][0], centres[k][0]), 1.))]
            for c in range(len(centres))]


def supported(c, rows, share, same):
    """Error of each roughness for colour `c`, with the say of its other shades.

    Each shade speaks as clearly as its errors differ. Where no roughness explains a shade, its own
    curve is nearly flat and the others decide, so that one material does not break into two glosses."""
    joint = rows[c]/max(rows[c].min(), 1e-9)
    for k in same:
        if k != c and rows[k] is not None:
            joint = joint+share[k]/(share[c]+share[k])*rows[k]/max(rows[k].min(), 1e-9)
    return joint


def metalness(centres, share, measured, prior, painted):
    """Metal or not for each colour of a part.

    Lighter and darker shades of one hue are one material and decide together. The input finish belongs
    to the input colour `painted`, so that hue needs clear proof against it. Rust, dirt, paint or bared
    metal of another hue follows the light alone. But a very dark colour is no bare metal, as all metals are bright."""
    hue, light = hues(centres)
    n, share = len(centres), np.asarray(share, float)
    own = np.maximum(np.float32(painted), .002)
    own = np.log(own[::2]/own[1])
    gain = np.zeros(n)                # share by which metal explains the pictures better
    for c, costs in enumerate(measured):
        if costs is not None:
            matte, metal = costs.min(1)
            gain[c] = (matte-metal)/max(matte, metal, TOLD)
    out = []
    for c, same in enumerate(shades(centres)):
        joint = float(np.average(gain[same], weights=share[same]+1e-9))
        need = .05
        if np.linalg.norm(hue[c]-own) < .5 and (joint > 0) != (prior >= .5):
            need = min(.2, .05+.5*abs(prior-.5))
        if joint > 0 and prior < .5 and light[same].max() < np.log(BARE):
            out.append((float(prior >= .5), "input kept, too dark for bare metal"))
        elif abs(joint) > need:
            out.append((float(joint > 0), "decided by light" if len(same) == 1
                        else "decided by light together with its other shades"))
        else:
            out.append((float(prior >= .5), "input kept, the light does not disprove it"))
    return out


def finish(sheet, shots, albedo, prior, painted, *, limit=30000):
    """Choose roughness and metalness for each colour of a part from its change with light and camera."""
    torch = load_torch()
    device = sheet.point.device
    field, weight = consensus(sheet, evidence(sheet, shots, albedo))
    seen = weight[:, 0] > 1e-3
    report = []
    colour = torch.exp(field)
    if int(seen.sum()) < 200:
        return None, [{"status": "not seen, input kept"}]
    values = lab(colour[seen])
    centres = groups(values, weight[seen, 0].cpu().numpy())
    tags = membership(tensor(values, device), centres).argmax(1)
    index = seen.nonzero()[:, 0]
    generator = torch.Generator(device=device).manual_seed(17)
    old_metal, old_rough = prior
    chosen, measured = [], []
    for c in range(len(centres)):
        mine = index[tags == c]
        pick = mine[torch.randperm(len(mine), generator=generator, device=device)[:limit]]
        lookup = torch.full((len(sheet.point),), -1, device=device)
        lookup[pick] = torch.arange(len(pick), device=device)
        observations = []
        for i in range(len(shots)):
            keep, xy = sheet.seen(i)
            here = lookup[keep]
            use = here >= 0
            if use.sum() < 40:
                continue
            shot = shots.get(i)
            xy = moved(shot, xy[use])
            basis = torch.stack([sample(shot.basis[k]*1., xy*shot.basis.shape[-1]/shot.owner.shape[1])
                                 for k in range(len(ROUGH))], 1)
            observations.append((here[use], sample(shot.ref, xy), sample(shot.diffuse, xy), basis,
                                 sample(shot.trust, xy)))
        lights = len(observations)
        entry = {"lab": [round(float(v), 1) for v in centres[c]], "share_percent": round(100*len(mine)/len(index), 1),
                 "pictures": lights}
        if lights < 2:
            chosen.append((old_metal, old_rough))
            measured.append(None)
            report.append({**entry, "status": "one picture, input gloss kept", "metallic": old_metal, "roughness": old_rough})
            continue
        costs = np.zeros((2, len(ROUGH)))
        for m, metal in enumerate((0., 1.)):
            for k in range(len(ROUGH)):
                top, base = torch.zeros(len(pick), 3, device=device), torch.zeros(len(pick), 1, device=device)
                solved = []
                for here, ref, diffuse, basis, trust in observations:
                    row = basis[:, k]
                    value = log(solve(ref, diffuse, row[:, :3], row[:, 3:6], row[:, 6:], metal))
                    solved.append(value)
                    top.index_add_(0, here, trust*value)
                    base.index_add_(0, here, trust)
                mean = torch.exp(top/base.clamp_min(1e-6))
                total = count = 0.
                for here, ref, diffuse, basis, trust in observations:
                    row = basis[:, k]
                    got = predict(mean[here], diffuse, row[:, :3], row[:, 3:6], row[:, 6:], metal)
                    miss = (got.clamp_min(0)+.003).sqrt()-(ref+.003).sqrt()
                    robust = ((miss**2+.03**2).sqrt()-.03).mean(1, keepdim=True)
                    # A picture taken at a slant may differ by shape. Every picture has one bounded vote.
                    total += float((robust*trust).sum()/trust.sum().clamp_min(1e-6))
                    count += 1
                costs[m, k] = total/count
        chosen.append(None)
        measured.append(costs)
        report.append(entry)
    share = [entry["share_percent"]+1e-3 for entry in report]
    metals = metalness(centres, share, measured, old_metal, painted)
    rows = [None if costs is None else costs[int(metal)] for costs, (metal, _) in zip(measured, metals)]
    kin = shades(centres)
    for c, costs in enumerate(measured):
        if costs is None:
            continue
        metal, status = metals[c]
        row = supported(c, rows, share, [k for k in kin[c] if metals[k][0] == metal])
        told = float(np.ptp(row)/row.min()) >= .03
        rough = finest(row) if told else old_rough
        chosen[c] = (metal, rough)
        report[c].update({"metallic": metal, "roughness": round(rough, 3), "metalness_status": status,
                          "roughness_status": "decided by light" if told else "input kept, no picture tells",
                          "error_matte_metal": [round(float(r.min()), 5) for r in costs]})
    return (centres, np.float32(chosen)), report


def spacing(sheet, keep, xy):
    """Median picture distance between neighbouring texels."""
    if len(keep) < 2:
        return 1.
    near = (keep[1:]-keep[:-1] == 1) & (sheet.row[keep[1:]] == sheet.row[keep[:-1]])
    steps = (xy[1:]-xy[:-1]).norm(dim=1)[near]
    return float(steps.median()) if len(steps) else 1.


class Looks(list):
    """What each picture says about a part."""

    def __init__(self, device, home):
        super().__init__()
        self.device, self.home = device, home

    def add(self, *values, shot):
        self.append((*(v.to(self.home) for v in values), shot.view))

    def __iter__(self):
        for *values, view in super().__iter__():
            yield (*(v.to(self.device) for v in values), view)
            del values
            spread_out(self.device, self.home)


def spare(x):
    """Light above the even glow that most of the picture shows."""
    return (x-1.15*x[::max(1, len(x)//50000)].median()).clamp_min(0)


def vote(trust, metal, view):
    """Say of a picture. Metal mirrors its surroundings also in the most frontal one, so there the votes are more even.

    A picture still fades in where it begins to see a surface, so that it leaves no edge there."""
    return (.35 if view.low_side else 1.)*trust*(trust+.03)**(-.6*metal)


def doubt(broad, agreed, metal):
    """Less say for a picture that contradicts the others.

    A stray reflection of the sun adds light. On metal, that of a dark neighbour removes it."""
    torch = load_torch()
    off = (broad-agreed).abs().mean(1, keepdim=True)
    stray = (lum(broad-agreed) > 0) != (metal > .5)
    return off, 1/(1+(off/torch.where(stray, .12, .24))**2)


def by_angle(at, values, weight, blur=.6):
    """Weighted sums of values, and of the weights, in a square table with places from -1 to 1."""
    torch = load_torch()
    place = ((at+1)/2*(ANGLES-1)).clamp(0, ANGLES-1.001)
    low = place.floor().long()
    part = place-low
    out = values.new_zeros(ANGLES*ANGLES, values.shape[1]+1)
    rows = torch.cat((values, torch.ones_like(weight)), 1)*weight
    for dx in (0, 1):
        for dy in (0, 1):
            share = (part[:, :1] if dx else 1-part[:, :1])*(part[:, 1:] if dy else 1-part[:, 1:])
            out.index_add_(0, (low[:, 1]+dy)*ANGLES+low[:, 0]+dx, rows*share)
    out = gauss(out.T.reshape(-1, ANGLES, ANGLES), blur)
    return out[:-1], out[-1:]


def same_side(looks, metal):
    """Share of its say that each picture keeps beside others from nearly the same side.

    A close picture shows the same reflection as the whole one from that side, so they agree without proving it."""
    torch = load_torch()
    n, device, groups = len(metal), metal.device, []
    for i, (*_, view) in enumerate(list.__iter__(looks)):
        axis = view.frame()[0][2]/np.linalg.norm(view.frame()[0][2])
        group = next((g for g in groups if g[0] @ axis > .97), None)
        if group is None:
            groups.append((axis, [i]))
        else:
            group[1].append(i)
    shares, held = [1.]*len(looks), list.__getitem__
    for _, group in groups:
        if len(group) < 2:
            continue
        total, says = torch.zeros(n, 1, device=device), []
        for i in group:
            keep, _, _, trust, view = held(looks, i)
            keep = keep.to(device)
            says.append((keep, vote(trust.to(device), metal[keep], view)))
            total[keep] += says[-1][1]
        for i, (keep, say) in zip(group, says):
            shares[i] = (say/total[keep].clamp_min(1e-9)).clamp_min(1e-3).to(looks.home)
    return shares


def reflection(sheet, looks, metal, agreed, shares, *, mirror=True, limit=500000):
    """What the joined colour of metal, or with `mirror` off of all else, took over from reflections.

    The light of a sheet stands still beside the camera. So a reflection comes back in every picture where the
    surface has the same angle, while a stain stays in its place on the surface. What at least three cameras of one
    height show alike at the same angle is taken for a reflection, as far as it explains where their pictures
    contradict each other on one and the same spot. A part that mirrors itself does so alike at the same height and
    turn, which is looked at next. The mean of every height on the part stays. `limit` texels are enough to learn it.
    """
    torch = load_torch()
    device, n = sheet.point.device, len(sheet.point)
    shiny = (metal[:, 0] > .5) == mirror
    nothing = torch.zeros_like(agreed)
    views = {}
    for i, (*_, view) in enumerate(list.__iter__(looks)):
        axes = tensor(view.frame()[0], device)
        axes = axes/axes.norm(dim=1, keepdim=True)
        views.setdefault((bool(view.low_side), round(float(axes[1, 1])*20)), []).append((i, axes))
    views = {k: v for k, v in views.items() if len(v) >= 3}
    if not views or int(shiny.sum()) < 500:
        return nothing
    some = torch.randperm(n, generator=torch.Generator(device=device).manual_seed(17), device=device)[:limit]
    some = some[shiny[some]]
    lookup = torch.full((n,), -1, device=device)
    lookup[some] = torch.arange(len(some), device=device)
    normal, height, first = sheet.normal[some], sheet.point[some, 1], agreed[some]
    bottom, top = height.aminmax()
    parts = []
    for keep, _, broad, trust, view in looks:
        here = lookup[keep]
        m = here >= 0
        parts.append((here[m], broad[m], vote(trust[m], float(mirror), view)))
    del lookup
    if sum(len(here) for here, *_ in parts) < 500:
        return nothing
    tone = plain(torch.cat([v[::7] for _, v, _ in parts]), torch.cat([w[::7] for *_, w in parts])[:, 0])
    line = torch.linspace(-1, 1, ANGLES, device=device)
    down, right = torch.meshgrid(line, line, indexing="ij")
    facing = torch.stack((right, down, (1-right**2-down**2).clamp_min(0).sqrt()), -1).view(-1, 3)

    def by_normal(normal, height, axes):
        return (normal @ axes.T)[:, :2]

    def by_turn(normal, height, axes):
        side = normal @ axes.T
        side = side-(side @ axes[:, 1])[:, None]*axes[:, 1]
        level = 2*(height-bottom)/(top-bottom).clamp_min(1e-9)-1
        return torch.stack((torch.atan2(side[:, 0], side[:, 2])/np.pi, level.clamp(-1, 1)), 1)

    def taken(tables, *where):
        return sum(sample(table, (place(*where)+1)/2*(ANGLES-1)+.5) for place, table in tables)

    learnt = {}
    for cameras in views.values():
        around = ((facing @ cameras[0][1][:, 1]+1)/2*(ANGLES//2)).round().long()
        rows = torch.arange(ANGLES, device=device).repeat_interleave(ANGLES)
        tables = []
        for place, ring in ((by_normal, around), (by_turn, rows)):
            seen, maps, masses, sound = [], [], [], 0.
            for i, axes in cameras:
                here, broad, say = parts[i]
                where = normal[here], height[here], axes
                at, value = place(*where), broad-tone-taken(tables, *where)
                sure = doubt(broad, first[here], torch.full_like(say, float(mirror)))[1]
                # A colour far from that of the part is a mark and tells little about its reflections.
                near = 1/(1+(value.abs().mean(1, keepdim=True)/.35)**2)
                total, mass = by_angle(at, torch.cat((value, sure), 1), (near*say).clamp_min(1e-5))
                seen.append((here, at, say, value))
                maps.append(total[:3]/mass.clamp_min(1e-9))
                masses.append(mass)
                sound = sound+total[3:]
            maps, masses = torch.stack(maps), torch.stack(masses)
            good = masses > .01*masses.amax((1, 2, 3), keepdim=True)
            several = good.sum(0) >= 3
            maps = torch.where(good.expand_as(maps), maps, torch.nan)
            alike = torch.nanmedian(maps, 0).values
            apart = torch.nan_to_num(torch.nanmedian((maps-alike).abs(), 0).values)*1.48/good.sum(0).clamp_min(1).sqrt()
            alike = torch.nan_to_num(alike)
            ratio = 2*apart.norm(dim=0, keepdim=True)/alike.norm(dim=0, keepdim=True).clamp_min(1e-6)
            alike = alike*(1-ratio**2).clamp_min(0)*several
            # What all directions around the vertical show belongs to the surface. Pictures that the others doubt
            # have little say in it, else the mirror image of a dark neighbour would darken the whole ring.
            mass = (sound*several).view(1, -1)
            sums = mass.new_zeros(ANGLES, 4).index_add_(0, ring, torch.cat((alike.reshape(3, -1)*mass, mass)).T)
            alike = (alike-(sums[:, :3]/sums[:, 3:].clamp_min(1e-9))[ring].T.view_as(alike))*several
            # Where the cameras see one spot alike, the pattern is colour after all.
            mean, weight = agreed.new_zeros(len(some), 6), agreed.new_zeros(len(some), 1)
            mirrored = [sample(alike, (at+1)/2*(ANGLES-1)+.5) for _, at, *_ in seen]
            for (here, _, say, value), wave in zip(seen, mirrored):
                mean.index_add_(0, here, say*torch.cat((value, wave), 1))
                weight.index_add_(0, here, say)
            mean /= weight.clamp_min(1e-6)
            proof = agreed.new_zeros(3, ANGLES, ANGLES)
            for (here, at, say, value), wave in zip(seen, mirrored):
                m = (weight[here] > 1.05*say)[:, 0]
                off, wave = (value-mean[here, :3]).clamp(-.5, .5), wave-mean[here, 3:]
                both = torch.stack(((off*wave).sum(1), (wave*wave).sum(1), (off*off).sum(1)), 1)
                proof += by_angle(at[m], both[m], say[m], 2.5)[0]
            along, wave, off = proof.split(1)
            share = (along/wave.clamp_min(1e-9)).clamp(0, 1)*(wave > 1e-4*wave.max())
            # A reflection explains a good part of what the cameras dispute. A painted pattern that only looks
            # like one explains next to nothing.
            told = (along**2/off.clamp_min(1e-9)).sum()/wave.sum().clamp_min(1e-9)
            tables.append((place, alike*share*((told-.1)/.15).clamp(0, 1)))
        learnt.update({i: (tables, axes) for i, axes in cameras})
    parts = seen = mirrored = None          # room for the whole pictures
    total = agreed.new_zeros(n, 1)
    for i, (keep, _, broad, trust, view) in enumerate(looks):
        share = torch.as_tensor(shares[i], device=device)
        w = vote(trust, metal[keep], view)*share*doubt(broad, agreed[keep], metal[keep])[1]
        total[keep] += w
        if i in learnt:
            nothing[keep] += w*taken(learnt[i][0], sheet.normal[keep], sheet.point[keep, 1], learnt[i][1])
    return nothing/total.clamp_min(1e-6)*(metal if mirror else 1-metal)


def shine(shot, spot, rough, portion=300000):
    """Light in some pixels of a picture at their roughness: gloss of plastic, slope and offset of metal.

    Then the brightest reflection of plastic and of metal that a somewhat lower, equal or higher roughness gives.
    The table behind it is large, so it is read in portions."""
    torch = load_torch()
    light, glints = [], []
    for spot, rough in zip(spot.split(portion), rough.split(portion)):
        rows = sample(shot.basis.flatten(0, 1), spot).view(-1, len(ROUGH), 9)
        light.append(torch.cat(at_roughness(rows, rough), 1))
        around = [at_roughness(rows, (rough+shift).clamp(ROUGH[0], ROUGH[-1])) for shift in (-.15, 0., .2)]
        glints.append(torch.cat([lum(x) for near, bright, _ in around for x in (near, bright)], 1))
    light, glints = torch.cat(light), torch.cat(glints)
    return (*light.split(3, 1), *(torch.stack([spare(glints[:, k:k+1]) for k in kind]).amax(0)
                                  for kind in ((0, 2, 4), (1, 3, 5))))


def look(sheet, shot, keep, xy, metal, rough, brightest):
    """What one picture says: texels, colour with its marks, broad colour, and how far to trust them."""
    torch = load_torch()
    # The base colour of this picture needs the finish of each pixel.
    own, known = reproject([sheet], shot, [(torch.cat((metal, rough), 1), torch.ones_like(metal))])
    inside = torch.isin(shot.owner, sheet.parts) & (known[0] > 0)
    yy, xx = inside.nonzero(as_tuple=True)
    if len(yy) < 12:
        return None
    mm, r = own[:1, yy, xx].T, own[1, yy, xx]
    del own, known
    spot = (torch.stack((xx, yy), 1)+.5)*(shot.basis.shape[-1]/shot.owner.shape[1])
    gloss, slope, offset, haze, glow = shine(shot, spot, r)
    ref = shot.ref[:, yy, xx].T
    value = solve(ref, shot.diffuse[:, yy, xx].T, gloss, slope, offset, mm)
    # Full white only tells that there was at least this much light. Such a pixel takes the
    # brightest measured colour of the part, raised if the picture asks for more.
    full = (ref.amax(1, keepdim=True) > .984*shot.white) & (ref.amin(1, keepdim=True) > .88*shot.white)
    more = (value/brightest).amax(1, keepdim=True).clamp_min(1.)
    value = torch.where(full, (brightest*more).clamp_max(1.), value)
    flat = ref.new_zeros(3, *shot.owner.shape)
    flat[:, yy, xx] = log(value).T
    # The sun's reflection may sit a few degrees beside its predicted place or be sharper than
    # predicted. The strongest one that a similar gloss gives marks where it can fall. A picture
    # has little say there, and least where the reflection leaves almost nothing of it.
    left = lum(ref)-(1-mm)*lum(gloss)
    beam = ((1-mm)*haze+mm*glow*lum(torch.exp(log(value))))/torch.minimum(lum(ref), left).clamp_min(.01)
    sure = (1/(1+(4*beam)**2)).clamp_min(.002)
    trust = shot.trust*0
    trust[:, yy, xx] = shot.trust[:, yy, xx]*sure.T
    mask = shot.solid*inside
    broad = blur(flat, mask*(shot.trust > 0), 3.*shot.grain)
    at = moved(shot, xy)
    # A texel wider than a picture pixel takes the mean below it.
    wide = spacing(sheet, keep, xy)
    flat = sharpened(flat, (mask*(shot.trust > 0)).float(), min(wide, 1.3))
    if wide > 1.3:
        flat = blur(flat, mask.clamp_min(1e-3), .4*wide)
    # Only pixels of this part lend their colour, else its outline mixes with the background.
    inner = (mask*(shot.trust > 0)).float()
    near = sample(inner, at)
    usable = near[:, 0] > .5
    keep, at, near = keep[usable], at[usable], near[usable]
    return keep, sample(flat*inner, at)/near, sample(broad*inner, at)/near, sample(trust, at)


def combine(sheet, shots, metal, rough, scale, brightest):
    """Join the pictures: broad colour from all, fine marks from the closest one."""
    torch = load_torch()
    device, n = sheet.point.device, len(sheet.point)
    looks = Looks(device, shots.home)
    for i in range(len(shots)):
        keep, xy = sheet.seen(i)
        if len(keep) < 12:
            continue
        shot = shots.get(i)
        values = look(sheet, shot, keep, xy, metal, rough, brightest)
        if values is not None:
            looks.add(*values, shot=shot)
        del keep, xy, shot, values
        spread_out(device, shots.home)

    shares = same_side(looks, metal)

    def join_broad(first):
        low, total = torch.zeros(n, 3, device=device), torch.zeros(n, 1, device=device)
        spread, square, proof = (torch.zeros_like(total) for _ in range(3))
        for (keep, _, broad, trust, view), share in zip(looks, shares):
            off, less, share = torch.zeros_like(trust), 1., torch.as_tensor(share, device=device)
            if first is not None:
                off, less = doubt(broad, first[keep], metal[keep])
            w = vote(trust, metal[keep], view)*share*less
            low[keep] += w*broad
            total[keep] += w
            square[keep] += w*w/share        # one side counts once
            spread[keep] += w*off**2
            proof[keep] += (.35 if view.low_side else 1.)*trust*less
        return low/total.clamp_min(1e-6), total, square, spread, proof
    first, total, square, spread, proof = join_broad(None)
    for _ in range(3):
        first, total, square, spread, proof = join_broad(first)
    first = first-sum(reflection(sheet, looks, metal, first, shares, mirror=kind) for kind in (True, False))
    votes = total**2/square.clamp_min(1e-12)
    low, noise, total = first, (spread/total.clamp_min(1e-6)).sqrt(), proof
    # Fine marks: the closest picture leads. One that contradicts the others, in its marks or in the broad colour
    # around them, is held back. It shows a mirror image there.
    middle = torch.zeros(n, 1, device=device)
    amount = torch.zeros(n, 1, device=device)
    for keep, fine, broad, trust, view in looks:
        w = trust*(0. if view.low_side else 1.)
        middle[keep] += w*lum(fine-broad)
        amount[keep] += w
    middle = middle/amount.clamp_min(1e-6)
    detail = torch.zeros(n, 3, device=device)
    weight = torch.zeros(n, 1, device=device)
    for keep, fine, broad, trust, view in looks:
        mark = fine-broad
        off = (lum(mark)-middle[keep]).abs()
        quality = trust.clamp_min(0)**.5*(view.camera.scale/scale)**1.2*(.25 if view.low_side else 1.)
        w = (quality/(1+(off/.30)**2)*doubt(broad, low[keep], metal[keep])[1]).clamp_min(1e-9)**6
        detail[keep] += w*mark
        weight[keep] += w
    detail = detail/weight.clamp_min(1e-30)
    return low, detail, total, votes, noise


def plain(values, weight):
    torch = load_torch()
    order = torch.argsort(values[:, 1])
    run = torch.cumsum(weight[order], 0)
    return values[order[min(int(torch.searchsorted(run, run[-1]*.5)), len(order)-1)]]


def carry(points, normals, tone, weight, step):
    """Colour of the nearest seen surface that faces the same way, from cells that double in size."""
    torch = load_torch()
    top = torch.zeros_like(tone)
    base = torch.zeros_like(weight)
    origin = points.amin(0)
    side = normals.abs().argmax(1)
    side = 2*side+(normals.gather(1, side[:, None])[:, 0] > 0)
    offsets = torch.rand(6, 3, generator=torch.Generator(device=points.device).manual_seed(17), device=points.device)
    for level, share in enumerate((1., .2, .04)):
        for offset in offsets:                   # several shifted grids leave no visible cell
            key = side
            for axis in range(3):                # one after another, a large part fills the card
                key = key*(1 << 19)+((points[:, axis]-origin[axis])/(step*2**level)+offset[axis]).floor().long()
            place = torch.unique(key, return_inverse=True)[1]
            del key
            n = int(place.max())+1
            value = tone.new_zeros(n, 3).index_add_(0, place, tone*weight)
            mass = tone.new_zeros(n, 1).index_add_(0, place, weight)
            count = tone.new_zeros(n, 1).index_add_(0, place, torch.ones_like(weight))
            known = share/len(offsets)*(mass/count/.004).clamp(0, 1)[place]
            top += known*(value/mass.clamp_min(1e-9))[place]
            base += known
    return top, base


def complete(sheet, looks, original, centres, step, metal, rough):
    """Keep what pictures prove, continue it a little way, and leave the rest plain. Empties `looks`."""
    torch = load_torch()
    low, detail, total, votes, noise = looks
    looks.clear()       # the large ones go as soon as they are used
    seen = total[:, 0] > SEEN
    if int(seen.sum()) < 100:
        return original.expand(len(low), 3), seen, None
    known = float(seen.float().mean()) >= PROOF
    middle = plain(low[seen], total[seen, 0]) if known else original
    # A small tone change is measured from the colour it belongs to, not from the mean of the part.
    kinds = log(linear(centres, low.device))
    home = membership(tensor(lab(torch.exp(low)), low.device), centres) @ kinds
    shift = low-home
    size = shift.norm(dim=1, keepdim=True)
    # Texels in a single picture cannot contradict it. They take the usual disagreement of the part.
    several = seen & (votes[:, 0] > 1.3)
    typical = noise[several].median() if int(several.sum()) > 100 else noise.new_tensor(.06)
    # A single view of smooth metal cannot tell its colour from what it mirrors.
    mirrored = .7*metal*(1-rough)/votes.clamp_min(1.)
    # A change smaller than the disagreement between the pictures is left out.
    doubtful = torch.maximum(torch.maximum(noise, typical), mirrored)
    keep = size**2/(size**2+1.2*doubtful**2+1e-6)
    # A slanted view measures a tone less exactly. Strong marks still show in it.
    slanted = .5*(1-(total/CLEAR).clamp(0, 1))/votes.clamp_min(1.)
    keep *= size**4/(size**4+(1.2*slanted**2)**2+1e-9)
    strength = detail.abs().amax(1, keepdim=True)
    fine = detail*((strength-.012)/.03).clamp(0, 1)
    tone = home+shift*keep
    del low, home, shift, size, keep, detail, strength, mirrored, slanted, doubtful
    good = seen & (total[:, 0] >= torch.quantile(total[seen, 0][::max(1, int(seen.sum())//200000)], .25))

    def within(x):
        """A badly seen texel stays within the brightness and hues that are seen well."""
        def split(x):
            return torch.cat((lum(x), x-lum(x)), 1)
        known = split(x[good][::max(1, int(good.sum())//200000)])
        lowest, highest = torch.quantile(known, .002, dim=0)-.05, torch.quantile(known, .998, dim=0)+.05
        got = (torch.minimum(torch.maximum(split(part), lowest), highest) for part in x.split(2000000))
        return torch.cat([part[:, :1]+part[:, 1:] for part in got])

    value, tone = within(tone+fine), within(tone)
    value = value.cpu() if tight(value.device) else value
    del fine
    release()
    top, base = carry(sheet.point, sheet.normal, tone, total*seen[:, None], step)
    hidden = (top+.02*middle)/(base+.02)
    sure = (total/CLEAR).clamp(0, 1)*seen[:, None]
    return value.to(sure.device)*sure+hidden*(1-sure), seen, torch.exp(middle)


def texture(sheet, values, fill):
    """Atlas picture with every chart carried a few texels into its unused border."""
    data = sheet.image(values).permute(1, 2, 0).cpu().numpy()
    used = np.zeros((sheet.size, sheet.size), bool)
    used[sheet.row.cpu().numpy(), sheet.col.cpu().numpy()] = True
    near = ndimage.distance_transform_edt(~used, return_distances=False, return_indices=True)
    return data[near[0], near[1]] if used.any() else np.broadcast_to(np.float32(fill), data.shape)


def texels(region, model, shots, largest):
    """Side of the part's picture that holds the sharpest view of it."""
    torch = load_torch()
    area = flat = 0.
    for i in region.indices:
        p = model.parts[i]
        x, u = p.pos[p.tris]*1000, p.uv[p.tris]
        area += .5*np.linalg.norm(np.cross(x[:, 1]-x[:, 0], x[:, 2]-x[:, 0]), axis=1).sum()
        e, f = u[:, 1]-u[:, 0], u[:, 2]-u[:, 0]
        flat += .5*np.abs(e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]).sum()
    density = math.sqrt(max(flat, 1e-12)/max(area, 1e-12))       # share of the picture side per mm
    parts = torch.tensor(region.indices, device=shots.device)
    need = 0.
    for shot in list.__iter__(shots):
        count = int(torch.isin(shot.owner.to(shots.device), parts).sum())
        if count/shot.view.camera.scale**2 > .02*area or count > .2*shot.owner.numel():
            need = max(need, 1.3*shot.view.camera.scale)
    if not need:
        return 256
    side = need/density
    return int(np.clip(2**math.ceil(math.log2(max(side, 1))), 256, largest))


def observe(model, regions, light, views, picture, renderer_type, mi, device="cuda"):
    """Pictures with the light in every camera, and the scale of the whole views."""
    import drjit as dr

    torch = load_torch()
    whole = [v for v in views if v.pair is None]
    scale = float(np.median([v.camera.scale for v in whole or views]))
    probe = Probe(renderer_type, model, regions, light, mi)
    device = torch.device(device)
    # Then everything that is not in use waits in main memory, which costs time only.
    home = torch.device("cpu") if tight(device) else device
    shots = Album((probe.shot(v, picture, scale, device) for v in views), device, home)
    del probe
    dr.flush_malloc_cache()
    return shots, scale


def join(sheet, shots, metal, rough, scale, original, centres):
    known = linear(centres, sheet.point.device)
    looks = list(combine(sheet, shots, metal, rough, scale, known[lum(known)[:, 0].argmax()]))
    votes, noise = looks[3:]
    release()
    value, seen, middle = complete(sheet, looks, original, centres, .002/scale, metal, rough)
    several = noise[seen & (votes[:, 0] > 1.3)]
    return value, seen, middle, float(several.median()) if len(several) else None


def shares(sheet, value, seen, chosen, prior):
    """Metalness and roughness per texel from its likeness to the measured colours of the part."""
    torch = load_torch()
    device = value.device
    belongs = membership(tensor(lab(torch.exp(value)), device), chosen[0])
    pair = belongs @ tensor(chosen[1], device)
    if float(seen.float().mean()) < PROOF:
        pair[~seen] = pair.new_tensor(prior)
    else:
        # Hidden texels take the most common finish of the part.
        pair[~seen] = tensor(chosen[1][int(belongs[seen].mean(0).argmax())], device)
    cover = sheet.image(torch.ones(len(value), 1, device=device))
    smooth = gauss(sheet.image(pair)*cover, 1.)/gauss(cover, 1.).clamp_min(1e-3)
    pair = smooth[:, sheet.row, sheet.col].T
    return pair[:, :1].clamp(0, 1), pair[:, 1:].clamp(.03, 1)


def picture8(a):
    return Image.fromarray(np.uint8(np.rint(np.clip(a, 0, 1)*255)))


def tight(device, need=10*2**30):
    return device.type == "cuda" and load_torch().cuda.mem_get_info(device)[0] < need


def release():
    load_torch().cuda.empty_cache()


def spread_out(device, home):
    """Every picture has a size of its own. Where they wait in main memory, the room of the last one is given back."""
    if device != home:
        release()


def recover(model, regions, shots, scale, copies, *, largest=4096, say=print):
    """Return base colour, roughness and metalness pictures for each region with a report."""
    torch = load_torch()
    device, home = shots.device, shots.home
    sizes = [texels(region, model, shots, largest) for region in regions]
    # Alignment and gloss need far fewer texels than the pigment.
    sheets = [Sheet(model, region, j, min(side, 1024), copies, device, shots, home)
              for j, (region, side) in enumerate(zip(regions, sizes))]
    sheets = [sheet for sheet in sheets if sheet.chart is not None]
    albedo = [appearance(shot, 0., .5).to(home) for shot in shots]
    moves = register(sheets, shots, albedo) if sheets else {}
    say("Aligned the pictures on the surface")
    out, notes = {}, {}
    while sheets:
        sheet = sheets.pop(0)       # a finished part leaves the card
        release()
        region = sheet.region
        pbr = region.material.get("pbrMetallicRoughness", {})
        orm = region.maps.get("orm")
        level = (np.asarray(orm.convert("RGB")).reshape(-1, 3).mean(0)/255 if orm is not None else np.ones(3))
        prior = (float(pbr.get("metallicFactor", 1)*level[2]), float(pbr.get("roughnessFactor", 1)*level[1]))
        original = region.maps.get("base_color")
        factor = np.float32(pbr.get("baseColorFactor", [1]*4)[:3])
        if original is not None:
            old = mesh.to_linear(np.asarray(original.convert("RGB")).reshape(-1, 3).astype(np.float32)/255)
            tone = np.median(old, axis=0)*factor
        else:
            tone = factor
        chosen, classes = finish(sheet, shots, albedo, prior, tone)
        if chosen is None:
            notes[region.name] = {"seen_percent": 0., "not_seen": "input finish", "finishes": classes}
            continue
        coarse, side = sheet, sizes[sheet.number]
        start = log(tensor(tone, device))
        metal, rough = (torch.full((len(coarse.point), 1), v, device=device) for v in prior)
        for _ in range(2):
            value, seen, _, _ = join(coarse, shots, metal, rough, scale, start, chosen[0])
            metal, rough = shares(coarse, value, seen, chosen, prior)
        if side != coarse.size:
            finer = Sheet(model, region, sheet.number, side, copies, device, shots, home)
            place = torch.stack((finer.col, finer.row), 1).float().add(.5)*(coarse.size/side)
            near = sample(coarse.image(torch.cat((metal, rough, torch.ones_like(metal)), 1)), place)
            metal, rough = ((near[:, k:k+1]/near[:, 2:].clamp_min(.05)).clamp(0, 1) for k in (0, 1))
            sheet = finer
            del finer, near, place
        del coarse
        release()
        value, seen, middle, noise = join(sheet, shots, metal, rough, scale, start, chosen[0])
        metal, rough = shares(sheet, value, seen, chosen, prior)
        n = len(sheet.point)
        colour = torch.exp(value).clamp(0, 1)
        base = texture(sheet, to_srgb(colour), mesh.to_srgb(tone))
        gloss = texture(sheet, torch.cat((torch.ones(n, 1, device=device), rough, metal), 1), (1, prior[1], prior[0]))
        flat = (float(metal.max()-metal.min()) < .01 and float(rough.max()-rough.min()) < .01)
        small = min(sheet.size, 2048)
        out[sheet.number] = {
            "base_color": picture8(base),
            "orm": (Image.new("RGB", (1, 1), tuple(int(round(255*float(x))) for x in (1, rough[0], metal[0]))) if flat
                    else picture8(cv2.resize(gloss, (small, small), interpolation=cv2.INTER_AREA)))}
        notes[region.name] = {
            "texture_px": sheet.size, "seen_percent": round(100*float(seen.float().mean()), 1),
            "not_seen": ("plain colour and most common finish of the part" if float(seen.float().mean()) >= PROOF
                         else "input finish, too little of the part is seen"),
            "disagreement_of_pictures_percent": None if noise is None else round(100*noise, 1),
            "finishes": classes}
    return out, {"registration": moves, "parts": notes}
