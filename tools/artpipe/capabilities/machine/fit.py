"""Fit part shapes to visible pixels. All coordinates are source pixels."""

from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from . import depth, diameters, measure

KINDS = {"column": "shaft", "block": "plate", "disc": "bearing", "screw thread": "screw",
         "bolt/nut": "bolt", "dish": "housing", "lever/handle": "lever", "hinge": "bearing"}


def line_shape(mask, kind):
    """The long axis of a slender part, then the widths normal to that axis."""
    pts = np.argwhere(mask)[:, ::-1].astype(float)
    centre = np.median(pts, axis=0)
    axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
    if max(abs(axis)) > .996 and kind != "chain":
        axis = np.eye(2)[abs(axis).argmax()]
    if axis[abs(axis).argmax()] < 0:
        axis *= -1
    normal = np.array([-axis[1], axis[0]])
    along, across = (pts-centre) @ axis, (pts-centre) @ normal
    start, end = np.percentile(along, [.15, 99.85])
    length = max(float(end-start), 1.)
    edges = np.linspace(start, end, int(np.clip(length/3, 8, 80))+1)
    cuts = np.clip(np.searchsorted(edges, along)-1, 0, len(edges)-2)
    lo, hi = np.full(len(edges)-1, np.inf), np.full(len(edges)-1, -np.inf)
    np.minimum.at(lo, cuts, across)
    np.maximum.at(hi, cuts, across)
    useful = hi > lo
    if useful.sum() < 3:
        raise ValueError("too few visible cross sections to fit a line")
    offset = np.median((hi[useful]+lo[useful])*.5)
    centre += normal*offset
    width = max(2., float(np.median(hi[useful]-lo[useful]))+1)
    radii = np.minimum(hi-offset, offset-lo)+.5
    valid = radii > .15*width
    if not valid.any():
        raise ValueError("part axis crosses no measurable width")
    radii = np.interp(np.arange(len(radii)), np.flatnonzero(valid), radii[valid])
    # An isolated end sample can include the edge of the next touching part.
    radii = median_filter(radii, 3, mode="mirror")
    shape = dict(line=np.round([centre+start*axis, centre+end*axis], 2).tolist(), width=round(width, 2))
    if kind in ("screw thread", "chain", "spring"):
        return shape
    if np.ptp(radii) >= .1*width:
        shape["profile"] = diameters._reduce(radii, 0., length)
    return shape


def repeats(gray, mask, line, width, kind):
    a, b = np.array(line)
    length = np.linalg.norm(b-a)
    if kind == "chain":
        # A face-on link has a visible window. The next is seen edge-on.
        n, _, stats, _ = cv2.connectedComponentsWithStats((~mask).astype("uint8"))
        areas = stats[1:, 4]
        holes = int(((areas > .05*width**2) & (areas < 3*width**2)).sum())
        return {"links": max(2, 2*holes)} if holes else {}
    if length < 9:
        return {}
    axis = (b-a)/length
    cross = np.array([-axis[1], axis[0]])*width
    grid = np.linspace(a, b, round(length))[:, None, :] + np.linspace(-.35, .35, 15)[None, :, None]*cross
    visible = cv2.remap(mask.astype("uint8"), grid.astype("f"), None, cv2.INTER_NEAREST).mean(1) >= .7
    intervals = np.flatnonzero(np.diff(np.r_[False, visible, False])).reshape(-1, 2)
    if not len(intervals):
        return {}
    start, end = max(intervals, key=lambda span: span[1]-span[0])
    strip = cv2.remap(gray, grid.astype("f"), None, cv2.INTER_LINEAR)[start:end].astype("f")
    if len(strip) < 9:
        return {}
    # Pick the stripe with the strongest regular reflection. Averaging across
    # the helix can cancel the periodic signal entirely.
    strip -= gaussian_filter1d(strip, max(1., .075*len(strip)), axis=0)
    spectrum = np.abs(np.fft.rfft(strip, axis=0))
    spectrum[:3] = 0
    spectrum[len(strip)//3+1:] = 0
    wave = strip[:, spectrum.max(0).argmax()]
    peaks = find_peaks(wave, distance=3, prominence=.55*wave.std())[0]
    if len(peaks) < 3:
        return {}
    step = np.diff(peaks)
    median = np.median(step)
    if np.mean(abs(step-median) <= max(1., .2*median)) < .6:
        return {}
    return dict(turns=round(float(length/median), 2))


def outer(mask):
    paths = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not paths:
        raise ValueError("no mask contour")
    return max(paths, key=cv2.contourArea)


def fit_one(mask, gray, item, subject):
    kind = item["kind"]
    path = outer(mask)
    x, y, w, h = cv2.boundingRect(path)
    if min(w, h) < 2 or cv2.contourArea(path) < 3:
        raise ValueError("too few visible pixels")
    ratio = min(w, h)/max(w, h)
    hull = cv2.convexHull(path)
    extent = cv2.contourArea(hull)/(w*h)
    circle = [round(x+w/2, 2), round(y+h/2, 2), round((w+h)*.25, 2)]
    if kind in ("gear", "disc", "wheel", "bolt/nut") and ratio > .75:
        result = dict(circle=circle)
        if kind == "wheel":
            from .refine import _radial
            observed = _radial(gray, circle[:2], circle[2])
            if observed:
                hub, inner, angles = observed
                result.update(hub=hub, rim=circle[2]-inner, spokes=np.round(-np.degrees(angles), 2).tolist())
        if kind == "gear":
            peaks = measure.tooth_peaks(measure.polar(gray, circle[:2], round(circle[2]*1.1)))
            if not peaks:
                raise ValueError("no periodic tooth evidence")
            result["teeth"] = peaks[0][1]
        if kind == "bolt/nut":
            result["row"] = [circle[:2]]
        return result
    if kind == "wheel" and ratio < .5:
        # Seen from the edge. Its shaft is perpendicular to the long rim.
        c = np.array(circle[:2])
        axis = np.array([0., -1.]) if w > h else np.array([1., 0.])
        radius = max(w, h)/2
        half = min(w, h)/2
        return dict(circle=[*c.tolist(), radius], line=[(c-axis*half).tolist(), (c+axis*half).tolist()], width=2*radius)
    if kind in ("rod", "column", "screw thread", "spring", "chain", "hinge", "bolt/nut"):
        data = line_shape(mask, kind)
        if kind in ("chain", "screw thread", "spring"):
            data.update(repeats(gray, mask, **data, kind=kind))
        return data
    if kind in ("block", "plate") and extent > .89:
        return dict(box=[x, y, x+w, y+h])
    if kind == "dish" and w > 2*h:
        # A shallow surface of revolution is seen side-on.
        left, right = np.argmax(mask[y:y+h], 1), mask.shape[1]-np.argmax(mask[y:y+h, ::-1], 1)
        radii = median_filter((right-left)/2, 3)
        return dict(line=[[x+w/2, y], [x+w/2, y+h]], width=w, profile=diameters._reduce(radii, 0., h))
    result = {}
    tol = max(.75, .003*max(w, h))
    if kind == "housing" and ratio > .80 and .68 < extent < .84 and len(hull) >= 5:
        # A near-round external frame may have a separate central leaf.
        centre, axes, _ = cv2.fitEllipse(hull)
        result["circle"] = np.round([*centre, sum(axes)/4], 2).tolist()
    else:
        result["outline"] = cv2.approxPolyDP(path, tol, True).reshape(-1, 2).tolist()
    # Exclude only true openings onto the background, never another foreground part.
    inside = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(inside, [path], 1)
    openings = cv2.findContours((inside & ~subject).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    holes = [cv2.approxPolyDP(p, tol, True).reshape(-1, 2).tolist() for p in openings if cv2.contourArea(p) > .005*w*h]
    if holes:
        result["openings"] = [p for p in holes if len(p) >= 3]
    return result


def common(parts, reports=None):
    """Pick one observed shape per compatible group. Preserve centres and axis directions."""
    groups = defaultdict(list)
    for part in parts:
        if "line" in part:
            extent = [np.linalg.norm(np.subtract(*part["line"])), part["width"]]
            key = "line"
        elif "circle" in part:
            extent = [part["circle"][2]]*2
            key = "circle"
        else:
            continue
        if min(extent) <= 0:
            continue
        groups[(part["kind"], key, bool(part.get("bore")), part.get("teeth"), bool(part.get("inner_profile")))].append((np.array(extent), part))
    for (kind, key, _, _, _), pending in groups.items():
        while len(pending) > 1:
            # Avoid chaining A~B and B~C when the two extremes do not match.
            limits = np.array([.16 if kind == "chain" else .12, .2])
            anchor = np.median([e for e, p in pending], axis=0)
            reference = min(pending, key=lambda q: np.linalg.norm(q[0]/anchor-1))[0]
            peers = [(e, p) for e, p in pending if (abs(e/reference-1) < limits).all()]
            pending = [(e, p) for e, p in pending if (abs(e/reference-1) >= limits).any()]
            if len(peers) < 2:
                continue
            median = np.median([e for e, p in peers], axis=0)
            counts = [p["links"] for e, p in peers if "links" in p]

            def quality(item):
                e, p = item
                score = (reports or {}).get(p["id"], {})
                error = score.get("p95_share", 0.) + 1-score.get("visible", 1.)
                count = abs(p.get("links", 0)-np.median(counts)) if counts else 0
                return error, np.linalg.norm(e/median-1), count

            size, best = min(peers, key=quality)
            for e, p in peers:
                if reports is not None:
                    reports[p["id"]]["shape_from"] = best["id"]
                if best is p:
                    continue
                if key == "circle":
                    p["circle"] = [*p["circle"][:2], best["circle"][2]]
                elif kind != "chain":
                    centre = np.mean(p["line"], axis=0)
                    p["line"] = (centre+(p["line"]-centre)*size[0]/e[0]).round(4).tolist()
                for field in ("profile", "inner_profile", "width", "links", "bore", "rim", "hub", "spoke_width", "turns"):
                    if field in best:
                        p[field] = deepcopy(best[field])
                    elif field in ("profile", "links"):
                        p.pop(field, None)
                if kind == "chain" and best.get("links"):
                    # Repeat a link, keeping both observed attachment points.
                    p["links"] = max(2, round(best["links"]*e[0]/size[0]))


def read(folder, size_mm, proxy=None, surfaces=None):
    folder = Path(folder)
    listing = json.loads((folder/"parts.json").read_text())
    rgb = np.array(Image.open(folder/"front.png").convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    subject = np.asarray(Image.open(folder/"subject.png")) >= 128
    height = int(np.ptp(np.nonzero(subject)[0])) + 1
    output = dict(format="artpipe.reading/2", name="assembly",
                  pictures={"front": dict(view="front", file="front.png", mask="subject.png")},
                  scale=dict(mm=size_mm, px=height, what="overall visible height"), parts=[], relations=[])
    notes = []
    for item in listing["parts"]:
        mask = np.asarray(Image.open(folder/item["mask"]).convert("L")) >= 128
        try:
            shape = fit_one(mask, gray, item, subject)
        except ValueError as exc:
            notes.append(f'{item["id"]} needs review, {exc}')
            continue
        colour = np.median(rgb[mask], axis=0).round().astype(int)
        part = dict(id=item["id"], kind=KINDS.get(item["kind"], item["kind"]),
                    layer=item["front"], color="#%02X%02X%02X" % tuple(colour), mask=item["mask"], **shape)
        output["parts"].append(part)
    if surfaces is None:
        common(output["parts"])
    for p in output["parts"]:
        if p["kind"] != "housing" or "circle" not in p:
            continue
        c = p["circle"]
        candidates = [q["circle"][2] for q in output["parts"] if "circle" in q
                      and q["layer"] > p["layer"] and .4*c[2] < q["circle"][2] < c[2]
                      and np.linalg.norm(np.subtract(c[:2], q["circle"][:2])) < .08*c[2]]
        if candidates:
            p["bore"] = max(candidates)
    if proxy:
        registration = depth.measure(output, folder, proxy, surfaces)
        (folder/"depth.json").write_text(json.dumps(registration, indent=2)+"\n")
    return output, notes
