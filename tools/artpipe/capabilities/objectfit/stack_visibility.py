"""Measure lower-layer exposure from the final proof's pixel owners."""
import time
import numpy as np
from capabilities.retexture.raster import silhouette, fill
from .plate_cut import PLATE_DEPTH
from .tuck import ENTRY_MARGIN, EXIT_MARGIN

REST_EXPOSURE_LIMIT = .3


def tuck_span(points, samples, longitudinal, mode):
    """Return the rest axis, protected opening planes and anatomical regions."""
    if samples is None or len(samples)<3:
        raise ValueError("A tucked layer needs its entry opening")
    a,b,c = longitudinal
    axis = np.array([a,-c,b],dtype=float)
    axis /= np.linalg.norm(axis)
    ring = points[samples]
    left = ring[:,0].mean()>0.
    entry = np.median(ring@axis)-ENTRY_MARGIN
    if mode=="shaft":
        # The foot of a boot is closed, so it has no distal opening margin.
        return axis, -np.inf, entry, (3 if left else 4,)
    arm = 1 if left else 2
    return axis, (points@axis).min()+EXIT_MARGIN, entry, (arm,arm+5)


def in_tuck_span(height, span):
    _,distal,entry,_ = span
    return (height>distal) & (height<entry)


def tuck_faces(face_labels, span):
    return np.isin(face_labels,span[3]).sum(axis=1)>=2


def tucked_pixels(data, high, selected, xy, lower, ids, bary, depth):
    spec = data["span_"+high]
    span = spec[:3],spec[3],spec[4],spec[5:]
    faces = data["faces"][ids[lower]]
    weights = bary[lower]*depth[faces]
    heights = (weights*(data["rest_points"][faces]@span[0])).sum(axis=1)/weights.sum(axis=1)
    anatomical = tuck_faces(data["rest_labels"][faces],span)
    pixels = int(np.count_nonzero(anatomical & in_tuck_span(heights,span)))
    rim = xy[data["faces"][selected][data["rim_"+high]]]
    sides = rim[:,1:]-rim[:,:1]
    facing = sides[:,0,0]*sides[:,1,1]-sides[:,0,1]*sides[:,1,0] < 0.
    band = silhouette(rim[facing],lower.shape[::-1])
    reserve = anatomical & (heights>=span[2]) & (heights<=span[2]+ENTRY_MARGIN)
    return pixels, int(np.count_nonzero(reserve & band[lower])), int(band.sum())


def lower_layer_exposure(report, pose, angle, data, xy, owners, trim, ids=None, bary=None, depth=None):
    start = time.perf_counter()
    plate_counts = {}
    rows = report.setdefault("poses", {}).setdefault(pose, {})
    report.setdefault("passes", None)
    report["rest_limit_percent"] = REST_EXPOSURE_LIMIT
    names = data["piece_names"].tolist()
    for high, rules in trim.items():
        if high not in names:
            continue
        selected = data["piece_ids"] == names.index(high)
        outlines = {}
        for low, mode in rules.items():
            name = "skin" if low == "body" else low
            if mode not in outlines:
                mask = selected
                if mode == "hem":
                    mask = mask & data["hem_faces"]
                faces = data["faces"][mask]
                if mode == "neck" and len(faces) and depth is not None:
                    # The far wall projects across the mouth through the open top.
                    # Keep the camera-facing half of the ring in this pose.
                    centre = np.median(depth[np.unique(faces)])
                    faces = faces[depth[faces].mean(axis=1) >= centre]
                outlines[mode] = silhouette(xy[faces], owners.shape[::-1])
            outline = outlines[mode]
            area = int(outline.sum())
            row = rows.setdefault(f"{low} / {high}", {}).setdefault(angle, {})
            row.update(mode=mode, outline_pixels=area, status="not measured", percent=None, passes=None)
            if not area or name not in names:
                continue
            lower = owners == names.index(name)
            pixels = int(np.count_nonzero(outline & lower))
            if mode=="plate" and depth is not None and ids is not None:
                plate_depth = fill(xy[data["faces"][selected]],owners.shape[::-1],-depth[data["faces"][selected]])[3]
                visible = lower & np.isfinite(plate_depth) & (ids>=0)
                triangles = data["faces"][ids[visible]]
                near = (depth[triangles]*bary[visible]).sum(axis=1)
                gap = -1./plate_depth[visible]-1./near
                pixels = int(np.count_nonzero((gap>1.e-6)&(gap<=PLATE_DEPTH)))
                plate_counts[high] = plate_counts.get(high,0)+pixels
            rim = 0
            tucked = mode in {"shaft","wrist"}
            if tucked:
                if "span_"+high not in data:
                    continue
                pixels, rim, rim_area = tucked_pixels(data,high,selected,xy,lower,ids,bary,depth)
                row.update(rim_pixels=rim, rim_outline_pixels=rim_area, rim_percent=round(100*rim/area,3))
            percent = 100*pixels/area
            passed = pixels == 0 if mode=="neck" else percent <= REST_EXPOSURE_LIMIT
            if mode=="plate":
                passed = pixels==0 if pose=="rest" else pose not in ("walk","arms_up") or pixels<100
            if tucked and (rim and pose=="rest" or 100*rim/area>REST_EXPOSURE_LIMIT):
                passed = False
            row.update(pixels=pixels, percent=round(percent, 3), passes=passed,
                       status="pass" if passed else "warning")
            if pose == "rest" or tucked:
                report["passes"] = passed and report["passes"] is not False
    for high,pixels in plate_counts.items():
        report["plate_rest_limit_pixels"] = 0
        report["plate_motion_limit_pixels"] = 100
        report.setdefault("plate_pixels",{}).setdefault(pose,{}).setdefault(high,{})[angle] = pixels
        if (pose=="rest" and pixels>0) or (pose in ("walk","arms_up") and pixels>=100):
            report["passes"] = False
    report["seconds"] = report.get("seconds", 0.) + time.perf_counter()-start
