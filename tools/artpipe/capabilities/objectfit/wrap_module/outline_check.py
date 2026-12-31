"""Compare fitted cloth to its own drawing before texture projection."""
import numpy as np

from capabilities.garmentextract.marks import project
from capabilities.retexture.raster import silhouette
from mask_distance import precise_distance


def compare(fitted, drawn):
    rows = fitted.any(axis=1)
    distance = precise_distance(drawn)
    outside = (fitted & (distance > 4)).any(axis=1)
    count, total = int(outside.sum()), int(rows.sum())
    return dict(rows=total, outside_rows=count, passes=count*100 <= total*3)


def jumps(fitted, drawn=None):
    """Compare adjacent occupied rows, keeping both edge directions separate."""
    result = {}
    for side, step in (("left",1),("right",-1)):
        delta = np.diff(fitted[:,::step].argmax(axis=1))
        rows = fitted.any(axis=1)
        bad = rows[1:] & rows[:-1] & (abs(delta)>2)
        if drawn is not None:
            reference = np.diff(drawn[:,::step].argmax(axis=1))
            known = drawn.any(axis=1)
            bad &= ~(known[1:] & known[:-1] & (abs(reference)>2) & (reference*delta>0))
        result[side] = [[int(i+1),int(delta[i]*step)] for i in np.flatnonzero(bad)]
    return result


def check(vertices, faces, camera, pictures, waist=None):
    from PIL import Image

    reports = {}
    for angle, view in camera["views"].items():
        uv,_ = project(vertices,camera,view)
        fitted = silhouette(uv[faces],camera["image_size"])
        drawn = None
        report = {}
        if angle in pictures:
            with Image.open(pictures[angle]) as image:
                drawn = np.asarray(image.convert("RGBA"))[:,:,3]>127
            if drawn.shape != fitted.shape:
                raise ValueError("Wrap paint cutouts must match the sheet camera size")
            report.update(compare(fitted,drawn))
        if waist is not None:
            # Only the width rule starts below the sloped waist opening.
            start = int(np.ceil(uv[waist,1].max()))
            report["waist_row"] = start
            fitted[:max(0,start)] = False
        report["jumps"] = jumps(fitted,drawn)
        reports[angle] = report
    return reports
