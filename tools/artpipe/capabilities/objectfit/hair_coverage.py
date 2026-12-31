"""Measure registered hair and skin labels against the visible fitted surface."""
import numpy as np
from scipy import ndimage

from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill


def coverage(body, pieces, camera, labels, other=()):
    """Count visible hair geometry inside labels eroded by three drawing pixels."""
    meshes = [body, *other, *pieces.values()]
    vertices, faces, alpha = [], [], []
    vertex_start = 0
    for index, mesh in enumerate(meshes):
        vertices.append(mesh.vertices)
        faces.append(mesh.faces+vertex_start)
        vertex_start += len(mesh.vertices)
        visual = mesh.visual
        if visual.kind=="texture":
            visual = visual.to_color()
        opacity = (np.asarray(visual.vertex_colors)[:, 3]
                   if index>len(other) else np.full(len(mesh.vertices),255))
        alpha.append(opacity[mesh.faces])
    first_hair_face = sum(len(mesh.faces) for mesh in meshes[:1+len(other)])
    vertices,faces,alpha = np.vstack(vertices),np.vstack(faces),np.vstack(alpha)
    result = {}
    for angle, masks in labels.items():
        if angle not in camera["views"]:
            continue
        region = np.logical_or.reduce(list(masks.values()))
        row,col = np.nonzero(region)
        if not len(row):
            continue
        left,top,right,bottom = col.min(),row.min(),col.max()+1,row.max()+1
        size = (right-left,bottom-top)
        uv,z = project(vertices,camera,camera["views"][angle])
        tri = uv[faces]-[left,top]
        keep = np.flatnonzero(((tri.max(1)>=0)&(tri.min(1)<size)).all(1))
        ids,*_ = fill(tri[keep],size,-z[faces[keep]],alpha=alpha[keep])
        visible = ids>=0
        original = np.full(ids.shape,-1,dtype=int)
        original[visible] = keep[ids[visible]]
        present = original>=first_hair_face
        masks = {name:ndimage.distance_transform_edt(mask)>3.
                 for name,mask in masks.items() if name!="face_and_ear"}
        if angle in {"135","180"}:
            if "ear" in masks:
                masks["negative"] = masks["ear"]
        elif "face" in masks or "ear" in masks:
            masks["negative"] = masks.get("face",False)|masks.get("ear",False)
        result[angle] = {}
        for name,mask in masks.items():
            target = mask[top:bottom,left:right]
            count = int(target.sum())
            if not count:
                result[angle][name] = None
                continue
            share = float(np.count_nonzero(target&present)/count)
            result[angle][name] = {
                "pixels": count, "hair_percent":round(100*share,2),
                "label_margin_px": 3,
                "unrendered_percent": round(100*np.count_nonzero(target&~visible)/count,2),
                "pass": share>=.90 if name=="hair" else share<=.05,
            }
    return result


def coverage_review(views):
    """Require 90% in each measured view, 95% overall, and at most 5% overlap."""
    positive = {a:row["hair"] for a,row in views.items() if row.get("hair")}
    mean = float(np.mean([entry["hair_percent"] for entry in positive.values()])) if positive else None
    failures = [f"{a}/hair" for a,entry in positive.items() if not entry["pass"]]
    failures.extend(f"{a}/negative" for a,row in views.items()
                    if row.get("negative") and not row["negative"]["pass"])
    if mean is not None and mean<95.:
        failures.append("mean/hair")
    return {"mean_hair_percent":round(mean,2) if mean is not None else None,"retry":failures}
