"""Judge painted asymmetry independently of silhouette fit."""
import json

import numpy as np
from PIL import Image
from scipy import ndimage

from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill


def artwork(drawing, fitted):
    """Compare both hands on the same interior pixels, ignoring slow light."""
    def crop(image):
        y,x = np.where(image[:,:,3]>127)
        if not len(x) or min(np.ptp(x),np.ptp(y))<12:
            return None
        region = image[y.min():y.max()+1,x.min():x.max()+1]
        return np.asarray(Image.fromarray(region).resize((256,480)))

    a,b = crop(drawing),crop(fitted)
    if a is None or b is None:
        return {"status":"not measured"}
    common = (a[:,:,3]>127)&(b[:,:,3]>127)&(b[:,::-1,3]>127)
    inside = ndimage.binary_erosion(common,iterations=6)
    if inside.sum()<1000:
        return {"status":"not measured"}

    def contrast(image):
        grey = image[:,:,:3].mean(axis=2)
        residual = ndimage.gaussian_filter(grey,3)-ndimage.gaussian_filter(grey,12)
        return residual[inside]

    reference = contrast(a)
    samples = [contrast(b),contrast(b[:,::-1])]
    if min(np.std(x) for x in [reference,*samples])<1:
        return {"status":"not measured"}
    direct,flipped = [round(float(np.corrcoef(reference,x)[0,1]),4) for x in samples]
    refused = flipped>.30 and flipped-direct>.15
    return dict(status="retry" if refused else "pass",direct=direct,mirrored=flipped)


def painted(mesh, camera, angle):
    """The placed shape with its own colours, as this view sees it; None when it carries none."""
    material = getattr(mesh.visual,"material",None)
    uv = getattr(mesh.visual,"uv",None)
    if uv is None or not hasattr(material,"to_color"):
        return None
    xy,depth = project(mesh.vertices,camera,camera["views"][angle])
    ids,bary,_,_ = fill(xy[mesh.faces],camera["image_size"],-depth[mesh.faces])
    keep = ids>=0
    texels = (bary[keep,:,None]*uv[mesh.faces[ids[keep]]]).sum(axis=1)
    image = np.zeros((*keep.shape,4),dtype=np.uint8)
    image[keep,:3] = material.to_color(texels)[:,:3]
    image[keep,3] = 255
    return image


def candidate(mesh, camera, picture):
    fitted = painted(mesh,camera,"000") if picture.is_file() else None
    if fitted is None:
        return {"status":"not measured"}
    with Image.open(picture) as image:
        return artwork(np.asarray(image.convert("RGBA")),fitted)


def colour_distance(mesh, camera, folder):
    """Mean difference in colour (Lab) from the drawings of all sides; None when nothing can be compared."""
    from skimage.color import rgb2lab

    found = []
    for angle in camera["views"]:
        picture = folder/f"object_{angle}.png"
        fitted = painted(mesh,camera,angle) if picture.is_file() else None
        if fitted is None:
            continue
        with Image.open(picture) as image:
            drawn = np.asarray(image.convert("RGBA"))
        if drawn.shape != fitted.shape:
            continue
        both = (drawn[:,:,3]>127)&(fitted[:,:,3]>127)
        if both.sum()<400:
            continue
        soft = lambda image: np.stack([ndimage.gaussian_filter(np.where(both,image[:,:,i],0).astype(float),3)
                                       / np.maximum(ndimage.gaussian_filter(both.astype(float),3),1e-6) for i in range(3)],-1)[both]
        a,b = (rgb2lab(soft(image)/255) for image in (drawn,fitted))
        found.append(np.linalg.norm(a-b,axis=1).mean())
    return round(float(np.mean(found)),2) if found else None


def choose(outline, colour, mirrored, near=.04, alike=1.1, gain=.01):
    """Which way round a shape sits. The outline decides; ways that fit it almost as well (near, a share of overlap) are
    told apart by their colours, and where those are alike too, a mirrored shape has to fit better by gain.
    colour(i) gives the distance of way i from the drawings, None where nothing lies on them."""
    left = [i for i,v in enumerate(outline) if v>=max(outline)-near]
    found = {i:d for i in left if (d := colour(i)) is not None} if len(left)>1 else {}
    if found:
        left = [i for i in found if found[i]<=alike*min(found.values())]
    return max(left,key=lambda i: outline[i]-gain*mirrored[i])


def check_artwork(proof, layers, objects, views):
    """Check each available drawing against its own rendered angle."""
    result = {key: {"views": {}} for key in objects}
    for angle in views:
        path = proof / "owners" / f"turn_{angle}.png"
        rendered = proof / f"turn_{angle}.png"
        if not path.is_file() or not path.with_suffix(".json").is_file() or not rendered.is_file():
            continue
        labels = json.loads(path.with_suffix(".json").read_text())
        with Image.open(path) as image:
            owners = np.asarray(image)
        with Image.open(rendered) as image:
            fitted = np.array(image.convert("RGBA"))
        for key, row in objects.items():
            picture = layers / key / f"object_{angle}.png"
            if not picture.is_file():
                continue
            slots = [i for i, name in enumerate(labels) if name in row.get("pieces", ())]
            fitted[:, :, 3] = np.isin(owners, slots) * 255
            with Image.open(picture) as image:
                result[key]["views"][angle] = artwork(np.asarray(image.convert("RGBA")), fitted)
    return {key: summarize_artwork(item["views"]) for key, item in result.items()}


def summarize_artwork(views):
    """A lone dissenting angle is evidence to inspect, never a mirror request."""
    measured = [v for v in views.values() if "direct" in v]
    dissent = [a for a, v in views.items() if v["status"] == "retry"]
    result = dict(views=views, mirrored_views=dissent, status="not measured")
    if measured:
        direct, mirrored = (float(np.mean([v[k] for v in measured])) for k in ("direct", "mirrored"))
        retry = len(dissent) > 1 and mirrored > .30 and mirrored-direct > .15
        result.update(direct=direct, mirrored=mirrored, status="retry" if retry else "pass")
    return result
