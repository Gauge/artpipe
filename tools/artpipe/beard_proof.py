"""Re-open the rig and fitted beard for a four-expression camera proof."""
import json
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from beard_wrap import Camera, load, raster, normals, unit

POSES = {"rest": (), "open": ("jawOpen",), "smile": ("mouthSmileLeft", "mouthSmileRight"),
         "frown": ("mouthFrownLeft", "mouthFrownRight", "browDown")}


def read_part(path, name):
    doc, blob, attr, tri, shapes = load(path, name)
    if "COLOR_0" in attr:
        return attr, tri, shapes, None
    view = doc["bufferViews"][doc["images"][int(name.startswith("eye_"))]["bufferView"]]
    data = np.frombuffer(blob, np.uint8, view["byteLength"], view.get("byteOffset", 0))
    tex = cv.imdecode(data, -1)
    return attr, tri, shapes, tex


def render(part, names, camera, center, side, width):
    attr, tri, shapes, tex = part
    x = attr["POSITION"] + sum(shapes[k] for k in names if k in shapes)
    at, depth = camera(x)
    pos = (at-camera(center)[0])*side/width + side/2
    pix, face, weights, z = raster(pos, tri, -depth, side)
    if tex is None:
        values = np.einsum("ij,ijk->ik", weights, attr["COLOR_0"][face])[:, :3][:, ::-1]
        values = 255*np.clip(values, 0, 1)**.45
    else:
        uv = np.einsum("ij,ijk->ik", weights, attr["TEXCOORD_0"][face])
        coords = (uv*tex.shape[1::-1]-.5).astype("float32")
        values = np.vstack([cv.remap(tex, row.reshape(-1, 1, 2), None, cv.INTER_LINEAR,
                                     borderMode=cv.BORDER_REPLICATE)[:, 0]
                            for row in np.array_split(coords, len(coords)//30000+1)]) if len(coords) else tex[:0, 0]
    n = unit(np.einsum("ij,ijk->ik", weights, normals(x, tri)[face]))
    light = .88 + .12*np.abs(n @ unit(np.array([np.sin(camera.turn), 0, np.cos(camera.turn)])))
    image = np.full((side*side, 4), (82, 77, 74, 0), np.float32)
    image[pix, :3] = values[:, :3]*light[:, None]
    image[pix, 3] = values[:, 3]/255 if values.shape[1] == 4 else 1.
    return image, z, pix, face


def patch_jump(colour, visible, width):
    """Largest neighbouring mean difference in projected one-centimetre squares."""
    grey = colour[:, :3].mean(1)
    size = round(len(grey)**.5)
    jumps = [0.]
    for start in (0, width//2):
        def block(array):
            n = (size-start)//width
            return array.reshape(size, size)[start:start+n*width, start:start+n*width].reshape(
                n, width, n, width).mean((1, 3))

        area = block(visible)
        mean = block(grey*visible)/np.maximum(area, 1e-8)
        for axis in (0, 1):
            valid = np.minimum(area, np.roll(area, -1, axis)) > .5
            ok = np.take(valid, range(len(area)-1), axis=axis)
            jumps.append(abs(np.diff(mean, axis=axis))[ok].max(initial=0))
    return round(float(max(jumps)), 2)


def proof(root, folder):
    camera = json.loads((root/"4-model/camera.json").read_text())
    rig = read_part(root/"5-rig/rig.glb", "skin")
    extras = [read_part(root/"5-rig/rig.glb", name) for name in
              ("eye_l", "eye_r", "teeth_up", "teeth_low", "tongue")]
    beard = read_part(folder/"object.glb", "beard")
    model = np.load(root/"4-model/model.npz")
    region = model["region"][cKDTree(model["points"]).query(rig[0]["POSITION"])[1]]
    lip = np.isin(region, ["lip_up", "lip_low"])
    center = rig[0]["POSITION"][lip].mean(0) + [0, .012, -.041]
    side = 448
    rows, stats, pairs = [], {}, []
    for title, names in POSES.items():
        from beard_wrap import signed_clearance
        body, hair_xyz = [part[0]["POSITION"] + sum(part[2][n] for n in names) for part in (rig, beard)]
        gap, _ = signed_clearance(body, rig[1], hair_xyz)
        views = []
        for angle in (0, 45, 90):
            cam = Camera(camera, angle)
            skin, zs, pix, face = render(rig, names, cam, center, side, 132)
            for piece in extras:
                colour, distance, _, _ = render(piece, names, cam, center, side, 132)
                take = distance > zs
                skin[take] = colour[take]
                zs[take] = distance[take]
            hair, zb, _, _ = render(beard, names, cam, center, side, 132)
            opaque = hair[:, 3] > .8
            covered = opaque & (zb > zs)
            upper = pix[(region[face]=="lip_up").all(1)]
            lower = pix[(region[face]=="lip_low").all(1)]
            lips = pix[lip[face].all(1)]
            stats[f"{title}-{angle}"] = dict(min_mm=float(1000*gap.min()), inside=int((gap<0).sum()), hidden=int((opaque & ~covered).sum()),
                opaque=int(opaque.sum()), lips=int(covered[lips].sum()), lip_pixels=len(lips),
                upper_lip=int(covered[upper].sum()),upper_lip_pixels=len(upper),
                lower_lip=int(covered[lower].sum()),lower_lip_pixels=len(lower))
            cm = max(1, round(.01*cam.focal/float(cam(center)[1])*side/132))
            stats[f"{title}-{angle}"]["patch_jump"] = patch_jump(hair, covered, cm)
            stats[f"{title}-{angle}"]["render"] = np.median(hair[covered, :3][:, ::-1], axis=0).astype(float).round(1).tolist()
            if angle in (0, 90):
                src = cv.imread(str(root/"2-layers"/folder.name/f"object_{angle:03d}.png"), -1)
                values = src[src[:, :, 3] > 230, :3]
                stats[f"{title}-{angle}"]["sheet"] = np.median(values[:, ::-1], axis=0).round(1).tolist()
            alpha = (hair[:, 3]*(zb > zs))[:, None]
            out = (skin[:, :3]*(1-alpha)+hair[:, :3]*alpha).reshape(side, side, 3).astype('uint8')
            cv.putText(out, f"{title}  {angle}", (12, 24), cv.FONT_HERSHEY_SIMPLEX, .55,
                       (245, 245, 245), 1, cv.LINE_AA)
            if title == "rest":
                path = root/"1-sheet"/f"view_{angle:03d}.png"
                if path.exists():
                    ref = cv.getRectSubPix(cv.imread(str(path)), (132, 132), tuple(map(float, cam(center)[0])))
                    pairs.append(np.hstack([cv.resize(ref, (side, side), interpolation=cv.INTER_CUBIC), out]))
            views.append(out)
        rows.append(np.hstack(views))
    if len(pairs) == 3:
        cv.imwrite(str(folder/"comparison.png"), np.vstack(pairs))
    cv.imwrite(str(folder/"expressions.png"), np.vstack(rows))
    (folder/"expressions.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    cv.setNumThreads(1)
    proof(Path(sys.argv[1]), Path(sys.argv[2]))
