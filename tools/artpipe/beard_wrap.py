"""Give the drawn beard a body of its own on the face of a rigged figure: it follows the bones and the expressions."""
import argparse
import io
import json
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy import sparse, ndimage
from scipy.spatial import cKDTree
import trimesh

import glbcheck
from capabilities.basemesh.view import Camera, unit
from capabilities.charlook.geometry import read
from capabilities.charrig.export import Glb
from capabilities.charrig.picture import normals
from capabilities.garmentextract.projection import project
from capabilities.objectfit import hair_texture
from capabilities.objectfit.hair_colour import drawing_hair
from capabilities.objectfit.hair_trace import drawn_ears
from capabilities.objectfit.hair_volume import (bare_depth, drawn_edge, head_only, head_picture, look, moved_picture, onto_head, outline_match,
                                                part_of, raise_hair, shell, soft_rim, strands)

def load(path, name):
    doc, data, _ = glbcheck._parse_glb_container(path)
    mesh = next(m for m in doc["meshes"] if m.get("name") == name)
    prim = mesh["primitives"][0]
    attr = {k: read(doc, data, v) for k, v in prim["attributes"].items()}
    tri = read(doc, data, prim["indices"]).reshape(-1, 3).astype(int)
    names = mesh.get("extras", {}).get("targetNames", [])
    shapes = {k: read(doc, data, v["POSITION"]) for k, v in zip(names, prim.get("targets", []))}
    return doc, data, attr, tri, shapes


class Drawing:
    def __init__(self, root, key, camera, angle, pixels=None):
        self.angle = angle
        self.camera = Camera(camera, angle)
        folder = root/"2-layers"/key
        pic = cv.imread(str(folder/f"object_{angle:03d}.png"),-1) if pixels is None else pixels
        mask = pic[:,:,3]>=128
        self.drawing = pic[...,:3]
        self.mask = mask
        self.field = ndimage.distance_transform_edt(mask)-ndimage.distance_transform_edt(~mask)
        label = root/"2-layers"/"_work"/"00-dressed"/"labels"/f"{angle:03d}"/f"{key}.png"
        sheet = root/"1-sheet"/f"view_{angle:03d}.png"
        self.measurement_mask = mask
        self.measurement = self.drawing
        if sheet.is_file():
            registered = cv.imread(str(sheet))
            if registered is not None and registered.shape[:2]==mask.shape:
                self.measurement = registered
        if label.is_file():
            areas = cv.imread(str(label),0)>127
            if areas.shape==mask.shape and areas.any():
                self.measurement_mask = areas
        inner = ndimage.binary_erosion(self.measurement_mask)
        self.samples = self.measurement[inner]
        if len(self.samples)<12:
            raise ValueError(f"The {angle:03d} beard drawing has too few labelled pixels")


def on_skin(skin, tri, points, near=24):
    """Each point as a mix of the three corners of the skin triangle it lies on: (points, skin points), sparse."""
    from trimesh.triangles import closest_point, points_to_barycentric

    flat = np.linalg.norm(np.cross(skin[tri[:, 1]]-skin[tri[:, 0]], skin[tri[:, 2]]-skin[tri[:, 0]]), axis=1) > 1e-12
    tri = tri[flat]
    parts = skin[tri]
    ids = cKDTree(parts.mean(1)).query(points, k=min(near, len(tri)))[1].reshape(len(points), -1)
    p = np.repeat(points, ids.shape[1], axis=0)
    at = closest_point(parts[ids.ravel()], p)
    far = np.linalg.norm(at-p, axis=1).reshape(ids.shape)
    best = far.argmin(1)
    row = np.arange(len(points))
    if far[row, best].max() > .001:
        raise ValueError("The beard left the skin it grows on")
    chosen = ids[row, best]
    share = points_to_barycentric(parts[chosen], at.reshape(*ids.shape, 3)[row, best]).clip(0, 1)
    share /= share.sum(1, keepdims=True)
    return sparse.csr_matrix((share.ravel(), (np.repeat(row, 3), tri[chosen].ravel())), shape=(len(points), len(skin)))


def refine(drawing, head):
    """Move the edge of the label to the drawn edge between hair and skin."""
    fine = drawn_edge(drawing.mask, drawing.drawing[..., ::-1], head)
    drawing.measurement_mask = np.where(drawing.mask == fine, drawing.measurement_mask, fine)
    drawing.mask = fine


def settle(drawing, place):
    """Lay a drawing over the head that was built, which may stand a few millimetres off the drawn one."""
    size = drawing.mask.shape[::-1]
    for name in ("drawing", "measurement", "mask", "measurement_mask"):
        setattr(drawing, name, moved_picture(getattr(drawing, name), place, size))
    drawing.field = ndimage.distance_transform_edt(drawing.mask)-ndimage.distance_transform_edt(~drawing.mask)
    drawing.samples = drawing.measurement[ndimage.binary_erosion(drawing.measurement_mask)]


def build(rig, faces, model, camera, drawings, bald, ear_marks=None):
    """The beard as a body of its own: lifted to the drawn outline, cut along the drawn line, each point tied to the skin."""
    x = rig["POSITION"]
    dist, source = cKDTree(model["points"]).query(x)
    if dist.max() > .0001:
        raise ValueError("The rig skin and face regions do not match")
    region = model["region"][source]
    _, ids, inverse = np.unique(x, axis=0, return_index=True, return_inverse=True)
    tri = inverse.ravel()[faces]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])]
    body = trimesh.Trimesh(x[ids], tri, process=False)
    region = region[ids]
    ears = model["points"][np.isin(model["region"], ["ear_l", "ear_r"])]
    camera = {**camera, "views": {f"{int(k):03d}": v for k, v in camera["views"].items()},
              "image_size": drawings[0].mask.shape[::-1]}
    head = part_of(body, head_only(ears)(body.vertices))
    marks = ear_marks({f"{d.angle:03d}": head_picture(head, camera, f"{d.angle:03d}") for d in drawings}, camera) if ear_marks else None
    moves = onto_head(head, camera, bald, ears, marks=marks)
    for drawing in drawings:
        if f"{drawing.angle:03d}" in bald:
            refine(drawing, bald[f"{drawing.angle:03d}"])
        if f"{drawing.angle:03d}" in moves:
            settle(drawing, moves[f"{drawing.angle:03d}"])
    # Hair may hang over the upper lip where the drawing shows it, but never grows on the lower lip or inside the mouth.
    at, near = project(body.vertices, camera, camera["views"]["000"])
    seen = 1/near < look(bare_depth(body, camera, ["000"])["000"], at, np.inf)+.002
    never = np.isin(region, ["lip_low", "mouth_bag"]) | ((region == "lip_up") & ~seen)
    labels = {f"{d.angle:03d}": d.mask for d in drawings}
    surface, direction, t, field, covered = raise_hair(body, camera, labels, ears, body.vertices[never], 2.)
    if not (field > 0).any():
        raise ValueError("The drawn beard does not lie on the face. Look at the beard outlines of step 2.")
    A, X, F, d, _, _ = shell(surface, direction, t, field, camera, covered, drawn=labels, depth=bare_depth(body, camera, labels))
    X = strands(X, F, d, camera, {f"{v.angle:03d}": v.drawing for v in drawings}, labels)
    return on_skin(x, faces, A), F, X, d, moves, camera, body


def paint(X, F, edge, camera, body, drawings):
    """The drawing itself as the colour of the beard, each view brought to its own drawn brightness: the way hair is painted."""
    labels = {f"{v.angle:03d}": v.mask for v in drawings}
    middle = np.median(np.concatenate([v.samples for v in drawings]), axis=0)[::-1]
    mesh = trimesh.Trimesh(X, F, process=False, vertex_colors=np.tile(np.r_[middle, 255].round().astype(np.uint8), (len(X), 1)))
    with tempfile.TemporaryDirectory() as folder:
        sheets = {}
        for v in drawings:
            sheets[f"{v.angle:03d}"] = path = Path(folder)/f"{v.angle:03d}.png"
            cv.imwrite(str(path), v.measurement)
        art = hair_texture.feathered(hair_texture.sources(camera, {}, labels, sheets))
        art = hair_texture.continued(hair_texture.even_light(art, mesh, camera))
        targets, _ = drawing_hair(sheets, labels, sheets)
    bake = lambda art: hair_texture.bake(mesh, camera, art, edge=edge, resolution=768, relight=.4)
    painted, source = bake(art)
    for _ in range(2):
        lit = hair_texture.page_colour({"cap": painted}, camera, targets, body)
        art = hair_texture.level(art, lit)
        painted, source = bake(art)
    return painted, source, hair_texture.page_colour({"cap": painted}, camera, targets, body), middle


def raster(uv, faces, depth, size):
    """Batch similarly sized projected triangles for a CPU z-buffer."""
    z = np.full(size*size, -np.inf)
    index = np.full(size*size, -1, int)
    bary = np.zeros((size*size, 3), np.float32)
    pts = uv[faces]
    lo = np.maximum(np.floor(pts.min(1)).astype(int), 0)
    hi = np.minimum(np.ceil(pts.max(1)).astype(int)+1, size)
    wh = hi-lo
    areas = np.prod(wh, axis=1)
    valid = np.flatnonzero((wh > 0).all(1))
    order = valid[np.argsort(areas[valid])]
    start = 0
    while start < len(order):
        end = min(len(order), start+max(1, min(4096, 150000//areas[order[start]])))
        batch = order[start:end]
        start = end
        count = areas[batch]
        ids = np.repeat(batch, count)
        pos = np.arange(len(ids)) - np.repeat(count.cumsum()-count, count)
        x, y = lo[ids].T + [pos % wh[ids, 0], pos // wh[ids, 0]]
        (ax, ay), (bx, by), (cx, cy) = pts[ids].transpose(1, 2, 0)
        det = (by-cy)*(ax-cx) + (cx-bx)*(ay-cy)
        det[abs(det) < 1e-10] = np.nan
        a = ((by-cy)*(x-cx) + (cx-bx)*(y-cy))/det
        b = ((cy-ay)*(x-cx) + (ax-cx)*(y-cy))/det
        keep = (a >= -1e-7) & (b >= -1e-7) & (a+b <= 1.0000001)
        pix, ids = (y*size+x)[keep], ids[keep]
        w = np.c_[a[keep], b[keep], 1-a[keep]-b[keep]]
        value = (depth[faces[ids]]*w).sum(1)
        np.maximum.at(z, pix, value)
        win = value == z[pix]
        index[pix[win]], bary[pix[win]] = ids[win], w[win]
    pix = np.flatnonzero(index >= 0)
    return pix, faces[index[pix]], bary[pix], z


def signed_clearance(surface, faces, points):
    """Local closest skin triangles in the facial region, in metres."""
    from trimesh.triangles import closest_point

    parts = surface[faces]
    center = parts.mean(1)
    use = (center > points.min(0)-.04).all(1) & (center < points.max(0)+.04).all(1)
    parts = parts[use]
    tree = cKDTree(parts.mean(1))
    delta, direction = [], []
    n = min(len(parts), 24)
    for group in np.array_split(points, max(1, len(points)//1000)):
        ids = tree.query(group, k=n)[1]
        near = parts[ids.ravel()]
        p = np.repeat(group, n, axis=0)
        diff = (p-closest_point(near, p)).reshape(-1, n, 3)
        ix = (diff*diff).sum(2).argmin(1)
        selected = near[np.arange(len(group))*n+ix]
        normal = unit(np.cross(selected[:, 1]-selected[:, 0], selected[:, 2]-selected[:, 0]))
        delta.extend((normal*diff[np.arange(len(group)), ix]).sum(1))
        direction.extend(normal)
    return np.array(delta), np.array(direction)


def separate(body, skin_tri, points, tri, rest):
    """Spread local corrections into nearby fibres so poses keep their volume."""
    links = sparse.csr_matrix((np.ones(tri.size), (tri.ravel(), tri[:, [1, 2, 0]].ravel())),
                              shape=(len(points),)*2)
    links = links + links.T
    links = sparse.diags(1/np.maximum(links.sum(1).A1, 1)) @ links
    result = points.copy()
    for iteration in range(16):
        gap, normal = signed_clearance(body, skin_tri, result)
        if gap.min() > .00006:
            break
        if iteration >= 4:
            # In a mouth crease the closest triangle can alternate sides.
            # Escape along the outer face instead of following the crease.
            normal = unit(normal + [0, 0, 1.8])
        correction = normal*np.maximum(0, .00032-gap[:, None])
        result += correction + .25*(links @ correction)
    # Check the final float32 values as stored. Avoid a local minimum in
    # a sharp crease by stepping out towards the front of the jaw.
    ids = np.arange(len(points))
    for _ in range(45):
        gap, _normal = signed_clearance(body, skin_tri, rest[ids].astype("f4") + (result[ids]-rest[ids]).astype("f4"))
        ids = ids[gap < .00004]
        if not len(ids):
            break
        result[ids, 2] += .00035
    return result-points


def export(path, doc, data, skin, skin_tri, shapes, W, tri, points, painted, source):
    """The beard with the bones and expressions of the skin below it. It moves as one surface and is split at the
    borders of the painting only when it is written, so that no border can open."""
    writer = Glb()
    out = writer.doc
    out["skins"] = doc["skins"]
    out["nodes"] = [node for node in doc["nodes"] if "mesh" not in node]
    count = len(out["nodes"])
    if any("mesh" in node for node in doc["nodes"][:count]):
        raise ValueError("Expected skeleton before mesh nodes")
    out["nodes"].append(dict(name="beard", mesh=0, skin=0))
    out.update(scene=0, scenes=[dict(nodes=[i for i in doc["scenes"][0]["nodes"] if i < count]+[count])])
    bind = doc["accessors"][out["skins"][0]["inverseBindMatrices"]]
    view = doc["bufferViews"][bind["bufferView"]]
    matrices = np.frombuffer(data, '<f4', bind["count"]*16, view.get("byteOffset", 0)).reshape(-1, 16)
    out["skins"][0]["inverseBindMatrices"] = writer.add(matrices, "MAT4")
    dense = np.zeros((len(skin["POSITION"]), len(matrices)))
    np.add.at(dense, (np.arange(len(dense))[:, None], skin["JOINTS_0"]), skin["WEIGHTS_0"])
    bone = W @ dense
    joints = np.argsort(-bone, axis=1)[:, :4]
    weight = np.take_along_axis(bone, joints, 1)
    weight /= weight.sum(1, keepdims=True)
    normal = normals(points, tri)
    attr = dict(POSITION=writer.add(points[source].astype('f4'), "VEC3", 34962, True),
                NORMAL=writer.add(normal[source].astype('f4'), "VEC3", 34962),
                TEXCOORD_0=writer.add(np.c_[painted.visual.uv[:, 0], 1-painted.visual.uv[:, 1]].astype('f4'), "VEC2", 34962),
                JOINTS_0=writer.add(joints[source].astype('u2'), "VEC4", 34962),
                WEIGHTS_0=writer.add(weight[source].astype('f4'), "VEC4", 34962))
    targets = []
    # Reorient the offset using the local rotation of the deformed skin.
    # A translated rest normal alone can end up inside an opening jaw.
    base = W @ skin["POSITION"]
    offset = points-base
    rest_n = normals(base, tri)
    # Thick hair keeps its form and only thin hair turns with the skin below it.
    share = np.clip(1.28-np.linalg.norm(offset, axis=1)/.010, .28, 1)
    for name, delta in shapes.items():
        moved = W @ delta
        if moved.any():
            new_n = normals(base+moved, tri)
            axis = np.cross(rest_n, new_n)
            rotated = np.cross(axis, offset)
            tilt = rotated + np.cross(axis, rotated)/np.maximum(
                .01, 1 + np.sum(rest_n*new_n, axis=1, keepdims=True))
            tilt *= share[:, None]
            moved += tilt
        if name == "jawOpen" or name.startswith(("mouthSmile", "mouthFrown")):
            moved += separate(skin["POSITION"]+delta, skin_tri, points+moved, tri, points)
        moved = moved[source]
        indices = np.flatnonzero(moved.any(1))
        if not len(indices) and targets:
            zero = next((t for t in targets if out["accessors"][t["POSITION"]].get("bufferView") is not None), None)
            if zero:
                targets.append(zero)
                continue
        targets.append(dict(POSITION=writer.sparse(len(source), indices, moved[indices])))
    primitive = dict(attributes=attr, indices=writer.add(painted.faces.ravel().astype('u4'), "SCALAR", 34963),
                     material=0, targets=targets)
    out["meshes"] = [dict(name="beard", primitives=[primitive], weights=[0.]*len(targets),
                          extras=doc["meshes"][0]["extras"])]
    png = io.BytesIO()
    painted.visual.material.baseColorTexture.save(png, "PNG")
    out["images"] = [dict(bufferView=writer.view(np.frombuffer(png.getvalue(), np.uint8)), mimeType="image/png")]
    out["textures"] = [dict(source=0)]
    out["materials"] = [dict(name="beard", alphaMode="BLEND", doubleSided=True,
                             pbrMetallicRoughness=dict(baseColorTexture=dict(index=0),
                                                       metallicFactor=0, roughnessFactor=1.))]
    writer.save(path)


def make(root, key):
    folder = root / "6-objects" / key
    folder.mkdir(parents=True, exist_ok=True)
    camera = json.loads((root / "4-model/camera.json").read_text())
    drawings = [Drawing(root,key,camera,k) for k in sorted(map(int,camera["views"]))
                if (root/"2-layers"/key/f"object_{k:03d}.png").is_file()]
    if len(drawings) < 2 or drawings[0].angle:
        raise ValueError("The beard needs its drawing from the front and from one side. Repeat step 2 for this layer.")
    doc, data, skin, tri, shapes = load(root / "5-rig/rig.glb", "skin")
    model = np.load(root / "4-model/model.npz")
    bald = {}
    for view in drawings:
        path = root/"3-base"/f"cut_{view.angle:03d}.png"
        if path.is_file():
            alpha = cv.imread(str(path),-1)[...,3]
            bald[f"{view.angle:03d}"] = cv.resize(alpha,view.mask.shape[::-1],interpolation=cv.INTER_AREA)>127
    W, faces, points, d, moves, camera, body = build(skin, tri, model, camera, drawings, bald,
                                                      lambda heads, view: drawn_ears(root, key, view, heads))
    height = np.linalg.norm(points-W@skin["POSITION"], axis=1)
    painted, source, colour, middle = paint(points, faces, soft_rim(d, height), camera, body, drawings)
    thick = 1000*height[d > .004]
    (folder/"palette.json").write_text(json.dumps({"median_rgb":middle.round(1).tolist(),
        "texture_views":[f"{v.angle:03d}" for v in drawings], "page_colour":colour,
        "outline":outline_match(points,faces,body,camera,{f"{v.angle:03d}":v.mask for v in drawings}),
        "thickness_mm":{"middle":round(float(np.median(thick)),1),"most":round(float(thick.max()),1)},
        "drawn_head_to_built_head":{a:m.report() for a,m in moves.items()}},indent=2)+"\n")
    export(folder/"object.glb",doc,data,skin,tri,shapes,W,faces,points,painted,source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("key", nargs="?", default="beard")
    args = parser.parse_args()
    from owned_paths import check_tree, component, unlinked
    component(args.key)
    unlinked(args.root)
    check_tree(args.root / "2-layers")
    check_tree(args.root / "6-objects")
    cv.setNumThreads(1)
    make(args.root, args.key)
    from beard_proof import proof
    proof(args.root, args.root/"6-objects"/args.key)
