"""Give a part a new texture layout where its present one cannot hold what the pictures show."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.csgraph import connected_components

import glb_maps
import glbcheck
from capabilities.retexture import mesh, raster, run as retexture
from spatial import GLBuffer

STRETCH = 3.
SHARE = .10
OVERLAP = .03
USED = .2            # a layout that covers less of its picture wastes texels; a new one must cover GAIN times as much
GAIN = 1.3
ROOM = .7            # a layout whose box is narrower than this is enlarged to fill its picture
EDGE = .01
DOUBLE = .0005       # share of a layout used twice from which the covered triangles get room of their own


def layout_quality(parts):
    """Area share of stretched or starved triangles, share of the layout used twice, and share of the picture used."""
    points = np.concatenate([p.pos[p.tris] for p in parts])*1000
    uv = np.concatenate([p.uv[p.tris] for p in parts])
    a, b = points[:, 1]-points[:, 0], points[:, 2]-points[:, 0]
    e, f = uv[:, 1]-uv[:, 0], uv[:, 2]-uv[:, 0]
    area = .5*np.linalg.norm(np.cross(a, b), axis=1)
    flat = .5*np.abs(e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0])
    length = np.maximum(np.linalg.norm(a, axis=1), 1e-12)
    along = (b*a).sum(1)/length
    height = np.maximum(2*area/length, 1e-12)
    across = (f-e*(along/length)[:, None])/height[:, None]
    e = e/length[:, None]
    # Largest and smallest texel density in any direction on the triangle.
    trace = (e**2).sum(1)+(across**2).sum(1)
    det = np.abs(e[:, 0]*across[:, 1]-e[:, 1]*across[:, 0])
    root = np.sqrt(np.maximum(trace**2-4*det**2, 0))
    high, low = np.sqrt((trace+root)/2), np.sqrt(np.maximum(trace-root, 0)/2)
    even = np.sqrt(flat.sum()/max(area.sum(), 1e-12))
    bad = (high > STRETCH*np.maximum(low, 1e-12)) | (low < .3*even)
    _, _, hits = raster.fill(uv*512, (512, 512))
    return {"stretched_share": float(area[bad].sum()/max(area.sum(), 1e-12)),
            "overlap_share": float((hits > 1).sum()/max((hits > 0).sum(), 1)),
            "used_share": float((hits > 0).mean())}


def covered(uv):
    """Share of the picture that a layout uses."""
    return float((raster.fill(uv*512, (512, 512))[2] > 0).mean())


def poor(quality):
    return quality["stretched_share"] > SHARE or quality["overlap_share"] > OVERLAP or quality["used_share"] < USED


def enlarged(parts):
    """The same layout scaled to fill the picture, or None where it already does or repeats."""
    uv = np.concatenate([p.uv[p.tris] for p in parts])
    low, high = uv.min((0, 1)), uv.max((0, 1))
    side = float((high-low).max())
    if low.min() < 0 or high.max() > 1 or not 1e-6 < side < ROOM:
        return None
    return ((uv-low)/side*(1-2*EDGE)+EDGE).astype(np.float32)


def sharing(points, uv):
    """Triangles that meet in an edge on the surface and in the layout: neighbours[start[i]:start[i+1]] of triangle i."""
    span = max(float(np.ptp(points.reshape(-1, 3), axis=0).max()), 1e-12)
    key = np.rint(np.concatenate((points.reshape(-1, 3)/span*1e6, uv.reshape(-1, 2)*1e6), 1)).astype(np.int64)
    corner = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1, 3)
    edge = np.sort(np.concatenate((corner[:, [0, 1]], corner[:, [1, 2]], corner[:, [2, 0]])), axis=1)
    same = np.unique(edge, axis=0, return_inverse=True)[1].reshape(-1)
    face, order = np.tile(np.arange(len(points)), 3), np.argsort(same, kind="stable")
    meet = np.flatnonzero(np.diff(same[order]) == 0)
    return _table(face[order[meet]], face[order[meet+1]], len(points))


def _table(a, b, count):
    return sparse.coo_matrix((np.ones(2*len(a)), (np.r_[a, b], np.r_[b, a])), shape=(count, count)).tocsr()


def covering(uv, side):
    """Triangles that cover each other in the layout, as a table like that of `sharing`."""
    found = [(t[inner], px[inner]) for t, px, bary in raster._pixels(uv*side, (side, side))
             for inner in [bary.min(1) > 1e-3]]
    face, pixel = (np.concatenate(x) if found else np.zeros(0, np.int64) for x in (zip(*found) if found else ((), ())))
    twice = np.bincount(pixel, minlength=1)[pixel] > 1
    face, pixel = face[twice], pixel[twice]
    order = np.argsort(pixel, kind="stable")
    face, pixel = face[order], pixel[order]
    first, second = [], []
    for step in range(1, len(face)):
        pair = np.flatnonzero(pixel[step:] == pixel[:-step])
        if not len(pair):
            break
        key = np.unique(face[pair].astype(np.int64)*len(uv)+face[pair+step])
        first.append(key//len(uv))
        second.append(key % len(uv))
    empty = np.zeros(0, np.int64)
    return _table(np.concatenate([empty, *first]), np.concatenate([empty, *second]), len(uv))


def separated(corner, points, *, side=2048, gap=4/1024):
    """The layout with no triangle on another: what is covered moves to free room below it, at the same scale.

    A piece that folds over itself is cut into sheets, grown from its outermost triangle over shared edges.
    """
    corner = np.array(corner, np.float64)
    over = covering(corner, side)
    if not over.nnz:
        return corner.astype(np.float32)
    near = sharing(points, corner)
    piece = connected_components(near, directed=False)[1]
    normal = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
    way = np.stack([np.bincount(piece, normal[:, k]) for k in range(3)], 1)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-20)
    height = (points.mean(1)*way[piece]).sum(1)
    folded = np.zeros(piece.max()+1, bool)
    a, b = over.nonzero()
    folded[piece[a[piece[a] == piece[b]]]] = True
    sheet = np.where(folded[piece], -1, piece)
    number = int(piece.max())+1
    for seed in np.lexsort((-height, piece)):
        if sheet[seed] >= 0:
            continue
        sheet[seed], waiting = number, deque([seed])
        while waiting:
            at = waiting.popleft()
            for other in near.indices[near.indptr[at]:near.indptr[at+1]]:
                if sheet[other] < 0 and not (sheet[over.indices[over.indptr[other]:over.indptr[other+1]]] == number).any():
                    sheet[other] = number
                    waiting.append(other)
        number += 1
    sheet = np.unique(sheet, return_inverse=True)[1].reshape(-1)
    e, f = corner[:, 1]-corner[:, 0], corner[:, 2]-corner[:, 0]
    size = np.bincount(sheet, np.abs(e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]))
    against = _table(sheet[a], sheet[b], len(size))
    stays = np.zeros(len(size), bool)
    for i in np.argsort(-size, kind="stable"):
        stays[i] = not stays[against.indices[against.indptr[i]:against.indptr[i+1]]].any()
    low, high = np.full((len(size), 2), np.inf), np.full((len(size), 2), -np.inf)
    np.minimum.at(low, np.repeat(sheet, 3), corner.reshape(-1, 2))
    np.maximum.at(high, np.repeat(sheet, 3), corner.reshape(-1, 2))
    # Upright strips side by side below the layout, tallest first.
    box, move, x, y, tall = high-low+gap, np.zeros_like(low), 0., 1+gap, 0.
    for i in np.argsort(-box[:, 1], kind="stable"):
        if stays[i]:
            continue
        if x and x+box[i, 0] > 1:
            x, y, tall = 0., y+tall, 0.
        move[i], x, tall = (x, y)-low[i]+gap/2, x+box[i, 0], max(tall, box[i, 1])
    return ((corner+move[sheet][:, None])/max(y+tall, 1.)).astype(np.float32)


def carried(image, faces, bary, old_uv, size):
    """Old picture resampled at the same surface points."""
    out = np.zeros((size, size, 3), np.float32)
    inside = faces >= 0
    at = (old_uv[faces[inside]]*bary[inside][:, :, None]).sum(1)
    data = np.asarray(image.convert("RGB"), np.float32)
    out[inside] = raster.sample(data, at[:, 0]*image.width, at[:, 1]*image.height, wrap=True)
    return Image.fromarray(np.uint8(np.rint(out)))


def improve(model, regions, out, names=None, threads=1):
    """Write a copy with new layouts for the poor parts, `threads` at a time. Returns its path or None, and what was found."""
    report, chosen = {}, []
    for region in regions:
        parts = [model.parts[i] for i in region.indices]
        quality = layout_quality(parts)
        relief = region.maps.get("normal")
        bound = bool(region.tangents) or (relief is not None and max(relief.size) > 1)
        larger = None if bound else enlarged(parts)
        if larger is not None:
            quality["used_share"] = covered(larger)
        entry = {k: round(v, 3) for k, v in quality.items()}
        if poor(quality) and (names is None or region.name in names):
            if bound:
                entry["layout"] = "kept: the normal picture depends on it"
            else:
                entry["layout"] = "new"
                chosen.append((region, None))
        else:
            entry["layout"] = "kept" if larger is None else "same, enlarged"
            uv = np.concatenate([p.uv[p.tris] for p in parts])
            if not bound and quality["overlap_share"] > DOUBLE and uv.min() >= 0 and uv.max() <= 1:
                larger = separated(uv if larger is None else larger, np.concatenate([p.pos[p.tris] for p in parts]))
                entry["layout"] = "same, covered triangles moved"
            if larger is not None:
                chosen.append((region, larger))
        report[region.name] = entry
    if not chosen:
        return None, report
    doc, buf = deepcopy(model.doc), GLBuffer()
    buf.data, buf.views = bytearray(model.blob), doc["bufferViews"]
    names = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1", 5122: "<i2", 5120: "i1"}

    def store(values, like, target):
        data = np.ascontiguousarray(values)
        doc["accessors"].append({k: v for k, v in like.items() if k not in ("bufferView", "byteOffset", "sparse", "count")}
                                | {"bufferView": buf.append(data.tobytes(), target), "count": len(data)})
        return len(doc["accessors"])-1

    with (tempfile.TemporaryDirectory(prefix=".unwrap-", dir=out.parent) as folder,
          ThreadPoolExecutor(max(1, threads)) as pool):
        def fresh_layout(number):
            region, larger = chosen[number]
            if larger is not None:
                return larger
            parts, own = [model.parts[i] for i in region.indices], Path(folder)/str(number)
            own.mkdir()
            made = separated(retexture.unwrap(parts, own, 1024), np.concatenate([p.pos[p.tris] for p in parts]))
            old = report[region.name]
            if old["stretched_share"] > SHARE or old["overlap_share"] > OVERLAP or covered(made) > GAIN*old["used_share"]:
                return made
            old["layout"] = "kept: a new one is not better"
            larger = enlarged(parts)
            return np.concatenate([p.uv[p.tris] for p in parts]) if larger is None else larger

        for (region, _), corner in zip(chosen, pool.map(fresh_layout, range(len(chosen)))):
            parts = [model.parts[i] for i in region.indices]
            at = 0
            for part in parts:
                uv = corner[at:at+len(part.tris)].reshape(-1, 2)
                at += len(part.tris)
                order = part.tris.reshape(-1)
                key = np.column_stack((order, uv.view(np.int32)))
                _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
                prim = doc["meshes"][part.mesh]["primitives"][part.index]
                for name in list(prim["attributes"]):
                    if name == "TANGENT" or name.startswith("TEXCOORD_"):
                        prim["attributes"].pop(name)
                        continue
                    like = model.doc["accessors"][prim["attributes"][name]]
                    raw = glbcheck._read_accessor_array(prim["attributes"][name], model.doc["accessors"],
                                                        model.doc["bufferViews"], [model.blob])
                    if like["componentType"] != 5126:
                        raise ValueError(f"{part.name}: a new texture layout needs floating point vertex data")
                    prim["attributes"][name] = store(np.asarray(raw, names[5126])[order[first]], like, 34962)
                prim["attributes"]["TEXCOORD_0"] = store(uv[first].astype("<f4"), {"componentType": 5126, "type": "VEC2"}, 34962)
                index = inverse.reshape(-1, 3).astype("<u4")
                if part.mirrored:
                    index = index[:, [0, 2, 1]]
                prim["indices"] = store(index.reshape(-1), {"componentType": 5125, "type": "SCALAR"}, 34963)
            # A material shared with a part that keeps its layout must not lose its picture there.
            number = model.parts[region.indices[0]].material
            maps = {slot: region.maps[slot] for slot in ("base_color", "orm")
                    if region.maps.get(slot) is not None and max(region.maps[slot].size) > 1}
            if maps and number is not None:
                size = min(2048, max(max(im.size) for im in maps.values()))
                faces, bary, _ = raster.fill(corner*size, (size, size))
                old = np.concatenate([p.uv[p.tris] for p in parts])
                doc["materials"].append(deepcopy(doc["materials"][number]))
                fresh = len(doc["materials"])-1
                for part in parts:
                    doc["meshes"][part.mesh]["primitives"][part.index]["material"] = fresh
                glb_maps.put(doc, buf, fresh, {slot: carried(im, faces, bary, old, size) for slot, im in maps.items()})
    if doc.get("images"):
        glb_maps.compact(doc, buf)
    buf.write(out, doc)
    after = mesh.load(out)
    for region, _ in chosen:
        quality = layout_quality([after.parts[i] for i in region.indices])
        report[region.name]["after"] = {k: round(v, 3) for k, v in quality.items()}
    return out, report
