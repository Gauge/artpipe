"""Build skinned torso bands from a registered sheet and its visible layer labels."""

import argparse
import json
import io
import struct
from pathlib import Path

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import glbcheck
import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from band_hardware import buckle, steel, metal_texture, field, flap, clasp
from band_bind import cloth_weights
from band_surface import Envelope, project, unit, waist_loop
from band_edges import scan, rails, swatch
from band_detail import waist, crossed, ownership
from band_edges import runs
from layer_marks import _trace_band


def waist_path(mask, group, limit):
    x, y = group["views"]["000"][1:3]
    width = group["width_px"]
    path = []
    for col in np.flatnonzero(mask.any(0)):
        parts = [
            ((v + u) / 2, v - u)
            for u, v in runs(mask[:, col])
            if 0.45 * width < v - u < 1.55 * width and abs((u + v) / 2 - y) < limit
        ]
        if parts:
            row = min(parts, key=lambda t: abs(t[0] - y))[0]
            path.append([col, row])
    if len(path) < 20:
        raise ValueError("Not enough visible waist stations")
    coords = np.asarray(path)
    coords[:, 1] = nd.median_filter(coords[:, 1], 9)
    return coords[::5].round().astype(int).tolist()


def leather(images, rows, masks):
    lit = []
    for a, mask in masks.items():
        clean = cv2.erode(mask.astype("uint8"), np.ones((5, 5), "uint8")) > 0
        if not clean.any():
            continue
        centre, spread = swatch(images[a], clean)
        pixels = images[a][clean]
        good = pixels[(abs(pixels - centre) < 2.5 * spread).all(1)]
        if len(good):
            lit.append(good[good.sum(1) >= np.median(good.sum(1))])

    # Sample full normal profiles from paired edges, with no white ground.
    patches = []
    for a, (length, x, y, width, angle) in rows.items():
        t = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        q = [x, y] + np.linspace(-0.4, 0.4, length * 3)[:, None] * t * length
        points = q[None] + np.linspace(-0.51, 0.51, 64)[:, None, None] * width * t[
            ::-1
        ] * [1, -1]
        patch = cv2.remap(
            images[a],
            np.float32(points[:, :, 0]),
            np.float32(points[:, :, 1]),
            cv2.INTER_CUBIC,
        )
        patches.append(patch)
    tile = max(patches, key=lambda q: q.shape[1])
    if lit:
        target = np.median(np.vstack(lit), axis=0)
        tile = np.clip(
            tile.astype(float) + target - np.median(tile[8:-8], axis=(0, 1)), 0, 255
        ).astype("uint8")
    return Image.fromarray(np.concatenate([tile, tile[:, ::-1]], axis=1))


def read(masks, cross, index, images, measures, scale):
    rgb = images["000"]
    mask = masks["000"].copy()
    if cross:
        face = measures["front"]
        if not face:
            raise ValueError("Two diagonal straps could not be measured")
        mask[
            np.arange(len(mask))
            > measures["waist"][0]["views"]["000"][2] - measures["waist"][0]["width_px"]
        ] = False
        observed, _ = _trace_band(mask, False, True)
        detail = crossed(rgb, mask, observed, scale)
        width = np.median(face["widths"] + measures["back"].get("widths", []))
        paths = [list(row) for row in face["paths"]]
        for k, trace in enumerate(paths):
            a, b = np.array(trace)[[0, -1]]
            end = np.where(mask.any(axis=1))[0][-1]
            paths[k] = (
                np.linspace(a, b + (b - a) * (end - b[1]) / (b[1] - a[1]), 32)
                .round()
                .astype(int)
                .tolist()
            )
        rows = {
            "000": max(
                (
                    row
                    for row in rails(rgb, mask)
                    if 30 < row[4] < 62 and abs(row[3] - width) < 5
                ),
                key=lambda v: v[0],
            )
        }
        if face["top"] == "B":
            paths.reverse()
        detail["top"] = face["top"]
        detail["branches"] = []
        # Additional paired edges between the two long diagonals and the flanks.
        cx, cy = face["xy"]
        for side in (-1, 1):
            candidates = [
                r
                for r in rails(rgb, mask, True)
                if width * 1.15 < r[3] < width * 2.1
                and abs(r[2] - cy) < 2 * width
                and (r[1] - cx) * side > width
                and r[0] >= width
                and (r[4] < 90) == (side > 0)
            ]
            if candidates:
                detail["branches"].append(candidates[0])
        slender = [
            r
            for r in rails(rgb, mask, True)
            if 0.4 * width < r[3] < 0.8 * width
            and min(r[4], 180 - r[4]) < 16
            and abs(r[2] - cy) < 2 * width
        ]
        if slender:
            detail["branches"].append(slender[0])
    else:
        group = measures["waist"][index]
        rows = group["views"].copy()
        width = group["width_px"]
        if len(measures["waist"]) == 1:
            mask = mask & (
                abs(np.arange(len(mask))[:, None] - rows["000"][2]) < width * 0.59
            )
        paths = [waist_path(mask, group, width * 0.88)]
        detail = (
            waist(np.dstack([rgb, mask.astype("uint8") * 255]), scale)
            if not index and width < 0.3 * np.ptp(np.where(mask)[1])
            else {}
        )
        if "buckle" in detail:
            # Keep the metal and holes out of the repeating swatch.
            u, v = detail["buckle"]
            half = round(detail["size_mm"][0] * scale / 2000)
            candidates = []
            for left, right in runs(mask[v]):
                for start, stop in ((left, u - half - 2), (u + half + 2, right)):
                    if stop - start < 9:
                        continue
                    centre = (start + stop) // 2
                    columns = rgb[v - 3 : v + 4, start:stop].mean(axis=(0, 2))
                    candidates.append((float(np.median(columns)), stop - start, centre))
            if candidates:
                _, length, cx = max(candidates)
                rows["000"] = [length, cx, v, round(0.78 * width), 0]
        if not index and measures["tail"] and not measures.get("bow"):
            paths.append(measures["tail"][1])
        detail["hidden_back"] = index > 0 and group["open_back"]
    return dict(
        paths={"000": paths},
        strip_width_mm=round(width * 1000 / scale, 2),
        details=detail,
    ), leather(images, rows, masks)


def stamped_parts(folder, cam, first, loop, loc, target=None):
    """Mount the registered plate on the outer surface of the measured strip."""
    info = json.loads((folder/"shape.json").read_text())
    model = trimesh.load(folder/"color.glb",force="mesh",process=False)
    plates = model.split(only_watertight=False)
    if len(plates) != len(info["plates"]):
        raise ValueError("The fitting pieces do not match the material list.")
    j = np.argmin(np.linalg.norm(project(loop,cam,"0")[0]-loc,axis=1)+(loop[:,2]<0)*1000)
    rail = first.vertices.reshape(256,28,3)[:,14:].mean(1)
    tangent = unit(rail[(j+1)%256]-rail[j-1])
    if tangent[0]<0:
        tangent = -tangent
    normal = unit(np.cross(tangent,[0,1,0]))
    basis = np.stack([tangent,unit(np.cross(normal,tangent)),normal])
    centre = plates[0].bounds.mean(0)
    centre[2] = model.bounds[0,2]-.0005
    for mesh,layer in zip(plates,info["plates"]):
        rgb = mesh.visual.vertex_colors[:,:3]/255.
        rgb = np.where(rgb<=.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055)
        uv = (mesh.vertices[:,:2]-mesh.bounds[0,:2])/np.maximum(mesh.extents[:2],1e-6)
        palette = np.zeros((512,512,3),np.uint8)
        x,y = np.rint(uv*511).astype(int).T
        order = np.argsort(mesh.vertices[:,2])
        palette[511-y[order],x[order]] = np.rint(rgb[order]*255).astype(np.uint8)
        unseen = np.ones((512,512),bool)
        unseen[511-y,x] = False
        near = nd.distance_transform_edt(unseen,return_distances=False,return_indices=True)
        palette = palette[tuple(near)]
        if target and layer["material"]=="metal":
            # Recover the bevel from the actual stamped outline.
            solid = nd.binary_fill_holes(nd.binary_closing(~unseen,iterations=4))
            depth = nd.distance_transform_edt(solid)
            span = np.maximum(1,nd.maximum_filter(depth,size=43))
            shade = np.interp(depth/span,[0,.12,.3,.55,1],[.32,.50,1.5,1.08,.81])
            palette=np.asarray(metal_texture(target,shade))
        mesh.vertices = (mesh.vertices-centre)@basis+rail[j]
        yield mesh,uv,Image.fromarray(palette),layer["material"]=="metal"


def ring_metal(cam, scale, mesh, p, loc, meta):
    j = np.argmin(
        np.linalg.norm(project(p, cam, "0")[0] - loc, axis=1) + (p[:, 2] < 0.03) * 1000
    )
    rail = mesh.vertices.reshape(256, 28, 3)[:, 14:].mean(1)
    t = unit(rail[(j + 1) % 256] - rail[j - 1])
    up = unit(
        mesh.vertices.reshape(256, 28, 3)[j, 14]
        - mesh.vertices.reshape(256, 28, 3)[j, -1]
    )
    if up[1] < 0:
        up = -up
    n = unit(np.cross(t, up))

    tube = trimesh.creation.torus(
        major_radius=(meta["outer_px"] + meta["inner_px"]) * scale / 4,
        minor_radius=(meta["outer_px"] - meta["inner_px"]) * scale / 4,
        major_sections=96,
        minor_sections=24,
    )
    tube.vertices = (
        tube.vertices @ np.stack([t, unit(np.cross(n, t)), n]) + rail[j] + 0.0041 * n
    )
    uv = (tube.vertices - rail[j]) @ np.stack([t, up]).T / 0.056 + 0.5
    y, x = np.mgrid[1:-1:256j, -1:1:256j]
    radius = np.hypot(x, y)
    steel = np.array(meta["metal"])
    gain = (
        1
        + 0.31 * y
        - 0.13 * x
        + 0.46 * np.exp(-(((radius - 0.82) / 0.084) ** 2))
        - 0.44 * np.exp(-(((radius - 0.65) / 0.08) ** 2))
    )
    return (
        tube,
        uv,
        Image.fromarray(np.clip(gain[:, :, None] * steel, 0, 255).astype("uint8")),
    )


def keeper(cam, mesh, loop, loc, length, depth, colour, frame=False, view="0", station=None, steel_bar=False):
    # Sweep a closed band across the leather using the actual outer and inner rails.
    rail = mesh.vertices.reshape(len(loop), 28, 3)
    j = station if station is not None else np.argmin(
        np.linalg.norm(project(loop, cam, view)[0] - loc, axis=1)
        + ((loop[:, 2] < 0.04) if view == "0" else (loop[:, 2] > 0.02)) * 1000
    )
    t = unit(loop[(j + 1) % len(loop)] - loop[j - 1])
    n = unit(rail[j, 14:].mean(0) - rail[j, :14].mean(0))
    across = unit(np.cross(n, t))
    width = np.linalg.norm(rail[j, 0] - rail[j, 13]) + 0.003
    center = rail[j,14:].mean(0) + n*.001

    if steel_bar:
        # A narrow clasp crosses the band without hiding the leather.
        length = .23*width
        depth = .003
        frame = False
    if station is not None or steel_bar or not frame:
        center = rail[j].mean(0)
    if frame:
        # Sweep a single continuous rounded rectangular frame.
        centers = []
        radius = min(0.0075, 0.19 * min(length, width))
        for j in range(4):
            phi = j * np.pi / 2 + np.linspace(0, np.pi / 2, 11)
            corner = (j + 0.5) * np.pi / 2
            centers.extend(
                np.stack(
                    [
                        (length / 2 - radius) * np.sign(np.cos(corner))
                        + radius * np.cos(phi),
                        (width / 2 - radius) * np.sign(np.sin(corner))
                        + radius * np.sin(phi),
                    ],
                    axis=1,
                )
            )
        path = np.array(centers)
        norm = unit(np.roll(path, -1, axis=0) - np.roll(path, 1, axis=0))[:, ::-1] * [
            1,
            -1,
        ]
        angle = np.arange(20) * np.pi / 10
        q = path[:, None, :] + depth * norm[:, None, :] * np.cos(angle)[None, :, None]
        verts = (
            center
            + t * q[:, :, 0:1]
            + across * q[:, :, 1:]
            + n * (0.0041 + depth * np.sin(angle)[None, :, None])
        )
        a = np.arange(len(path) * 20).reshape(-1, 20)
        b = np.roll(a, 1, 0)
        c = np.roll(b, 1, 1)
        d = np.roll(a, 1, 1)
        mesh = trimesh.Trimesh(
            verts.reshape(-1, 3),
            np.stack([a, b, c, a, c, d], -1).reshape(-1, 3),
            process=False,
        )
        if mesh.volume < 0:
            mesh.invert()
    else:
        section = np.array(
            [
                [-width / 2, -0.002],
                [width / 2, -0.002],
                [width / 2, 0.002],
                [-width / 2, 0.002],
            ]
        )
        coords = np.concatenate([section, section[0:1]])
        seg = []
        for a, b in zip(coords[:-1], coords[1:]):
            for u in np.linspace(0, 1, 12, endpoint=False):
                seg.append((1 - u) * a + u * b)
        seg = nd.gaussian_filter1d(np.array(seg), 1, axis=0, mode="wrap")
        ring = unit(np.roll(seg, -1, axis=0) - np.roll(seg, 1, axis=0))[:, ::-1] * [
            1,
            -1,
        ]
        outline = np.array(
            [
                [-length / 2, 0],
                [length / 2, 0],
                [length / 2, depth],
                [-length / 2, depth],
            ]
        )
        q = seg[:, None, :] + ring[:, None, :] * outline[None, :, 1:2]
        v = center + t * outline[None, :, 0:1] + q[:, :, 0:1] * across + q[:, :, 1:] * n
        a = np.arange(len(seg) * 4).reshape(-1, 4)
        b = np.roll(a, 1, 0)
        c = np.roll(b, 1, 1)
        d = np.roll(a, 1, 1)
        mesh = trimesh.Trimesh(
            v.reshape(-1, 3),
            np.stack([a, b, c, a, c, d], -1).reshape(-1, 3),
            process=False,
        )
        if mesh.volume < 0:
            mesh.invert()
    if station is not None or steel_bar or not frame:
        # A keeper has its own dark edge on each side of the raised face.
        pixel = np.asarray(colour,dtype=float)
        ramp = np.interp(np.linspace(0,1,32),[0,.14,.20,.30,.8,.9,1],[.33,.33,1.26,1.12,.94,.38,.33])
        face = np.clip(pixel*ramp[:,None],0,255).astype("uint8")
        coords = np.full((len(mesh.vertices),2),.5)
        coords[:,0] += (mesh.vertices-center)@t/length
        if steel_bar:
            coords[:,1]=np.clip(.5+(mesh.vertices-center)@across/width,0,1)
            return mesh,coords,metal_texture(pixel,np.tile(ramp,(64,1))),True
        face[5:10]=np.clip(pixel*1.42+22,0,255)
        return mesh,coords,Image.fromarray(np.tile(face,(8,1,1))),False
    return (
        mesh,
        np.full((len(mesh.vertices), 2), 0.5),
        Image.new("RGB", (8, 8), tuple(colour)),
        frame,
    )


def ring_joint(weights, names):
    """Use the same rigid trunk joint for the complete ring and all its hardware."""
    eligible = [i for i, name in enumerate(names) if name.lower() in ("hips", "pelvis", "spine")]
    if not eligible:
        raise ValueError("The waist band needs a pelvis or lower spine joint.")
    return max(eligible, key=lambda i: weights[:, i].sum())


def export(rig, name, parts, path, transfer, under, *, waist=False, tail=False):
    base, blob, _ = glbcheck._parse_glb_container(rig)
    # Common rig uses a contiguous joint prefix. Exclude hands and arm bones.
    index = base["skins"][0]["joints"]
    if index != list(range(len(index))):
        raise ValueError("Expected the common joint order")
    pr = base["meshes"][0]["primitives"][0]

    def read(k):
        return np.asarray(
            glbcheck._read_accessor_array(
                pr["attributes"][k], base["accessors"], base["bufferViews"], [blob]
            )
        )

    joint = read("JOINTS_0")
    weight = read("WEIGHTS_0")
    weight = np.where(joint < 14, weight, 0)
    ok = weight.sum(1) > 0.65
    tree = cKDTree(read("POSITION")[ok])
    matrix = np.zeros((len(weight), len(index)))
    np.add.at(matrix, (np.arange(len(weight))[:, None], joint), weight)
    matrix = matrix[ok]

    def donor(pts):
        d, i = tree.query(pts, k=6)
        return np.einsum("ij,ijk->ik", 1 / (d + 0.002) ** 2, matrix[i])

    skin = base["skins"][0]
    view = base["bufferViews"][
        base["accessors"][skin["inverseBindMatrices"]]["bufferView"]
    ]
    buf = bytearray()
    doc = dict(
        asset={"version": "2.0"},
        scenes=[dict(nodes=[0])],
        scene=0,
        nodes=base["nodes"][: len(skin["joints"])],
        skins=[skin],
        meshes=[],
        materials=[],
        images=[],
        textures=[],
        accessors=[],
        bufferViews=[],
    )

    def put(content):
        buf.extend(bytes(-len(buf) % 4))
        doc["bufferViews"].append(
            dict(buffer=0, byteOffset=len(buf), byteLength=len(content))
        )
        buf.extend(content)
        return len(doc["bufferViews"]) - 1

    def dataref(a, typ="VEC3", dt="<f4"):
        a = np.array(a, dtype=dt)
        acc = dict(
            bufferView=put(a.tobytes()),
            componentType={"<f4": 5126, "<u4": 5125, "<u2": 5123}[dt],
            count=len(a),
            type=typ,
        )
        if typ == "VEC3":
            acc.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        doc["accessors"].append(acc)
        return len(doc["accessors"]) - 1

    ib = np.frombuffer(
        blob,
        dtype="<f4",
        count=16 * len(skin["joints"]),
        offset=view.get("byteOffset", 0),
    ).reshape(-1, 16)
    skin["inverseBindMatrices"] = dataref(ib, "MAT4")
    pivot = None
    for i, (mesh, uv, img, metal) in enumerate(parts):
        if not mesh.is_watertight or not mesh.is_winding_consistent:
            raise ValueError("Open or reversed band " + name)
        p = mesh.vertices
        bind = under if under and i >= 2 else transfer
        w = bind(p) if bind else np.zeros((len(p), len(index)))
        missing = w.sum(1) < 0.5
        w[missing] = donor(p[missing])
        if waist:
            if pivot is None:
                pivot = ring_joint(w, [base["nodes"][j]["name"] for j in index])
            if tail and i == 1:
                # A loose end bends with the skirt, with its upper end still on the belt.
                travel = np.clip((p[:,1].max()-p[:,1])/.035,0.,1.)
                w *= travel[:,None]
                w[:,pivot] += 1.-travel
            else:
                w = np.zeros_like(w)
                w[:, pivot] = 1.
        idx = np.argsort(-w, axis=1)[:, :4]
        wt = np.take_along_axis(w, idx, axis=1)
        a = dict(
            POSITION=dataref(p),
            NORMAL=dataref(mesh.vertex_normals),
            TEXCOORD_0=dataref(uv * [1, -1] + [0, 1], "VEC2"),
            JOINTS_0=dataref(idx, "VEC4", "<u2"),
            WEIGHTS_0=dataref(wt / wt.sum(1, keepdims=True), "VEC4"),
        )
        label = f"{name}.{'metal' if metal else 'leather'}.{i}"
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append(dict(name=label, mesh=i, skin=0))
        doc["meshes"].append(
            dict(
                name=label,
                primitives=[
                    dict(
                        attributes=a,
                        indices=dataref(mesh.faces.flatten(), "SCALAR", "<u4"),
                        material=i,
                    )
                ],
            )
        )
        doc["materials"].append(
            dict(
                name=label,
                pbrMetallicRoughness=dict(
                    baseColorTexture=dict(index=i),
                    metallicFactor=0.87 if metal else 0,
                    roughnessFactor=0.35 if metal else 0.59,
                ),
            )
        )
        pic = io.BytesIO()
        img.convert("RGB").save(pic, format="PNG")
        doc["images"].append(dict(bufferView=put(pic.getvalue()), mimeType="image/png"))
        doc["textures"].append(dict(source=i))
    buf.extend(bytes(-len(buf) % 4))
    doc["buffers"] = [dict(byteLength=len(buf))]
    h = json.dumps(doc, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(h) + len(buf), len(h), b"JSON")
        + h
        + struct.pack("<I4s", len(buf), b"BIN\0")
        + buf
    )


def under_panel(path, mask, crossing):
    """Test the upper run only. Both straps share pixels near the crossing."""
    stations = np.asarray(path)
    x, y = stations[stations[:, 1] < (stations[0, 1] + crossing) / 2].T
    valid = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
    return valid.sum() >= 3 and mask[y[valid], x[valid]].mean() < 0.25


def ribbon(s, p, width, closed, over=None, tail=False, below=None, ease=0.0, *, trim_loop=True):
    tangent = unit(
        np.roll(p, -1, 0) - np.roll(p, 1, 0) if closed else np.gradient(p, axis=0)
    )
    axis = unit(np.cross(tangent, s.sample(p)[1]))
    grid = (
        p[:, None]
        + axis[:, None] * np.linspace(-width / 2, width / 2, 14)[None, :, None]
    )
    inner = s.snap(grid)
    if len(p) == 256:
        size = round(0.06 * len(p) / np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        inner = nd.uniform_filter1d(inner, size | 1, axis=0, mode="wrap")
        inner = s.snap(inner)
    inner = s.conform(inner) if trim_loop else s.conform(inner, regular=False)
    normal = s.sample(inner)[1]
    if len(p) == 256:
        # Use one straight cross section on a smoothed waist normal,
        # preserving width even where the tunic meets the skirt.
        centre = nd.gaussian_filter1d(inner.mean(axis=1),2,axis=0,mode="wrap")
        normal = unit(nd.gaussian_filter1d(normal.mean(axis=1),5,axis=0,mode="wrap"))[:,None]
        axis = unit(np.cross(tangent,normal[:,0]))
        delta = axis[:,None]*np.linspace(-width/2,width/2,14)[None,:,None]
        lift = ((inner-centre[:,None]-delta)*normal).sum(-1).max(axis=1)
        centre += normal[:,0]*nd.maximum_filter1d(lift,5,mode="wrap")[:,None]
        inner = centre[:,None]+delta
        # The skirt compresses and twists with the thigh in a long step.
        inner += normal * ease
        if closed and ease:
            # Limit free space separately along each edge. A straight section
            # held out by the tallest fold can otherwise bridge the waist.
            contact = s.conform(inner)
            excess = ((inner-contact)*normal).sum(axis=-1)
            inner -= normal*np.maximum(0.,excess-.001)[...,None]
    if closed and len(p) == 320:
        # The convex torso field bridges the shoulder to the raised neck.
        # Roll the exposed ribbon onto the actual cloth under its crown.
        crest = np.clip((normal[:,:,1]-.42)/.45,0.,1.)
        crest *= np.clip((p[:,1]-p[:,1].max()+.10)/.05,0.,1.)[:,None]
        active = crest>0
        if active.any():
            sites = inner[active]
            neighbours = s.samples.data[s.samples.query(sites,k=96)[1]]
            diff = neighbours-sites[:,None]
            horizontal = np.linalg.norm(diff[:,:,[0,2]],axis=2)
            high = np.max(diff[:,:,1]-horizontal**2/.022,axis=1)
            amount = np.zeros_like(crest)
            amount[active] = np.clip(high+s.gap,-.015,.010)
            inner[:,:,1] += crest*nd.gaussian_filter(amount,(1.2,1.),mode=("wrap","nearest"))
            p = inner.mean(axis=1)
    if below is not None:
        # Walk from the shoulder seam around index zero to the armpit.
        start, stop = p[:, 1].argmax(), p[:, 1].argmin()
        front = (np.arange(len(p)) - start) % len(p) < (stop - start) % len(p)
        blend = nd.gaussian_filter1d(front.astype(float), 2, mode="wrap")[:, None, None]
        lower = below.conform(below.snap(grid))
        inner += blend * (lower - inner)
        normal = unit(normal + blend * (below.sample(lower)[1] - normal))
        p = inner.mean(axis=1)
    if over is not None:
        distance = cKDTree(over).query(inner)[0]
        inner += (
            normal
            * 0.0047
            * np.clip((1.12 * width - distance) / (0.48 * width), 0, 1)[..., None]
        )
    if tail:
        inner += normal * np.linspace(0.005, 0.014, len(p))[:, None, None]
    rounding = np.abs(np.linspace(-1,1,14))**8
    outer = inner + (.0036-.0012*rounding[None,:,None])*normal
    q = np.concatenate([inner,outer[:,::-1]],axis=1)
    if not closed and not tail and trim_loop:
        from band_marks import open_stations
        take = open_stations(len(q))
        q = q[take]
        p = p[take]
    n = len(p)
    a = np.arange(n * 28).reshape(n, 28)
    b = np.roll(a, -1, 0)
    quads = np.stack([a, b, np.roll(b, -1, 1), np.roll(a, -1, 1)], -1)
    if not closed:
        ends = [
            [[r[i], r[i + 1], r[-i - 2], r[-i - 1]] for i in range(13)]
            for r in (a[0], a[-1])
        ]
        quads = np.vstack([quads[:-1].reshape(-1, 4), np.reshape(ends, (-1, 4))])
    mesh = trimesh.Trimesh(q.reshape(-1, 3), quads.reshape(-1, 4), process=False)
    mesh.fix_normals()
    u = np.abs(2 * ((np.arange(n) / n + 0.25) % 1) - 1)
    v = np.linspace(0.02, 0.98, 14)
    uv = np.stack(np.meshgrid(u, np.r_[v, v[::-1]], indexing="ij"), -1)
    return mesh, uv.reshape(-1, 2), p


def rear_tips(mask, waist, crossing):
    if not waist or not crossing or not (line := waist[0]["views"].get("180")):
        return {}
    mid = crossing[0]
    row = round(line[2]-line[3]/2)
    tips = {}
    for sign in (-1,1):
        for y in range(row-3,max(0,row-line[3]),-1):
            ranges = [(a,b) for a,b in runs(mask[y]) if 4<=b-a<=2*line[3] and sign*(a+b-2*mid)>0]
            if ranges:
                a,b = max(ranges,key=lambda pair:pair[1]-pair[0])
                tips[sign] = ((a+b)/2,row)
                break
    return tips


def seated_path(mesh, trace):
    """Record the solid centre after shoulder clearance and waist tucking."""
    sections = mesh.vertices.reshape(-1, 28, 3)
    centre = sections[:, [6, 7, 20, 21]].mean(axis=1)
    delta = np.linalg.norm(centre - trace["points"], axis=1)
    trace["max_seating_shift_mm"] = round(1000 * float(delta.max()), 3)
    trace["points"] = centre.round(6).tolist()


def paint_paths(parts, paths, cam, images, masks, layer, waist_detail=None):
    from band_station import transfer

    donor = None
    supplied = layer/"strip.png"
    if supplied.exists():
        with Image.open(supplied) as src:
            rgba = src.convert("RGBA")
            # Crop the clear surround, then continue edge colours through transparent texels.
            rgba = np.asarray(rgba.crop(rgba.getbbox()))
            good = rgba[:, :, 3] > 127
            if good.any():
                from scipy.ndimage import distance_transform_edt
                nearest = distance_transform_edt(~good, return_distances=False, return_indices=True)
                donor = rgba[tuple(nearest)][:,:,:3]
    ribbons = []
    for i, trace in enumerate(paths):
        mesh = parts[i][0]
        edges = mesh.vertices.reshape(-1,28,3)[:,[14,27]]
        ribbons.append(edges)
    for i, (trace,edges) in enumerate(zip(paths,ribbons)):
        covers = {}
        for angle in masks:
            mark = layer/f"material_metal_{angle}.png"
            hidden = cv2.imread(str(mark),0) if mark.is_file() else np.zeros(masks[angle].shape,np.uint8)
            for j, other in enumerate(ribbons):
                if i==j:
                    continue
                xy = project(other.reshape(-1,3),cam,angle)[0].reshape(-1,2,2)
                front = np.sum(other.mean(1)*[np.sin(np.deg2rad(float(angle))),0,np.cos(np.deg2rad(float(angle)))],axis=1)>0
                for j0 in np.flatnonzero(front[:-1]&front[1:]):
                    cv2.fillConvexPoly(hidden,np.vstack((xy[j0],xy[j0+1,::-1])).round().astype(np.int32),255)
            covers[angle] = hidden>0
        width = np.median(np.linalg.norm(edges[:,0]-edges[:,1],axis=1))
        mesh,uv,fallback,metal = parts[i]
        strip = transfer(edges,cam,images,masks,trace["closed"],covers,donor)
        uv[:,0] = np.repeat(np.linspace(0.,1.,len(edges)),28)
        if not i and waist_detail is not None:
            from band_marks import relief
            strip = relief(edges.mean(1),width,cam,images,masks,waist_detail,strip,uv[::28,0])
        if not i:
            donor = strip
        parts[i] = mesh,uv,Image.fromarray(strip),metal
    return donor


def read_layer_rows(path):
    return json.loads(path.read_text()).get("layers", []) if path.is_file() else []


def band_labels(rows, images, masks, folder):
    """Read wearing properties, or measure the paths in unclassified labels."""
    staged = [row for row in reversed(rows) if row.get("form") == "band"]
    if staged:
        return [(row["id"], "crossed" if row.get("crossed") or row.get("trunk") is False
                 else "transverse") for row in staged]

    found = []
    for label in sorted((folder / "000").glob("*.png")):
        marks = masks(label.stem)
        for angle in ("000", "180"):
            mark = marks[angle]
            if mark.any() and measure_crossing(images[angle], mark):
                found.append((label.stem, "crossed"))
                break
        else:
            front = marks["000"]
            if not front.any():
                continue
            y, x = np.where(front)
            width = np.ptp(x) + 1
            if width >= 2.5 * (np.ptp(y) + 1) and width >= .12 * front.shape[1]:
                found.append((label.stem, "transverse"))
    return found


def measure_crossing(image, mask):
    from band_edges import crossing

    low = np.flatnonzero(mask.any(axis=1))[-1] + 1
    return crossing(image, rails(image, mask), low, mask.shape[1] / 2)


def shoulder_supports(paths, rows):
    """Separate shoulder shells from the underlayer using staged fit geometry."""
    from capabilities.objectfit.character import fit_kind

    kinds = {row["id"]: fit_kind(row) for row in rows}
    return tuple(path for path in paths if kinds.get(path.parent.name) == "shoulders")


def build(root, out, labels, garments, measure_only=False, sheet=None, label_root=None):
    sheet = sheet or root / "1-sheet"
    label_root = label_root or root / "2-layers/_work/00-dressed/labels"

    cv2.setNumThreads(1)
    images = {
        a: np.array(Image.open(sheet / f"view_{a}.png").convert("RGB"))
        for a in ("000", "090", "180", "270")
    }

    def masks(key):
        result = {}
        for a, rgb in images.items():
            path = label_root / a / (key + ".png")
            result[a] = (
                cv2.imread(str(path), 0) > 127
                if path.is_file()
                else np.zeros(rgb.shape[:2], bool)
            )
        return result

    inventory = root / "2-layers/step.json"
    rows = read_layer_rows(inventory)
    if not labels:
        labels = band_labels(rows, images, masks, label_root)
    if not labels:
        raise ValueError("No labelled transverse or crossing bands. Supply a band row with trunk or crossed.")
    if any(not key or Path(key).name != key or key in (".", "..") for key, _ in labels):
        raise ValueError("Invalid layer name")
    waist_key = next((key for key, mode in labels if mode != "crossed"), None)
    crossing_key = next((key for key, mode in labels if mode == "crossed"), None)
    chest = masks(crossing_key) if crossing_key else {
        angle: np.zeros(rgb.shape[:2], bool) for angle, rgb in images.items()
    }
    belts = masks(waist_key) if waist_key else chest
    shoulders = shoulder_supports(garments, rows)
    inner = tuple(path for path in garments if path not in shoulders)
    m = scan(images, belts, chest)

    out.mkdir(parents=True, exist_ok=True)
    if (
        m.get("tail")
        and not m["front"]
        and len(m["shoulders"]) == 2
        and len(m["waist"]) == 1
    ):
        m["bow"] = {
            "form": "object",
            "at": m["tail"][1][0],
            "source": "item_draw",
            "kind": "waist knot with bow loops and ends",
        }
    (out / "measures.json").write_text(json.dumps(m, indent=2))
    if measure_only and not waist_key:
        return
    model = root / "4-model"
    rig = root / "5-rig/rig.glb"
    if not rig.exists():
        rig = model / "model.glb"
    cam = json.loads(((sheet if measure_only else model) / "camera.json").read_text())
    scale = cam["views"]["0"]["focal_pixels"] / cam["distance_m"]
    data = None if measure_only else np.load(model / "model.npz")
    cache = {}
    bones = []
    if not measure_only:
        doc = glbcheck._parse_glb_container(rig)[0]
        bones = [doc["nodes"][j]["name"] for j in doc["skins"][0]["joints"]]
    i = 0
    upper_course = upper_edge = None
    shared_chroma = None
    for key, kind in labels:
        cross = kind == "crossed"
        if not key or Path(key).name != key or key in (".", ".."):
            raise ValueError("Invalid layer name")
        if not cross and i >= len(m.get("waist", [])):
            raise ValueError("Missing paired edges for " + key)
        current = masks(key)
        line, pic = read(current, cross, i, images, m, scale)
        folder = out / key
        folder.mkdir(exist_ok=True)
        supplied = root/"2-layers"/key/"strip.png"
        if supplied.is_file() and not cross:
            with Image.open(supplied) as im:
                pic = im.convert("RGB")
        pic.save(folder / "strip.png")
        if not cross and "buckle" in line["details"]:
            info = ownership(line["details"], images["000"])
            x, y = info["buckle"]
            u, v = np.ceil(np.array(info["size_mm"]) / info["mm_per_px"] / 2).astype(
                int
            )
            Image.fromarray(images["000"][y - v : y + v, x - u : x + u]).save(
                folder / "fitting_000.png"
            )

        if not cross:
            i += 1
        if measure_only:
            (folder / "line.json").write_text(json.dumps(line, indent=1))
            continue
        supports = tuple(garments) if cross else inner
        if supports not in cache:
            cache[supports] = Envelope(data, supports, cam)
        s = cache[supports]

        paths = line["paths"]["000"]
        detail = line["details"]
        width = line["strip_width_mm"] * 0.001
        contacts = {}
        tips = rear_tips(current["180"],m["waist"],m["back"].get("xy")) if cross else {}
        loops = ([s.loop(path,m["back"].get("xy"),tips) for path in paths] if cross
                 else [waist_loop(s, paths[0],m["waist"][i-1]["views"])])
        original = loops
        if not cross:
            from band_marks import align
            loops[0] = align(s, loops[0], width, current, detail, upper_course)
            if not detail.get("hidden_back"):
                upper_course = loops[0][:,1]-width/2
                upper_edge = loops[0].copy()
                upper_edge[:,1] += width/2
        elif tips:
            from band_marks import landings,seat_diagonal
            contacts = landings(cam,sheet,upper_edge,width,images["180"][current["180"]],tips,detail)
            loops = [seat_diagonal(s,p,contacts,width,current,upper_edge) for p in loops]
        parts = []
        line["surface_paths"] = []
        base = inner
        from band_marks import clear_shoulder
        shoulder_meshes = ()
        if cross and shoulders:
            from band_surface import geometry

            shoulder_meshes = tuple(geometry(path) for path in shoulders)
        fastener=masks("pendant")["000"] if cross else None
        for idx, p in enumerate(loops):
            closed = not detail.get("hidden_back")
            below = None
            if (
                cross
                and base != supports
                and under_panel(paths[idx], current["000"], m["front"]["xy"][1])
            ):
                if base not in cache:
                    cache[base] = Envelope(data, base, cam)
                below = cache[base]
                detail.setdefault("under_front_panel", []).append(idx)
            mesh, uv, coords = ribbon(
                s,
                p,
                width,
                closed,
                loops[1] if cross and not idx else None,
                below=below,
                ease=0.002 if supports and not cross else 0.0,
            )
            for shoulder in shoulder_meshes:
                clear_shoulder(mesh, shoulder, hidden_front=below is not None)
            if below is not None:
                from band_station import bury
                bury(mesh.vertices.reshape(-1,28,3),cam,fastener)
            if cross and np.sign(p[p[:,1].argmin(),0]) in contacts:
                from band_marks import beneath_waist
                beneath_waist(mesh,upper_edge,width)
            if detail.get("hidden_back"):
                from band_marks import tuck
                tuck(mesh, width)
            parts.append((mesh, uv, pic, False))
            line["surface_paths"].append(
                dict(
                    points=coords.round(6).tolist(),
                    closed=closed,
                    order=len(loops) - idx - 1,
                )
            )
        patch_info = None
        first = parts[0][0]
        if not cross and len(paths) > 1:
            tail = np.array([s.front(q) for q in paths[1]])
            mesh, uv, coords = ribbon(s, tail, 0.62 * width, False, tail=True)
            parts.append((mesh, uv, pic, False))
            line["surface_paths"].append(
                dict(points=coords.round(6).tolist(), closed=False, order=1)
            )
        plate = root/"6-objects"/key/"_fitting"
        if "ring" in detail and (plate/"color.glb").is_file():
            metal_path = root / "2-layers" / key / "material_metal_000.png"
            target = None
            if metal_path.is_file():
                mask = cv2.imread(str(metal_path),0)>127
                mx,my = detail["ring"]
                yy,xx = np.ogrid[:mask.shape[0],:mask.shape[1]]
                target = steel(images["000"],mask & (np.hypot(xx-mx,yy-my)<=detail["outer_px"]/2))
                if target:
                    detail["metal"]=target
            parts.extend(stamped_parts(plate,cam,first,loops[0],detail["ring"],target))
            detail["fitting_source"] = "_fitting"
        elif "ring" in detail:
            # Use the metal inside the measured ring only, leaving the
            # leather tongue to carry its own front texture.
            metal_path = root / "2-layers" / key / "material_metal_000.png"
            metal = None
            if metal_path.is_file():
                metal = np.asarray(Image.open(metal_path).convert("L")) > 127
                mx, my = detail["ring"]
                yy, xx = np.ogrid[:metal.shape[0], :metal.shape[1]]
                metal &= np.hypot(xx - mx, yy - my) <= detail["outer_px"] / 2
                front_rgb = images["000"]
                lit = metal & (np.ptp(front_rgb,axis=2) <= .20*front_rgb.max(axis=2))
                if lit.sum() >= 8:
                    detail["metal"] = np.median(front_rgb[lit], axis=0).astype(int).tolist()
            # Detect a leather tongue covering part of the rim from the visible
            # colour of both arcs. Its hidden attachment is a short pentagon.
            parts.append(
                (
                    *ring_metal(
                        cam, 1 / scale, first, loops[0], detail["ring"], detail
                    ),
                    True,
                )
            )
            x, y = detail["ring"]
            radius = detail["outer_px"] // 2
            offsets = np.arange(-radius // 2, radius // 2)
            arcs = images["000"][
                y + offsets[:, None], x + np.array([-1, 1]) * (radius - 2)
            ].astype(float)
            warm = np.median(arcs[:, :, 0] - arcs[:, :, 1], axis=0)
            if max(warm) > 12 and np.ptp(warm) > 8:
                sign = 1 if warm[1] > warm[0] else -1
                sample = images["000"][
                    y - radius : y + radius,
                    x + min(0, sign * 2 * radius) : x + max(0, sign * 2 * radius),
                ]
                if metal is not None:
                    avoid = metal[y-radius:y+radius, x+min(0,sign*2*radius):x+max(0,sign*2*radius)]
                    if avoid.any() and not avoid.all():
                        nearest = nd.distance_transform_edt(avoid, return_distances=False, return_indices=True)
                        sample = sample[tuple(nearest)]
                if sign < 0:
                    sample = sample[:, ::-1]
                cap = parts[-1][0]
                middle = cap.vertices.mean(axis=0)
                r = radius / scale
                polygon = np.array(
                    [[0, 0], [0.43, -0.83], [1.86, -0.83], [1.86, 0.83], [0.43, 0.83]]
                )
                verts = np.vstack(
                    [
                        np.column_stack(
                            [sign * polygon[:, 0] * r, polygon[:, 1] * r, np.full(5, z)]
                        )
                        for z in (0.004, 0.007)
                    ]
                )
                solid = trimesh.convex.convex_hull(verts)
                uv = solid.vertices[:, :2] / r * [sign * 0.47, 0.49] + [0.02, 0.5]
                solid.apply_translation(middle)
                parts.append((solid, uv, Image.fromarray(sample), False))
                detail["flap_side"] = sign
        if cross:
            junctions = []
            for length, x, y, w, angle in detail["branches"]:
                side = np.sign(x - m["front"]["xy"][0])
                t = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
                if w < width * scale:
                    # Tuck thin ties under the two broad pieces.
                    ends = np.array([x, y]) + np.array([[-.68], [1.15]]) * length * t
                    run = np.array([s.front(loc) for loc in np.linspace(*ends, 70)])
                    # Keep only the contiguous run seen on the front.
                    cut = np.flatnonzero(np.linalg.norm(np.diff(run,axis=0),axis=1)>.025)
                    if len(cut):
                        run = run[cut[-1]+1:]
                    run = run[::-1]
                else:
                    ends = np.array([x, y]) + np.array([[-0.65], [0.85]]) * length * t
                    front = np.array([s.front(loc) for loc in np.linspace(*ends, 6)])
                    forward = np.vstack(original)
                    forward = forward[forward[:, 2] > 0.04]
                    nearest = forward[
                        np.argmin(np.linalg.norm(forward - front[0], axis=1))
                    ]
                    front = np.vstack([nearest, front])
                    # Continue the measured diagonal in developed surface
                    # distance. No extra turn or vertical drop at the armpit.
                    ring = s.ring(front[-1, 1])
                    j = np.argmin(
                        np.linalg.norm(ring[:, [0, 2]] - front[-1, [0, 2]], axis=1)
                    )
                    arc = ring[
                        side * np.arange(min(j, len(ring) - j), len(ring) // 4 + 1)
                    ].copy()
                    knots = np.vstack([front, arc])
                    dist = np.r_[
                        0,
                        np.linalg.norm(
                            np.diff(knots[:, [0, 2]], axis=0), axis=1
                        ).cumsum(),
                    ]
                    knots[:, 1] = front[1, 1] - (dist - dist[1]) * abs(t[1] / t[0])
                    run = np.stack(
                        [
                            np.interp(np.linspace(0, dist[-1], 96), dist, q)
                            for q in knots.T
                        ],
                        axis=1,
                    )
                    run = s.snap(nd.gaussian_filter1d(run, 4, axis=0, mode="nearest"))
                support = cache.get(base, s)
                # Continue round the ribs into the rear diagonal. Never
                # interpolate a chord through the trunk or end on the side.
                if len(run)<3:
                    raise ValueError(f"{key} side branch has fewer than three stations.")
                side = np.sign(run[-1,0])
                behind = np.vstack(original)
                behind = behind[(side*behind[:,0]>0)&(behind[:,2]<0)]
                if len(behind) and w>=width*scale:
                    if tips:
                        end = behind[behind[:,1].argmin()]
                    else:
                        end = behind[np.linalg.norm(behind-run[-1],axis=1).argmin()]
                    ring = support.ring(run[-1,1])
                    def station(q):
                        return int(np.argmin(np.linalg.norm(ring[:,[0,2]]-q[[0,2]],axis=1)))
                    distance = side*(station(end)-station(run[-1]))
                    count = int(distance%len(ring))
                    if count < len(ring)//2:
                        span = ring[(station(run[-1])+int(side)*np.arange(1,count+1))%len(ring)]
                        span[:,1] = np.linspace(run[-1,1],end[1],len(span))
                        run = np.vstack((run,span,end))
                run = support.snap(nd.gaussian_filter1d(run,2,axis=0,mode="nearest"))
                from band_marks import merge_tail,turn_to_belt
                # Establish shared runs before turning any concealed ends.
                # Thin ties terminate at their measured seam.
                if w>=width*scale:
                    run = merge_tail(run,junctions,width)
                    if fastener.any():
                        center=np.array(nd.center_of_mass(fastener))[::-1]
                        uv0=project(run,cam,"0")[0]
                        if np.linalg.norm(uv0[0]-center)<1.4*w:
                            stub=np.array([support.front(loc) for loc in np.linspace(center,uv0[0],18)[:-1]])
                            run=np.vstack((stub,run))
                junctions.append(dict(points=run,closed=False))
                if side in contacts and w>=width*scale:
                    turn = turn_to_belt(support,run,current,upper_edge,width,side,48)
                    if turn:
                        stop,arc = turn
                        run = np.vstack([run[:stop+1],arc[1:]])
                mesh, uv, coords = ribbon(
                    support, run, min(width * 1.18, w / scale), False, tail=True
                )
                mesh.vertices -= (
                    support.sample(mesh.vertices)[1]
                    * np.repeat(
                        np.linspace(0.005, 0.014, len(run)) - 0.001,
                        28,
                    )[:, None]
                )
                # These branches run around the ribs, below the panel. A
                # shoulder clearance lift here folds them over the lower rim.
                if shoulder_meshes:
                    gap, normals = support.sample(mesh.vertices)
                    mesh.vertices -= np.maximum(gap-.008,0.)[:,None]*normals
                if side in contacts and w>=width*scale:
                    from band_marks import beneath_waist
                    beneath_waist(mesh,upper_edge,width)
                if w<width*scale:
                    if base:
                        from band_surface import geometry
                        from band_station import lay_tie
                        lay_tie(mesh,geometry(base[-1]))
                parts.append((mesh, uv, pic, False))
                line["surface_paths"].append(
                    dict(points=coords.round(6).tolist(), closed=False, order=0)
                )
            skin = np.array(pic)
            color = np.percentile(skin.reshape(-1, 3), 80, axis=0).astype(int)
            for pt in detail["keepers"]:
                x, y = pt
                patch = images["000"][max(0,y-3):y+4,max(0,x-3):x+4]
                shade = np.mean(patch, axis=(0,1)) if patch.size else color
                parts.append(keeper(cam, first, loops[0], pt, 0.012, 0.0026, shade))
            if "buckle" in detail:
                from band_station import knot
                fastening=keeper(cam,first,loops[0],detail["buckle"],width*.86,.003,color)
                parts.append(knot(fastening,images["000"],cam,color))
            if measures_back := m["back"].get("paths"):
                # Search below the registered crossing for rear fittings.
                for k, path in enumerate(measures_back):
                    pts = np.array(path)
                    end = pts[-1] + (pts[-1] - pts[0]) * 0.22

                    cols = images["180"]
                    v = unit((end - pts[0]).astype(float))
                    length = int(np.linalg.norm(end - pts[0]))
                    stations = np.linspace(pts[0], end, length)
                    sites = stations[:, None] + np.arange(-6, 7)[None, :, None] * v[
                        ::-1
                    ] * [-1, 1]
                    signal = cv2.remap(
                        cols,
                        np.float32(sites[:, :, 0]),
                        np.float32(sites[:, :, 1]),
                        cv2.INTER_LINEAR,
                    ).mean((1, 2))
                    jump = np.abs(signal[3:] - signal[:-3])
                    j = int(
                        np.searchsorted(
                            stations[:, 1], m["back"]["xy"][1] + width * scale
                        )
                    )
                    if len(jump) > j and jump[j:].max() > 35:
                        station = stations[j + int(jump[j:].argmax())]
                        idx = min(range(len(loops)),key=lambda i:np.linalg.norm(
                            project(loops[i][loops[i][:,2]<0],cam,"180")[0]-station,axis=1).min())
                        candidates = np.where((jump>24)&(np.arange(len(jump))>=j))[0]
                        far = candidates[abs(candidates-j-int(jump[j:].argmax()))>width*scale*1.2]
                        sites = [station]
                        if len(far):
                            second = stations[far[np.argmax(jump[far])]]
                            sites.append(second)
                            detail["rear_second"] = second.round().astype(int).tolist()
                        region=np.zeros(cols.shape[:2],np.uint8)
                        across=v[::-1]*[-1,1]*width*scale*.48
                        for site in sites:
                            cv2.line(region,tuple(np.rint(site-across).astype(int)),
                                     tuple(np.rint(site+across).astype(int)),1,max(3,int(width*scale*.4)))
                        tone=steel(cols,region>0)
                        if tone:
                            detail["rear_metal"]=tone
                        else:
                            tone=np.median(cols[region>0],axis=0).astype(int).tolist()
                        bars=[keeper(cam,parts[idx][0],loops[idx],point,width,.002,tone,True,
                                     "180",steel_bar=len(sites)==2) for point in sites]

                        if len(bars)==2:
                            patch,closed=field(cols,sites,width*scale)
                            detail["rear_closed"]=closed
                            if closed:
                                parts.extend(buckle(bars,tone))
                            else:
                                patch_info=idx,bars,patch,sites
                                top=int(sites[1][1] < sites[0][1])
                                bars[top]=clasp(bars[top],patch,cam,sites[1-top]-sites[top])
                        parts.extend(bars)
                        detail["rear_frame"] = station.round().astype(int).tolist()
                        break
        if not cross and not detail.get("hidden_back"):
            from band_marks import measure
            detail["loops"] = list(measure(loops[0],cam,width,current,images,detail))
            for feature in detail["loops"]:
                parts.append(keeper(cam, first, loops[0], None, feature["width_m"],
                                    .0025, feature["rgb"], station=feature["station"]))
            from band_marks import studs, stud_mesh
            detail["studs"] = list(studs(loops[0],cam,width,current,images,detail))
            for feature in detail["studs"]:
                x,y = feature["xy"]
                patch = images[feature["view"]][y-3:y+4,x-3:x+4]
                parts.append(stud_mesh(first, feature["station"],width,patch[::-1]))
        if not cross:
            from band_marks import fringe, course
            fringe_path = root/"2-layers"/key/"material_fringe_000.png"
            if fringe_path.is_file():
                rail = first.vertices.reshape(-1,28,3)[:,14:].mean(1)
                track = course(current["000"],rail,cam,"000",width)
                tuft = fringe(first,cv2.imread(str(fringe_path),0)>127,images["000"],cam,width,track)
                if tuft is not None:
                    parts.append(tuft)
                    detail["fringe_faces"] = len(tuft[0].faces)
        if not cross and shared_chroma is not None:
            detail["shared_chroma"] = shared_chroma
        donor = paint_paths(parts,line["surface_paths"],cam,images,current,root/"2-layers"/key, None if cross else detail)
        if patch_info:
            idx,bars,patch,sites=patch_info
            parts[idx]=flap(parts[idx],bars,patch,cam,sites)
        for part, trace in zip(parts, line["surface_paths"]):
            seated_path(part[0], trace)
        if not cross and not detail.get("hidden_back"):
            shared_chroma = detail.get("chroma_target")
        (folder / "line.json").write_text(json.dumps(line, indent=1))
        if donor is not None:
            Image.fromarray(donor).save(folder/"strip.png")
        under = cloth_weights(base[-1:], bones) if cross and base != supports else None
        export(
            rig,
            key,
            parts,
            folder / "object.glb",
            cloth_weights(supports[-2:] if cross else supports[-1:], bones),
            under, waist=not cross, tail=not cross and len(paths)>1,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--support", action="append", type=Path, default=[])
    parser.add_argument("--measure-only", action="store_true")
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    from owned_paths import empty_folder
    empty_folder(args.out)
    build(
        args.root,
        args.out,
        (),
        args.support,
        args.measure_only,
        args.sheet,
        args.labels,
    )
