"""Read calibrated marks, keep visible garment surfaces and finish named shells."""
import json
import re
from pathlib import Path

import numpy as np

from .projection import project
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial import cKDTree
import trimesh

from garment_cut import cut_surface
from mannequin import _raster
from .finish import finish, graph, paint
from .fit import anchor_regions, belt, buckle, press_under, register


FIGURE_PAGE_LIGHT = (.88,.32)


def safe_mask(parent, name, size):
    if not isinstance(name, str) or Path(name).is_absolute():
        raise ValueError("Use mask paths relative to the marks JSON")
    file = (parent / name).resolve()
    if not file.is_relative_to(parent) or file.suffix.lower() != ".png":
        raise ValueError("Keep PNG masks in the marks folder or one of its subfolders")
    with Image.open(file) as im:
        if im.size != size or im.mode not in ("L", "1"):
            raise ValueError(f"{name}: supply a one-channel PNG at the camera's image size")
        return np.asarray(im.convert("L")) >= 128


def number(value, low, high, label):
    if type(value) not in (int, float) or not np.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{label}: expected a number from {low} to {high}")
    return value


def vector(value, label):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label}: supply three numbers in metre XYZ")
    return [number(x, -100, 100, label) for x in value]


def file_marks(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("The marks file must contain an object")
    camera = data.get("camera")
    if not isinstance(camera, dict):
        raise ValueError("Supply camera with image_size and a calibrated views map")
    size = camera.get("image_size", camera.get("picture_size"))
    if not isinstance(size, list) or len(size) != 2 or any(type(x) is not int or not 32 <= x <= 8192 for x in size):
        raise ValueError("camera.image_size must be [width, height] in pixels")
    camera["image_size"] = tuple(size)
    number(camera.get("distance_m"), .1, 1000, "camera.distance_m")
    number(camera.get("height_m"), -10, 100, "camera.height_m")
    if "middle_row" in camera:
        number(camera["middle_row"], -size[1], 2 * size[1], "camera.middle_row")
    views = camera.get("views")
    if not isinstance(views, dict) or not views or len(views) > 16:
        raise ValueError("Supply one to sixteen camera views keyed by angle strings such as 000 and 090")
    for angle, view in views.items():
        if not re.fullmatch("[0-9]{3}", angle) or int(angle) >= 360 or not isinstance(view, dict):
            raise ValueError("Use padded integer angle keys from 000 to 359")
        for field, lo, hi in (("turn", -360, 720), ("tilt_down_degrees", -90, 90),
                               ("axis_column", -size[0], 2*size[0]), ("focal_pixels", 1, 100000)):
            number(view.get(field), lo, hi, f"camera.views.{angle}.{field}")
        number(view.get("middle_row",camera.get("middle_row")),-size[1],2*size[1],
               f"camera.views.{angle}.middle_row")
    if "align" in data:
        try:
            align = np.asarray(data["align"], dtype=float)
        except (ValueError, TypeError) as error:
            raise ValueError("align must be a finite 4×4 under-to-dressed transform") from error
        is_transform = (align.shape == (4, 4) and np.isfinite(align).all() and
                        np.allclose(align[3], [0, 0, 0, 1]) and np.linalg.det(align[:3, :3]) > 0)
        if not is_transform:
            raise ValueError("align must be a finite, orientation-preserving 4×4 under-to-dressed transform")
    if type(data.get("under_is_dummy", False)) is not bool:
        raise ValueError("under_is_dummy must be true or false")
    body_keep = data.get("body_keep",{})
    if not isinstance(body_keep,dict) or set(body_keep)-views.keys():
        raise ValueError("body_keep must contain PNG paths keyed by calibrated camera angle")
    data["body_keep"] = {angle:safe_mask(path.parent,filename,tuple(size))
                         for angle,filename in body_keep.items()}
    pieces = data.get("pieces")
    if not isinstance(pieces, dict) or not pieces or len(pieces) > 48:
        raise ValueError("Name one to forty-eight pieces in the marks JSON")
    for name, spec in pieces.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,60}", name) or not isinstance(spec, dict):
            raise ValueError("Give each piece a short node name and a mapping")
        if set(spec) - {"source", "masks", "unknown", "seams", "fill_mm", "layer", "band"}:
            raise ValueError(f"{name}: use source, masks, unknown, seams, fill_mm, layer or band")
        source = spec.get("source", "dressed")
        if source not in ("dressed", "under") or source == "under" and data.get("under_is_dummy"):
            raise ValueError(f"{name}: choose dressed or a non-dummy under shape")
        number(spec.get("layer", 1 if source == "dressed" else 0), 0, 100, f"{name}.layer")
        number(spec.get("fill_mm", 40), 0, 160, f"{name}.fill_mm")
        for field in ("masks", "unknown"):
            mapping = spec.get(field, {})
            if not isinstance(mapping, dict) or set(mapping) - views.keys():
                raise ValueError(f"{name}.{field}: use PNG paths keyed by supplied camera angles")
            if field == "masks" and not mapping:
                raise ValueError(f"{name}: provide at least one visible cloth mask")
            spec[field] = {key: safe_mask(path.parent, file, tuple(size)) for key, file in mapping.items()}
        seams = spec.get("seams", [])
        if not isinstance(seams, list) or len(seams) > 12:
            raise ValueError(f"{name}.seams: use a list of at most twelve measured rim descriptions")
        for seam in seams:
            if not isinstance(seam, dict) or set(seam) - {"center","outward","overlap_mm","inset","curve_mm","flatten","search_mm"}:
                raise ValueError(f"{name}: use center, outward, overlap_mm, inset, curve_mm, flatten or search_mm for a seam")
            vector(seam.get("center"), f"{name}.center")
            if np.linalg.norm(vector(seam.get("outward"), f"{name}.outward")) < 1e-9:
                raise ValueError(f"{name}.outward: supply a nonzero direction")
            for k, lo, hi in (("overlap_mm", 0, 100), ("inset", 0, .5), ("curve_mm", 1, 30),
                              ("flatten", 0, 1), ("search_mm", 10, 160)):
                if k in seam:
                    number(seam[k], lo, hi, f"{name}.{k}")
        if "band" in spec:
            desc = spec["band"]
            if not isinstance(desc, dict) or set(desc) - {"height_m", "width_mm", "buckle"}:
                raise ValueError(f"{name}.band: use height_m, width_mm and optional buckle")
            number(desc.get("height_m"), 0, 10, f"{name}.band.height_m")
            number(desc.get("width_mm"), 5, 70, f"{name}.band.width_mm")
            if type(desc.get("buckle", False)) is not bool:
                raise ValueError(f"{name}.band.buckle must be true or false")
    return data


def load_mesh(path, *, dummy=False, node=None):
    scene = trimesh.load(path, force="scene", process=False)
    if not scene.geometry:
        raise ValueError("The GLB contains no triangle surface")
    if dummy:
        preferred = [node.casefold()] if node else ["dummy", "skin"]
        names = [key for key in scene.graph.nodes_geometry
                 if key.casefold() in preferred or scene.graph[key][1].casefold() in preferred]
        if len(names) == 1:
            tf, key = scene.graph[names[0]]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(tf)
            return mesh
        if len(scene.graph.nodes_geometry) != 1:
            raise ValueError("Use one body mesh, a mesh named Dummy or skin, or name the body node")
    return scene.to_geometry()


def view_faces(mesh, camera, size):
    w, h = camera["image_size"]
    scale = min(1., size / max(w, h))
    scans = {}
    for angle, view in camera["views"].items():
        uv, z = project(mesh.vertices, camera, view)
        _, ids = _raster(uv*scale, z, mesh.faces, round(w*scale), round(h*scale))
        scans[angle] = ids
    return scans


def resize_mask(mask, shape):
    return np.asarray(Image.fromarray(mask).resize(shape[::-1], Image.Resampling.NEAREST))


def votes(mesh, scans, piece):
    n = len(mesh.faces)
    direct = np.zeros(n)
    weight = np.zeros(n)
    for angle, mask in piece["masks"].items():
        ids = scans[angle]
        m = resize_mask(mask, ids.shape)
        if angle in piece["unknown"]:
            hidden = resize_mask(piece["unknown"][angle], ids.shape)
        else:
            hidden = np.zeros(ids.shape, bool)
        valid = (ids >= 0) & ~hidden
        distance = ndimage.distance_transform_edt(m) - ndimage.distance_transform_edt(~m)
        w = np.bincount(ids[valid], minlength=n)
        value = np.bincount(ids[valid], weights=np.clip(distance[valid] / 9, -1, 1), minlength=n)
        direct += np.divide(value, np.sqrt(w), out=np.zeros(n), where=w>0)
        weight += np.sqrt(w)
    return direct, weight


def surface_mark(mesh, scans, piece):
    direct, weight = votes(mesh, scans, piece)
    faces = np.asarray(mesh.faces)
    topology = graph(faces, len(mesh.vertices))
    vote = np.zeros(len(mesh.vertices))
    evidence = np.zeros(len(mesh.vertices))
    np.add.at(vote, faces.ravel(), np.repeat(direct, 3))
    np.add.at(evidence, faces.ravel(), np.repeat(weight, 3))
    target = np.divide(vote, evidence, out=np.zeros_like(vote), where=evidence > 0)
    trust = np.clip(evidence / 16., 0, 4.)
    value = target.copy()
    for _ in range(75):
        value = (topology @ value + target * trust - .004) / (1 + trust)
    marked = value > .035
    selected_faces = marked[faces].any(1)
    guessed_faces = (weight == 0) & selected_faces
    area = mesh.area_faces
    guessed = float(area[guessed_faces].sum() / max(1e-12, area[selected_faces].sum()))
    return value - .035, guessed, selected_faces


def missing_shell(source, under, scans, chosen):
    seen = np.zeros(len(source.faces), bool)
    for scan in scans.values():
        seen[np.unique(scan[scan >= 0])] = True
    centers = source.triangles_center
    extent = np.ptp(source.vertices[:, 1])
    anchor = anchor_regions(centers)
    protect = np.logical_or.reduce(list(anchor.values()))
    gap = cKDTree(under.vertices).query(centers)[0]
    candidate = seen & ~chosen & ~protect & (gap > .028) & (centers[:,1] > .14 * extent)
    return {"candidate_faces": int(candidate.sum()),
            "candidate_area_cm2": round(float(source.area_faces[candidate].sum()*1e4), 1),
            "minimum_distance_mm": 28}


def rendered(mesh, camera, view, size, *, smooth=False, neutral=False):
    w, h = camera["image_size"]
    scale = size[1] / h
    uv, z = project(mesh.vertices, camera, view)
    uv *= scale
    uv[:, 0] += (size[0] - w*scale)*.5
    visual=mesh.visual
    if hasattr(visual,"to_color"):
        visual=visual.to_color()
    base=np.broadcast_to([156,150,139],(len(mesh.faces),3))
    rgba = None
    if isinstance(visual,trimesh.visual.ColorVisuals) and visual.defined:
        if visual.kind=="vertex":
            color=np.asarray(visual.vertex_colors)
            if color.shape==(len(mesh.vertices),4):
                rgba = color
                base=color[mesh.faces,:3].mean(axis=1)
            elif color.shape==(4,):
                base=np.broadcast_to(color[:3],base.shape)
        else:
            color=np.asarray(visual.face_colors)
            if color.shape==(len(mesh.faces),4):
                base=color[:,:3]
    yaw = np.deg2rad(view["turn"])
    light = np.array([np.sin(yaw)*.83-np.cos(yaw)*.27, .48, np.cos(yaw)*.83+np.sin(yaw)*.27])
    ambient, diffuse = (.69,.29) if neutral else FIGURE_PAGE_LIGHT
    alpha = rgba[:,3] if smooth and rgba is not None and np.any(rgba[:,3]<255) else None
    if len(mesh.faces) >= 80000:
        from capabilities.retexture.raster import fill
        ids, _, _, _ = fill(uv[mesh.faces],size,-z[mesh.faces],
                            alpha=None if alpha is None else alpha[mesh.faces])
    else:
        _, ids = _raster(uv,z,mesh.faces,*size,alpha=alpha)
    im = np.full((*ids.shape,3), [231,228,222], np.uint8)
    if smooth:
        rows, cols = np.where(ids>=0)
        chosen = ids[rows,cols]
        faces = mesh.faces[chosen]
        a,b,c = uv[faces].transpose(1,0,2)
        e, f = b-a,c-a
        p = np.c_[cols+.5,rows+.5]-a
        determinant = e[:,0]*f[:,1]-e[:,1]*f[:,0]
        v = (p[:,0]*f[:,1]-p[:,1]*f[:,0])/determinant
        w = (e[:,0]*p[:,1]-e[:,1]*p[:,0])/determinant
        bary = np.c_[1-v-w,v,w]
        normals = np.einsum("ij,ijk->ik",bary,mesh.vertex_normals[faces])
        normals /= np.maximum(1e-12,np.linalg.norm(normals,axis=1,keepdims=True))
        shade = ambient + diffuse*np.clip(normals@light,-.4,1)
        if (flat := mesh.metadata.get("unlit_faces")) is not None:
            shade[np.asarray(flat,dtype=bool)[chosen]] = 1.
        colors = base[chosen] if rgba is None else np.einsum("ij,ijk->ik",bary,rgba[faces,:3])
        im[rows,cols] = np.clip(colors*shade[:,None],0,255).astype(np.uint8)
    else:
        shade = ambient + diffuse*np.clip(mesh.face_normals@light,-.4,1)
        values = np.clip(base*shade[:,None],0,255).astype(np.uint8)
        im[ids>=0] = values[ids[ids>=0]]
    return Image.fromarray(im)


def review(path, parts, body, camera):
    layers = sorted({number for number, _ in parts.values()}, reverse=True)
    rows = list(sorted(camera["views"].items()))
    width, height = 235, 308
    cols = len(layers)+1
    image = Image.new("RGB", (cols*width+60, len(rows)*height+44), "#eeeae3")
    labels = ImageDraw.Draw(image)
    for col in range(cols):
        remaining = set(layers[col:])
        if col == 0:
            title = "Dressed"
        elif not remaining:
            title = "Dummy"
        else:
            title = f"Layer {layers[col - 1]:g} off"
        labels.text((64+col*width,10), title, fill="#282826", font=ImageFont.load_default(size=18))
        mesh = trimesh.util.concatenate([body, *(p for layer,p in parts.values() if layer in remaining)])
        for row, (angle, view) in enumerate(rows):
            labels.text((7,row*height+58), f"{int(angle)}°", fill="#282826", font=ImageFont.load_default(size=16))
            image.paste(rendered(mesh,camera,view,(width,height)),(60+col*width,row*height+44))
    image.save(path)
