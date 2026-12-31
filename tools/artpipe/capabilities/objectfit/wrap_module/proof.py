"""Camera-space checks and full-resolution textured wrap proofs."""
import json

import numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image

from capabilities.garmentextract.marks import project
from capabilities.retexture.raster import fill
from ..hair_colour import page_shade
from .garment_shell import complete_wrap, unit


def coverage_proof(dest, camera, marks, joints, wraps):
    poses = json.loads((dest/"pose-graphics.json").read_text())
    with np.load(dest/(poses["rest"]+".npz")) as rest:
        points, body = rest["points"], rest["body_faces"]
        used = np.unique(body)
        regions = {}
        for name,mode in wraps.items():
            mark = marks["pieces"][name]
            front = mark["masks"]["000"] | mark["unknown"].get("000",False)
            signed, hands = complete_wrap(points[used],joints,camera,front,mode)
            remap = np.searchsorted(used,body)
            regions[name] = signed[remap], hands[remap]
    report = {}
    size = camera["image_size"]
    fallback = camera["views"]["000"]
    for pose,filename in poses.items():
        with np.load(dest/(filename+".npz")) as source:
            data = dict(source)
        points, faces = data["points"], data["faces"]
        body = data["body_faces"]
        rows = {name:{} for name in wraps}
        for turn in range(0,360,45):
            angle = f"{turn:03d}"
            view = dict(camera["views"].get(angle,dict(fallback,turn=turn)))
            uv,depth = project(points,camera,view)
            # Recenter a pose if its raised hands or feet leave the sheet.
            y = uv[:,1]
            if y.min()<5 or y.max()>size[1]-5:
                factor = min(1.,(size[1]-12)/max(1.,np.ptp(y)))
                uv = (uv-[view["axis_column"],(y.min()+y.max())/2])*factor+[size[0]/2,size[1]/2]
            face, bary, _, skin = fill(uv[body],size,-depth[body])
            body_pixel = face>=0
            picked, sample = face[body_pixel], bary[body_pixel]
            for index,name in enumerate(data["wrap_names"],1):
                if name not in wraps:
                    continue
                shell = faces[data["face_owner"]==index]
                nearest = fill(uv[shell],size,-depth[shell])[3]
                signed, hands = regions[name]
                margin = (signed[picked]*sample).sum(axis=1)
                hand = (hands[picked]*sample).sum(axis=1)>.98
                closeness = nearest[body_pixel]-skin[body_pixel]
                opening = np.zeros(len(picked),dtype=bool)
                if "opening_faces" in data:
                    caps = data["opening_faces"][data["opening_owners"]==index]
                    if len(caps):
                        through = fill(uv[caps],size,-depth[caps])[3][body_pixel]
                        opening = through<skin[body_pixel]
                exposed = (margin>.007) & (closeness>1e-7) & ~opening
                covered_hand = hand & (closeness<0) & (closeness>-.0002)
                rows[name][angle] = {
                    "exposed_skin":int(exposed.sum()),
                    "cloth_on_hands":int(covered_hand.sum()),
                }
                if pose == "rest" and (exposed.any() or covered_hand.any()):
                    defects = np.zeros((*body_pixel.shape,4),dtype=np.uint8)
                    pixels = np.flatnonzero(body_pixel)
                    defects.reshape(-1,4)[pixels[exposed]] = [235,32,40,255]
                    defects.reshape(-1,4)[pixels[covered_hand]] = [159,54,224,255]
                    folder = dest/"coverage-defects"
                    folder.mkdir(exist_ok=True)
                    Image.fromarray(defects).save(folder/f"{index}-{angle}.png")
        report[pose] = rows
    return report


def textured_proof(mesh, data, camera, view, textures, native=None, owner_path=None, trim=None, exposure=None, pose=None):
    size = camera["image_size"]
    uv,depth = project(mesh.vertices,camera,view)
    bounds = np.array([uv.min(axis=0), uv.max(axis=0)])
    canvas = np.asarray(size)
    if (bounds[0] < 8).any() or (bounds[1] > canvas-8).any():
        scale = min(1., np.min((canvas-16)/np.maximum(1., np.ptp(bounds, axis=0))))
        uv = (uv-bounds.mean(axis=0))*scale + canvas/2
    faces = mesh.faces
    alpha = data["colors"][:, 3]
    ids,bary,_,_ = fill(uv[faces],size,-depth[faces],
                        alpha=alpha[faces] if (alpha < 255).any() else None)
    visible = ids>=0
    winner = ids[visible]
    if owner_path is not None and "piece_ids" in data:
        owners = np.zeros(ids.shape, dtype=np.uint16)
        owners[visible] = data["piece_ids"][winner]
        owner_path.parent.mkdir(exist_ok=True)
        Image.fromarray(owners).save(owner_path)
        if exposure is not None and trim:
            from ..stack_visibility import lower_layer_exposure
            lower_layer_exposure(exposure, pose, owner_path.stem[-3:], data, uv, owners, trim, ids, bary, depth)
        if trim and owner_path.stem.endswith("_180"):
            hem_pairs = [(hi,lo) for hi,below in trim.items() for lo,kind in below.items() if kind=="hem"]
            rows = hem_clearance(data,uv,depth,size,owners,hem_pairs)
            owner_path.with_suffix(".clearance.json").write_text(json.dumps(rows))
        owner_path.with_suffix(".json").write_text(json.dumps(data["piece_names"].tolist()))
    weights = bary[visible]
    rgb = (weights[:,:,None]*data["colors"][faces[winner],:3]).sum(axis=1)
    textured = np.zeros(len(rgb),dtype=bool)
    sources = [(textures[name],data["face_owner"],index) for index,name in
               enumerate(data.get("wrap_names",()),1) if name in textures]
    if native and "native_face_owner" in data:
        sources.extend((image,data["native_face_owner"],index) for index,image in native.items())
    for image,owners,index in sources:
        own = owners[winner]==index
        xy = (weights[own,:,None]*data["face_uv"][winner[own]]).sum(axis=1)
        coords = [(1-xy[:,1])*image.shape[0]-.5, xy[:,0]*image.shape[1]-.5]
        for channel in range(3):
            rgb[own,channel] = map_coordinates(image[:,:,channel],coords,order=1,mode="nearest")
        textured |= own
    yaw = np.deg2rad(view["turn"])
    light = np.array([np.sin(yaw)*.75-.20,.55,np.cos(yaw)*.75+.15])
    amount = np.clip((weights*(mesh.vertex_normals@light)[faces[winner]]).sum(axis=1),0,1)
    shade = np.where(textured,.93+.11*amount,.70+.30*amount)
    if "figure_light" in data:
        figure = data["figure_light"][winner]
        use = figure==1
        normals = unit(np.einsum("ij,ijk->ik",weights[use],mesh.vertex_normals[faces[winner[use]]]))
        shade[use] = page_shade(normals,view["turn"])
        if "piece_ids" in data:
            skin = (data["piece_names"] == "skin")[data["piece_ids"][winner]]
            shade[skin] = np.minimum(shade[skin], 1.)
        shade[figure==2] = 1.
    pixels = np.full((*visible.shape,3),[230,227,220],dtype=np.uint8)
    lit = rgb*shade[:,None]
    # Retain detail in very pale strands under the key light.
    lit = np.minimum(lit,216) + 39 * (1-np.exp(-np.maximum(lit-216,0)/39))
    pixels[visible] = np.rint(lit).clip(0,255).astype(np.uint8)
    return Image.fromarray(pixels)


def hem_clearance(data, uv, depth, size, owners, pairs):
    """Measure rear line-of-sight separation and identify the visible piece."""
    from scipy.ndimage import binary_erosion

    names = data["piece_names"].tolist()
    rows = []
    for high, low in pairs:
        if high not in names or low not in names:
            continue
        layers = []
        for key in (high,low):
            faces = data["faces"][data["piece_ids"] == names.index(key)]
            near = fill(uv[faces], size, -depth[faces])[3]
            layers.append(-1./near)
        above, below = layers
        active = binary_erosion((above > 0) & (below > 0), iterations=2)
        if not active.any():
            rows.append(dict(outer=high, inner=low, status="not measured", passes=None))
            continue
        gap = below-above
        failed = active & (gap < .004)
        labels, count = np.unique(owners[failed], return_counts=True)
        rows.append(dict(outer=high,inner=low, passes=not failed.any(), status="retry" if failed.any() else "pass", checked_px=int(active.sum()),
                         under_4mm_px=int(failed.sum()), minimum_mm=round(float(gap[active].min())*1000,2),
                         visible={names[i]:int(n) for i,n in zip(labels,count)}))
    return rows
