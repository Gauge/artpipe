"""High-resolution drawing paint for the finished wrap."""
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
import trimesh
from scipy import ndimage

import spatial
from .projection import OverlappingIslands, calibrated_texture
from capabilities.retexture.raster import fill
from capabilities.garmentextract.marks import project


def side_exclusions(vertices, faces, labels, camera, view, source_parts, alpha):
    """Leave room for a drawn sleeve that sits off its fitted projection."""
    uv,depth = project(vertices,camera,view)
    ids,bary,_,_ = fill(uv[faces],camera["image_size"],-depth[faces])
    seen = ids>=0
    owner = np.full(alpha.shape,-1,dtype=int)
    picked = faces[ids[seen]]
    owner[seen] = labels[picked[np.arange(len(picked)),bary[seen].argmax(axis=1)]]
    rows = np.nonzero(alpha)[0]
    radius = max(1,round(.04*np.ptp(rows))) if len(rows) else 1
    arm = np.isin(owner,(1,2))
    trunk = owner==0
    from_arm = ndimage.distance_transform_edt(~arm)
    from_trunk = ndimage.distance_transform_edt(~trunk)
    # In profile the sleeve is in front of the flank. The sleeve exclusion
    # uses the matching edge band around visible trunk and source ownership.
    mask_trunk = (from_arm<=radius)|np.isin(source_parts,(1,2))
    mask_sleeves = ((from_trunk<=radius*.40)&(from_trunk<from_arm))|(source_parts==0)
    return mask_trunk, mask_sleeves


def sleeve_bands(rgba, labels, materials=None, marked=None):
    """Find a transverse band by local colour or texture contrast on each sleeve."""
    rgb = np.ascontiguousarray(rgba[:, :, :3])
    lab = cv.cvtColor(rgb, cv.COLOR_RGB2LAB).astype(np.float32)
    light = lab[:, :, 0]
    relief = cv.absdiff(light, cv.GaussianBlur(light, (0, 0), 2))
    features = np.dstack((light, 6*lab[:, :, 1:], 2*relief))
    marks = np.full(labels.shape, -1, dtype=np.int8)
    for part in (1, 2):
        cloth = (labels == part) & (rgba[:, :, 3] > 200)
        interior = cv.erode(cloth.astype('uint8'), np.ones((5, 5), np.uint8)) > 0
        rows = np.flatnonzero(interior.sum(axis=1) >= 5)
        if len(rows) < 35:
            continue
        # A separate mark that spans the sleeve locates the band more
        # precisely than contrast alone when it borders an emblem or fold.
        if materials is not None:
            main = np.bincount(materials[interior]).argmax()
            other = interior & (materials != 0) & (materials != main)
            groups, _ = ndimage.label(other)
            candidates = []
            for n, (y, x) in enumerate(ndimage.find_objects(groups), 1):
                width = np.median(interior[y].sum(axis=1))
                if x.stop-x.start >= .5*width and y.stop-y.start <= .25*len(rows):
                    candidates.append((np.count_nonzero(groups[y, x] == n), n))
            if candidates:
                chosen = groups == max(candidates)[1]
                marks[chosen] = part
                if marked is not None:
                    marked[part] = (main, int(np.median(materials[chosen])))
                continue
        profile = np.array([np.median(features[y, interior[y]], axis=0) for y in rows])
        # A band differs from the same cloth on both sides. A single step
        # between two panels has no return to the original material.
        score = np.zeros(len(rows))
        for gap in np.unique(np.maximum(2, np.rint(len(rows)*np.array([.025,.06,.12])).astype(int))):
            above, below = profile[:-2*gap], profile[2*gap:]
            mid = profile[gap:-gap]
            # A fold may change lightness across a coloured band without
            # changing the surrounding chroma. Compare each signal separately.
            delta = np.minimum(mid-above, mid-below)
            inverse = np.minimum(above-mid, below-mid)
            score[gap:-gap] = np.maximum(score[gap:-gap], np.maximum(delta, inverse).max(axis=1))
        groups, _ = ndimage.label(score > max(12, 2*np.median(score)))
        runs = [s for (s,) in ndimage.find_objects(groups) if s.stop-s.start >= 2]
        if runs:
            band = max(runs, key=lambda s: score[s].max() * np.sqrt(s.stop-s.start))
            selected = rows[band]
            marks[selected] = np.where(cloth[selected], part, marks[selected])
    return marks


def sleeve_station(rgba, labels, chroma, part):
    rows,cols = np.where((labels==part)&(rgba[:,:,3]>200))
    if not len(rows):
        return None
    low,high = np.quantile(rows,[.04,.96])
    marked = chroma[rows,cols]>=0
    if marked.sum()<20 or high-low<35:
        return None
    return rows,cols,low,high,float(np.median(rows[marked]))


def band_measurement(rgba, labels, bands, part, mark):
    selected = bands == part
    thickness = selected.sum(axis=0)
    width = np.median(thickness[thickness > 0])
    def lab(mask):
        pixels = rgba[mask, :3].astype(np.float32)/255
        return cv.cvtColor(pixels[None], cv.COLOR_RGB2LAB)[0]
    tone = np.median(lab(selected), axis=0)
    # A shared material mark gives a lighting reference in differently
    # exposed views. Measure its lit ground outside the band.
    ground = (labels == part) & (rgba[:, :, 3] > 200) & ~selected
    light = np.percentile(lab(ground)[:, 0], 80) if mark and ground.any() else None
    return width, tone, mark, light


def common_trim(reference, candidate):
    width, tone, mark, light = reference
    other_width, other_tone, other_mark, other_light = candidate
    difference = other_tone - tone
    if light is not None and other_light is not None:
        if mark != other_mark:
            return False
        difference[0] -= other_light - light
    return abs(other_width-width) <= .4*width and np.all(np.abs(difference) <= [10, 6, 6])


def registered_side_views(views, part_images, exclusions, accent_lead=None, centres=None, materials=None, originals=None):
    """Register a sleeve band to its leading drawing, preserving cuff and shoulder."""
    marked = {angle: {} for angle, *_ in views}
    chroma = {angle: sleeve_bands(rgba, part_images[angle], (materials or {}).get(angle), marked[angle])
              for angle, _, _, rgba in views}
    if originals is not None:
        for angle, _, _, rgba in views:
            if angle in exclusions:
                mask = (materials or {}).get(angle)
                originals[angle] = (rgba, None if mask is None else mask.copy(), chroma[angle])
    references = {}
    leading_height = {}
    for angle,camera,view,rgba in views:
        if angle != "000":
            continue
        labels = part_images[angle]
        for part in (1, 2):
            station = sleeve_station(rgba,labels,chroma[angle],part)
            if station is None:
                continue
            _,_,low,high,mark = station
            measurement = band_measurement(rgba, labels, chroma[angle], part, marked[angle].get(part))
            references[part] = ((mark-low)/(high-low), measurement)
            if accent_lead and centres is not None and part in centres:
                x,_,z = centres[part]
                yaw,tilt = np.deg2rad([view["turn"],view["tilt_down_degrees"]])
                away = camera["distance_m"]-x*np.sin(yaw)-z*np.cos(yaw)
                middle = view.get("middle_row",camera.get("middle_row"))
                slope = (middle-mark)/view["focal_pixels"]
                up = away*(slope*np.cos(tilt)-np.sin(tilt))/(np.cos(tilt)+slope*np.sin(tilt))
                leading_height[part] = camera["height_m"]+up
    updated,trims,shifts = [],{},{}
    for angle,camera,view,rgba in views:
        image = rgba.copy()
        source = chroma[angle].copy()
        masks = part_images[angle]
        moves = {}
        for part in (1,2):
            if angle == "000" or not np.any(masks == part):
                continue
            fitted = sleeve_station(rgba,masks,source,part)
            moves[str(part)] = "no common trim"
            if not fitted or part not in references:
                source[source == part] = -1
                continue
            station_fraction, lead = references[part]
            candidate = band_measurement(rgba, masks, source, part, marked[angle].get(part))
            if not common_trim(lead, candidate):
                source[source == part] = -1
                continue
            rows,cols,low,high,station = fitted
            target = low+station_fraction*(high-low)
            if part in leading_height:
                center = centres[part].copy()
                center[1] = leading_height[part]
                target = project(center[None],camera,view)[0][0,1]
            if not low+5<target<high-5 or not low+5<station<high-5:
                continue
            if abs(target-station)>.22*(high-low):
                continue
            mapped = np.rint(np.interp(rows,[low,target,high],[low,station,high])).astype(int)
            interior = (rows>=low)&(rows<=high)&(masks[mapped,cols]==part)&(rgba[mapped,cols,3]>200)
            image[rows[interior],cols[interior]] = rgba[mapped[interior],cols[interior]]
            source[rows[interior],cols[interior]] = chroma[angle][mapped[interior],cols[interior]]
            if materials and angle in materials:
                marks = materials[angle]
                marks[rows[interior],cols[interior]] = marks[mapped[interior],cols[interior]]
            moves[str(part)] = round(float(target-station),2)
        if angle in exclusions:
            trunk,sleeves = exclusions[angle]
            exclusions[angle] = trunk | (source>=0),sleeves
        trims[angle] = source
        if moves or angle in exclusions:
            shifts[angle] = moves
        updated.append((angle,camera,view,image))
    return updated,trims,shifts

def registered_detail(camera, view, registered, detail):
    """Re-express the sheet camera on the larger crop without resampling its paint."""
    def bounds(rgba):
        row,col = np.nonzero(rgba[:,:,3]>127)
        if not len(col):
            raise ValueError("A registered paint crop needs visible alpha")
        return np.array([[col.min(),row.min()],[col.max()+1,row.max()+1]],dtype=float)

    sheet_box, detail_box = (bounds(image) for image in (registered,detail))
    ratio = np.ptp(detail_box,axis=0)/np.maximum(1,np.ptp(sheet_box,axis=0))
    if abs(ratio[0]/ratio[1]-1.)>.02:
        raise ValueError("The large paint crop must match the registered drawing aspect")
    scale = float(ratio.mean())
    shift = detail_box.mean(axis=0)-scale*sheet_box.mean(axis=0)
    calibrated = dict(view,focal_pixels=view["focal_pixels"]*scale,
                      axis_column=view["axis_column"]*scale+shift[0],
                      middle_row=view.get("middle_row",camera.get("middle_row"))*scale+shift[1])
    return dict(camera,image_size=detail.shape[1::-1]),calibrated


def without_overlying_hem(rgba, hem, margin_px=8):
    """Leave the overlying hem and its edge shadow out of lower-layer paint."""
    if hem.shape!=rgba.shape[:2]:
        raise ValueError("An overlying hem mark must match its registered drawing")
    rows = np.arange(hem.shape[0])[:,None]
    edge = np.where(hem,rows,-1).max(axis=0)
    eligible = (edge>=0)&(rgba[:,:,3]>127).any(axis=0)
    columns = np.flatnonzero(eligible)
    if not len(columns):
        return rgba
    low,high = columns[[0,-1]]
    span = np.arange(low,high+1)
    fitted = np.interp(span,columns,edge[columns])
    fitted = ndimage.gaussian_filter1d(fitted,3.)
    result = rgba.copy()
    result[:,span,3] = np.where(rows<=fitted+margin_px,0,result[:,span,3])
    return result


def repair_dark_slits(image):
    """Continue midtone fine patterns across narrow, nearly black ink gaps."""
    import cv2

    rgb = image[:, :, :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 28).astype(np.uint8))
    restored = image.copy()
    count = 0
    for k, (x,y,w,h,area) in enumerate(stats[1:].tolist(),1):
        if not (24 <= area <= 400 and 12 <= max(w,h) <= 48 and min(w,h) <= 15):
            continue
        r = max(w,h)
        if min(x,y,len(gray)-y-h,gray.shape[1]-x-w) < r:
            continue
        roi = np.s_[y-r:y+h+r,x-r:x+w+r]
        patch = gray[roi]
        if np.median(patch) < 58 or (patch < 35).mean() > .09 or np.ptp(rgb[roi],axis=2).mean() > 18:
            continue
        mark = labels[roi] == k
        if patch[mark].min() > 9:
            continue
        mask = cv2.dilate(mark.astype(np.uint8), np.ones((5,5),np.uint8))
        border = (cv2.dilate(mask,np.ones((7,7),np.uint8)) > mask)
        best = None
        for dy,dx in ((r,0),(-r,0),(0,r),(0,-r)):
            donor = np.roll(patch,(dy,dx),(0,1))
            if donor[mask>0].min() < 28:
                continue
            error = np.abs(patch[border].astype(float)-donor[border]).mean()
            if best is None or error < best[0]:
                best = error,dy,dx
        if best is not None:
            donor = np.roll(rgb[roi],best[1:],(0,1))
            restored[roi][:,:,:3][mask>0] = donor[mask>0]
            count += 1
    return restored, count


def paint_wrap_texture(mesh, anchors, camera, pictures, folder: Path, name, parts=None, checks=None, material_masks=None, corner_uv=None, profile_accent_lead=None, skirt_start=None, skirt_end=None, occluding_hem=None, fade_height=None, sheet_pictures=None, side_panels=None):
    from .outline_check import check

    size = 2048
    work = folder / f"unwrap-{name}"
    work.mkdir(exist_ok=True)
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    outlines = check(vertices,faces,camera,pictures,mesh.metadata.get("waist_loop"))
    if corner_uv is None:
        np.savez(work/"unwrap_in.npz",verts=vertices,tris=faces)
    views = []
    part_images, exclusions, materials = {}, {}, {}
    labels = checks[:,0].astype(int) if checks is not None else None
    material_masks = material_masks or {}
    material_names = sorted({key for row in material_masks.values() for key in row})
    for angle,path in sorted(pictures.items(),key=lambda pair:({"000":0,"180":1}.get(pair[0],2),pair[0])):
        with Image.open(path) as image:
            rgba = np.asarray(image.convert("RGBA"))
        if rgba.shape[:2] != tuple(camera["image_size"][::-1]):
            raise ValueError("Wrap paint cutouts must match the sheet camera size")
        if parts is not None and parts.coverage in {"upper","lower"} and len(material_names)==1:
            # Do not sample a hand, apron or the cutout background as linen.
            for key,allowed in (("mask",True),("unknown",False)):
                label = Path(path).with_name(f"{key}_{angle}.png")
                if label.is_file():
                    with Image.open(label) as im:
                        usable = (np.asarray(im.convert("L"))>127)==allowed
                    rgba = rgba.copy()
                    rgba[~usable,3] = 0
        from ..own_mask import own_outline
        allowed = own_outline(path,angle,rgba[:,:,3]>127)
        if not np.array_equal(allowed,rgba[:,:,3]>127):
            rgba = rgba.copy()
            rgba[~allowed,3] = 0
        if not outlines[angle]["passes"]:
            # A displaced cutout border is not a donor. Keep the fit for pose
            # review and let the normal interior cloth samples fill unseen areas.
            interior = cv.erode(rgba[:,:,3],np.ones((9,9),np.uint8))
            if (interior>127).any():
                rgba = rgba.copy()
                rgba[:,:,3] = interior
        if occluding_hem and angle in occluding_hem:
            rgba = without_overlying_hem(rgba,occluding_hem[angle])
        view = camera["views"][angle]
        paint_camera = camera
        if "mantle_outer" in mesh.metadata:
            detail_path = Path(path).parent/"_large"/f"{angle}.png"
            if detail_path.is_file():
                with Image.open(detail_path) as image:
                    detail = np.asarray(image.convert("RGBA"))
                paint_camera,view = registered_detail(camera,view,rgba,detail)
                rgba = detail
        if "mantle_outer" in mesh.metadata and angle in ("090","270"):
            # Profile shadows below the rim do not belong on the outer back.
            rgba = rgba.copy()
            luminance = rgba[:,:,:3].mean(axis=2)
            lit = rgba[:,:,3]>127
            if lit.any():
                rgba[:,:,3][luminance<np.quantile(luminance[lit],.32)] = 0
        views.append((angle,paint_camera,view,rgba))
        if parts is not None:
            from .wrap_parts import drawing_parts
            part_images[angle] = drawing_parts(parts,camera,view,rgba[:,:,3]>127)
            material = np.zeros(rgba.shape[:2],dtype=np.int16)
            for kind,path in material_masks.get(angle,{}).items():
                with Image.open(path) as mask:
                    marked = np.asarray(mask.convert("L"))>127
                if marked.shape!=material.shape:
                    raise ValueError("A material mask must match its registered picture")
                material[marked] = 1+material_names.index(kind)
            materials[angle] = material
            if angle in ("090","270") and parts.coverage=="upper":
                exclusions[angle] = side_exclusions(vertices,faces,labels,camera,view,part_images[angle],
                                                     rgba[:,:,3]>127)
    trims, registration, originals = {}, {}, {}
    if exclusions:
        centres = {part:np.median(vertices[labels==part],axis=0) for part in (1,2) if np.any(labels==part)}
        views,trims,registration = registered_side_views(views,part_images,exclusions,profile_accent_lead,centres,materials,originals)
    image = None
    corner = None
    seen = 0.
    counts = {}
    for angle_limit in (66.,46.,32.) if corner_uv is None else (None,):
        if angle_limit is None:
            corner = corner_uv
        else:
            spatial.write_json(work/"unwrap.json",{"angle":angle_limit,"margin":3/size})
            spatial.run_blender(work,"capabilities/retexture/scene.py")
            corner = np.load(work/"unwrap_out.npy")
        try:
            image, seen = calibrated_texture(vertices,mesh.vertex_normals,faces,corner,views,project,size,
                                             part_labels=labels,part_images=part_images,part_exclusions=exclusions,
                                             material_images=materials,calm_ends=parts is not None and parts.coverage=="lower",
                                             straight_first=parts is not None and parts.coverage=="upper", side_trims=trims,accent_lead=profile_accent_lead,skirt_start=skirt_start,
                                             skirt_end=skirt_end,band_direction=mesh.metadata.get("band_direction"),counts=counts, fade_height=fade_height, originals=originals, sheet_pictures={} if {"000","090","180","270"} <= pictures.keys() else sheet_pictures)
        except OverlappingIslands:
            continue
        break
    if image is None:
        raise OverlappingIslands("The wrap needs non-overlapping UV islands")
    if "mantle_outer" in mesh.metadata:
        from .stiff_binding import paint_binding

        image = paint_binding(vertices,faces,mesh.metadata["mantle_outer"],corner,image,views,project)
        if "band_direction" in mesh.metadata:
            # chart_uv separates the inward faces from the rolled edge.
            outer = mesh.metadata["mantle_outer"]
            lining = corner[len(outer):2*len(outer)]
            start = max(0, int(lining[:,:,1].min()*size)-2)
            base = np.median(image[:int(corner[outer,:,1].max()*size)], axis=(0,1))*.75
            grain = np.random.default_rng(0).normal(0, 1.5, (size-start,size,1))
            image[start:] = np.rint(base + grain).clip(0,255).astype(np.uint8)
            counts["lining_faces"] = len(lining)
    if material_masks and 'mantle_outer' not in mesh.metadata:
        image,counts['repaired_dark_slits'] = repair_dark_slits(image)
    side_report = {}
    if side_panels is not None:
        from .side_panel import paint_side_panels

        if labels is None:
            raise ValueError("Side panels require the wrap's trunk and sleeve labels")
        torso_faces = (labels[faces]==0).sum(axis=1)>=2
        image,side_report = paint_side_panels(image,corner,vertices,faces,torso_faces,
                                             camera,pictures,side_panels)
    picture = Image.fromarray(image)
    picture.save(folder/f"wrap-texture-{name}.png")
    rows = np.c_[faces.ravel(),corner.reshape(-1,2)]
    combinations, indexes = np.unique(rows,return_inverse=True,axis=0)
    vertex_ids = combinations[:,0].astype(int)
    uv = combinations[:,1:].copy()
    uv[:,1] = 1.-uv[:,1]
    material = trimesh.visual.material.PBRMaterial(name=f"Wrap texture {name}",baseColorTexture=picture,
                                                   metallicFactor=0.,roughnessFactor=.9)
    visual = trimesh.visual.TextureVisuals(uv=uv,material=material)
    textured = trimesh.Trimesh(vertices[vertex_ids],indexes.reshape(-1,3),
                               vertex_normals=mesh.vertex_normals[vertex_ids],visual=visual,process=False)
    return textured, anchors[vertex_ids], {"outlines":outlines,"paint_counts":counts,"resolution":size,"visible_texel_fraction":round(seen,4),
                                            "profile_sleeve_shifts_px":registration,"side_panels":side_report,"sleeve_sources":"independent_views"}
