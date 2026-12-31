import cv2 as cv
import numpy as np
from capabilities.retexture import raster


class OverlappingIslands(ValueError):
    """Two parts of the unwrap share texels."""


def replace_edge_ink(image, owned, marked):
    """Restore local fabric under an unwanted mark without sampling another part."""
    from scipy import ndimage

    selected = np.flatnonzero(marked)
    if not len(selected) or (owned&~marked).sum()<30:
        return
    row,col = np.unravel_index(selected,owned.shape)
    limits = (slice(max(0,row.min()-12),row.max()+13),slice(max(0,col.min()-12),col.max()+13))
    local = owned[limits]
    repair = marked[limits]
    if not local.any():
        return
    rgb = np.ascontiguousarray(image[limits][:,:,:3])
    _,nearest = ndimage.distance_transform_edt(~local,return_indices=True)
    rgb[~local] = rgb[tuple(nearest[:,~local])]
    result = cv.inpaint(rgb,repair.astype(np.uint8),4.,cv.INPAINT_TELEA)
    image[limits][:,:,:3][repair] = result[repair]


def repair_outlines(rgba, parts, exclusions=None):
    """Only connected thin ink at the silhouette or a known occluder can be replaced."""
    alpha = rgba[:, :, 3] > 127
    gray = cv.cvtColor(np.ascontiguousarray(rgba[:, :, :3]), cv.COLOR_RGB2GRAY)
    image = rgba.copy()
    for part in np.unique(parts[alpha]):
        panel = alpha & (parts == part)
        support = alpha
        if exclusions is not None and part in (0, 1, 2):
            support = alpha & ~exclusions[int(part != 0)]
            panel &= support
        if not panel.any():
            continue
        dark = panel & (gray < .65*np.median(gray[panel]))
        if not dark.any():
            continue
        distance = cv.distanceTransform(support.astype('uint8'), cv.DIST_C, 3)
        # Keep broad dark trim even where it meets the silhouette.
        broad = cv.morphologyEx(dark.astype('uint8'), cv.MORPH_OPEN, np.ones((4,4),np.uint8), anchor=(1,1))
        thin = dark & (distance <= 3) & (cv.dilate(broad, np.ones((3,3),np.uint8)) == 0)
        _, ids = cv.connectedComponents(thin.astype('uint8'))
        touching = np.unique(ids[thin & (distance == 1)])
        if touching.size:
            replace_edge_ink(image, panel, np.isin(ids, touching))
    return image, int(np.any(image != rgba, axis=2).sum())


def camera(angle):
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return np.array([[c, 0, s], [0, -1, 0], [-s, 0, c]], np.float32)

def nearest(mask):
    _, ids = cv.distanceTransformWithLabels(
        (~mask).astype("uint8"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    return ids - 1

def interpolate(values, tri, bary):
    return sum(values[ids] * w[:, None] for ids, w in zip(tri.T, bary.T))

def clean_patch(rgb, mask, patterned=False, quiet=False):
    """Choose a compact interior swatch with representative fabric brightness."""
    distance = cv.distanceTransform(mask.astype("uint8"),cv.DIST_L2,5)
    if patterned and mask.any():
        # Keep repeating fabric patches away from isolated coloured trims.
        hsv = cv.cvtColor(rgb,cv.COLOR_RGB2HSV)
        hue = hsv[:,:,0].astype(int)
        saturated = mask&(hsv[:,:,1]>45)&(hsv[:,:,2]>20)
        if saturated.any():
            histogram = np.bincount(hue[saturated]//10,minlength=18)
            dominant = 10*histogram.argmax()+5
            deviation = abs((hue-dominant+90)%180-90)
            clean = mask & (~saturated | (deviation<19))
            candidate = cv.distanceTransform(clean.astype("uint8"),cv.DIST_L2,5)
            if candidate.max()>=7.:
                distance = candidate
    reach = float(distance.max())
    if reach < 3.5:
        return None
    radius = int(np.clip(reach*.40,3,18))
    width = 2*radius+1
    light = cv.cvtColor(rgb,cv.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv.blur(light,(width,width))
    measured = light[mask]
    middle = np.median(measured)
    space = distance>radius*1.48+1.
    if not space.any():
        return None
    contrast = np.sqrt(np.maximum(0.,cv.blur(light**2,(width,width))-mean**2))
    prefer = abs(contrast-np.quantile(contrast[space],.70)) if patterned else contrast
    if quiet:
        prefer = 4.*contrast
    score = np.where(space,abs(mean-middle)+.45*prefer-.10*np.minimum(distance,3*radius),np.inf)
    y,x = np.unravel_index(score.argmin(),score.shape)
    patch = rgb[y-radius:y+radius+1,x-radius:x+radius+1,:3].astype(float)
    return float(score[y,x]),patch

def continue_material(samples, normals, labels, colors, visible, fallback, materials=None,
                      patches=None, clean=None, light=None, calm=None, filled=None):
    """Tile an interior swatch, with local brightness rather than edge-pixel colour."""
    from scipy.spatial import cKDTree

    result = colors.copy()
    result[~visible] = fallback
    if labels is None or not patches:
        return result
    material = np.zeros(len(samples),dtype=int) if materials is None else materials.copy()
    clean = visible if clean is None else clean
    brightness = colors @ [.2126,.7152,.0722] if light is None else light
    calm = np.zeros(len(samples),dtype=bool) if calm is None else calm
    features = np.c_[samples,normals*.026]
    for part in np.unique(labels):
        blind = np.flatnonzero(~visible & (labels==part))
        if not len(blind):
            continue
        native = np.flatnonzero(visible & (labels==part))
        # A uniformly marked panel has the same nearest material everywhere.
        if len(native) and np.ptp(material[native]) == 0:
            material[blind] = material[native[0]]
        elif len(native):
            tree = cKDTree(features[native])
            _, closest = tree.query(features[blind])
            material[blind] = material[native[closest]]
        for kind in np.unique(material[blind]):
            selected = blind[material[blind]==kind]
            key = (part,int(kind))
            patch_info = patches.get(key)
            if patch_info is None:
                # A narrow panel may have no interior swatch. Use the closest
                # clean samples of the same fabric, then the same panel.
                source = native[material[native] == kind]
                if not len(source):
                    source = native
                if not len(source):
                    continue
                if clean[source].any():
                    source = source[clean[source]]
                _, pick = cKDTree(features[source]).query(features[selected])
                result[selected] = colors[source[pick]]
                if filled is not None:
                    filled[selected] = True
                continue
            _, patch = patch_info
            focus = samples[labels==part].mean(axis=0)
            delta = samples[selected]-focus
            # Object-space tiling keeps the weave fixed to the part, including
            # across UV seams. Mirror the swatch at its own edges.
            circumference = np.arctan2(delta[:,0],delta[:,2])*max(.035,np.quantile(
                np.linalg.norm(samples[labels==part][:,[0,2]]-focus[[0,2]],axis=1),.45))
            xy = np.c_[circumference,delta[:,1]]*560
            height,width = patch.shape[:2]
            indices = np.floor(xy).astype(int)
            x = abs((indices[:,0]+width)%(2*width)-width).clip(0,width-1)
            y = abs((indices[:,1]+height)%(2*height)-height).clip(0,height-1)
            base = np.median(patch.reshape(-1,3),axis=0)
            texture = patch[y,x].copy()
            texture[calm[selected]] = base
            support = np.flatnonzero(clean & (labels==part) & (material==kind))
            if len(support):
                # The neighbours supply smooth brightness only, never
                # colour or pattern from a nearest projected pixel.
                _, unique = np.unique(np.floor(features[support]/.006).astype(np.int32),
                                      axis=0,return_index=True)
                support = support[unique]
                search = cKDTree(features[support])
                # The blend is identically zero beyond 40 mm. Only query
                # all neighbours where they contribute to the painted result.
                first,_ = search.query(features[selected],distance_upper_bound=.04)
                near = np.isfinite(first)
                distance, nearest = search.query(features[selected[near]],k=list(range(1,min(9,len(support))+1)))
                local_light = np.median(brightness[support[nearest]],axis=1)
                base_light = max(1.,base@[.2126,.7152,.0722])
                ratio = np.clip(local_light/base_light,.72,1.22)
                blend = np.clip(1.-distance[:,0]/.04,0.,1.)
                blend = blend*blend*(3-2*blend)
                texture[near] *= (1.+blend*(ratio-1.))[:,None]
            result[selected] = texture
            if filled is not None:
                filled[selected] = True
    return result

def match_view_seams(points, normals, parts, materials, colors, light, clean, owners):
    """Match tone at adjacent same-material photo edges without mixing patterns."""
    from scipy.spatial import cKDTree

    result = colors.copy()
    features = np.c_[points,normals*.022]
    for part,material in np.unique(np.c_[parts,materials],axis=0):
        region = (parts==part)&(materials==material)
        for owner in np.unique(owners[region & clean]):
            picked = np.flatnonzero(region & clean & (owners==owner))
            opposite = np.flatnonzero(region & clean & (owners!=owner))
            if not len(opposite):
                continue
            _,sample = np.unique(np.floor(features[opposite]/.006).astype(np.int32),
                                 axis=0,return_index=True)
            opposite = opposite[sample]
            depth = min(5,len(opposite))
            distance, nearest = cKDTree(features[opposite]).query(features[picked],k=list(range(1,depth+1)))
            other = np.median(light[opposite[nearest]],axis=1)
            ratio = np.clip(other/np.maximum(1.,light[picked]),.76,1.30)
            blend = np.clip(1.-distance[:,0]/.04,0.,1.)
            result[picked] *= (1.+.5*blend**2*(3-2*blend)*(ratio-1.))[:,None]
    return result

def cloth_share(radial, yaw, radius):
    """A 40 mm transition across the bisector of two cardinal cameras."""
    edge = np.abs(np.arctan2(radial[:,0],radial[:,1])-yaw)
    distance = (np.pi/4-np.arccos(np.clip(np.cos(edge),-1.,1.)))*radius
    u = np.clip(.5+distance/.040,0.,1.)
    return u*u*(3.-2.*u)


def calibrated_texture(points, normals, triangles, uv, views, project, size=2048, part_labels=None, part_images=None, part_exclusions=None,
                       material_images=None, calm_ends=False, straight_first=False, side_trims=None, accent_lead=None,
                       skirt_start=None, skirt_end=None, band_direction=None, counts=None, fade_height=None, originals=None, sheet_pictures=None):
    """Paint UV texels from calibrated drawings with depth and facing checks."""
    faces, bary, coverage = raster.fill(uv * size, (size, size))
    occupied = faces >= 0
    if not occupied.any() or (coverage > 1).sum() > .02 * occupied.sum():
        raise OverlappingIslands("The wrap needs non-overlapping UV islands")
    ids = triangles[faces[occupied]]
    samples = interpolate(points, ids, bary[occupied])
    facing_normals = interpolate(normals, ids, bary[occupied])
    sample_parts = None
    if part_labels is not None:
        sample_parts = part_labels[ids[np.arange(len(ids)),bary[occupied].argmax(axis=1)]]
    winning = np.zeros(len(samples))
    result = np.zeros((len(samples),3))
    tones = []
    clean = np.zeros(len(samples),dtype=bool)
    light = np.zeros(len(samples))
    material = np.zeros(len(samples),dtype=int)
    material_strength = np.zeros(len(samples))
    calm = np.zeros(len(samples),dtype=bool)
    patches = {}
    view_owner = np.full(len(samples),-1,dtype=np.int8)
    ownership = None
    mixture = radius = None
    uniform = sample_parts is not None and (calm_ends or straight_first) and (
        not material_images or max((m.max() for m in material_images.values()),default=0)<=1)
    if uniform:
        radius = np.empty(len(samples),dtype=np.float32)
        mixture = np.zeros((len(samples),4),dtype=np.float32)
    if sample_parts is not None:
        ownership = np.zeros((len(samples),2))
        for part in np.unique(sample_parts):
            area = sample_parts == part
            low,high = np.quantile(samples[area][:,[0,2]],[.12,.88],axis=0)
            if uniform:
                radius[area] = max(.02,np.mean(high-low)/2)
            centered = (samples[area][:,[0,2]]-(low+high)/2)/np.maximum(.025,high-low)
            ownership[area] = centered / np.maximum(1e-8,np.linalg.norm(centered,axis=1)[:,None])
    sleeve = np.flatnonzero(np.isin(sample_parts,(1,2))) if straight_first else np.empty(0,dtype=int)
    sleeve_colors = np.zeros((len(views),len(sleeve),3),dtype=np.float32)
    plain = len(sleeve) and material_images and max((m.max() for m in material_images.values()),default=0)==1
    if plain:
        from .panel_paint import sleeve_axis
        for part in (1,2):
            area = sample_parts==part
            if area.any():
                offset = samples[area][:,[0,2]]-sleeve_axis(samples[area])
                ownership[area] = offset/np.maximum(1e-8,np.linalg.norm(offset,axis=1)[:,None])
    sleeve_scores = np.full((len(views),len(sleeve)),-np.inf,dtype=np.float32)
    ink_counts = {}
    lower_tones = []
    band_blend = None
    if band_direction is not None:
        sector = interpolate(band_direction,ids,bary[occupied])
        sector /= np.maximum(1e-8,np.linalg.norm(sector,axis=1,keepdims=True))
        turns = np.deg2rad([view["turn"] for _,_,view,_ in views])
        orientation = sector@np.stack((np.sin(turns),np.cos(turns)))
        band_blend = orientation,orientation.max(axis=1),np.zeros_like(result),np.zeros(len(samples))
    for view_id,(angle,camera,view,rgba) in enumerate(views):
        alpha = rgba[:,:,3]>127
        if not alpha.any() or alpha.all():
            raise ValueError("Wrap painting needs a registered RGBA object cutout")
        tone = np.median(rgba[alpha,:3],axis=0)
        tones.append(tone)
        ink_support = alpha
        if part_labels is not None:
            rgba, ink_counts[angle] = repair_outlines(rgba, part_images[angle], (part_exclusions or {}).get(angle))
        drawing_size = (rgba.shape[1],rgba.shape[0])
        projected, depth = project(points,camera,view)
        _, _, _, surface_depth = raster.fill(projected[triangles],drawing_size,-depth[triangles])
        xy, sample_depth = project(samples,camera,view)
        col,row = np.floor(xy).astype(int).T
        inside = (row>=0)&(col>=0)&(row<drawing_size[1])&(col<drawing_size[0])
        col = col.clip(0,drawing_size[0]-1)
        row = row.clip(0,drawing_size[1]-1)
        yaw = np.deg2rad(view["turn"])
        eye = camera["distance_m"]*np.array([np.sin(yaw),0,np.cos(yaw)])+[0.,camera["height_m"],0.]
        ray = eye-samples
        facing = (facing_normals*ray).sum(axis=1)/np.maximum(np.linalg.norm(ray,axis=1),1e-8)
        depth_gap = abs(-surface_depth[row,col]-sample_depth)
        geometric = inside & (facing>.20) & (depth_gap < .00048)
        hem_paint = np.zeros(len(samples),dtype=bool)
        if angle in ("000","090","180","270") and skirt_start is not None and skirt_end is not None:
            source_parts = part_images[angle]
            panel = alpha&~np.isin(source_parts,(1,2))
            bottom = np.where(panel,np.arange(len(panel))[:,None],-1).max(axis=0)
            columns = np.flatnonzero(bottom>=0)
            skirt = (sample_parts==0)&(samples[:,1]<skirt_start)&geometric
            if len(columns) and skirt.any():
                levels = samples[skirt].copy()
                levels[:,1] = skirt_start
                belt_row = project(levels,camera,view)[0][:,1]
                span = np.clip((skirt_start-samples[skirt,1])/max(.01,skirt_start-skirt_end),0.,1.)
                end = np.interp(col[skirt],columns,bottom[columns])
                mapped = np.rint(belt_row+span*(end-belt_row-1.)).astype(int).clip(0,drawing_size[1]-1)
                selected = np.flatnonzero(skirt)
                usable = panel[mapped,col[selected]]&(end>belt_row+12)
                row[selected[usable]] = mapped[usable]
                hem_paint[selected[usable]] = True
        visible = geometric & (ink_support[row,col]|hem_paint)
        safe_masks = {}
        source_material = np.zeros(alpha.shape,dtype=int)
        if material_images and angle in material_images:
            source_material = material_images[angle]
        if sample_parts is not None:
            source_parts = part_images[angle]
            rgb = np.ascontiguousarray(rgba[:,:,:3])
            if calm_ends and angle in ("000","180"):
                lower_tones.append(float(np.median(cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)[ink_support])))
            for part in np.unique(sample_parts):
                safe = ink_support & (source_parts==part)
                if part_exclusions and angle in part_exclusions:
                    trunk, sleeves = part_exclusions[angle]
                    if part==0:
                        safe &= ~trunk
                    elif part in (1,2):
                        safe &= ~sleeves
                for kind in np.unique(source_material[safe]):
                    region = safe & (source_material==kind)
                    inner = cv.erode(region.astype("uint8"),np.ones((9,9),np.uint8))>0
                    safe_masks[(part,kind)] = inner
                    if accent_lead and angle in (side_trims or {}) and part in (1,2):
                        inner &= side_trims[angle]<0
                    patch = clean_patch(rgb,inner,patterned=part in (1,2),quiet=part in (1,2))
                    if patch is not None:
                        key = (int(part),int(kind))
                        preference = 0. if angle in ("000","180") else 2.
                        if key not in patches or patch[0]+preference<patches[key][0]:
                            patches[key] = (patch[0]+preference,patch[1])
            visible &= (source_parts[row,col]==sample_parts)|hem_paint
            if part_exclusions and angle in part_exclusions:
                trunk, sleeves = part_exclusions[angle]
                visible &= ~np.where(sample_parts==0,trunk[row,col]&~hem_paint,
                                     ((sample_parts==1)|(sample_parts==2)) & sleeves[row,col])
        if len(sleeve):
            chosen = visible[sleeve]
            if plain:
                # Trim the antialiased fringe before adjusting low frequency light.
                distance = cv.distanceTransform(alpha.astype("uint8"),cv.DIST_L2,3)
                chosen &= distance[row[sleeve],col[sleeve]]>2.
            profile = angle in ("090","270")
            scores = ownership[sleeve] @ [np.sin(yaw),np.cos(yaw)]
            rgb = rgba[row[sleeve],col[sleeve],:3].astype(np.float32)
            for part in (1,2):
                cloth = ink_support & (part_images[angle]==part)
                if side_trims and angle in side_trims:
                    cloth &= side_trims[angle]<0
                if cloth.any():
                    brightness = np.median(rgba[cloth,:3] @ [.2126,.7152,.0722])
                    if plain and len(tones)>1:
                        local = sample_parts[sleeve]==part
                        rgb[local] += np.clip(tones[0].astype(float)-tone.astype(float),-20.,20.)
                    patch = patches.get((part,0))
                    if patch is not None:
                        base = np.median(patch[1] @ [.2126,.7152,.0722])
                        rgb[sample_parts[sleeve]==part] *= np.clip(base/max(1.,brightness),.84,1.16)
            if not profile:
                if angle not in ("000","180"):
                    components = abs(ownership[sleeve])
                    # Oblique drawings contribute the seam strip only,
                    # preserving the known cloth in the straight drawings.
                    chosen &= abs(components[:,0]-components[:,1])<.27
                    scores -= .12
            sleeve_scores[view_id,chosen] = scores[chosen]
            sleeve_colors[view_id,chosen] = rgb[chosen]
            visible[sleeve] = False
        if plain and not uniform and angle in ("090","270"):
            # A missing rear hem cannot be filled from the side of the arm.
            visible &= (sample_parts!=0)|(ownership[:,0]*np.sin(yaw)>.73)
        weight = facing.copy()
        if ownership is not None:
            alignment = ownership @ [np.sin(yaw),np.cos(yaw)]
            # Camera ownership follows a broad region rather than individual
            # polygon normals. Prefer the drawing that labels the mail.
            weight = .24*facing + .76*(alignment+1.)/2
            if calm_ends:
                # A leg tapers and changes direction. Use its local surface
                # facing instead of assigning the whole flank to a profile.
                weight = .72*facing + .28*np.maximum(0.,alignment)
                if angle in ("090","270"):
                    visible &= facing>.52
            if angle in ("000","180") and not calm_ends:
                weight += .27*((sample_parts==0)&(source_material[row,col]>0))
        if band_blend is not None:
            swatch = clean_patch(np.ascontiguousarray(rgba[:,:,:3]), ink_support, patterned=True)
            if swatch is not None:
                patches[view_id] = swatch
            orientation,leading,band_paint,band_weight = band_blend
            amount = np.clip(1.-(leading-orientation[:,view_id])/.15,0.,1.)*visible
            band_paint += amount[:,None]*rgba[row,col,:3]
            band_weight += amount
        if uniform and angle in ("000","090","180","270"):
            ids_seen = np.flatnonzero(visible)
            share = cloth_share(ownership[ids_seen],yaw,radius[ids_seen])
            mixture[ids_seen,:3] += rgba[row[ids_seen],col[ids_seen],:3]*share[:,None]
            mixture[ids_seen,3] += share
        take = visible & (weight>winning)
        winning[take] = weight[take]
        view_owner[take] = view_id
        result[take] = rgba[row[take],col[take],:3]
        if sample_parts is not None and angle in ("090","270"):
            side_rgb = np.ascontiguousarray(rgba[:,:,:3])
            gray_side = cv.cvtColor(side_rgb,cv.COLOR_RGB2GRAY)
            if calm_ends and lower_tones:
                tone_scale = np.clip(np.mean(lower_tones)/max(1.,np.median(gray_side[ink_support])),.60,1.45)
                result[take] *= tone_scale
        if sample_parts is not None:
            gray = cv.cvtColor(np.ascontiguousarray(rgba[:,:,:3]),cv.COLOR_RGB2GRAY).astype(float)
            taken = np.flatnonzero(take)
            clean[taken] = False
            if material_images and angle in material_images:
                evidence = weight + .10*(source_material[row,col]>0)
                classify = visible & (evidence>material_strength)
                material[classify] = source_material[row[classify],col[classify]]
                material_strength[classify] = evidence[classify]
            for (part,kind),mask in safe_masks.items():
                selected = taken[(sample_parts[taken]==part)&(source_material[row[taken],col[taken]]==kind)]
                if not len(selected) or not mask.any():
                    continue
                y,x = row[selected],col[selected]
                blurred = cv.GaussianBlur(gray*mask,(0,0),4)/np.maximum(.001,cv.GaussianBlur(mask.astype(float),(0,0),4))
                clean[selected] = mask[y,x]
                light[selected] = blurred[y,x]
            if angle=="000" and calm_ends:
                yy,xx = np.nonzero(alpha)
                for side in (-1,1):
                    leg = (xx-view["axis_column"])*side>0
                    end = np.quantile(yy[leg],.987) if leg.any() else rgba.shape[0]
                    calm |= ((xy[:,0]-view["axis_column"])*side>0)&(xy[:,1]>end)
    if len(sleeve):
        leading = sleeve_scores.argmax(axis=0)
        index = np.arange(len(sleeve))
        strongest = sleeve_scores[leading,index]
        seen = np.isfinite(strongest)
        reference = sleeve_colors[leading,index]
        difference = np.where(seen,strongest,0.)[None,:]-sleeve_scores
        similarity = np.linalg.norm(sleeve_colors-reference[None,:,:],axis=2)
        blend = np.clip(1.-difference/.40,0.,1.)*np.clip(1.-similarity/49.,0.,1.)
        if plain:
            # Centre the join halfway between viewing directions. A difference
            # in brightness must not force a hard cut at the armhole.
            blend = np.clip(1.-difference/.58,0.,1.)
        if uniform:
            blend = np.stack([cloth_share(ownership[sleeve],np.deg2rad(view["turn"]),radius[sleeve])
                              for _,_,view,_ in views])*np.isfinite(sleeve_scores)
            missing = seen & (blend.sum(0)==0)
            blend[leading[missing],index[missing]] = 1.
        else:
            blend = blend**2*(3.-2.*blend)
        blended = (sleeve_colors*blend[:,:,None]).sum(axis=0)
        result[sleeve[seen]] = blended[seen]/blend.sum(axis=0)[seen,None]
        winning[sleeve[seen]] = 1.
        view_owner[sleeve[seen]] = leading[seen]
        clean[sleeve[seen]] = True
        light[sleeve[seen]] = result[sleeve[seen]] @ [.2126,.7152,.0722]
    if uniform:
        seen = mixture[:,3]>0
        result[seen] = mixture[seen,:3]/mixture[seen,3,None]
        light[seen] = result[seen] @ [.2126,.7152,.0722]
    if sample_parts is not None and material_images and not calm_ends:
        result = match_view_seams(samples,facing_normals,sample_parts,material,result,light,clean,view_owner)
    # Cross-fade directly seen fabric into continuation over the first
    # three centimetres below the covering hem, in garment space.
    fringe = np.empty(0,dtype=int)
    original = np.empty((0,3))
    fade = np.empty((0,1))
    if calm_ends and fade_height is not None:
        depth = fade_height-samples[:,1]
        fringe = np.flatnonzero((winning>0)&(depth>=0.)&(depth<.030))
        original = result[fringe].copy()
        t = (depth[fringe]/.030)[:,None]
        fade = t*t*(3.-2.*t)
        winning[fringe] = 0.
    filled = winning>0
    direct = int(filled.sum())
    result = continue_material(samples,facing_normals,sample_parts,result,winning>0,np.median(tones,axis=0),
                               materials=material,patches=patches,clean=clean,light=light,calm=calm,filled=filled)
    if band_blend is not None:
        _,_,band_paint,band_weight = band_blend
        dyed = band_weight>0.
        result[dyed] = band_paint[dyed]/band_weight[dyed,None]
        filled |= dyed
        direct = int(filled.sum())
        # Repeat an interior tile from the camera facing this shoulder.
        # Reflect it at its edges, so joins retain the original grain.
        if patches:
            angles = np.array(list(patches))
            missing = np.flatnonzero(~filled)
            best = angles[band_blend[0][missing][:,angles].argmax(axis=1)]
            u, v = np.nonzero(occupied)
            for angle, (_, tile) in patches.items():
                part = missing[best == angle]
                def repeat(coord, n):
                    return np.abs((coord[part] // 3) % (2*n-2) - n+1)
                result[part] = tile[repeat(u,len(tile)),repeat(v,tile.shape[1])]
                filled[part] = True
    if straight_first and len(sleeve) and originals and not uniform:
        from .panel_paint import finish_panels
        finish_panels(samples, sample_parts, ownership, result, views, project, part_images,
                      side_trims, material_images or {}, counts, originals, sheet_pictures, plain=plain)
    if plain:
        from .shirt import armhole_join
        armhole_join(samples,sample_parts,facing_normals,result,views,project)
    if len(fringe):
        result[fringe] += fade*(original-result[fringe])
    if counts is not None:
        counts.update(outline_pixels_by_view=ink_counts, outline_pixels=sum(ink_counts.values()),
                      texels=len(filled), projected=direct, continued=int(filled.sum())-direct,
                      unpainted=int((~filled).sum()))
    image = np.zeros((size,size,3),dtype=np.uint8)
    image[occupied] = result.round().clip(0,255).astype(np.uint8)
    # Pad texture islands for ordinary bilinear texture filtering.
    padded = image[occupied][nearest(occupied)]
    return padded, float((winning>0).mean())
