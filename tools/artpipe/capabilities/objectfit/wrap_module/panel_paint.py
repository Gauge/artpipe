"""Continuous paint on upper wraps in garment space."""
import cv2 as cv
import numpy as np
from scipy import ndimage


def ramp(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


def sleeve_axis(points):
    """Follow the arm by robust centres of transverse sections."""
    station = np.rint((points[:,1]-points[:,1].min())/.008).astype(int)
    spans = np.array([np.percentile(points[station==s][:,[0,2]], [3,97], axis=0)
                      for s in np.unique(station)])
    spans = ndimage.gaussian_filter1d(spans, 1.4, axis=0)
    along = (points[:,1]-points[:,1].min())/.008
    return np.column_stack([np.interp(along, np.unique(station), axis)
                            for axis in spans.mean(axis=1).T])


def sleeve_source(trim, materials, part):
    region = trim == part
    if not region.any():
        return None
    # Drawing part labels stop at the projected arm. Follow the material
    # across the rest of the drawn band before locating its centre.
    if materials is not None:
        kind = np.bincount(materials[region]).argmax()
        if kind:
            labels, _ = ndimage.label(materials==kind)
            group = np.bincount(labels[region]).argmax()
            if group and (labels==group).sum() < 4*region.sum():
                region = labels == group
    y,x = np.where(region)
    return np.median(x), np.median(y), np.ptp(x)+1


def place_ornament(points, view, camera, rgba, source, project, sign, color, aligned):
    """Unroll the straightest drawing on the outside of this sleeve only."""
    center = sleeve_axis(points)
    delta = points[:,[0,2]]-center
    angle = np.arctan2(-sign*delta[:,1], sign*delta[:,0])
    x,y,width = source
    _, rows = project(points,camera,view)[0].T
    rows += y-aligned
    across = angle/1.05
    height = (rows-y)/width
    gate = ramp((1.64-np.abs(across))/.57)*ramp((1.30-np.abs(height))/.43)
    u = x + .49*width*np.sin(np.clip(across,-1.56,1.56))
    coords = np.stack((rows-.5,u-.5))
    sampled = np.stack([ndimage.map_coordinates(rgba[:,:,i],coords,order=1,mode="constant")
                        for i in range(4)],axis=1).astype(float)
    gate *= sampled[:,3]/255.
    # Use plain sleeve cloth beyond the straight view so partial copies
    # of the ornament in the front and rear views cannot meet it.
    extent = np.abs(across)
    blend = ramp((extent-.9)/.4)*ramp((2.15-extent)/.55)*ramp((1.16-np.abs(height))/.50)
    # Continue the band around the arm from the adjacent front and back.
    blend *= ramp((np.abs(height)-.095)/.11)
    blend *= sampled[:,3]/255.
    color += blend[:,None]*(sampled[:,:3]-color)
    return color + gate[:,None]*(sampled[:,:3]-color)


def continuous_sleeve(points, color, front, labels, part, band, project):
    """When the rear alone shows a second cuff, carry front folds around the arm."""
    cam, view, image = front
    rows = np.nonzero(band == part)[0]
    if len(rows)<20 or len(points)<80:
        return 0
    scale = view["focal_pixels"]/cam["distance_m"]
    end = np.percentile(rows,95)
    center = sleeve_axis(points)
    depth = points[:,2]-center[:,1]
    reflected = points.copy()
    reflected[:,2] = center[:,1]+abs(depth)
    uv = project(reflected,cam,view)[0]
    distance = (uv[:,1]-end)/scale
    below = (distance>.02)&(distance<.15)
    forward, rear = below&(depth>.025), below&(depth<-.025)
    if min(forward.sum(),rear.sum())<30:
        return 0
    # A soft light change alone moves the ground and highlights together.
    # Require both a different highlight spread and a different dye.
    def finish(mask):
        rgb = color[mask]
        mid,high = np.percentile(rgb.mean(1),[50,95])
        return high-mid, np.median(rgb-rgb.mean(1,keepdims=True),axis=0)
    a,c = finish(forward)
    b,d = finish(rear)
    if abs(a-b)<10 or np.linalg.norm(c-d)<2:
        return 0
    mix = ramp((-depth+.008)/.04)*ramp(distance/.025)*ramp((.21-distance)/.05)
    use = np.flatnonzero(mix>0)
    if not len(use):
        return 0
    # Sample only the registered arm, excluding its hardware, edge and background.
    mask = (labels==part)&(image[:,:,3]>200)&(band<0)
    mask = cv.erode(mask.astype("uint8"),np.ones((5,5),np.uint8))!=0
    if mask.sum()<4:
        return 0
    y,x = np.nonzero(mask)
    from scipy.spatial import cKDTree
    _, near = cKDTree(np.column_stack((x+.5,y+.5))).query(uv[use], k=4)
    cloth = image[y[near],x[near],:3].mean(axis=1)
    source = color[forward]
    cloth += np.median(source,axis=0)-np.median(cloth,axis=0)
    color[use] += mix[use,None]*(cloth-color[use])
    return len(use)


def finish_panels(samples, parts, ownership, colors, views, project, part_images, trims, materials, counts, originals, sheets=None, plain=False):
    by_view = {a:(cam,view,rgba) for a,cam,view,rgba in views}
    trunk = parts == 0
    if not trunk.any() or '000' not in by_view:
        return
    sources = {}
    middle = np.median(samples[trunk,0])
    for part in (1,2):
        sleeve = parts == part
        if not sleeve.any():
            continue
        points = samples[sleeve]
        if "000" in trims and "180" in trims:
            local = colors[sleeve]
            changed = continuous_sleeve(points,local,by_view["000"],part_images["000"],
                                        part,trims["000"],project)
            if changed:
                colors[sleeve] = local
                if counts is not None:
                    counts.setdefault("front_sleeve_texels",{})[str(part)] = changed
        sign = np.sign(np.median(points[:,0])-middle)
        key = '090' if sign > 0 else '270'
        if not sign or key not in by_view or key not in trims or key not in originals:
            continue
        cam,view,rgba = by_view[key]
        if not (trims[key] == part).any():
            continue
        rgba, marks, original_trim = originals[key]
        source = sleeve_source(original_trim, marks, part)
        if source is not None:
            sources[key] = source
            aligned = np.median(np.where(trims[key] == part)[0])
            colors[sleeve] = place_ornament(points, view, cam, rgba, source, project, sign, colors[sleeve], aligned)
    if counts is not None:
        counts["sleeve_profiles"] = sorted(sources)
    front = by_view['000'][2]
    ground = (part_images['000']==0) & (front[:,:,3]>200)
    if not ground.any():
        return
    kind = None
    if '000' in materials:
        kind = np.bincount(materials['000'][ground]).argmax()
        ground &= materials['000']==kind
    front_rgb = front[ground,:3]
    base = np.median(front_rgb[front_rgb.sum(axis=1)>=np.median(front_rgb.sum(axis=1))],axis=0)
    rear = trunk & (ownership[:,1] < -np.sqrt(.5))
    measured = False
    for key, sign in (('090',1),('270',-1)):
        if key not in by_view:
            continue
        cam,view,rgba = by_view[key]
        arms = samples[parts == (1 if sign>0 else 2)]
        if not len(arms):
            continue
        # Cross-fade over garment distance, never texture distance.
        radius = np.quantile(np.abs(samples[trunk,0]-middle),.85)
        lateral = np.arcsin(np.clip(sign*ownership[:,0], -1., 1.))
        weight = ramp((lateral-np.pi/4)*radius/.050)
        weight *= ramp((np.quantile(arms[:,1],.99)-samples[:,1])/.065)
        pick = np.flatnonzero(trunk & (weight>0))
        if not len(pick):
            continue
        x,y = np.floor(project(samples[pick],cam,view)[0]).astype(int).T
        x=x.clip(0,rgba.shape[1]-1)
        y=y.clip(0,rgba.shape[0]-1)
        alpha = rgba[:,:,3]>200
        safe = alpha & (part_images[key]==0)
        if key in sources:
            u, v, width = sources[key]
            col = np.arange(alpha.shape[1])[None,:]
            row = np.arange(alpha.shape[0])[:,None]
            safe &= (np.abs(col-u)>.68*width) | (np.abs(row-v)>1.35*width)
            projected_arm = np.isin(part_images[key], (1,2))
            distance = cv.distanceTransform((~projected_arm).astype("uint8"),cv.DIST_L2,3)
            safe &= distance > width*.45
        if key in materials and kind:
            safe &= materials[key]==kind
        if not safe.any():
            continue
        # Continue only the exposed material under the arm. Let the
        # completed side drawing back in below the physical sleeve end.
        end = np.quantile(arms[:,1],.01)
        cloth = rgba[:,:,:3].astype(np.float32)
        scale = view['focal_pixels']/cam['distance_m']
        sigma = max(1.,.025*scale)
        field = cv.GaussianBlur(safe.astype('float32'),(0,0),sigma)
        avg = cv.GaussianBlur(cloth*safe[:,:,None],(0,0),sigma)/np.maximum(.0001,field[:,:,None])
        smooth = avg[y,x]
        delta = np.clip(base-np.median(cloth[safe],axis=0),-15,15)
        level = ramp(field[y,x]/.20)[:,None]
        tone = base + level*(smooth+delta-base)
        clear = ramp((end+.018-samples[pick,1])/.06)*alpha[y,x]
        if kind and key in materials:
            # Trust a directly visible different material. An arm in
            # projection is not evidence about the cloth behind it.
            other = alpha & (part_images[key] == 0) & (materials[key] > 0) & (materials[key] != kind)
            depth = cv.distanceTransform(other.astype("uint8"), cv.DIST_L2, 3)
            weight[pick] *= 1 - ramp(depth[y,x]/max(1., .008*scale))
            clear *= materials[key][y,x] == kind
        # Fine folds sit on a common low-frequency field.
        relief = cloth - cv.GaussianBlur(cloth,(0,0),max(1.,.012*scale))
        edge = cv.distanceTransform(safe.astype('uint8'),cv.DIST_L2,3)
        detail = ramp(edge[y,x]/(.03*scale))
        if key in sources:
            # The profile label can be narrower than the painted sleeve.
            # Do not transfer its shoulder detail to the torso a second time.
            _, v, width = sources[key]
            detail *= ramp((y-v-2.25*width)/(.045*scale))
        tone += (.7*detail*level[:,0])[:,None]*relief[y,x]
        # Where the panel meets an opening, do not prolong an isolated
        # dark stroke into the area covered by the sleeve.
        clear *= ramp((end+.018-samples[pick,1])/.105)
        # Preserve dark seams, light stripes and folds wherever the
        # drawing sees the panel itself, regardless of their hue.
        clear = np.maximum(clear, detail)
        if plain:
            clear *= safe[y,x]
        if key in sources:
            # Reject residual narrow hard lines of the drawn arm below the cuff.
            clear *= ramp((edge[y,x]-1)/(.015*scale))
        tone += clear[:,None]*(cloth[y,x]+delta-tone)
        from .panel_border import back_panel, texture, cloth_detail, level_panel
        lower = samples[pick,1]<end
        if lower.any():
            relief_tone = tone[lower]
            cloth_detail(samples[pick[lower]], sign, cam, project, sheets or {}, base, relief_tone, scale)
            tone[lower] = relief_tone
        arc = np.degrees(np.arccos(np.clip(ownership[pick,1], -1., 1.)))
        panel = back_panel(samples[pick], arc, by_view, materials, part_images, kind,
                           texture(front[:,:,:3])[ground], project, sheets or {}, sign, counts)
        if panel is not None:
            measured = True
            gain, valid, paint = panel
            # Limit tone matching to the side material. The border itself
            # has only a one-degree antialias ramp.
            weight[pick] *= 1-gain
            rear[pick] = gain>=.5
            side = gain<.5
            if side.any():
                material_tone = tone[side]
                goal = base @ [.2126,.7152,.0722] - 3*np.sin(np.radians(arc[side]))
                level_panel(samples[pick[side]],arc[side],material_tone,goal,radius)
                tone[side] = material_tone
            amount = gain * valid * ramp((135-arc)/12)
            colors[pick] += amount[:,None]*(paint-colors[pick])
        colors[pick] += weight[pick,None]*(tone-colors[pick])
        if counts is not None:
            counts.setdefault("panel_texels", {})[key] = len(pick)
    if measured:
        from .panel_border import even_back
        even_back(samples,rear,ownership,colors,by_view["180"],materials["180"],part_images["180"],project)
