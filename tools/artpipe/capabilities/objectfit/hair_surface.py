"""Build a cap from the drawing labels observed on the visible scalp."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

from capabilities.garmentextract.finish import graph
from capabilities.garmentextract.projection import project
from .skin_shell import observation, refined_skin, skin_graph, skin_neighbours


def anatomical_ears(model, reference=None, surface=None):
    """Read ear vertices, optionally using matching base IDs on an older body."""
    with np.load(model) as data:
        if "points" not in data:
            return None
        if "region" in data:
            ears = np.isin(data["region"],("ear_l","ear_r"))
            return data["points"][ears]
        if reference is not None and "base_ids" in data:
            with np.load(reference) as labels:
                ids = labels["base_ids"][np.isin(labels["region"],("ear_l","ear_r"))]
            if len(ids) and np.isin(ids,data["base_ids"]).all():
                use = np.isin(data["base_ids"],ids)
                candidates = [data["points"][use]]
                if surface is not None and "dummy" in data:
                    candidates.append(data["dummy"][use])
                    mesh = cKDTree(surface)
                    return min(candidates,key=lambda points: float(np.median(mesh.query(points)[0])))
                return candidates[0]
    return None


def rear_ear_clearance(points, ears):
    """Signed lateral protection behind each pinna, in the head's rest frame."""
    margin = np.full(len(points),np.inf)
    for side in (-1,1):
        ear = ears[side*ears[:,0]>0.]
        if not len(ear):
            continue
        ymin,ymax = np.quantile(ear[:,1],[.02,.98])
        # Follow the ear's medial contour as it tapers toward the lobe and
        # the helix. A global width would remove an angular notch of scalp.
        levels = np.linspace(ymin,ymax,16)
        nearest = np.argsort(abs(levels[:,None]-ear[None,:,1]),axis=1)[:,:30]
        medial = np.quantile(side*ear[nearest,0],.15,axis=1)-.002
        max_x = np.interp(points[:,1],levels,medial)
        behind = points[:,2]<np.quantile(ear[:,2],.09)
        between = (points[:,1]>=ymin)&(points[:,1]<=ymax)
        margin = np.where(behind&between,np.minimum(margin,max_x-side*points[:,0]),margin)
    return margin


def vote_scalp(body, camera, labels, ears, head_skin=None, *, direct_nape=False):
    surface = refined_skin(body,camera,labels,2)
    points,faces,normals = surface.vertices,surface.faces,surface.vertex_normals
    totals = np.zeros(len(points))
    votes = np.zeros(len(points))
    front_hair = np.zeros(len(points),dtype=bool)
    supported_hair = np.zeros(len(points),dtype=bool)
    profile_hair = np.zeros(len(points),dtype=bool)
    rear_hair = np.zeros(len(points),dtype=bool)
    outlines = {}
    for angle,mask in labels.items():
        if direct_nape and angle in {"000","090","180","270"}:
            rows = np.flatnonzero(mask.any(1))
            radius = max(2,round(.022*np.ptp(rows))) if len(rows)>2 else 2
            y,x = np.ogrid[-radius:radius+1,-radius:radius+1]
            disk = x*x+y*y<=radius*radius
            mask = ndimage.binary_closing(mask,structure=disk)
            mask = ndimage.binary_opening(mask,structure=disk)
        signed,seen,_,_ = observation(points,faces,normals,camera,camera["views"][angle],mask,incidence_floor=0.)
        # observation returns the cube of the visible incidence. Recover
        # the linear incidence so grazing and front-facing evidence can vote.
        weight = np.cbrt(seen)*(2. if angle=="000" else 1.)
        votes += (signed>=0)*weight
        totals += weight
        supported_hair |= (signed>.0014)&(weight>.075)
        if angle in ("000","045","315"):
            front_hair |= (signed>.0014)&(weight>.19)
        if direct_nape and angle in {"000","090","180","270"}:
            outlines[angle] = signed,weight
        if angle in ("090","270"):
            profile_hair |= (signed>.0012)&(weight>.22)
        if angle=="180":
            rear_hair = (signed>.0018)&(weight>.18)
    ear_seeds = np.zeros(len(points),dtype=bool)
    if ears is not None and len(ears):
        # Original ear points are retained through subdivision and UV welding.
        distance,index = cKDTree(points).query(ears)
        ear_seeds[index[distance<.0006]] = True
    known = totals>0.
    field = np.divide(votes,totals,out=np.full(len(points),.5),where=known)-.5
    smooth = graph(faces,len(points))
    observation_weight = np.where(known,1.65,0.)
    evidence = field*observation_weight
    for _ in range(14):
        field = (smooth@field+evidence)/(1.+observation_weight)

    # The candidates are on the head, plus the neck transition at the
    # hairline. Drawn tails over the body cannot recruit trunk vertices.
    on_head = np.ones(len(points),dtype=bool)
    if head_skin is not None:
        xyz, weight = head_skin
        d, neighbors = cKDTree(xyz).query(points,k=4)
        inverse = 1./np.maximum(d,.00001)**2
        share = (inverse*weight[neighbors]).sum(1)/inverse.sum(1)
        on_head = share>=.38
        field = np.where(on_head,field,-.5)
    if ear_seeds.any():
        ear_height = float(np.ptp(ears[:,1]))
        nape_y = float(np.quantile(ears[:,1],.035))-.32*ear_height
        behind_ear = points[:,2]<np.quantile(ears[:,2],.35)
        nape_extent = .24*ear_height
        marked_nape = profile_hair&behind_ear&(points[:,1]>=nape_y-nape_extent)
        field[(points[:,1]<nape_y)&~marked_nape] = -.5
        topology = skin_graph(surface)
        distance,_ = skin_neighbours(surface,ear_seeds,.002,topology)
        near_ear = cKDTree(ears).query(points)[0]<.022
        anatomical = np.isfinite(distance)
        clear = anatomical|(near_ear&(rear_ear_clearance(points,ears)<-.0005))
        if direct_nape:
            clear = anatomical.copy()
            # On a short cap the rear label directly observes the nape.
            # A glancing or unobserved profile cannot split that surface.
            rear = rear_hair&~anatomical&behind_ear&(points[:,1]>=nape_y-.31*ear_height)
            field[rear] = np.maximum(field[rear],.18)
            clear[rear] = False
        # Use directly observed hair to close a narrow temple disagreement.
        # Keep the anatomical ear mask, the open face, and the nape boundary.
        distance_to_hair,_ = skin_neighbours(surface,(field>0.)&~clear,.012,topology)
        temple = (points[:,1]>=np.median(ears[:,1]))&front_hair&~clear&np.isfinite(distance_to_hair)&(field>-.28)
        field[temple] = np.maximum(field[temple],.10*(1.-distance_to_hair[temple]/.014))
        # Close short channels between positive patches on the scalp itself.
        # A bare vertex can join only when a registered view shows hair there.
        nearby = (distance_to_hair<.006)&~clear
        distance_to_open,_ = skin_neighbours(surface,~nearby,.006,topology)
        join = nearby&~np.isfinite(distance_to_open)&supported_hair&(field>-.42)
        field[join] = np.maximum(field[join],.07)
        nape_join = marked_nape&~clear&np.isfinite(distance_to_hair)&(field>-.38)
        field[nape_join] = np.maximum(field[nape_join],.084)
        field[clear] = np.minimum(field[clear],-.46)
    else:
        clear = ear_seeds
    # Smooth the fitted border on the skin without shifting the crown or
    # filling openings at the pinna and face.
    line = (abs(field)<.21)&~clear
    original = field.copy()
    for _ in range(7):
        averaged = smooth@field
        field[line] = .46*field[line]+.40*averaged[line]+.14*original[line]
    if outlines:
        # The front draws the middle hairline. As the scalp turns away
        # from the front camera its corresponding profile draws the side.
        sum_weights = np.zeros(len(points))
        sum_distance = np.zeros(len(points))
        for angle,(signed,weight) in outlines.items():
            if angle=="000":
                weight = weight*np.clip((normals[:,2]-.24)/.57,0.,1.)**2
            weight = np.where(weight>.105,weight**3,0.)
            sum_weights += weight
            sum_distance += weight*np.clip(signed/.011,-.5,.5)
        distance = np.divide(sum_distance,sum_weights,out=np.zeros(len(points)),where=sum_weights>0.)
        seen = (sum_weights>.0025)&on_head&~clear
        blend = .88*np.clip(sum_weights/.13,0.,1.)
        field[seen] += blend[seen]*(distance[seen]-field[seen])
        # Drop narrow tongues from the cap itself in surface distance.
        # Smoothing the field in screen space alone can leave long thin
        # slivers where the front and the profile labels meet.
        width = .0036 if ears is None or not len(ears) else .044*np.ptp(ears[:,1])
        positive = field>0.
        border,_ = skin_neighbours(surface,~positive,width)
        core = positive&~np.isfinite(border)
        if core.any():
            reach,_ = skin_neighbours(surface,core,1.8*width)
            fragment = positive&~np.isfinite(reach)
            field[fragment] = -.18
        # Keep the drawn rear rim on the scalp. Strong frontal evidence
        # is restricted to the forehead proper so it cannot introduce a
        # second temple edge in a profile.
        fixed = np.zeros(len(points),dtype=bool)
        for angle,(signed,weight) in outlines.items():
            region = normals[:,2]>.68 if angle=="000" else normals[:,2]<.12
            if ears is not None and len(ears):
                region &= (points[:,1]>np.median(ears[:,1]) if angle=="000"
                           else points[:,2]<np.quantile(ears[:,2],.40))
            measured = region&(weight>.15)&on_head&~clear&(signed>.0015)
            fixed |= measured
            field[measured] = np.maximum(field[measured],.16)
        rim = (abs(field)<.22)&~clear&~fixed
        for _ in range(12):
            average = smooth@field
            field[rim] = .43*field[rim]+.57*average[rim]
    # A bald island encircled by hair is a disagreement in the projected
    # drawing, unless it belongs to the protected anatomical ear.
    bare = np.flatnonzero(field<=0.)
    _,group = connected_components(smooth[bare][:,bare],directed=False)
    sizes = np.bincount(group)
    if len(sizes):
        keep = np.unique(np.r_[int(np.argmax(sizes)),group[clear[bare]]])
        interior = bare[~np.isin(group,keep)]
        field[interior] = .16
    return surface,field,{"scalp_voted_vertices":int(known.sum()),"ear_vertices":int(ear_seeds.sum()),
                          "ear_exclusion_vertices":int(clear.sum()),"ear_margin_mm":2}


def behind_ear_candidates(cap, rim, ears, side, mirror_from=None):
    """Find the low cap rim roughly 20 mm behind the anatomical pinna."""
    sign = 1 if side=="left" else -1
    ear = ears[sign*ears[:,0]>0.]
    if not len(ear):
        return None
    bounds = np.quantile(ear,[.03,.97],axis=0)
    points = cap.vertices
    rim = np.unique(rim)
    points = points[rim]
    behind = bounds[0,2]-points[:,2]
    below = bounds[0,1]-points[:,1]
    lateral = sign*points[:,0]
    valid = (behind>=.015)&(behind<=.025)&(below>=.0005)&(lateral>=.44*abs(bounds[:,0].mean()))
    cost = 2.4*(behind-.020)**2+(below-.005)**2+(lateral-.72*abs(bounds[:,0].mean()))**2
    if not valid.any() and mirror_from is not None:
        opposite = ears[sign*ears[:,0]<0.]
        if not len(opposite):
            return None
        middle = .5*(np.median(ear[:,0])+np.median(opposite[:,0]))
        target = np.asarray(mirror_from).copy()
        target[0] = 2.*middle-target[0]
        distance = np.linalg.norm(points-target,axis=1)
        valid = (behind>=.008)&(behind<=.033)&(below>=0.)&(below<=.030)
        valid &= (lateral>=.44*abs(bounds[:,0].mean()))&(distance<=.018)
        valid &= cKDTree(ear).query(points)[0]>=.003
        cost = distance**2
    if not valid.any():
        return None
    index = rim[np.argmin(np.where(valid,cost,np.inf))]
    return cap.vertices[index],cap.vertex_normals[index],bounds


def rear_outline(vertices, faces, camera, view, sign):
    """Read the outer edge of the rendered scalp surface at registered rows."""
    from capabilities.retexture.raster import fill

    uv,z = project(vertices,camera,view)
    ids,*_ = fill(uv[faces],camera["image_size"],-z[faces])
    row,col = np.where(ids>=0)
    edge = np.full(ids.shape[0],-np.inf)
    np.maximum.at(edge,row,sign*(col+.5))
    return uv,float(np.median(view["focal_pixels"]*z)),edge


def profile_targets(mask, reference, sign, scale, tie_pixel):
    """Follow the scalp component where the tail and scalp separate in profile."""
    target = np.full(len(reference),np.nan)
    for row in np.flatnonzero(np.isfinite(reference)):
        columns = np.flatnonzero(mask[row])
        if not len(columns):
            continue
        intervals = np.split(columns,np.where(np.diff(columns)>1)[0]+1)
        intervals = [np.sort(sign*(span+.5)) for span in intervals if len(span)>2]
        if not intervals:
            continue
        # Select the connected run covering the skull just in front of
        # its rear edge. A disconnected tail starts behind that interval.
        low,high = reference[row]-.046*scale,reference[row]-.010*scale
        overlap = [min(span[-1],high)-max(span[0],low) for span in intervals]
        scalp = intervals[int(np.argmax(overlap))]
        if max(overlap)<-.013*scale:
            continue
        edge = scalp[-1]
        if tie_pixel is not None and row>tie_pixel[1] and edge>sign*tie_pixel[0]+.007*scale:
            continue
        target[row] = edge
    return target


def profile_measurement(exterior, anchors, faces, camera, labels, tie):
    """Measure outline error and straight stretches in the two profile views."""
    result = {}
    for angle,sign in (("090",1),("270",-1)):
        if angle not in labels:
            continue
        view = camera["views"][angle]
        _,scale,rest = rear_outline(anchors,faces,camera,view,sign)
        _,_,fitted = rear_outline(exterior,faces,camera,view,sign)
        tie_uv = project(tie[None],camera,view)[0][0] if tie is not None else None
        target = profile_targets(labels[angle],rest,sign,scale,tie_uv)
        valid = np.flatnonzero(np.isfinite(target)&np.isfinite(fitted))
        if len(valid)<8:
            continue
        rows = valid[valid>=valid[0]+.020*scale]
        if not len(rows):
            continue
        difference = np.abs(fitted[rows]-target[rows])*1000./scale
        curve = np.column_stack((rows,fitted[rows]))/scale
        curve[:,1] = ndimage.gaussian_filter1d(curve[:,1],max(1.,.003*scale))
        longest = 0.
        for start in range(len(curve)-2):
            for end in range(start+2,len(curve)):
                if np.any(np.diff(rows[start:end+1])>2):
                    break
                chord = curve[end]-curve[start]
                ds,dx = (curve[start:end+1]-curve[start]).T
                deviation = np.max(abs(chord[0]*dx-chord[1]*ds))/np.linalg.norm(chord)
                if deviation>.0009:
                    continue
                longest = max(longest,float(np.linalg.norm(chord)))
        result[angle] = {"rows":len(rows),"median_error_mm":round(float(np.median(difference)),2),
                         "max_error_mm":round(float(difference.max()),2),
                         "longest_straight_mm":round(1000*longest,2),
                         "passes":bool(difference.max()<=6. and longest<=.040)}
    return result


def low_rounded_crown(anchors, normal, fade, camera, labels, tie):
    """Shape the cap as one low dome and bound its lift by the drawn profiles."""
    from capabilities.garmentextract.projection import project

    # A broad crown and a thin nape share a single slow height transition.
    low,high = np.quantile(anchors,[.03,.98],axis=0)
    size = high-low
    level = np.clip((anchors[:,1]-low[1])/(.64*size[1]),0.,1.)
    level = level*level*(3.-2.*level)
    height = .004+.0065*level
    offset = (.001+(height-.001)*fade)[:,None]*normal
    point,_ = smooth_dome(anchors,anchors+offset,fade)
    crown = (level>.98)&(fade>.97)
    delta = point-anchors
    norm = np.linalg.norm(delta,axis=1)
    amp = np.clip(norm,.008,.015)
    point[crown] = anchors[crown]+delta[crown]*(amp[crown]/np.maximum(norm[crown],1.e-8))[:,None]
    constraint = np.ones(len(anchors))
    for angle in ("045","090","270"):
        if angle not in labels:
            continue
        mask,view = labels[angle],camera["views"][angle]
        row,col = np.where(mask)
        if len(row)<20:
            continue
        uv,depth = project(anchors,camera,view)
        shell,_ = project(point,camera,view)
        scale = view["focal_pixels"]*depth
        # Upper supporting lines constrain the dome and avoid direct point
        # pulls towards irregular pixels or the disconnected tail.
        y0 = np.quantile(row,.01)
        y1 = y0+np.ptp(row)*.59
        if tie is not None:
            y1 = min(y1,project(tie[None],camera,view)[0][0,1]+.008*np.median(scale))
        use = row<=y1
        points = np.c_[col[use]+.5,row[use]+.5]
        if len(points)<12:
            continue
        angle_grid = np.linspace(-1.20,1.20,23)
        normals = np.c_[np.sin(angle_grid),-np.cos(angle_grid)]
        boundary = np.max(points@normals.T,axis=0)
        before = uv@normals.T-boundary
        motion = shell@normals.T-uv@normals.T
        limit = .0038*scale[:,None]
        fraction = np.divide(limit-before,motion,out=np.ones_like(motion),where=motion>1.e-6)
        local = np.clip(fraction.min(1),0.,1.)
        upper = np.clip((y1+.018*scale-uv[:,1])/(.018*scale),0.,1.)
        constraint = np.minimum(constraint,1.-(1.-local)*upper)
    # Clearance takes precedence where the base itself projects beyond the
    # drawing. The final outline audit records that remaining excess.
    keep = np.maximum(.001/np.maximum(np.linalg.norm(point-anchors,axis=1),.001),constraint)
    return anchors+(point-anchors)*keep[:,None],crown


def smooth_dome(anchors, exterior, fade):
    """Fit a low-frequency radial envelope while leaving the voted rim fixed."""
    from .skin_shell import unit

    center = np.quantile(anchors,[.03,.97],axis=0).mean(0)
    vector = anchors-center
    axis = unit(vector)
    length = np.linalg.norm(vector,axis=1)
    radius = np.einsum("ij,ij->i",exterior-center,axis)
    powers = np.asarray([(x,y,z) for x in range(5) for y in range(5-x)
                         for z in range(5-x-y)])
    degree = powers.sum(1)
    terms = (axis[:,None,:]**powers[None,:,:]).prod(2)
    sample = (fade>.78)&(length>.01)
    if sample.sum()<25:
        return exterior,axis
    weight = fade[sample]
    regularity = np.diag(.11+.12*degree**2)
    coeff = np.linalg.lstsq(np.vstack((terms[sample]*weight[:,None],regularity)),
                            np.r_[radius[sample]*weight,np.zeros(len(powers))],rcond=None)[0]
    fitted = terms @ coeff
    blend = np.clip((fade-.04)/.92,0.,1.)
    blend = blend*blend*(3.-2.*blend)
    # Consolidate small alternating displacements without pulling the cap
    # through the skull or changing the pinned 1 mm hairline.
    radial = np.maximum(length+.00075*blend,fitted)
    aim = center+axis*radial[:,None]
    delta = aim-exterior
    distance = np.linalg.norm(delta,axis=1)
    budget = .115*float(np.ptp(anchors[:,1]))
    scaled = np.minimum(1.,budget/np.maximum(1.e-7,distance))
    corrected = exterior+delta*(blend*scaled)[:,None]
    gradient = []
    for dimension in range(3):
        reduced = powers.copy()
        reduced[:,dimension] = np.maximum(0,reduced[:,dimension]-1)
        derivative = (axis[:,None,:]**reduced[None,:,:]).prod(2)
        gradient.append(derivative@(coeff*powers[:,dimension]))
    gradient = np.column_stack(gradient)
    tangential = gradient-axis*np.sum(gradient*axis,axis=1)[:,None]
    normals = unit(axis-tangential/np.maximum(.025,fitted)[:,None])
    return corrected,normals
