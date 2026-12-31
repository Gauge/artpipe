"""Low-frequency allowances for anatomically separated cloth."""
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from capabilities.garmentextract.marks import project
from ..skin_shell import unit

from ..regions import NAMES, joint_regions

RING = .055


def rail(points, joints, part):
    if part == 0:
        line = np.array([joints["hips"],joints["chest"],joints["neck"]])
    else:
        side = "left" if part in (1,3) else "right"
        suffixes = ("UpperArm","LowerArm","Hand") if part<3 else ("UpperLeg","LowerLeg","Foot")
        line = np.array([joints[side+key] for key in suffixes])
    delta = np.diff(line,axis=0)
    length = np.linalg.norm(delta,axis=1)
    axis = unit(delta)
    advance = np.einsum("nki,ki->nk",points[:,None]-line[:-1],axis)
    on = line[:-1]+np.clip(advance,0.,length)[...,None]*axis
    part_index = np.argmin(np.linalg.norm(on-points[:,None],axis=2),axis=1)
    rows = np.arange(len(points))
    station = advance[rows,part_index]+np.r_[0.,length[0]][part_index]
    origin = line[part_index]+advance[rows,part_index,None]*axis[part_index]
    forward = np.broadcast_to([0.,0.,1.],origin.shape)
    transverse = unit(np.cross(axis[part_index],forward))
    depth = unit(np.cross(transverse,axis[part_index]))
    radius = points-origin
    theta = np.arctan2((radius*depth).sum(axis=1),(radius*transverse).sum(axis=1))
    return station,theta,origin,transverse


def allowance(positions, part, joints, camera, masks):
    """Estimate radial room from each view with a clear measured cross-section."""
    station, _, centres, _ = rail(positions, joints, part)
    if len(station) < 8:
        return np.array([0.]), np.array([.010])
    order = np.arange(station.min(), station.max() + RING, RING)
    low, high = station.argmin(), station.argmax()
    direction = unit(centres[high] - centres[low])
    scans = []
    for angle, mask in masks.items():
        view = camera["views"][angle]
        xy, _ = project(positions, camera, view)
        projected, depth = project(centres, camera, view)
        advanced, _ = project(centres + .01 * direction, camera, view)
        axis = unit((advanced - projected)[:, [1, 0]] * [-1., 1.])
        image_height, image_width = mask.shape
        values = np.full(len(order), np.nan)
        reach = np.arange(-120, 121)
        for index, level in enumerate(order):
            local = np.flatnonzero(abs(station - level) < RING * .60)
            if len(local) < 6:
                continue
            pivot = local[np.argmin(abs(station[local] - level))]
            origin = projected[pivot]
            rate = view["focal_pixels"] * depth[pivot]
            if np.linalg.norm(advanced[pivot] - origin) < .20 * rate * .01:
                continue
            points = np.rint(origin + reach[:, None] * axis[pivot]).astype(int)
            known = ((points >= 0) & (points < [image_width, image_height])).all(axis=1)
            if not known[len(reach) // 2]:
                continue
            x, y = np.clip(points, 0, [image_width - 1, image_height - 1]).T
            hit = mask[y, x] & known
            centre = len(reach) // 2
            left = np.flatnonzero(~hit[:centre])
            right = np.flatnonzero(~hit[centre + 1:])
            if not hit[centre] or not len(left) or not len(right) or not known[[left[-1], centre + 1 + right[0]]].all():
                continue
            cross = (xy[local] - origin) @ axis[pivot]
            radius = np.ptp(np.quantile(cross, [.10, .90])) / (2 * rate)
            width = (centre + right[0] - left[-1]) / (2 * rate)
            values[index] = width - radius + .010
        scans.append(values)
    fallback = .014 if part else .025
    if not scans:
        return order, np.full(len(order), fallback)
    observations = np.asarray(scans)
    weights = np.isfinite(observations).sum(axis=0)
    known = weights > 0
    means = np.divide(np.nansum(observations, axis=0), weights,
                      out=np.full(len(order), fallback), where=known)
    gaps = np.interp(order, order[known], means[known]) if known.any() else means
    ceiling = min(.065, float(np.quantile(gaps, .75)) + .012)
    return order, np.clip(gaps, .004, max(.012, ceiling))


class Parts:
    def __init__(self, donor, joints, camera, masks, coverage):
        mesh,weights,names = donor
        self.mesh = mesh
        self.coverage = coverage
        required = {"hips","chest","neck"}
        required |= {side+key for side in ("left","right") for key in
                     ("UpperArm","LowerArm","Hand","UpperLeg","LowerLeg","Foot")}
        self.joints = {**joints,"hips":joints.get("hips",joints.get("pelvis")),
                       "chest":joints.get("chest",joints.get("spine"))}
        if any(self.joints.get(key) is None for key in required):
            raise ValueError("Part-aware wrap depth needs the hip, chest, neck and limb joints")
        joints_by_region = joint_regions(names)
        mapping = np.eye(len(NAMES))[[joint.index(wrap=True) for joint in joints_by_region]]
        self.weights = weights@mapping
        anatomy = self.weights.copy()
        clavicles = [i for i,joint in enumerate(joints_by_region) if joint.kind=="trunk" and joint.side]
        self.arm_weight = anatomy[:,1:3].sum(axis=1)+weights[:,clavicles].sum(axis=1)
        self.skirt_anatomy = anatomy
        hands = [i for i,joint in enumerate(joints_by_region) if joint.kind=="hand"]
        self.hands = weights[:,hands].sum(axis=1)
        self.labels = self.weights.argmax(axis=1)
        self.tree = cKDTree(mesh.vertices)
        if isinstance(masks, np.ndarray):
            masks = {"000": masks}
        labels = {angle: drawing_parts(self, camera, camera["views"][angle], mask)
                  for angle, mask in masks.items()}
        self.limits = [allowance(mesh.vertices[self.labels == part], part, self.joints, camera,
                                 {angle: mask & (labels[angle] == part) for angle, mask in masks.items()})
                       for part in range(len(NAMES))]
        if coverage == "upper":
            # In a tunic the hem covers the pelvis and upper thighs as a
            # trunk panel. Keep the arms separate at the edge of that panel.
            self.weights[:,0] += self.weights[:,3:].sum(axis=1)
            self.weights[:,3:] = 0.
            self.labels = self.weights.argmax(axis=1)

    def at(self, points, exact=False, with_hands=False):
        if not exact:
            distance, indices = self.tree.query(points,k=4)
            influence = 1/np.maximum(.001,distance)**2
            return (self.weights[indices]*influence[:,:,None]).sum(axis=1)/influence.sum(axis=1)[:,None]
        hits,_,face = trimesh.proximity.closest_point(self.mesh,points)
        ids = self.mesh.faces[face]
        bary = np.clip(trimesh.triangles.points_to_barycentric(self.mesh.vertices[ids],hits),0.,1.)
        found = np.einsum("ni,nij->nj",bary,self.weights[ids])
        if with_hands:
            return found, (bary*self.hands[ids]).sum(axis=1)
        return found

    def skirt_donor(self, part=None):
        """Keep skirt anchors on body triangles without any arm or hand influence."""
        faces = self.mesh.faces
        allowed = self.arm_weight<=1e-7
        selected = allowed[faces].all(axis=1)
        if part is not None:
            selected &= self.skirt_anatomy[faces,part].mean(axis=1)>.38
        if not selected.any():
            raise ValueError("The rig has no eligible torso or leg donor surface for the wrap")
        return trimesh.Trimesh(self.mesh.vertices,faces[selected],process=False)

    def protect_trunk_anchors(self, vertices, anchors, parts):
        """Remap every contaminated trunk anchor below the armhole."""
        shoulder = .5*(self.joints["leftUpperArm"][1]+self.joints["rightUpperArm"][1])
        trunk = (parts==0)&(vertices[:,1]<shoulder-.065)
        revised = anchors.copy()
        if not trunk.any():
            return revised,0
        slots = revised[trunk].reshape(int(trunk.sum()),-1,4) if revised.shape[1]>3 else None
        coordinates = revised[trunk] if slots is None else slots[:,:,:3].reshape(-1,3)
        active = np.ones(len(coordinates),dtype=bool) if slots is None else slots[:,:,3].ravel()>0.
        # Independent exact triangle lookup, including long thin thumb and wrist faces.
        faces = np.concatenate([
            trimesh.proximity.closest_point(self.mesh,chunk)[2]
            for chunk in np.array_split(coordinates[active],max(1,1+int(active.sum())//1500))])
        forbidden = (self.arm_weight[self.mesh.faces[faces]]>1e-7).any(axis=1)
        bad = np.flatnonzero(active)[forbidden]
        if len(bad):
            coordinates[bad],_,_ = trimesh.proximity.closest_point(self.skirt_donor(),coordinates[bad])
        if slots is None:
            revised[trunk] = coordinates
        else:
            slots[:,:,:3] = coordinates.reshape(slots.shape[0],slots.shape[1],3)
            revised[trunk] = slots.reshape(slots.shape[0],-1)
        return revised,len(bad)

    def without_hand_faces(self, raw):
        """Remove hand-owned proxy triangles before measuring trouser depth."""
        distance, source = self.tree.query(raw.triangles_center,k=4)
        weights = 1./np.maximum(.001,distance)**2
        hand = (self.hands[source]*weights).sum(axis=1)/weights.sum(axis=1)
        remove = (hand>.35)&(distance[:,0]<.065)
        if not remove.any():
            return raw, 0
        garment = raw.copy()
        garment.update_faces(~remove)
        garment.remove_unreferenced_vertices()
        return garment, int(remove.sum())

    def cap(self, points, labels):
        out = np.zeros(len(points))
        for part, (stations,limits) in enumerate(self.limits):
            mask = labels==part
            if mask.any():
                y = rail(points[mask],self.joints,part)[0]
                out[mask] = np.interp(y,stations,limits)
        return out

    def prior(self, part, station):
        return np.interp(station,*self.limits[part])*.40


def fit_depth(parts, points, membership, depths):
    """Fit five angular terms at 55 mm stations using same-part samples."""
    result = np.zeros(len(points))
    coverage = np.zeros(len(points))
    for part in range(len(NAMES)):
        pick = membership[:,part]>.14
        if not pick.any():
            continue
        station, angle, _, _ = rail(points[pick],parts.joints,part)
        valid = np.isfinite(depths[pick]) & (membership[pick].argmax(axis=1)==part)
        harmonic = np.c_[np.ones(len(angle)),np.cos(angle),np.sin(angle),np.cos(2*angle),np.sin(2*angle)]
        if parts.coverage=="lower" and part==0:
            # Keep the established broad pelvic ring at the hidden fly.
            harmonic[:,3:] = 0.
        if parts.coverage=="lower" and part in (3,4):
            side = "left" if part==3 else "right"
            knee = parts.joints[side+"LowerLeg"]
            hip = parts.joints[side+"UpperLeg"]
            near_knee = np.exp(-.5*((points[pick,1]-knee[1])/.075)**2)
            inboard = np.clip(1.-(points[pick,0]-knee[0])*np.sign(hip[0])/.04,0.,1.)
            harmonic[:,3:] *= (1.-near_knee*inboard)[:,None]
        rings = np.arange(station.min(),station.max()+RING,RING)
        coefficients = []
        for level in rings:
            nearby = valid & (abs(station-level)<2*RING)
            prior = parts.prior(part,level)
            weights = np.exp(-.5*((station[nearby]-level)/(.66*RING))**2)
            a = harmonic[nearby]*np.sqrt(weights)[:,None]
            values = depths[pick][nearby]
            regularizer = np.diag([2.,4.,4.,6.,6.])
            goal = np.array([2*prior,0.,0.,0.,0.])
            coefficients.append(np.linalg.lstsq(np.vstack((a,regularizer)),
                                np.r_[values*np.sqrt(weights),goal],rcond=None)[0])
        curve = np.column_stack([np.interp(station,rings,c) for c in np.asarray(coefficients).T])
        weight = np.maximum(membership[pick,part]-.14,0.)**2
        result[pick] += (curve*harmonic).sum(axis=1)*weight
        coverage[pick] += weight
    return np.maximum(.004,result/np.maximum(1e-10,coverage))


def drawing_parts(parts, camera, view, alpha):
    """Extend the rig's visible part labels into the registered cutout."""
    from scipy import ndimage
    from capabilities.retexture.raster import fill

    vertices, triangles = parts.mesh.vertices, parts.mesh.faces
    uv, depth = project(vertices,camera,view)
    face,bary,_,_ = fill(uv[triangles],camera["image_size"],-depth[triangles])
    seen = (face>=0)&alpha
    if not seen.any():
        return np.full(alpha.shape,-1,dtype=np.int8)
    support = np.full(alpha.shape,-1,dtype=np.int8)
    weights = (parts.weights[triangles[face[seen]]]*bary[seen,:,None]).sum(axis=1)
    support[seen] = weights.argmax(axis=1)
    distance,pixels = ndimage.distance_transform_edt(~seen,return_indices=True)
    propagated = support[tuple(pixels)]
    return np.where(alpha & (distance<36),propagated,-1)


def skin_clearance_depth(body, camera, view):
    """Rasterize the body with the mandatory outward skin clearance."""
    from capabilities.retexture.raster import fill

    outer = body.vertices+.004*body.vertex_normals
    xy,depth = project(outer,camera,view)
    return fill(xy[body.faces],camera["image_size"],-depth[body.faces])[3]


def check_shape(mesh, checks, camera, mark, body=None, parts=None, leg_depth=None):
    """Measure both mask errors, plus visible allowance in each oblique view."""
    from capabilities.retexture.raster import fill

    outline, thickness = {}, {}
    size = camera["image_size"]
    upper = parts is not None and parts.coverage=="upper"
    faces = mesh.faces
    for turn in range(0,360,45):
        angle = f"{turn:03d}"
        view = camera["views"].get(angle,dict(camera["views"]["000"],turn=turn))
        uv,depth = project(mesh.vertices,camera,view)
        ids,bary,_,garment_depth = fill(uv[faces],size,-depth[faces])
        seen = ids>=0
        if body is not None:
            skin_uv,skin_depth = project(body.vertices,camera,view)
            body_depth = fill(skin_uv[body.faces],size,-skin_depth[body.faces])[3]
            seen &= garment_depth<=body_depth+1e-7
        silhouettes = mark["section_masks"] if leg_depth is not None else mark["masks"]
        if angle in silhouettes and turn%90==0 and (leg_depth is None or turn in (0,180)):
            target = silhouettes[angle]
            known = ~np.broadcast_to(mark.get("unknown",{}).get(angle,False),target.shape)
            if leg_depth is not None:
                known = known & ~mark.get("section_occlusion",{}).get(angle,np.zeros_like(known))
                rows = np.flatnonzero(target.any(axis=1))
                known = known & (np.arange(target.shape[0])[:,None]>=rows[0])
                known &= np.arange(target.shape[0])[:,None]<=rows[-1]
            sides = angle in ("090","270")
            floor = skin_clearance_depth(body,camera,view) if body is not None else None
            row = outline_error(seen,target,known,None if sides and not upper else 2.,floor,view["focal_pixels"])
            if sides and upper:
                joints = parts.joints
                shoulders = np.vstack((joints["leftUpperArm"],joints["rightUpperArm"])).mean(axis=0)
                shoulders[1] -= .065
                armpit = project(shoulders[None],camera,view)[0][0,1]
                garment_rows = np.nonzero(target)[0]
                if len(garment_rows):
                    rows = np.arange(size[1])[:,None]
                    height = (rows>=armpit)&(rows<=np.quantile(garment_rows,.995))
                    scope = known & height
                    if (target&scope).any():
                        row["trunk_height_band"] = outline_error(seen,target,scope,2.,floor,view["focal_pixels"])
            outline[angle] = row
        if turn%90:
            used = faces[ids[seen]]
            share = bary[seen]
            labels = checks[used[np.arange(len(used)),share.argmax(axis=1)],0].astype(int)
            values = (checks[used,1:]*share[:,:,None]).sum(axis=1)
            rows = {}
            for part,name in enumerate(NAMES):
                sample = values[(labels==part)&(values[:,1]>0)]
                if not len(sample):
                    continue
                depth95,limit95 = np.quantile(sample,.95,axis=0)
                usage = float(np.quantile(sample[:,0]/np.maximum(1e-6,sample[:,1]),.95))
                rows[name] = {"p95_mm":round(1000*float(depth95),2),
                              "p95_limit_mm":round(1000*float(limit95),2),
                              "p95_fraction_of_local_limit":round(usage,4),"passes":usage<=1.0001}
            thickness[angle] = rows
    judged = [row for row in outline.values() if row["limit_percent"] is not None]
    excluded = sorted({"000","090","180","270"}-outline.keys())
    if leg_depth is not None:
        return {"front_back_limit_percent":2.,"outline":outline,"leg_depth":leg_depth,
                "passes":bool(outline.get("000",{}).get("passes")) and all(row["passes"] for row in judged) and leg_depth["passes"]}
    return {"front_back_limit_percent":2.,"side_limit_percent":2. if upper else None,"outline":outline,
            "excluded_outline_angles":excluded,"oblique_depth":thickness,
            "passes":{"000","090","270"}<=outline.keys() and
                     all(row is not None and row["passes"] for row in judged) and
                     all(row["passes"] for view in thickness.values() for row in view.values())}


def outline_error(seen, target, known, limit, skin_floor=None, focal=None):
    denom = max(1,int((known&target).sum()))
    excess = seen&~target&known
    extra = int(excess.sum())
    missing = int((~seen&target&known).sum())
    blocked = np.zeros_like(excess) if skin_floor is None else excess&np.isfinite(skin_floor)
    adjusted = extra-int(blocked.sum())
    result = {"covered_background_percent":round(100*adjusted/denom,2),
              "raw_covered_background_percent":round(100*extra/denom,2),
              "uncovered_drawing_percent":round(100*missing/denom,2),
              "limit_percent":limit,
              "passes":None if limit is None else max(adjusted,missing)<=limit/100*denom}
    if skin_floor is not None:
        from scipy.ndimage import find_objects, label

        areas, _ = label(blocked)
        components = []
        for number,bounds in enumerate(find_objects(areas),1):
            rows,columns = bounds
            occupied = areas[bounds]==number
            pixels = int(occupied.sum())
            if pixels<5:
                continue
            depth = np.abs(skin_floor[bounds][occupied])
            width = np.max(occupied.sum(axis=1))
            components.append({"pixels":pixels,"rows_px":[rows.start,rows.stop-1],
                               "columns_px":[columns.start,columns.stop-1],
                               "maximum_width_mm":round(1000*width/(focal*np.median(depth)),2)})
        result["body_clearance_excess"] = {"pixels":int(blocked.sum()),
            "percent":round(100*blocked.sum()/denom,2),
            "regions":sorted(components,key=lambda region:region["pixels"],reverse=True)}
    return result
