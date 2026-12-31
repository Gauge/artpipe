"""Conservative, pose-stable face cuts and visible contact for the dressed stack."""
from itertools import combinations
import json

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import numpy as np

from .stack import COVERED_MATERIAL, COVERING, OPENING_MARGIN, REGIONS
from .regions import JointNames, joint_regions
from .plate_cut import PLATE_MARGIN, PLATE_DEPTH, owned_plate_faces, drawn_interior, rigid_rim_faces
from .stack_visibility import in_tuck_span, tuck_faces, tuck_span
from capabilities.retexture.raster import nearest_faces


def bulk(items, field, width=1, dtype=np.int32):
    """Read Blender RNA arrays without allocating one Python object per corner."""
    buffer = np.empty(len(items)*width, dtype=dtype)
    items.foreach_get(field, buffer)
    return buffer.reshape(-1,width) if width > 1 else buffer


def geometry_of(obj, depsgraph):
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        points = np.asarray([evaluated.matrix_world @ v.co for v in mesh.vertices])
        faces = bulk(mesh.loop_triangles, "vertices", 3)
        polygons = bulk(mesh.loop_triangles, "polygon_index")
        return points, faces, polygons
    finally:
        evaluated.to_mesh_clear()


def labels_of(obj):
    rig = obj.find_armature()
    parents = {bone.name:bone.parent.name for bone in rig.data.bones if bone.parent} if rig else {}
    names = JointNames([group.name for group in obj.vertex_groups],parents)
    groups = [joint.index() for joint in joint_regions(names)]
    weights = np.zeros((len(obj.data.vertices), len(REGIONS)))
    for v in obj.data.vertices:
        for group in v.groups:
            weights[v.index, groups[group.group]] += group.weight
    return weights.argmax(axis=1)


def related(low, high):
    return (low == high) | ((low == 6) & (high == 1)) | ((low == 7) & (high == 2)) | (
        (low == 1) & (high == 6)) | ((low == 2) & (high == 7))


def rim_tree(points):
    kd = KDTree(len(points))
    for i, point in enumerate(points):
        kd.insert(point, i)
    kd.balance()
    return kd


def facing_hit(tree, point, ray, normal, margin, radius, *, inset=OPENING_MARGIN, through=False):
    """Require a matching surface well inside the rim, even for a small breakthrough."""
    directions = ((ray,.12),(-ray,.035)) if through else ((ray,.12),)
    for direction,distance in directions:
        origin = point
        for _ in range(3):
            hit,facing,_,travelled = tree.ray_cast(origin,direction,distance)
            if hit is None:
                break
            if facing.dot(normal)>=.25:
                if margin.find(hit)[2]>=inset+radius:
                    return True
                if not through:
                    return False
            distance -= travelled+.00015
            if distance<=0.:
                break
            origin = hit+direction*.00015
    return False


def fully_covered(lower, upper, tree, margin, low_labels, high_labels, possible, *,
                  match_parts=True, inset=OPENING_MARGIN, through=False):
    points, faces, _ = lower
    high_points = upper[0]
    triangles = points[faces]
    centres = triangles.mean(axis=1)
    allowed = possible.copy()
    if match_parts:
        permitted = np.unique(high_labels)
        allowed &= np.any(related(low_labels[:, None], permitted), axis=1)
    allowed &= ((centres >= high_points.min(axis=0)-.045) &
                (centres <= high_points.max(axis=0)+.045)).all(axis=1)
    result = np.zeros(len(faces), dtype=bool)
    candidates = np.flatnonzero(allowed)
    patches = triangles[candidates]
    radii = np.linalg.norm(patches-centres[candidates,None,:],axis=2).max(axis=1)
    normals = np.cross(patches[:,1]-patches[:,0],patches[:,2]-patches[:,0])
    for i, tri, radius, axis_normal in zip(candidates, patches, radii, normals):
        centre = Vector(centres[i])
        normal = Vector(axis_normal).normalized()
        axis = normal.cross(Vector((0, 0, 1)))
        if axis.length < .1:
            axis = normal.cross(Vector((0, 1, 0)))
        spread = .24 * axis.normalized()
        # The face centre must be inside an outward-facing shell with room
        # for the entire face and overlap, not merely inside a silhouette.
        options = {"inset":inset,"through":through}
        if not facing_hit(tree,centre,normal,normal,margin,radius,**options):
            continue
        if not all(facing_hit(tree,centre,(normal+s*spread).normalized(),normal,margin,radius,**options)
                   for s in (-1,1)):
            continue
        result[i] = all(facing_hit(tree,Vector(v),normal,normal,margin,0.,**options) for v in tri)
    return result


def plate_ownership(lower, upper, outline, labels, regions, covered=None, *, possible=None):
    """Hide bind-pose faces close to either side of the plate interior."""
    points,faces,_ = lower
    plate_vertices,plate_faces,_ = upper
    bounds = plate_vertices.min(axis=0)-PLATE_DEPTH,plate_vertices.max(axis=0)+PLATE_DEPTH
    within = ((points>=bounds[0])&(points<=bounds[1])).all(axis=1)
    # Anatomical ownership protects unrelated visible layers near the plate.
    eligible = within & np.isin(labels,regions)
    if covered is not None:
        eligible &= covered
    eligible_faces = eligible[faces].all(axis=1)
    if possible is not None:
        eligible_faces &= possible
    candidates = np.flatnonzero(eligible_faces)
    if not len(candidates):
        return np.zeros(len(faces),bool)
    boundary = rim_tree(plate_vertices[outline])
    tree = BVHTree.FromPolygons(plate_vertices,plate_faces,all_triangles=True)

    def closest(position):
        location,_,_,distance = tree.find_nearest(Vector(position),PLATE_DEPTH)
        return (distance,boundary.find(location)[2]) if location is not None else (np.inf,np.inf)

    def measure(points):
        return np.asarray([closest(point) for point in points])

    return owned_plate_faces(points,faces,candidates,measure)


def surface_visibility(meshes, hidden):
    """Eight azimuths and elevated views for sampled visibility of retained faces."""
    vertices, triangles, ranges = [], [], {}
    offset = end = 0
    for name, (points, faces, _) in meshes.items():
        active = np.flatnonzero(~hidden[name])
        vertices.append(points)
        triangles.append(faces[active]+offset)
        ranges[name] = (end, active)
        offset += len(points)
        end += len(active)
    vertices, triangles = np.vstack(vertices), np.vstack(triangles)
    visible = np.zeros(end, dtype=np.uint16)
    centre = (vertices.max(0)+vertices.min(0))/2
    pts = vertices - centre
    width = max(np.linalg.norm(pts, axis=1).max()*2, .1)
    pixels = 640
    views = [(a,0) for a in range(0,360,45)] + [(0,55),(180,55),(0,-55),(180,-55)]
    for index, (yaw,elevation) in enumerate(views):
        yaw, elevation = np.deg2rad((yaw, elevation))
        right = np.array([np.cos(yaw), np.sin(yaw), 0.])
        toward = np.array([-np.sin(yaw)*np.cos(elevation), np.cos(yaw)*np.cos(elevation), np.sin(elevation)])
        up = np.cross(toward, right)
        uv = np.c_[pts@right, pts@up]*(pixels-12)/width + pixels/2
        indices = nearest_faces(uv, triangles, -pts@toward, (pixels, pixels))
        seen = indices[indices>=0]
        visible[np.unique(seen)] |= np.uint16(1<<index)
    result = {}
    for name, (start, retained) in ranges.items():
        values = np.zeros(len(meshes[name][1]), dtype=np.uint16)
        values[retained] = visible[start:start+len(retained)]
        result[name] = values
    return result


class CutStack:
    def __init__(self, body, garments, order, kinds, shells, trim=None, openings=None, camera=None, trim_axes=None):
        self.objects = [body, *garments]
        self.order = {body.name: -1, **order}
        self.body = body.name
        self.kinds = kinds
        self.labels = {obj.name:labels_of(obj) for obj in self.objects}
        self.rims = {obj.name: np.asarray(ids, dtype=int) for obj, ids in shells.items() if len(ids)}
        self.poses = {}
        self.bib_stops = {}
        self.plate_masks = {}
        self.trim = {
            upper: {self.body if lower == "body" else lower: mode for lower, mode in rules.items()}
            for upper, rules in (trim or {}).items()
        }
        self.openings = openings or {}
        self.camera = camera
        self.trim_axes = trim_axes or {}

    def capture(self, label):
        """Cache the evaluated geometry before changing the authored face sets."""
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        # All poses share the same polygon indices, except where a modifier
        # actually changed triangulation. Keep just one copy when identical.
        first = next(iter(self.poses.values()),{})
        captured = {}
        for obj in self.objects:
            points,faces,polygons = geometry_of(obj,depsgraph)
            if obj.name in first:
                _,prior_faces,prior_polygons = first[obj.name]
                if np.array_equal(faces,prior_faces):
                    faces = prior_faces
                if np.array_equal(polygons,prior_polygons):
                    polygons = prior_polygons
            captured[obj.name] = points,faces,polygons
        self.poses[label] = captured
        return {}, set()

    def ownership(self, rest, poses=None):
        """Cut closed tucks by ownership, and mark the local overlap edges."""
        owned = {name:np.zeros(len(faces),bool) for name,(_,faces,_) in rest.items()}
        edge = {name: np.zeros(len(faces),bool) for name,(_,faces,_) in rest.items()}
        for high, rules in self.trim.items():
            for low, mode in rules.items():
                if low not in rest:
                    continue
                if mode=="rigid_rim":
                    if not self.camera:
                        raise ValueError(f"{high}: rigid rim cover needs calibrated views")
                    covered = np.ones(len(rest[low][1]),dtype=bool)
                    samples = poses.values() if poses is not None else (rest,)
                    for meshes in samples:
                        covered = rigid_rim_faces(meshes[low],meshes[high],self.camera,covered)
                    owned[low] |= covered
                    continue
                if mode=="plate":
                    if high not in self.rims:
                        raise ValueError(f"{high}: a plate cut needs its fitted rim")
                    panel = rest[high]
                    kept = slice(None)
                    covered = None
                    if high in self.plate_masks:
                        covered = drawn_interior(rest[low][0],self.camera,self.plate_masks[high])
                        vertices,faces,polygons = panel
                        kept = vertices[faces,2].mean(axis=1)<=self.bib_stops[high]
                    regions = (0,1,2) if self.kinds.get(high)=="shoulders" else (0,)
                    # Drawn ownership and the bib stop are fixed in bind space.
                    # Only retain interior faces that stay covered in every pose.
                    eligible = np.ones(len(rest[low][1]),dtype=bool)
                    for sample in poses.values() if poses else (rest,):
                        posed = sample[high]
                        if high in self.plate_masks:
                            vertices,faces,polygons = posed
                            posed = vertices,faces[kept],polygons[kept]
                        eligible &= plate_ownership(sample[low],posed,self.rims[high],self.labels[low],regions,
                                                    covered,possible=eligible)
                        if not eligible.any():
                            break
                    owned[low] |= eligible
                    continue
                points, faces, _ = rest[low]
                upper = rest[high][0]
                triangles = points[faces]
                bounds = upper[:,:2]
                inside = ((triangles[:,:,:2]>=bounds.min(axis=0)-.036) &
                          (triangles[:,:,:2]<=bounds.max(axis=0)+.036)).all(axis=(1,2))
                if mode=="hem":
                    corners = self.openings.get(high)
                    if corners is None or not len(corners):
                        raise ValueError(f"{high}: the hem cut needs its authored opening ring")
                    loops = [upper[np.unique(corners[corners[:,0]==root])]
                             for root in np.unique(corners[:,0])]
                    axis = (upper[:,0].min()+upper[:,0].max())/2
                    central = [ring for ring in loops if abs(ring[:,0].mean()-axis) < np.ptp(upper[:,0])*.24]
                    if not central:
                        raise ValueError(f"{high}: no trunk hem ring was found")
                    ring = min(central,key=lambda v:v[:,2].mean())
                    centre = ring[:,:2].mean(axis=0)
                    v = triangles[:,:,:2]-centre
                    theta = np.arctan2(v[:,:,1],v[:,:,0])
                    r = ring[:,:2]-centre
                    station = np.arctan2(r[:,1],r[:,0])
                    boundary = np.interp(theta,station,ring[:,2],period=np.pi*2)
                    spacing = triangles[:,:,2]-boundary
                elif mode in {"shaft","wrist"}:
                    span = tuck_span(upper,self.rims.get(high),self.trim_axes.get(high,(0.,1.,0.)),mode)
                    position = triangles@span[0]
                    inside = tuck_faces(self.labels[low][faces],span)
                    station = position.mean(axis=1)
                    if mode=="wrist":
                        # Preserve the complete sleeve up to 15 mm inside
                        # the lowest point of the actual sloping cuff.
                        rim = upper[self.rims[high]]@span[0]
                        owned[low] |= inside & (position.max(axis=1)<rim.min()-.015) & (position.min(axis=1)>span[1])
                        skin, body_faces, _ = rest[self.body]
                        covered_arm = tuck_faces(self.labels[self.body][body_faces],span)
                        level = (skin[body_faces]@span[0]).mean(axis=1)
                        # The tucked sleeve continues above the bracer. Only
                        # hide the arm at the joint shared by those layers.
                        owned[self.body] |= covered_arm & (level>span[1]-.018) & (level<rim.max()+.085)
                    else:
                        owned[low] |= inside & in_tuck_span(station,span)
                    if mode=="shaft" and low==self.body:
                        # A closed trouser ring owns the adjacent skin as it
                        # enters the boot. Leave the hem visible, not a strip
                        # of bare calf between the two nested layers.
                        for garment,kind in rules.items():
                            if kind!="shaft" or garment==low or garment not in self.rims:
                                continue
                            rims = self.rims[garment]
                            local = rest[garment][0][rims]@span[0]
                            same_leg = np.isin(self.labels[garment][rims],span[3])
                            near = same_leg & (local<span[2]+.14)
                            if near.any():
                                highest = (upper[self.rims[high]]@span[0]).max()+OPENING_MARGIN
                                owned[low] |= inside & (station>=local[near].min()) & (station<highest)
                    spacing = span[2]+OPENING_MARGIN-position
                else:
                    raise ValueError("Use hem, shaft or cuff for a tucked interface")
                edge[low] |= inside & (np.abs(spacing).min(axis=1)<OPENING_MARGIN*2)
        return owned,edge

    def analyse(self):
        rest = next(iter(self.poses.values()))
        owned,authored_rim = self.ownership(rest,self.poses)
        for name,stop in self.bib_stops.items():
            if name in rest:
                points,faces,_ = rest[name]
                owned[name] |= points[faces,2].mean(axis=1)>stop
        # A sleeve encloses the upper arm and axilla even when the arm lifts.
        # Only own skin inside the rest shell, clear of neck, cuff and hem.
        skin, triangles, _ = rest[self.body]
        groups = self.labels[self.body]
        for name in self.rims:
            if name not in rest:
                continue
            if self.kinds.get(name)!="wrap" and "hem" not in self.trim.get(name,{}).values():
                continue
            points, faces, _ = rest[name]
            sleeve = np.isin(self.labels[name], (1,2))
            if not sleeve.any() or not self.rims[name].size:
                continue
            arm = np.isin(groups,(1,2))
            if not arm.any():
                continue
            high = skin[arm,2].max()
            span = high-skin[arm,2].min()
            region = (skin[:,2] > high-.42*span) & np.isin(groups,(0,1,2))
            candidate = region[triangles].all(axis=1)
            owned[self.body] |= fully_covered(
                rest[self.body],rest[name],BVHTree.FromPolygons(points,faces,all_triangles=True),
                rim_tree(points[self.rims[name]]),groups[triangles[:,0]],self.labels[name][faces[:,0]],candidate)
        raw, rims, seen = {}, {}, {}
        pairs = [(a,b) for a,b in combinations(self.order,2) if self.order[a] != self.order[b]]
        pairs = [(a,b) if self.order[a] < self.order[b] else (b,a) for a,b in pairs]
        possible = {name:~mask for name,mask in owned.items()}
        for pose, meshes in self.poses.items():
            tree = {name: BVHTree.FromPolygons(points, faces, all_triangles=True)
                    for name,(points,faces,_) in meshes.items()}
            cover = {name: np.zeros(len(faces), dtype=bool) for name,(_,faces,_) in meshes.items()}
            seen[pose] = surface_visibility(meshes, owned)
            raw[pose] = {}
            rims[pose] = {}
            labels = {name:self.labels[name][faces[:,0]] for name,(_,faces,_) in meshes.items()}
            opening = {name: rim_tree(points[self.rims[name]]) for name,(points,_,_) in meshes.items()
                       if name in self.rims}
            touched = {name: [] for name in opening}
            for low, high in pairs:
                contacts = np.asarray(tree[low].overlap(tree[high]), dtype=np.int32).reshape(-1,2)
                raw[pose][low,high] = contacts
                for col, name in enumerate((low,high)):
                    if name in opening and len(contacts):
                        touched[name].append(contacts[:,col])
                select = possible[low] & (seen[pose][low]==0) & ~cover[low]
                mode = self.trim.get(high,{}).get(low)
                if mode not in {"shaft","wrist","plate","rigid_rim"} and self.kinds.get(high) in COVERING and high in opening and select.any():
                    cover[low] |= fully_covered(meshes[low], meshes[high], tree[high], opening[high],
                                               labels[low], labels[high], select,match_parts=mode!="hem")
            for name,(points, faces, _) in meshes.items():
                rim = np.zeros(len(faces), dtype=bool)
                if touched.get(name):
                    indices = np.unique(np.concatenate(touched[name]))
                    centres = points[faces[indices]].mean(axis=1)
                    near = [opening[name].find(centre)[2] <= OPENING_MARGIN for centre in centres]
                    rim[indices] = near
                rims[pose][name] = rim | authored_rim[name]
            del tree
            possible = cover
            print(f"Stack coverage checked at {pose}",flush=True)
        # Per-pose sets are only candidates. The topology is identical in every pose.
        retain = {}
        for name in self.order:
            faces = possible[name] | owned[name]
            polygons = next(iter(self.poses.values()))[name][2]
            not_cut = np.bincount(polygons, weights=~faces)
            retain[name] = not_cut[polygons] == 0
        counts, details = {}, {}
        for pose, meshes in self.poses.items():
            shown = seen[pose]
            counts[pose] = {name:{} for name in self.order if name != self.body}
            details[pose] = {}
            for (low,high), hit in raw[pose].items():
                a,b = hit.T
                active = ~retain[low][a] & ~retain[high][b]
                visible = active & ((shown[low][a] & shown[high][b]) != 0)
                rim = active & (rims[pose][low][a] | rims[pose][high][b]) & ~visible
                counts[pose][high][low if low != self.body else "body"] = int(visible.sum()+rim.sum())
                details[pose][f"{low} / {high}"] = dict(raw=len(hit), visible=int(visible.sum()),
                                                        rim=int(rim.sum()), cut=int((~active).sum()))
        return retain, counts, details, seen

    def export(self, directory, display, drawings):
        from .strain import edge_stretch
        hidden, records, detail, seen = self.analyse()
        strain = edge_stretch(self.poses, self.body, visibility=seen)
        first = next(iter(self.poses.values()))
        cut = {}
        for obj in self.objects:
            indices = np.unique(first[obj.name][2][hidden[obj.name]])
            cut[obj.name] = len(indices)
            slots = {}
            if len(indices) and not obj.data.materials:
                obj.data.materials.append(bpy.data.materials.new("Body"))
            for index in indices:
                face = obj.data.polygons[index]
                original = face.material_index
                if original not in slots:
                    material = obj.data.materials[original]
                    replacement = material.copy() if material else bpy.data.materials.new("Surface")
                    replacement.name = COVERED_MATERIAL + replacement.name
                    slots[original] = len(obj.data.materials)
                    obj.data.materials.append(replacement)
                face.material_index = slots[original]
            obj.data.update()
        # Mark the skirt once in rest space. Sleeves can project over trousers.
        hems = {}
        for high, rules in self.trim.items():
            for low, mode in rules.items():
                if mode == "hem" and low in first and high in first:
                    upper, faces, _ = first[high]
                    faces = faces[~hidden[high]]
                    hems[high] = ((np.isin(self.labels[high][faces], [0,3,4]).sum(axis=1)>=2)
                                  & (upper[faces,2].min(axis=1)<=first[low][0][:,2].max()))
        # Use the proof mesh vertex order, including untrimmed eyes and mouth.
        checks = dict(rest_points=np.concatenate([
            first[o.name][0] if o.name in first else np.zeros((len(o.data.vertices),3)) for o in display]),
            rest_labels=np.concatenate([self.labels[o.name] if o.name in first else
                                        np.full(len(o.data.vertices),-1) for o in display]))
        for high, rules in self.trim.items():
            for mode in set(rules.values()) & {"shaft","wrist"}:
                points,faces,_ = first[high]
                rim = self.rims[high]
                axis,lo,hi,regions = tuck_span(points,rim,self.trim_axes.get(high,(0.,1.,0.)),mode)
                checks["span_"+high] = np.r_[axis,lo,hi,regions]
                tri = points[faces[~hidden[high]]]
                delta = tri.mean(axis=1)-points[rim].mean(axis=0)
                radial = delta-(delta@axis)[:,None]*axis
                normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
                checks["rim_"+high] = ((normal*radial).sum(axis=1)>0) & ((tri@axis).max(axis=1)>hi)
        np.savez(directory/"tuck-check.npz",**checks)
        for pose, file in drawings.items():
            with np.load(directory/(file+".npz")) as saved:
                data = dict(saved)
            visible = np.concatenate([~hidden[obj.name] if obj.name in hidden else
                                      np.ones(len(obj.data.loop_triangles), dtype=bool) for obj in display])
            for field in ("faces", "face_owner", "face_uv", "native_face_owner", "figure_light", "piece_ids"):
                if field in data:
                    data[field] = data[field][visible]
            if "piece_ids" in data:
                data["hem_faces"] = np.zeros(len(data["faces"]), bool)
                for high, mask in hems.items():
                    index = data["piece_names"].tolist().index(high)
                    data["hem_faces"][data["piece_ids"] == index] = mask
            np.savez(directory/(file+".npz"), **data)
        (directory/"stack.json").write_text(json.dumps(dict(opening_margin_mm=25, distal_tuck_margin_mm=8,plate_margin_mm=round(1000*PLATE_MARGIN),
                                                              cut_faces=cut,edge_stretch=strain,contacts=detail), indent=2)+"\n")
        return records, cut[self.body]
