"""Bind fitted objects once and check collisions in the requested poses."""
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector, geometry
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from capabilities.charfit.scene import bind
from deformation_scene import surface
from capabilities.objectfit.binding import bind_inpainted, precise_anchor, tree


def shoulder_mounts(rig, sides):
    """Make a chest-carried joint that takes half the upper arm's local turn."""
    if not sides:
        return {}
    from capabilities.objectfit.regions import shoulder_bones

    heights = {bone.name:bone.head_local.z for bone in rig.data.bones}
    parents = {bone.name:bone.parent.name for bone in rig.data.bones if bone.parent}
    placements = {side:shoulder_bones(heights,parents,side) for side in sorted(set(sides))}
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    mounts = {}
    try:
        for side,(chest,arm) in placements.items():
            upper = rig.data.edit_bones[arm]
            joint = rig.data.edit_bones.new(f"Objectfit shoulder {side}")
            joint.parent = rig.data.edit_bones[chest]
            joint.matrix = upper.matrix.copy()
            joint.length = max(.03,upper.length*.3)
            mounts[side] = joint.name
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    for side,name in mounts.items():
        constraint = rig.pose.bones[name].constraints.new("COPY_ROTATION")
        constraint.target = rig
        constraint.subtarget = placements[side][1]
        constraint.target_space = "LOCAL"
        constraint.owner_space = "LOCAL"
        constraint.influence = .5
    return mounts


def press_authored(mesh, samples):
    """Apply the bind-space press to the base and each authored shape key."""
    index = KDTree(len(samples))
    for point_index,point in enumerate(samples[:,:3]):
        index.insert(point,point_index)
    index.balance()
    matrix = np.asarray(mesh.matrix_world)
    values = np.empty(len(mesh.data.vertices)*3,np.float32)
    mesh.data.vertices.foreach_get("co",values)
    points = values.reshape(-1,3).copy()
    world = points@matrix[:3,:3].T+matrix[:3,3]
    glb = world[:,[0,2,1]]*[1,1,-1]
    matches = [index.find(point)[1:] for point in glb]
    ids = np.fromiter((match[0] for match in matches),dtype=int,count=len(points))
    if any(match[1]>2.5e-5 for match in matches):
        raise ValueError(f"{mesh.name}: the pressed mesh differs from its authored bind shape")
    delta = samples[ids,3:]-samples[ids,:3]
    movement = (delta[:,[0,2,1]]*[1,-1,1])@np.linalg.inv(matrix[:3,:3]).T
    moved = np.asarray(points+movement,dtype=np.float32)
    mesh.data.vertices.foreach_set("co",moved.ravel())
    blocks = mesh.data.shape_keys.key_blocks if mesh.data.shape_keys else ()
    for block in blocks:
        block.data.foreach_get("co",values)
        coordinates = np.asarray(values.reshape(-1,3)+movement,dtype=np.float32)
        block.data.foreach_set("co",coordinates.ravel())
    mesh.data.update()


def native_accessory(scene, name, path, samples):
    """Reposition the original GLB geometry under its original UVs and materials."""
    prior = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    imported = set(bpy.data.objects)-prior
    bpy.context.window.scene = scene
    solids = [obj for obj in imported if obj.type=="MESH" and obj.data.polygons]
    if not solids:
        raise ValueError(f"{name}: the painted source contains no surface")
    locations = KDTree(len(samples))
    for i, point in enumerate(samples[:,:3]):
        locations.insert(point,i)
    locations.balance()
    coordinates = np.c_[samples[:,:3],np.ones(len(samples))]
    change = np.linalg.lstsq(coordinates,samples[:,3:],rcond=None)[0]
    reflected = np.linalg.det(change[:3])<0.
    bpy.ops.object.select_all(action="DESELECT")
    for obj in solids:
        if obj.name not in scene.objects:
            scene.collection.objects.link(obj)
        world = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = world
        inverse = world.inverted()
        for vertex in obj.data.vertices:
            a,b,c = world@vertex.co
            _,i,distance = locations.find((a,c,-b))
            if distance>.000025:
                raise ValueError(f"{name}: the native texture mesh differs from its fit")
            x,y,z = samples[i,3:]
            vertex.co = inverse@Vector((x,-z,y))
        if reflected:
            obj.data.flip_normals()
        obj.select_set(True)
    for obj in imported-set(solids):
        bpy.data.objects.remove(obj,do_unlink=True)
    result = solids[0]
    bpy.context.view_layer.objects.active = result
    if len(solids)>1:
        bpy.ops.object.join()
    if result.data.has_custom_normals:
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    result.name = name
    result.data.update()
    return result


def fit_shaft_seams(garments, job, shells):
    from capabilities.objectfit.stack_scene import labels_of
    from capabilities.objectfit.tuck import SHAFT_TUCK, shaft_hem, shaft_tuck

    profiles = job.get("shaft_profiles",{})
    for garment in garments:
        targets = []
        for upper,profile in profiles.items():
            mode = job["trim"].get(upper,{}).get(garment.name)
            if mode in {"shaft","wrist"}:
                targets.append({**profile,"mode":mode})
        if not targets:
            continue
        matrix = garment.matrix_world
        points = np.asarray([matrix@v.co for v in garment.data.vertices])[:,[0,2,1]]*[1,1,-1]
        labels = labels_of(garment)
        adjusted = points
        if garment in shells:
            for profile in targets:
                if profile["mode"]=="shaft":
                    adjusted = shaft_hem(adjusted,labels,np.asarray(shells[garment]),profile)
        adjusted = shaft_tuck(adjusted,targets,labels=labels)
        if not np.any(np.linalg.norm(adjusted-points,axis=1)>.00001):
            continue
        if garment.data.shape_keys is None:
            garment.shape_key_add(name="Basis")
        tucked = garment.shape_key_add(name=SHAFT_TUCK,from_mix=False)
        inverse = matrix.inverted()
        for value,(x,y,z) in zip(tucked.data,adjusted):
            value.co = inverse@Vector((x,-z,y))
        tucked.value = 1.


def bone_pose(rig, bone, rotation, shift):
    basis=rig.matrix_world.to_3x3() @ bone.bone.matrix_local.to_3x3()
    to_blender=Matrix(((1,0,0),(0,0,-1),(0,1,0)))
    transform=basis.inverted() @ to_blender
    turn=Euler([math.radians(v) for v in rotation],"XYZ").to_matrix()
    bone.rotation_mode="QUATERNION"
    bone.rotation_quaternion=(transform @ turn @ transform.inverted()).to_quaternion()
    bone.location=transform @ Vector(shift)


def evaluated_tree(obj):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        return BVHTree.FromPolygons([evaluated.matrix_world @ v.co for v in mesh.vertices],
                                    [p.vertices[:] for p in mesh.loop_triangles], all_triangles=True)
    finally:
        evaluated.to_mesh_clear()


def outward_ray(tree, point, direction, maximum):
    hit, normal, _, travelled = tree.ray_cast(point,direction,maximum)
    if hit is not None and direction.dot(normal) < 0:
        # For a closed lining the first ray hit is the inner face.
        hit, normal, _, _ = tree.ray_cast(hit + direction.normalized()*.00005,direction,maximum-travelled)
    return hit,normal


def covered_faces(body, shells, trees):
    if not shells:
        return set()
    evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        matrix = evaluated.matrix_world
        normal_matrix = matrix.to_3x3().inverted().transposed()
        rims = {}
        for obj, indices in shells.items():
            if indices:
                current = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                rims[obj] = tree([current.matrix_world @ current.data.vertices[i].co for i in indices])
        hidden = set()
        for face in mesh.polygons:
            point = matrix @ face.center
            radius = max((matrix @ mesh.vertices[i].co - point).length for i in face.vertices)
            normal = (normal_matrix @ face.normal).normalized()
            sideways = normal.cross(Vector((0, 0, 1)))
            if sideways.length < .1:
                sideways = normal.cross(Vector((0, 1, 0)))
            spread = .22 * sideways.normalized()
            for obj, rim in rims.items():
                exterior = trees[obj.name]
                near, orientation, _, distance = exterior.find_nearest(point, .065)
                if near is None or rim.find(near)[2] < .018 + radius:
                    continue
                rays = [outward_ray(exterior, point, normal + i*spread, .085) for i in (-1,0,1)]
                if all(hit is not None and normal.dot(surface_normal) > .2 and rim.find(hit)[2] > .014 + radius
                       and (hit-point).dot(normal) > .003 for hit, surface_normal in rays):
                    hidden.add(face.index)
                    break
        return hidden
    finally:
        evaluated.to_mesh_clear()


def snapshot(body, objects, order, shells):
    bpy.context.view_layer.update()
    base = evaluated_tree(body)
    objects_tree = {obj.name: evaluated_tree(obj) for obj in objects}
    hidden = covered_faces(body, shells, objects_tree)
    result = {}
    for obj in objects:
        this = objects_tree[obj.name]
        hits = {"body": sum(face not in hidden for face, _ in base.overlap(this))}
        for other in objects:
            if order[other.name] < order[obj.name]:
                hits[other.name] = len(objects_tree[other.name].overlap(this))
        result[obj.name] = hits
    return result, hidden


def export_body_cover(body, masks):
    """Hide only faces fully covered in every study pose, retaining all morph data."""
    common = set.intersection(*masks.values()) if masks else set()
    if not common:
        return 0
    mesh = body.data
    if not mesh.materials:
        # Keep an explicit visible material in the first slot.
        mesh.materials.append(bpy.data.materials.new("Body"))
    material = bpy.data.materials.new("Covered skin")
    material.use_nodes = True
    material.diffuse_color = (0., 0., 0., 0.)
    material.surface_render_method = "DITHERED"
    material.node_tree.nodes.get("Principled BSDF").inputs["Alpha"].default_value = 0.
    index = len(mesh.materials)
    mesh.materials.append(material)
    for face in common:
        mesh.polygons[face].material_index = index
    mesh.update()
    return len(common)


def native_swatches(directory, garments, names, tone):
    textures = {}
    images = {}
    owners = {}
    slots = {}
    for obj in garments:
        if obj.name not in names and obj.name not in tone:
            continue
        for material in obj.data.materials:
            image = base_colour_image(material)
            if image is None:
                continue
            key = (obj.name if obj.name in tone else None, image.name)
            if key not in images:
                index = len(images)+1
                images[key] = index
                width,height = image.size
                pixels = np.empty(width*height*4,dtype=np.float32)
                image.pixels.foreach_get(pixels)
                rgba = (pixels.reshape(height,width,4)[::-1]*255).round().clip(0,255).astype(np.uint8)
                np.save(directory/f"native-colour-{index:03}.npy",rgba[:,:,:3])
                if obj.name in tone and (rgba[:,:,3] < 255).any():
                    np.save(directory/f"tone-alpha-{index:03}.npy",rgba[:,:,3])
            index = images[key]
            textures[obj.name,material.name] = index
            if obj.name in tone:
                owners[index] = obj.name
                slots.setdefault(index, []).append((obj,material))
    return textures, owners, slots


def correct_tone(directory, job, snapshot, owners, slots, textures):
    if owners:
        (directory/"tone-owners.json").write_text(json.dumps(owners))
        subprocess.run([job["tone_python"],str(Path(__file__).with_name("tone.py")),
                        str(directory),str(directory/(snapshot+".npz"))],check=True)
    for index, targets in slots.items():
        path = directory/f"tone-colour-{index:03}.png"
        if not path.is_file():
            continue
        image = bpy.data.images.load(str(path))
        try:
            image.pack()
        except RuntimeError:
            bpy.data.images.remove(image)
            raise
        width,height = image.size
        pixels = np.empty(width*height*4,dtype=np.float32)
        image.pixels.foreach_get(pixels)
        np.save(directory/f"native-colour-{index:03}.npy",
                (pixels.reshape(height,width,4)[::-1,:,:3]*255).round().clip(0,255).astype(np.uint8))
        replaced = {}
        for obj,material in targets:
            key = (obj.name,material.name)
            if key in replaced:
                continue
            updated = material.copy()
            shader = next(node for node in updated.node_tree.nodes if node.type=="BSDF_PRINCIPLED")
            shader.inputs["Base Color"].links[0].from_node.image = image
            for slot in obj.material_slots:
                if slot.material == material:
                    slot.material = updated
            textures[obj.name,updated.name] = textures.pop(key)
            replaced[key] = updated


def base_colour_image(material):
    if not material or not material.node_tree:
        return None
    shader = next((node for node in material.node_tree.nodes if node.type=="BSDF_PRINCIPLED"),None)
    if shader and shader.inputs["Base Color"].is_linked:
        node = shader.inputs["Base Color"].links[0].from_node
        if node.type=="TEX_IMAGE":
            return node.image
    return None


def pose_geometry(directory, key, objects, body, hidden, opening_faces, native_textures=None, captured=None, figure_light=(), unlit_hair=()):
    from capabilities.objectfit.stack_scene import bulk
    points, faces, colors = [], [], []
    checked = list(opening_faces)
    owners, coordinates, caps, cap_owners = [], [], [], []
    native_owners = []
    page_owners = []
    piece_names, piece_ids = [], []
    body_facets = np.empty((0,3),dtype=int)
    offset = 0
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for ob in objects:
        evaluated = ob.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            # Collision capture just evaluated this exact pose. The other
            # rig meshes (eyes, teeth) still need their own geometry.
            if captured and ob.name in captured:
                positions, indices, _ = captured[ob.name]
            else:
                positions = np.asarray([evaluated.matrix_world @ v.co for v in mesh.vertices])
                indices = bulk(mesh.loop_triangles,"vertices",3)
            points.append(positions[:, [0, 2, 1]] * [1, 1, -1])
            triangles = indices.astype(int)+offset
            shown = np.asarray([t.polygon_index not in hidden for t in mesh.loop_triangles]) if ob is body else slice(None)
            faces.append(triangles[shown])
            piece_names.append("skin" if ob is body else ob.name)
            piece_ids.append(np.full(len(faces[-1]),len(piece_names),dtype=np.uint16))
            if figure_light:
                mode = 2 if ob.name in unlit_hair else int(ob.name in figure_light)
                page_owners.append(np.full(len(faces[-1]),mode,dtype=np.uint8))
            native_ids = {}
            if native_textures:
                native_ids = {i:native_textures.get((ob.name,material.name),0)
                              for i,material in enumerate(mesh.materials) if material is not None}
                indices = np.fromiter((native_ids.get(t.material_index,0) for t in mesh.loop_triangles),
                                      np.int16,count=len(triangles))
                native_owners.append(indices[shown])
            if checked or native_textures:
                if ob is body:
                    body_facets = triangles
                owner = checked.index(ob.name)+1 if ob.name in checked else 0
                owners.append(np.full(len(faces[-1]),owner,dtype=np.int16))
                if owner:
                    triangles_cap = opening_faces[ob.name]+offset
                    caps.append(triangles_cap)
                    cap_owners.append(np.full(len(triangles_cap),owner,dtype=np.int16))
                uv = mesh.uv_layers.active if owner or any(native_ids.values()) else None
                if uv:
                    uv_data = bulk(uv.data,"uv",2,np.float32).astype(float)
                    coords = uv_data[bulk(mesh.loop_triangles,"loops",3)]
                else:
                    coords = np.zeros((len(triangles),3,2))
                coordinates.append(coords[shown])
            colors.append(pose_colors(mesh))
            offset += len(positions)
        finally:
            evaluated.to_mesh_clear()
    extra = dict(body_faces=body_facets, face_owner=np.concatenate(owners),
                 face_uv=np.vstack(coordinates), wrap_names=np.asarray(checked),
                 opening_faces=np.vstack(caps), opening_owners=np.concatenate(cap_owners)) if checked else {}
    if native_textures:
        extra["face_uv"] = np.vstack(coordinates)
        extra["native_face_owner"] = np.concatenate(native_owners)
    extra["piece_names"] = np.asarray(["background", *piece_names])
    extra["piece_ids"] = np.concatenate(piece_ids)
    if page_owners:
        extra["figure_light"] = np.concatenate(page_owners)
    np.savez(directory / (key+".npz"), points=np.vstack(points), faces=np.vstack(faces), colors=np.vstack(colors), **extra)


def pose_colors(mesh):
    from capabilities.objectfit.stack_scene import bulk
    attr = mesh.color_attributes.active_color
    if attr is None:
        uv = mesh.uv_layers.active
        if not mesh.materials:
            return np.broadcast_to([166,158,146,255], (len(mesh.vertices),4))
        defaults = np.broadcast_to([.65,.62,.57,1.],(len(mesh.loops),4)).copy()
        materials = np.empty(len(mesh.polygons),dtype=np.int32)
        mesh.polygons.foreach_get("material_index",materials)
        if len(mesh.loops)==3*len(materials):
            corner_material = materials.repeat(3)
        else:
            corner_material = materials.repeat([p.loop_total for p in mesh.polygons])
        coords = bulk(uv.data,"uv",2,np.float32).astype(float) if uv else None
        for index, material in enumerate(mesh.materials):
            if material is None:
                continue
            entries = corner_material == index
            if not entries.any():
                continue
            shader = next((node for node in material.node_tree.nodes if node.type=="BSDF_PRINCIPLED"),None) if material.node_tree else None
            if shader is None:
                defaults[entries] = material.diffuse_color
                continue
            base = shader.inputs["Base Color"]
            linked = base.links[0].from_node if base.is_linked else None
            if coords is not None and linked and linked.type=="TEX_IMAGE" and linked.image:
                texture = linked.image
                width,height = texture.size
                pixels = np.empty(width*height*4,dtype=np.float32)
                texture.pixels.foreach_get(pixels)
                xy = coords[entries]*[width-1,height-1]
                ix,iy = np.rint(xy).astype(int).T
                defaults[entries] = pixels.reshape(height,width,4)[iy.clip(0,height-1),ix.clip(0,width-1)]
            else:
                rgba = np.asarray(base.default_value)
                defaults[entries,:3] = np.where(rgba[:3]<=.0031308, rgba[:3]*12.92,
                                                 1.055*rgba[:3]**(1/2.4)-.055)
                defaults[entries,3] = shader.inputs["Alpha"].default_value
        rgba = defaults
        corner = True
    else:
        rgba = np.empty(len(attr.data)*4,dtype=np.float32)
        attr.data.foreach_get("color_srgb",rgba)
        rgba = rgba.reshape(-1,4)
        corner = attr.domain == "CORNER"
    if corner:
        vertex = bulk(mesh.loops, "vertex_index")
        rgb = np.zeros((len(mesh.vertices),4))
        np.add.at(rgb,vertex,rgba)
        rgba = rgb/np.maximum(1.,np.bincount(vertex,minlength=len(rgb)))[:,None]
    return np.rint(np.clip(rgba,0.,1.)*255).astype(np.uint8)


def bind_skin_shell(obj, body, rig, limit, samples):
    """Bind to the visible skin, or to a blend of skin points under a skirt."""
    positions = samples[:, :3][:,[0,2,1]] * [1,-1,1]
    if samples.shape[1] == 6:
        anchors = samples[:,None,3:][:,:,[0,2,1]] * [1,-1,1]
        amounts = np.ones((len(samples),1))
    else:
        values = samples[:,3:].reshape(len(samples),-1,4)
        anchors = values[:,:,[0,2,1]] * [1,-1,1]
        amounts = values[:,:,3]
    index = KDTree(len(positions))
    for i, point in enumerate(positions):
        index.insert(point, i)
    index.balance()
    points, faces, tree = surface([body])
    names = [group.name for group in body.vertex_groups]
    rows, donor_faces, barycentrics = [], [], []
    for vertex in obj.data.vertices:
        _, i, shift = index.find(obj.matrix_world @ vertex.co)
        if shift > 1e-6:
            raise ValueError(f"{obj.name}: export moved a close-shell anchor")
        total_vertices, total_weights = [], []
        for anchor, amount in zip(anchors[i],amounts[i]):
            if not amount:
                total_vertices.extend((0,0,0))
                total_weights.extend((0.,0.,0.))
                continue
            hit, _, face, error = tree.find_nearest(Vector(anchor))
            if hit is None or error > 2e-6:
                retry = precise_anchor(anchor, tree, points, faces, 2e-6)
                if retry is None:
                    raise ValueError(f"{obj.name}: a close-shell anchor is off the base skin")
                tri, bary = retry
            else:
                tri = faces[face]
                bary = geometry.barycentric_transform(hit, *(points[v] for v in tri),
                                                      Vector((1,0,0)), Vector((0,1,0)), Vector((0,0,1)))
            total_vertices.extend(tri)
            total_weights.extend(amount*np.asarray(bary))
        donor_faces.append(total_vertices)
        barycentrics.append(total_weights)
        totals = defaultdict(float)
        for v, fraction in zip(total_vertices,total_weights):
            if fraction <= 0:
                continue
            for group in body.data.vertices[v].groups:
                totals[names[group.group]] += max(0., fraction)*group.weight
        rows.append(sorted(((value, name) for name,value in totals.items() if value > 0), reverse=True)[:limit])
    bind(obj, body, rig, limit, rows=rows)
    source = body.data.shape_keys
    if not source:
        return []
    basis = obj.shape_key_add(name="Basis", from_mix=False)
    transform = np.asarray(obj.matrix_world.to_3x3().inverted() @ body.matrix_world.to_3x3())
    neutral = np.empty(len(basis.data)*3,dtype=np.float32)
    basis.data.foreach_get("co",neutral)
    donor = np.empty(len(source.reference_key.data)*3,dtype=np.float32)
    source.reference_key.data.foreach_get("co",donor)
    indices, weights = np.asarray(donor_faces), np.asarray(barycentrics)
    transfer = []
    for shape in source.key_blocks:
        if shape == source.reference_key:
            continue
        new = obj.shape_key_add(name=shape.name, from_mix=False)
        coordinates = np.empty_like(donor)
        shape.data.foreach_get("co",coordinates)
        deltas = (coordinates-donor).reshape(-1,3) @ transform.T
        inherited = neutral.reshape(-1,3) + np.einsum("ni,nij->nj",weights,deltas[indices])
        new.data.foreach_set("co",inherited.astype(np.float32).ravel())
        new.value = shape.value
        transfer.append(shape.name)
    follow_shape_action(obj, source)
    return transfer


def follow_shape_action(obj, source):
    if source.animation_data is not None:
        old = source.animation_data
        new = obj.data.shape_keys.animation_data_create()
        new.action = old.action
        if old.action:
            new.action_slot = old.action_slot
        for track in old.nla_tracks:
            target = new.nla_tracks.new()
            target.name, target.mute = track.name, track.mute
            for strip in track.strips:
                if not strip.action:
                    continue
                copied = target.strips.new(strip.name, int(strip.frame_start), strip.action)
                copied.action_slot = strip.action_slot
                copied.action_frame_start = strip.action_frame_start
                copied.action_frame_end = strip.action_frame_end
                copied.frame_start, copied.frame_end = strip.frame_start, strip.frame_end
                copied.blend_type, copied.influence = strip.blend_type, strip.influence

def bind_long_hair(obj, body, rig, limit, samples, names):
    lookup = KDTree(len(samples))
    for i, position in enumerate(samples[:,[0,2,1]]*[1,-1,1]):
        lookup.insert(position,i)
    lookup.balance()
    rows = []
    for vertex in obj.data.vertices:
        _,index,delta = lookup.find(obj.matrix_world@vertex.co)
        if delta > 1e-6:
            raise ValueError(f"{obj.name}: export moved a long-hair weight point")
        row = [(float(w),name) for w,name in zip(samples[index,3:],names) if w>0.]
        rows.append(sorted(row,reverse=True)[:limit])
    bind(obj,body,rig,limit,rows=rows)


def bind_band(obj, donors, rig, limit, pin=None, trunk=False):
    points, faces, tree = surface(donors)
    influences = [tuple((donor.vertex_groups[g.group].name,g.weight) for g in v.groups)
                  for donor in donors for v in donor.data.vertices]
    if trunk:
        from capabilities.objectfit.stack_scene import labels_of

        labels = np.concatenate([labels_of(donor) for donor in donors])
        indices = np.asarray(faces, dtype=int)
        keep = (labels[indices] == 0).all(axis=1)
        if not keep.any():
            raise ValueError(f"{obj.name}: no trunk faces to bind the band")
        faces = [face for face, use in zip(faces, keep) if use]
        tree = BVHTree.FromPolygons(points, faces, all_triangles=True)
    rows = []
    samples = [pin] if pin is not None else [obj.matrix_world @ v.co for v in obj.data.vertices]
    for sample in samples:
        hit, _, index, _ = tree.find_nearest(sample)
        tri = faces[index]
        bary = geometry.barycentric_transform(hit, *(points[v] for v in tri),
                                              Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
        totals = defaultdict(float)
        for vertex, portion in zip(tri,bary):
            for name,value in influences[vertex]:
                totals[name] += max(0.,portion)*value
        ordered = sorted(((value,name) for name,value in totals.items() if value>0),reverse=True)
        rows.append(ordered[:(1 if pin is not None else limit)])
    if pin is not None:
        rows *= len(obj.data.vertices)
    bind(obj,body=donors[0],rig=rig,limit=limit,rows=rows)


def follow_mantle(obj, mantle, limit):
    """Transfer the mantle's actual joint blend to the leather lying on it."""
    points, faces, tree = mantle
    for vertex in obj.data.vertices:
        sample = obj.matrix_world @ vertex.co
        hit, _, index, distance = tree.find_nearest(sample, .04)
        if hit is None:
            continue
        # Fade back to the fitted band over the last 25 mm off the support.
        amount = min(1., (.04-distance)/.025)
        triangle, donors = faces[index]
        bary = geometry.barycentric_transform(hit, *(points[i] for i in triangle),
                                              Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
        weights = defaultdict(float)
        for group in vertex.groups:
            weights[obj.vertex_groups[group.group].name] += (1-amount)*group.weight
        for donor, fraction in zip(donors, bary):
            for name, value in donor:
                weights[name] += amount*max(0., fraction)*value
        best = sorted(weights.items(), key=lambda pair: -pair[1])[:limit]
        total = sum(value for _, value in best)
        if total <= 0:
            continue
        for group in [g.group for g in vertex.groups]:
            obj.vertex_groups[group].remove([vertex.index])
        for name, value in best:
            if value > 0:
                group = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
                group.add([vertex.index], value/total, "REPLACE")


def blend_armholes(obj, limit):
    """Smooth upper-arm donor changes on the continuous wrap, including UV splits."""
    from capabilities.objectfit.regions import JointNames, joint_regions
    from capabilities.objectfit.armhole import blend
    rig = obj.find_armature()
    parents = {bone.name:bone.parent.name for bone in rig.data.bones if bone.parent}
    names = JointNames([group.name for group in obj.vertex_groups],parents)
    regions = joint_regions(names)
    arms = [i for i,r in enumerate(regions) if r.role=="upper_arm"]
    if not arms:
        return
    active = {g.group for v in obj.data.vertices for g in v.groups if g.weight>0}
    if not active.intersection(arms):
        return
    slots = sorted(active)
    index = {j:i for i,j in enumerate(slots)}
    points = np.asarray([obj.matrix_world @ v.co for v in obj.data.vertices])
    weights = np.zeros((len(points),len(slots)),np.float32)
    for v in obj.data.vertices:
        for g in v.groups:
            if g.weight>0:
                weights[v.index,index[g.group]]=g.weight
    for i, row in blend(points,weights,[index[j] for j in arms if j in index],limit):
        for g in np.flatnonzero(weights[i]):
            obj.vertex_groups[slots[g]].remove([int(i)])
        for g in np.flatnonzero(row):
            obj.vertex_groups[slots[g]].add([int(i)],float(row[g]),"REPLACE")


def mantle_surface(objects):
    points, faces, tree = surface(objects)
    donors = [tuple((obj.vertex_groups[g.group].name,g.weight) for g in vertex.groups)
              for obj in objects for vertex in obj.data.vertices]
    return points, [(face, [donors[i] for i in face]) for face in faces], tree


def band_vertices(obj, rail):
    location = KDTree(len(obj.data.vertices))
    for v in obj.data.vertices:
        location.insert(obj.matrix_world @ v.co,v.index)
    location.balance()
    matches = [location.find(p) for p in rail[:, [0,2,1]]*[1,-1,1]]
    if any(error>.00025 for _,_,error in matches):
        raise ValueError(f"{obj.name}: export moved a band centreline sample")
    return [index for _,index,_ in matches]


def measured_band_lengths(rails, garments, closed):
    report = {}
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in garments:
        if obj.name not in rails:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            points = np.asarray([evaluated.matrix_world @ mesh.vertices[i].co for i in rails[obj.name]])
        finally:
            evaluated.to_mesh_clear()
        if closed[obj.name]:
            points = np.vstack((points,points[0]))
        report[obj.name] = np.linalg.norm(np.diff(points,axis=0),axis=1)
    return report


def measure_skin_clearance(directory):
    """Sample the first opposing surface for every skin vertex in each study pose."""
    job = json.loads((directory/"clearance-input.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=job["base"])
    scene = bpy.context.scene
    body = next(ob for ob in scene.objects if ob.type=="MESH" and ob.find_armature()
                and (job["body"] in (ob.name,ob.data.name)
                     or ob.parent and ob.parent.name==job["body"]))
    rig = body.find_armature()
    shapes = body.data.shape_keys
    blocks = [rig] + ([shapes] if shapes else [])
    states = [(data,data.action,data.action_slot) for block in blocks
              if (data := block.animation_data) is not None]
    tracks = [track for data,_,_ in states for track in data.nla_tracks]
    for track in tracks:
        track.mute = True
    positions, distances = [], []
    poses = list(job["poses"].values())
    if not poses:
        for action in {action for _,action,_ in states if action}:
            first,last = action.frame_range
            poses.extend({"clip":action.name,"frame":frame} for frame in (first,(first+last)/2,last))
    for settings in ({}, *poses):
        for data,_,_ in states:
            data.action = None
        for track in tracks:
            track.mute = True
        for bone in rig.pose.bones:
            bone.matrix_basis.identity()
        if shapes:
            for shape in list(shapes.key_blocks)[1:]:
                shape.value = 0.
        if "clip" in settings:
            clip = settings["clip"]
            selected = [(data,action,slot) for data,action,slot in states if action and action.name==clip]
            if not selected:
                matching = [track for track in tracks if track.name==clip]
                if not matching:
                    raise ValueError(f"The skin clearance study could not find clip {clip}")
                for track in matching:
                    track.mute = False
            for data,action,slot in selected:
                data.action = action
                data.action_slot = slot
            frame = settings["frame"]
            scene.frame_set(math.floor(frame),subframe=frame%1)
        else:
            for name, rotation in settings.get("joints",{}).items():
                bone = rig.pose.bones[name]
                bone.rotation_mode = "XYZ"
                bone.rotation_euler = [math.radians(v) for v in rotation]
            worlds, shifts = settings.get("world_joints",{}), settings.get("shift_m",{})
            for name in worlds.keys() | shifts.keys():
                bone_pose(rig,rig.pose.bones[name],worlds.get(name,[0,0,0]),shifts.get(name,[0,0,0]))
            for name,value in settings.get("shapes",{}).items():
                if shapes and name in shapes.key_blocks:
                    shapes.key_blocks[name].value = value
        bpy.context.view_layer.update()
        evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            points = [evaluated.matrix_world @ v.co for v in mesh.vertices]
            normal_matrix = evaluated.matrix_world.to_3x3().inverted().transposed()
            normals = [(normal_matrix @ v.normal).normalized() for v in mesh.vertices]
            tree = BVHTree.FromPolygons(points,[p.vertices[:] for p in mesh.loop_triangles],all_triangles=True)
            samples = np.full(len(points),.25)
            for i,(point,normal) in enumerate(zip(points,normals)):
                travelled = .0002
                for _ in range(10):
                    if travelled >= .25:
                        break
                    hit, facing, _, distance = tree.ray_cast(point+normal*travelled,normal,.25-travelled)
                    if hit is None:
                        break
                    travelled += distance
                    if travelled > .00035 and normal.dot(facing) < -.12:
                        samples[i] = travelled
                        break
                    travelled += .0002
            positions.append(np.asarray(points)[:,[0,2,1]]*[1,1,-1])
            distances.append(samples)
        finally:
            evaluated.to_mesh_clear()
    np.savez(directory/"skin-clearance.npz",points=positions[0],distances=np.asarray(distances))


def main(directory):
    job = json.loads((directory / "binding.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=job["base"])
    scene = bpy.context.scene
    original = set(scene.objects)
    donors = [ob for ob in original if ob.type == "MESH" and ob.find_armature()
              and (not job.get("body") or ob.name == job["body"]
                   or ob.data.name == job["body"] or ob.parent and ob.parent.name == job["body"])]
    if len(donors) != 1:
        raise ValueError("Supply one skinned base mesh or select its node with body")
    body = donors[0]
    if job.get("scalp_paint"):
        image = bpy.data.images.load(str(directory/job["scalp_paint"]))
        image.pack()
        for slot in body.material_slots:
            material = slot.material
            if base_colour_image(material) is not None:
                updated = material.copy()
                shader = next(node for node in updated.node_tree.nodes if node.type=="BSDF_PRINCIPLED")
                shader.inputs["Base Color"].links[0].from_node.image = image
                slot.material = updated
    rig = body.find_armature()
    if job.get("pressed_body"):
        with np.load(directory/"pressed-body.npz") as saved:
            press_authored(body,saved["samples"])
    for other in tuple(original):
        if (other is not body and other.type=="MESH" and other.find_armature() is rig
                and {other.name.casefold(),body.name.casefold()}=={"body","dummy"}
                and len(other.data.vertices)==len(body.data.vertices)):
            original.remove(other)
            bpy.data.objects.remove(other,do_unlink=True)
    blocks = [rig, *(ob.data.shape_keys for ob in original if ob.type == "MESH" and ob.data.shape_keys)]
    states = [(data, data.action, data.action_slot) for block in blocks
              if (data := block.animation_data) is not None]
    actions = list(bpy.data.actions)
    if (directory/"placed.glb").is_file():
        bpy.ops.import_scene.gltf(filepath=str(directory / "placed.glb"))
    if job.get("native"):
        with np.load(directory/"native-placement.npz") as samples:
            for name,path in job["native"].items():
                native_accessory(scene,name,path,samples[name])
    for name,path in job.get("authored",{}).items():
        current = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=path)
        imported = set(bpy.data.objects)-current
        # A fitted panel may supply its skin via the matching anchor file.
        # Keep the native atlas and let bind_skin_shell install the armature.
        if name in job.get("skin_shells", []):
            panels = [obj for obj in imported if obj.type == "MESH" and len(obj.data.polygons)]
            if len(panels) == 1 and panels[0].find_armature() is None:
                panels[0].name = name
                if panels[0].name not in scene.objects:
                    scene.collection.objects.link(panels[0])
                if bpy.context.window is not None:
                    bpy.context.window.scene = scene
                continue
        meshes = [obj for obj in imported if obj.type=="MESH" and len(obj.data.polygons)
                  and obj.find_armature() is not None]
        if len(meshes) != 1:
            found = ", ".join(sorted(obj.name for obj in imported))
            raise ValueError(f"{name}: expected one whole skinned garment; imported {found or 'nothing'}")
        garment = meshes[0]
        if garment.name not in scene.objects:
            scene.collection.objects.link(garment)
        if bpy.context.window is not None:
            bpy.context.window.scene = scene
        modifiers = [mod for mod in garment.modifiers if mod.type=="ARMATURE"]
        if len(modifiers) != 1 or not {g.name for g in garment.vertex_groups} <= set(rig.data.bones.keys()):
            raise ValueError(f"{name}: authored skin does not match the published rig")
        matrix = garment.matrix_world.copy()
        garment.parent = rig
        garment.matrix_world = matrix
        modifiers[0].object = rig
        garment.name = name
        if name in job.get("pressed_authored",()):
            with np.load(directory/"pressed-authored.npz") as samples:
                press_authored(garment,samples[name])
        if garment.data.shape_keys is not None and body.data.shape_keys is not None:
            follow_shape_action(garment,body.data.shape_keys)
        for obj in imported-{garment}:
            bpy.data.objects.remove(obj,do_unlink=True)
    garments = sorted((ob for ob in set(scene.objects)-original if ob.type=="MESH" and ob.data.polygons),
                      key=lambda ob: ob.name)
    if set(job["layers"]) != {ob.name for ob in garments}:
        raise ValueError("The garment node names changed between placement and binding")
    transferred = {}
    if job.get("skin_shells"):
        with np.load(directory / "skin-anchors.npz") as samples:
            for garment in garments:
                if garment.name in samples:
                    transferred[garment.name] = bind_skin_shell(garment, body, rig, job["max_influences"], samples[garment.name])
    for garment in garments:
        shapes = garment.data.shape_keys
        if (garment.name in transferred or garment.name in job.get("authored",{})) and shapes is not None and (data := shapes.animation_data) is not None:
            states.append((data,data.action,data.action_slot))
    bands = job.get("bands", {})
    buckles = job.get("buckles", {})
    rails, bound = {}, {body.name:body}
    if bands:
        with np.load(directory / "band-rails.npz") as samples:
            rails = {obj.name:band_vertices(obj,samples[obj.name]) for obj in garments if obj.name in bands}
    opening_faces = {}
    opening_file = directory / "wrap-openings.npz"
    if opening_file.is_file():
        with np.load(opening_file) as openings:
            for garment in garments:
                if garment.name in openings:
                    points = openings[garment.name]
                    indices = band_vertices(garment, points.reshape(-1, 3))
                    opening_faces[garment.name] = np.asarray(indices, dtype=int).reshape(-1, 3)
    shells = {}
    long_weights = {}
    if (directory / "hair-binding.npz").is_file():
        with np.load(directory / "hair-binding.npz") as samples:
            long_weights = dict(samples)
    if job.get("wraps"):
        with np.load(directory / "wrap-rims.npz") as samples:
            shells.update({obj:band_vertices(obj,samples[obj.name]) for obj in garments if obj.name in samples})
    shoulder_binding = job.get("shoulder_bindings",{})
    mounts = shoulder_mounts(rig,shoulder_binding.values())
    for garment in sorted(garments, key=lambda obj:job["layers"][obj.name]):
        if bone := job.get("rigid_bones",{}).get(garment.name):
            bind(garment,body,rig,1,rows=[[(1.,bone)]]*len(garment.data.vertices))
        elif side := shoulder_binding.get(garment.name):
            bind(garment,body,rig,1,rows=[[(1.,mounts[side])]]*len(garment.data.vertices))
        elif garment.name in long_weights:
            bind_long_hair(garment,body,rig,job["max_influences"],long_weights[garment.name],job["hair_bones"])
        elif garment.name in bands and garment.name not in job.get("weights",{}):
            bind_band(garment, list(bound.values()), rig, job["max_influences"],
                      trunk=garment.name in job.get("trunk_bands",[]))
        elif garment.name in job.get("surface_mounts", {}) and garment.name not in buckles:
            spec = job["surface_mounts"][garment.name]
            x,y,z = spec["point"]
            support = body if spec["support"] == "body" else bound[spec["support"]]
            bind_band(garment, [support], rig, job["max_influences"], pin=Vector((x,-z,y)))
        elif garment.name in buckles:
            spec = buckles[garment.name]
            x,y,z = spec["point"]
            bind_band(garment, [bound[spec["band"]]], rig, 1, pin=Vector((x,-z,y)))
        elif garment.name in job.get("weights", {}):
            with np.load(directory / job["weights"][garment.name]) as weights:
                bind_inpainted(garment, rig, weights)
        elif garment.name not in transferred and garment.name not in job.get("authored",{}):
            bind(garment, body, rig, job["max_influences"])
        bound[garment.name] = garment
    kinds = job.get("stack_kinds", {})
    shoulders = [obj for obj in garments if kinds.get(obj.name) == "shoulders"]
    if shoulders and bands:
        support = mantle_surface(shoulders)
        for garment in garments:
            if garment.name in bands and job["layers"][garment.name] > max(job["layers"][o.name] for o in shoulders):
                follow_mantle(garment, support, job["max_influences"])
    for garment in garments:
        if garment.name in job.get("armholes", ()):
            blend_armholes(garment, job["max_influences"])
    from capabilities.objectfit.waist_seat import fit as seat_waist
    (directory/"waist.json").write_text(json.dumps(seat_waist(garments,job)))
    fit_shaft_seams(garments,job,shells)
    (directory / "skin-morphs.json").write_text(json.dumps(transferred))
    rig.animation_data_create()
    track_state = [(track, track.mute) for data, _, _ in states for track in data.nla_tracks]
    for track, _ in track_state:
        track.mute = True
    for data, _, _ in states:
        data.action = None
    for bone in rig.pose.bones:
        bone.matrix_basis.identity()
    cut_stack = None
    if job.get("stack_kinds"):
        from capabilities.objectfit.stack_scene import CutStack

        with np.load(directory/"stack-rims.npz") as recorded:
            extra = {obj:band_vertices(obj, recorded[obj.name]) for obj in garments if obj.name in recorded}
        cut_stack = CutStack(body, garments, job["layers"], job["stack_kinds"], shells | extra,
                             job.get("trim",{}), opening_faces, job.get("camera"),job.get("trim_axes"))

    if cut_stack:
        cut_stack.bib_stops = job.get("bib_stops",{})
        if cut_stack.bib_stops:
            with np.load(directory/"plate-masks.npz") as masks:
                cut_stack.plate_masks = dict(masks)

    def check_pose(label):
        if cut_stack:
            return cut_stack.capture(label)
        return snapshot(body, garments, job["layers"], shells)

    records = {}
    masks = {}
    records["rest"], masks["rest"] = check_pose("rest")
    drawings = {"rest": "check-000"}
    rest_lengths = measured_band_lengths(rails,garments,bands)
    lengths = {}

    def measure(label):
        current = measured_band_lengths(rails,garments,bands)
        lengths[label] = {name:{"length_change_percent":round(100*abs(float(values.sum()/rest_lengths[name].sum())-1),3),
                                "segment_p95_percent":round(100*float(np.quantile(np.abs(values/np.maximum(rest_lengths[name],1e-8)-1),.95)),3)}
                          for name,values in current.items()}

    measure("rest")
    widgets = {bone.custom_shape for bone in rig.pose.bones}
    rig_meshes = [ob for ob in original if ob.type == "MESH" and ob.data.polygons
                  and ob not in widgets and not ob.hide_render and ob.visible_get()]
    display = [*sorted(rig_meshes,key=lambda ob:ob.name),*garments]
    painted = set(job.get("native",{})) | set(job.get("authored",{}))
    painted.update(key for key, kind in job.get("stack_kinds", {}).items() if kind == "band")
    # Keep UV detail even when no material was changed by the fit.
    painted.update(obj.name for obj in display)
    sleeves = {name for rules in job.get("trim",{}).values() for name,kind in rules.items() if kind=="wrist"}
    tone = job.get("tone",{})
    native_textures, tone_owners, tone_slots = native_swatches(directory,display,painted,set(tone)|sleeves)
    sleeve_slots = {key:tone_owners.pop(key) for key,name in list(tone_owners.items()) if name not in tone}
    figure_light = set(long_weights)
    unlit_hair = set(job.get("unlit_hair",()))
    figure_light.add(body.name)
    # Strand lightness was fitted to the drawing. Do not boost it again.
    unlit_hair.update(long_weights)
    shape_targets = {}
    initial_shapes = []
    for obj in display:
        if obj.data.shape_keys:
            for key in list(obj.data.shape_keys.key_blocks)[1:]:
                shape_targets.setdefault(key.name,[]).append(key)
                initial_shapes.append((key,key.value))
    pose_geometry(directory, drawings["rest"], display, body, masks["rest"], opening_faces,native_textures,
                  cut_stack.poses["rest"] if cut_stack else None, figure_light, unlit_hair)
    if sleeve_slots:
        subprocess.run([job["tone_python"],str(Path(__file__).with_name("cuff_finish.py")),
                        str(directory),str(directory/(drawings["rest"]+".npz")),json.dumps(sleeve_slots)],check=True)
    correct_tone(directory,job,drawings["rest"],tone_owners,tone_slots,native_textures)
    transition_checks = cut_stack is not None
    rest_bones = [(bone,bone.matrix_basis.copy()) for bone in rig.pose.bones] if transition_checks else []

    def current_channels():
        return ([bone.matrix_basis.copy() for bone,_ in rest_bones],
                [key.value for key,_ in initial_shapes])

    def check_halfway(label, current):
        matrices, shares = current
        try:
            for (bone,neutral), posed in zip(rest_bones,matrices):
                bone.matrix_basis = neutral.lerp(posed,.5)
            for (key,neutral), posed in zip(initial_shapes,shares):
                key.value = .5*(neutral+posed)
            cut_stack.capture(f"halfway_{label}")
        finally:
            for (bone,_), posed in zip(rest_bones,matrices):
                bone.matrix_basis = posed
            for (key,_), posed in zip(initial_shapes,shares):
                key.value = posed

    for label, settings in job.get("poses", {}).items():
        if "clip" in settings:
            clip = settings["clip"]
            selected = [(data, action, slot) for data, action, slot in states if action and action.name == clip]
            tracks = [track for track, _ in track_state if track.name == clip]
            if not selected and not tracks:
                raise ValueError(f"Pose {label} uses missing embedded clip {clip}")
            for data, action, slot in selected:
                data.action = action
                data.action_slot = slot
            if not selected:
                for track in tracks:
                    track.mute = False
            frame = settings["frame"]
            scene.frame_set(math.floor(frame), subframe=frame % 1)
            records[label], masks[label] = check_pose(label)
            measure(label)
            drawings[label] = f"check-{len(drawings):03d}"
            pose_geometry(directory, drawings[label], display, body, masks[label], opening_faces,native_textures,
                  cut_stack.poses[label] if cut_stack else None, figure_light, unlit_hair)
            halfway = current_channels() if transition_checks else None
            for data, _, _ in selected:
                data.action = None
            for track in tracks:
                track.mute = True
            if halfway is not None:
                check_halfway(label,halfway)
            continue
        for bone in rig.pose.bones:
            bone.matrix_basis.identity()
        for key,value in initial_shapes:
            key.value=value
        for name, deg in settings["joints"].items():
            bone = rig.pose.bones.get(name)
            if bone is None:
                raise ValueError(f"Pose {label} uses missing joint {name}")
            bone.rotation_mode = "XYZ"
            bone.rotation_euler = [math.radians(v) for v in deg]
        for name in settings["world_joints"].keys() | settings["shift_m"].keys():
            bone=rig.pose.bones.get(name)
            if bone is None:
                raise ValueError(f"Pose {label} uses missing joint {name}")
            bone_pose(rig,bone,settings["world_joints"].get(name,[0,0,0]),settings["shift_m"].get(name,[0,0,0]))
        for name, value in settings["shapes"].items():
            if name not in shape_targets:
                raise ValueError(f"Pose {label} uses missing face shape {name}")
            for key in shape_targets[name]:
                key.value=value
        if label=="standing" and cut_stack:
            from capabilities.objectfit.standing_cloth import hold
            initial_shapes.extend((key,0.) for key in hold(garments,rig,job))
        records[label], masks[label] = check_pose(label)
        measure(label)
        drawings[label] = f"check-{len(drawings):03d}"
        pose_geometry(directory, drawings[label], display, body, masks[label], opening_faces,native_textures,
                  cut_stack.poses[label] if cut_stack else None, figure_light, unlit_hair)
        if transition_checks:
            check_halfway(label,current_channels())
    for bone in rig.pose.bones:
        bone.matrix_basis.identity()
    for key,value in initial_shapes:
        key.value=value
    # When poses are provided, they are the reference check. Otherwise
    # check the actual clips embedded in the rig at start, middle and end.
    if not job.get("poses"):
        for action in actions:
            rig.animation_data.action = action
            start, end = action.frame_range
            middle = round((start+end)/2)
            for frame in sorted({round(start), round((start+end)/2), round(end)}):
                scene.frame_set(frame)
                key = f"{action.name}@{frame}"
                records[key], masks[key] = check_pose(key)
                measure(key)
                if frame == middle and re.fullmatch(r"[a-z0-9_-]{1,48}", action.name) and action.name not in drawings:
                    drawings[action.name] = f"check-{len(drawings):03d}"
                    pose_geometry(directory, drawings[action.name], display, body, masks[key], opening_faces,native_textures,
                  cut_stack.poses[key] if cut_stack else None, figure_light, unlit_hair)
    for data, action, slot in states:
        data.action = action
        if action:
            data.action_slot = slot
    for track, mute in track_state:
        track.mute = mute
    scene.frame_set(1)
    # Publish the pose index only after the last array has been closed.
    pending = directory / "captured.tmp"
    pending.write_text(json.dumps(drawings))
    pending.replace(directory / "captured.json")
    if cut_stack:
        records, masked_faces = cut_stack.export(directory, display, drawings)
    else:
        masked_faces = export_body_cover(body, masks)
    (directory / "body-cover-count.json").write_text(json.dumps(masked_faces))
    # Dense wraps inherit the rig's positional correctives. Avoid baking a
    # second full normal field for every copied expression on these shells.
    morph_normals = not job.get("wraps")
    bpy.ops.export_scene.gltf(filepath=str(directory / "fitted.glb"), export_format="GLB",
                              export_all_influences=True, export_attributes=True,
                              export_morph_normal=morph_normals,
                              export_animations=bool(actions), export_force_sampling=bool(mounts))
    for label, names in job["objects"].items():
        folder = directory / "objects" / label
        folder.mkdir(parents=True,exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        rig.select_set(True)
        for garment in garments:
            if garment.name in names:
                garment.select_set(True)
        bpy.ops.export_scene.gltf(filepath=str(folder/"object.glb"), export_format="GLB",
                                  use_selection=True, export_all_influences=True,
                                  export_attributes=True, export_animations=False,
                                  export_morph_normal=morph_normals)
    (directory / "band-lengths.json").write_text(json.dumps(lengths))
    (directory / "body-visibility.json").write_text(json.dumps({pose: sorted(ids) for pose, ids in masks.items()}))
    (directory / "poses.json").write_text(json.dumps(records, indent=2) + "\n")
    (directory / "pose-graphics.json").write_text(json.dumps(drawings) + "\n")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--")+1:]
    directory = Path(args[0])
    if args[1:] == ["skin-clearance"]:
        measure_skin_clearance(directory)
    else:
        main(directory)
