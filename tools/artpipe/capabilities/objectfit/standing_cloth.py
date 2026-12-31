"""Cancel thigh twist on hip-hung layers in the standing clip only."""
import numpy as np

KEY = "standing drape"


def hold(garments, rig, job):
    import bpy

    bpy.context.view_layer.update()
    hanging = {name for name,rules in job["trim"].items() if "hem" in rules.values()}
    if "standing" not in job.get("poses",{}):
        return []
    hems = {}
    for panel in garments:
        if panel.name in hanging:
            hem = min((panel.matrix_world@v.co).z for v in panel.data.vertices)
            for low,mode in job["trim"][panel.name].items():
                if mode=="hem":
                    hems[low] = min(hem,hems.get(low,hem))
    keys = []
    for obj in garments:
        kind = job["stack_kinds"].get(obj.name)
        if obj.name not in hems and obj.name not in hanging and kind not in {"band","rigid"}:
            continue
        to_rig = rig.matrix_world.inverted() @ obj.matrix_world
        changes = {}
        for group in obj.vertex_groups:
            bone = rig.pose.bones.get(group.name)
            if bone is None:
                continue
            transform = to_rig.inverted() @ bone.matrix @ bone.bone.matrix_local.inverted() @ to_rig
            diff = np.asarray(transform)-np.eye(4)
            if np.max(abs(diff)) > 1.e-5:
                changes[group.index] = diff[:3]
        if not changes:
            continue
        rows, matrices = [], []
        for v in obj.data.vertices:
            influences = [g for g in v.groups if g.group in changes and g.weight>0.]
            if influences:
                rows.append(v.index)
                total = sum(g.weight for g in v.groups)
                matrices.append(sum(g.weight*changes[g.group] for g in influences)/total)
        if not rows:
            continue
        if obj.data.shape_keys is None:
            obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name=KEY,from_mix=False)
        values = np.empty((len(key.data),3),dtype=np.float32)
        key.data.foreach_get("co",values.ravel())
        # Invert the blended skinning transform, including the active cuff
        # and shaft offsets. The rest vertices and motion clips stay intact.
        base = values.copy()
        for other in list(obj.data.shape_keys.key_blocks)[1:]:
            if other.value:
                coords = np.empty_like(values)
                other.data.foreach_get("co",coords.ravel())
                base += other.value*(coords-values)
        matrix = np.asarray(matrices)
        held = np.linalg.solve(np.eye(3)+matrix[:,:,:3],(base[rows]-matrix[:,:,3])[:,:,None])[:,:,0]
        change = held-base[rows]
        if obj.name in hems:
            vertical = np.asarray(obj.matrix_world)[2]
            height = base[rows]@vertical[:3]+vertical[3]
            change *= hip_share(height,hems[obj.name])[:,None]
        values[rows] += change
        key.data.foreach_set("co",values.ravel())
        key.value = 1.
        keys.append(key)
    return keys


def hip_share(height, hem):
    """Hold the upper leg cloth inside the skirt and release it below the hem."""
    t = np.clip((height-hem+.16)/.15,0.,1.)
    return t*t*(3.-2.*t)
