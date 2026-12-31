"""Role names for biped skeletons, shared by Blender steps and plain glTF steps."""
import re
from types import SimpleNamespace


def canonical(name):
    # Common BVH/Mixamo, Blender and KayKit bone names.
    key = re.sub("[^a-z0-9]", "", name.lower().split(":")[-1])
    key = key.removeprefix("mixamorig").removeprefix("def")
    side = ""
    for word, letter in (("left", "l"), ("right", "r")):
        if key.startswith(word) or key.endswith(word):
            key, side = key.removeprefix(word).removesuffix(word), letter
            break
    if not side and re.search(r"[._ -][lr]$", name.lower()):
        key, side = key[:-1], key[-1]
    aliases = {"pelvis": "hips", "hip": "hips", "spine2": "chest", "spine02": "chest",
               "spine01": "spine", "arm": "upperarm", "forearm": "lowerarm",
               "thigh": "upperleg", "upleg": "upperleg", "leg": "lowerleg",
               "shin": "lowerleg", "calf": "lowerleg", "toebase": "toes"}
    return aliases.get(key, key) + side


def is_cloth(bone):
    """Joints that loose_cloth hung below the hips."""
    return str(bone if isinstance(bone, str) else getattr(bone, "label", bone.name)).startswith("cloth_")


def infer_biped(rig):
    """Name likely trunk and paired limb chains on an unnamed UniRig skeleton."""
    return infer_bones(rig.data.bones)


def infer_bones(bones):
    bones = [b for b in bones if not is_cloth(b)]
    root = next(b for b in bones if not b.parent)
    names = {root.name: "hips"}
    # Follow the whole path to the highest central joint. Quantization and
    # helper bones can give an ascending trunk several stationary joints.
    tip = max(bones, key=lambda b: b.head_local.z - abs(b.head_local.x - root.head_local.x))
    trunk = list(reversed(tip.parent_recursive)) + [tip]
    if len(trunk) > 1:
        names[tip.name] = "head"
    if len(trunk) > 2:
        chest = next((b for b in reversed(trunk[1:-1]) if len(b.children) >= 3), trunk[-2])
        names[chest.name] = "chest"
        if chest.parent != root:
            names[chest.parent.name] = "spine"
        if tip.parent != chest:
            names[tip.parent.name] = "neck"
    for center in trunk:
        for branch in center.children:
            if branch in trunk or is_cloth(branch):
                continue
            side = "l" if branch.head_local.x > root.head_local.x else "r"
            limb = ["upperleg", "lowerleg", "foot", "toes"] if (
                center == root and min(branch.head_local.z, branch.tail_local.z) < root.head_local.z
            ) else ["upperarm", "lowerarm", "hand"]
            if limb[0] == "upperarm" and not branch.children:
                continue
            chain = [branch]
            while len(chain[-1].children) == 1:
                chain.append(chain[-1].children[0])
            if limb[0] == "upperarm" and len(chain) > 3:
                chain = chain[1:]  # clavicle
            names.update((bone.name, role + side) for bone, role in zip(chain, limb))
    return names


def gltf_roles(doc, world):
    """{role such as upperarm.l: joint node index} for a glTF skin. world holds rest matrices by node."""
    indices = sorted({i for skin in doc["skins"] for i in skin["joints"]})
    parents = {c: i for i, node in enumerate(doc["nodes"]) for c in node.get("children", [])}

    def point(i):
        x, y, z = (float(v) for v in world[i][:3, 3])
        return SimpleNamespace(x=x, y=-z, z=y)  # Blender axes, as infer_bones expects

    bones = {i: SimpleNamespace(name=i, label=doc["nodes"][i].get("name", ""), head_local=point(i), children=[], parent=None) for i in indices}
    for i, bone in bones.items():
        up = parents.get(i)
        while up is not None and up not in bones:
            up = parents.get(up)
        if up is not None:
            bone.parent = bones[up]
            bones[up].children.append(bone)
    for bone in bones.values():
        bone.tail_local = bone.children[0].head_local if bone.children else bone.head_local
        bone.parent_recursive = []
        up = bone.parent
        while up:
            bone.parent_recursive.append(up)
            up = up.parent
    names = [doc["nodes"][i].get("name", "") for i in indices]
    if all(re.fullmatch(r"bone_\d+", n) for n in names if not is_cloth(n)):
        found = infer_bones(list(bones.values()))
    else:
        found = {i: canonical(n) for i, n in zip(indices, names)}
    roles = {}
    for i, key in found.items():
        role = f"{key[:-1]}.{key[-1]}" if key[-1:] in ("l", "r") and key[:-1] in LIMB_ROLES else key
        roles[role] = i if role not in roles else None
    return roles


LIMB_ROLES = {"upperarm", "lowerarm", "hand", "upperleg", "lowerleg", "foot", "toes"}
