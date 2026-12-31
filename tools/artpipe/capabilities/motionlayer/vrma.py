"""Write one standalone VRMC_vrm_animation 1.0 GLB per named clip."""
import numpy as np

import glb_animation as animation
import glbcheck
import spatial
import vrm
from .edit import clip, read

PRESETS = set("happy angry sad relaxed surprised aa ih ou ee oh blink blinkLeft blinkRight neutral".split())
EXT = "VRMC_vrm_animation"


def hierarchy(doc, bones, nodes, roots):
    parent = {child: i for i, n in enumerate(doc["nodes"]) for child in n.get("children", [])}
    indices = {}

    def copy(i):
        if i not in indices:
            children = roots if i not in parent else nodes[copy(parent[i])].setdefault("children", [])
            indices[i] = len(nodes)
            children.append(indices[i])
            nodes.append({k: v for k, v in doc["nodes"][i].items()
                          if k in ("name", "translation", "rotation", "scale", "matrix")})
        return indices[i]

    return {role: {"node": copy(i)} for role, i in bones.items()}


def export(doc, buf, options, path):
    source = clip(doc, options["clip"])
    ext = dict(specVersion="1.0")
    roots, nodes = [], []
    action = dict(name=source["name"], channels=[], samplers=[])
    model = dict(asset={"version": "2.0"}, extensionsUsed=[EXT], extensions={EXT: ext}, scene=0,
                 scenes=[dict(nodes=roots)], nodes=nodes, animations=[action], accessors=[])
    out = spatial.GLBuffer()
    expected = []
    roles = {}
    if any(ch["target"]["path"] != "weights" for ch in source["channels"]):
        if not doc.get("skins"):
            raise ValueError("VRMA joint animation requires a skinned humanoid in a VRM T-pose")
        bones = vrm.human_bones(doc, options.get("bones", {}))
        roles = {i: role for role, i in bones.items()}
        human = hierarchy(doc, bones, nodes, roots)
        ext["humanoid"] = dict(humanBones=human)

    def channel(node, prop, times, data, mode):
        if np.any(np.diff(times) <= 0):
            raise ValueError("VRMA needs increasing key times")
        target = dict(node=node, path=prop)
        action["channels"].append(dict(sampler=len(action["samplers"]), target=target))
        action["samplers"].append(dict(
            input=animation.accessor(out, model, times, "SCALAR", bounds=True),
            output=animation.accessor(out, model, data, "VEC4" if prop == "rotation" else "VEC3"),
            interpolation=mode))
        expected.append((target, times, data))

    mapping = options.get("expressions", {})
    expressions = {}
    active = source.get("extras", {}).get("targets")
    for ch in source["channels"]:
        i, prop = ch["target"]["node"], ch["target"]["path"]
        sampler = source["samplers"][ch["sampler"]]
        times = read(doc, buf, sampler["input"])
        data = read(doc, buf, sampler["output"])
        mode = sampler.get("interpolation", "LINEAR")
        if mode not in ("LINEAR", "STEP"):
            raise ValueError("VRMA export supports baked LINEAR or STEP tracks")
        node = doc["nodes"][i]
        if prop == "weights":
            mesh = doc["meshes"][node["mesh"]]
            names = mesh.get("extras", {}).get("targetNames", [])
            if not names or len(names) != data.size // len(times) or len(set(names)) != len(names):
                raise ValueError("VRMA expressions need distinct glTF target names")
            for name, values in zip(names, data.reshape(len(times), -1).T):
                if active is not None and name not in active:
                    continue
                expr = mapping.get(name, name)
                if expr in ("lookUp", "lookDown", "lookLeft", "lookRight") or np.any((values < 0) | (values > 1)):
                    raise ValueError("Use non-gaze VRMA expressions with weights in 0..1")
                # The same expression can drive multiple meshes on one face.
                if expr in expressions:
                    other, t, v, m = expressions[expr]
                    if name != other or mode != m or not np.array_equal(times, t) or not np.array_equal(values, v):
                        raise ValueError(f"Conflicting VRMA curves for {expr}")
                expressions[expr] = (name, times, values, mode)
            continue
        role = roles.get(i)
        if (role and role not in ("leftEye", "rightEye") and
                (prop == "rotation" or (role == "hips" and prop == "translation"))):
            channel(human[role]["node"], prop, times, data, mode)
        else:
            # Exporters often key unchanged scale/translation on every joint.
            default = {"scale": [1]*3, "translation": [0]*3, "rotation": [0, 0, 0, 1]}[prop]
            rest = node.get(prop, default)
            if not np.allclose(data, rest, atol=1e-5):
                raise ValueError(f"Unsupported VRMA motion on {node.get('name', i)}.{prop}")

    if mapping.keys() - {e[0] for e in expressions.values()}:
        raise ValueError("VRMA expression mapping names absent targets")
    for expr, (_, times, values, mode) in expressions.items():
        kind = "preset" if expr in PRESETS else "custom"
        idx = len(nodes)
        ext.setdefault("expressions", {}).setdefault(kind, {})[expr] = dict(node=idx)
        roots.append(idx)
        nodes.append(dict(name=expr))
        channel(idx, "translation", times, np.column_stack([values, np.zeros((len(values), 2))]), mode)
    if not expected:
        raise ValueError("No transferable VRMA channels")
    out.write(path, model)

    reopened, raw, _ = glbcheck._parse_glb_container(path)
    saved, = reopened["animations"]
    if reopened["extensions"][EXT] != ext or len(saved["channels"]) != len(expected):
        raise ValueError("VRMA channel or extension mismatch")
    for ch, (target, times, data) in zip(saved["channels"], expected):
        sampler = saved["samplers"][ch["sampler"]]
        if ch["target"] != target:
            raise ValueError("VRMA target mismatch")
        for field, original in (("input", times), ("output", data)):
            values = glbcheck._read_accessor_array(sampler[field], reopened["accessors"], reopened["bufferViews"], [raw])
            if not np.array_equal(original, values):
                raise ValueError("VRMA sample mismatch")
    return dict(clip=action["name"], file=path.name, channels=len(expected),
                expressions=list(expressions), verified=True)
