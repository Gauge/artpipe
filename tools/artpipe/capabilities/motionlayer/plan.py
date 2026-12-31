"""Shape and timing checks for independently editable glTF clips."""
import shapes

SPHERE = {"joint": "str", "radius": "num", "offset?": "num[3]"}
SPRING = {"joints": ["str"], "stiffness?": "num", "drag?": "num", "gravity?": "num[3]",
          "radius?": "num", "spheres?": [SPHERE]}
NESTED = {
    "attachments": [{"node": "str", "primitive": "int", "vertices": ["int"], "joint": "str"}],
    "retime": [{"clip": "str", "joints": ["str"], "keys": ["num[2]"]}],
    "layers": [{"name": "str", "rotations?": {"*": ["num[4]"]}, "translations?": {"*": ["num[4]"]},
                "weights?": {"*": ["num[2]"]}, "contacts?": shapes.CONTACTS, "root?": "str",
                "driver?": "str", "springs?": [SPRING], "settle?": "num"}],
    "vrma": [{"clip": "str", "bones?": {"*": "str"}, "expressions?": {"*": "str"}}],
}


def increasing(times):
    return len(times) > 1 and times[0] >= 0 and all(a < b for a, b in zip(times, times[1:]))


def validate(step):
    import contacts
    import vrm

    if not any(step[key] for key in NESTED):
        raise ValueError("Specify layers, retime, attachments or vrma")
    for row in step["attachments"]:
        if not row["vertices"] or min(row["vertices"]) < 0 or row["primitive"] < 0:
            raise ValueError("Specify nonnegative primitive and vertex indices")
    names = [layer["name"] for layer in step["layers"]]
    if len(set(names)) != len(names):
        raise ValueError("Layer names must be unique")
    edited = set()
    for row in step["retime"]:
        pairs = row["keys"]
        if (len(pairs) < 3 or not all(increasing(t) for t in zip(*pairs))
                or any(a != b for a, b in (pairs[0], pairs[-1]))):
            raise ValueError("Retime keys must increase on both axes with fixed endpoints")
        if not row["joints"] or row["clip"] in names:
            raise ValueError("Retime needs joints on a clip that is not being replaced")
        for joint in row["joints"]:
            key = (row["clip"], joint)
            if key in edited:
                raise ValueError("Retime each joint once per clip")
            edited.add(key)
    used = set()
    pending = set(names)
    for layer in step["layers"]:
        if layer.get("springs"):
            if (not layer.get("driver") or layer["driver"] in pending
                    or layer.get("settle", 0) < 0 or layer.keys() - {"name", "driver", "springs", "settle"}):
                raise ValueError("Springs need a separate driver clip and optional nonnegative settle")
            for chain in layer["springs"]:
                joints = chain["joints"]
                if (len(joints) < 2 or len(set(joints)) != len(joints) or used.intersection(joints)
                        or not 0 <= chain.get("drag", 0) <= 1 or chain.get("stiffness", 0) < 0
                        or chain.get("radius", 0) < 0 or any(s["radius"] <= 0 for s in chain.get("spheres", []))):
                    raise ValueError("Use independent spring chains, nonnegative sizes and stiffness, drag in [0,1]")
                used.update(joints)
            continue
        pending.remove(layer["name"])
        if "driver" in layer or "settle" in layer or ("root" in layer and not layer.get("contacts")):
            raise ValueError("Use driver and settle with springs, root with contacts")
        contacts.validate(layer)
        curves = [(kind, name, keys) for kind in ("rotations", "translations", "weights")
                  for name, keys in layer.get(kind, {}).items()]
        if not curves or any(not n.strip() or not increasing([row[0] for row in keys])
                             for _, n, keys in curves):
            raise ValueError("Expected named curves with at least two increasing nonnegative times")
        if any(not 0 <= v <= 1 for keys in layer.get("weights", {}).values() for _, v in keys):
            raise ValueError("Weights must be in [0,1]")
    for row in step["vrma"]:
        if row.get("bones", {}).keys() - vrm.PARENTS.keys():
            raise ValueError("Unknown VRM bone role")


def outputs(step):
    files = {f"clip{i}.vrma": dict(type="vrma", deliver=True) for i, _ in enumerate(step["vrma"], 1)}
    if any(layer.get("springs") for layer in step["layers"]):
        files["springs.json"] = dict(type="json", deliver=True)
        files["spring.glb"] = dict(type="glb", deliver=True)
    return files
