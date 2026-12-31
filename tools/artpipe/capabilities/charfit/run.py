"""Export joint child nodes and glTF material and morph variations."""
import copy
import json

import glbcheck
import spatial


def customize(doc, garments, style):
    nodes = doc["nodes"]
    joints = {i for skin in doc["skins"] for i in skin["joints"]}
    for socket, joint in style.get("sockets", {}).items():
        matches = [i for i in joints if nodes[i].get("name") == joint]
        if len(matches) != 1 or any(n.get("name") == socket for n in nodes):
            raise ValueError(f"Socket {socket} needs a fresh name and a unique joint {joint}")
        nodes[matches[0]].setdefault("children", []).append(len(nodes))
        nodes.append({"name": socket})
    morphs = style.get("morphs", {})
    missing = set(morphs)
    if "color" in style:
        mats = doc.setdefault("materials", [])
        mats.append({"name": style["name"], "pbrMetallicRoughness": {
            "baseColorFactor": [*style["color"], 1], "metallicFactor": 0}})
    for node in nodes:
        if "mesh" not in node:
            continue
        mesh = doc["meshes"][node["mesh"]]
        if "color" in style and node.get("name") in garments:
            for prim in mesh["primitives"]:
                prim["material"] = len(mats) - 1
        targets = mesh.get("extras", {}).get("targetNames", [])
        if morphs.keys() & set(targets):
            weights = list(node.get("weights", mesh.get("weights", [0] * len(targets))))
            for i, name in enumerate(targets):
                if name in morphs:
                    weights[i] = morphs[name]
                    missing.discard(name)
            node["weights"] = weights
    if missing:
        raise ValueError(f"Unknown morph targets {sorted(missing)}")


def run(step, dest, resolve, render):
    body, cloth = resolve(step["input"]), resolve(step["garment"])
    check = {"allow_open": step.get("allow_open", False)}
    rig = glbcheck.inspect_glb(body, require_skin=True, **check)["action_readiness"]
    gear = glbcheck.inspect_glb(cloth, **check)["action_readiness"]
    if gear["skin_count"] or gear["animation_count"]:
        raise ValueError("Supply an unskinned garment without animation")
    spatial.write_json(dest / "request.json", dict(step, input=str(body), garment=str(cloth), clips=rig["animation_count"]))
    spatial.run_blender(dest, "capabilities/charfit/scene.py")
    path = dest / "fitted.glb"
    # Closed inputs open here on purpose: covered body faces are removed under the garment.
    check = {"allow_open": True}
    report = json.loads((dest / "fit.json").read_text())
    report["skin"] = glbcheck.inspect_glb(path, require_skin=True, **check)["skin"]
    doc, data, _ = glbcheck._parse_glb_container(path)
    skinned = {n["name"] for n in doc["nodes"] if "skin" in n and "name" in n}
    if not set(report["garments"]) <= skinned:
        raise ValueError("Export lost garment skin")
    report["styles"] = []
    buffer = spatial.GLBuffer()
    buffer.data = bytearray(data)
    buffer.views = doc["bufferViews"]
    for i, style in enumerate(step["styles"], 1):
        output = dest / f"style{i}.glb"
        variant = copy.deepcopy(doc)
        customize(variant, report["garments"], style)
        buffer.write(output, variant)
        glbcheck.inspect_glb(output, require_skin=True, **check)
        report["styles"].append(dict(style, path=output.name))
    kept = len(doc.get("animations", []))
    if kept != rig["animation_count"]:
        raise ValueError(f"The figure has {rig['animation_count']} clips, the fitted one {kept}")
    spatial.write_json(dest / "fit.json", report)
    return path
