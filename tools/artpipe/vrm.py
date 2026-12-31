"""VRM 1.0 delivery for already skinned, named humanoids. No inferred permissions."""
import glbcheck

LICENSE = "https://vrm.dev/licenses/1.0/"
META = {"name": "str", "authors": ["str"], "licenseUrl": "str", "commercialUsage?": "str",
        "copyrightInformation?": "str", "thirdPartyLicenses?": "str", "otherLicenseUrl?": "str"}
PARENTS = {"hips": None, "spine": "hips", "chest": "spine", "upperChest": "chest",
           "neck": "upperChest", "head": "neck", "jaw": "head"}
REQUIRED = {"hips", "spine", "head"}
ALIASES = {}
for side in ("left", "right"):
    for chain in (("hips", "UpperLeg", "LowerLeg", "Foot", "Toes"),
                  ("upperChest", "Shoulder", "UpperArm", "LowerArm", "Hand"), ("head", "Eye")):
        parent = chain[0]
        for part in chain[1:]:
            role = side + part
            PARENTS[role] = parent
            ALIASES[role] = part.lower() + "." + side[0]
            if part not in ("Shoulder", "Toes", "Eye"):
                REQUIRED.add(role)
            parent = role


def _check_permissions(meta):
    if not meta["authors"] or meta["licenseUrl"] != LICENSE:
        raise ValueError(f"Provide VRM authors and explicitly specify licenseUrl {LICENSE}")
    if meta.get("commercialUsage", "personalNonProfit") not in (
            "personalNonProfit", "personalProfit", "corporation"):
        raise ValueError("Invalid VRM commercialUsage")


def validate(options):
    import shapes

    shapes.check(options, {**META, "bones?": {"*": "str"}}, "vrm")
    _check_permissions(options)
    if options.get("bones", {}).keys() - PARENTS.keys():
        raise ValueError("Unsupported VRM bone role")


def check_bones(doc, mapping):
    nodes = doc["nodes"]
    if missing := REQUIRED - mapping.keys():
        raise ValueError(f"Missing required VRM bones {sorted(missing)}")
    if "upperChest" in mapping and "chest" not in mapping:
        raise ValueError("VRM upperChest needs chest")
    if any(type(i) is not int for i in mapping.values()) or len(set(mapping.values())) != len(mapping):
        raise ValueError("VRM bones need distinct joint indices")
    active = {node["skin"] for node in nodes if "mesh" in node and "skin" in node}
    if not any(set(mapping.values()) <= set(doc["skins"][i]["joints"]) for i in active):
        raise ValueError("Expected one skinned mesh with all mapped VRM joints")
    parents = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    for role, index in mapping.items():
        node = nodes[index]
        if "matrix" in node or min(node.get("scale", [1, 1, 1])) <= 0:
            raise ValueError(f"VRM {role} needs TRS and positive scale")
        parent = PARENTS[role]
        while parent and parent not in mapping:
            parent = PARENTS[parent]
        actual = parents.get(index)
        while actual is not None and actual not in mapping.values():
            actual = parents.get(actual)
        if actual != mapping.get(parent):
            raise ValueError(f"Invalid VRM hierarchy at {role}, expected parent {parent}")


def human_bones(doc, overrides):
    import glb_animation

    names = glb_animation.joints(doc)
    bones = {}
    for role in PARENTS:
        name = overrides.get(role, role if role in names else ALIASES.get(role, role))
        if name in names or role in overrides:
            if names.get(name) is None:
                raise ValueError(f"Missing or ambiguous VRM joint {name}")
            bones[role] = names[name]
    check_bones(doc, bones)
    return bones


def recorded_expressions(doc):
    """Expression bindings that charlook recorded in the GLB, resolved to current indices."""
    look = doc.get("extras", {}).get("artpipeLook") or {}
    if not look.get("expressions"):
        return None
    from capabilities.charlook.expressions import bindings

    return bindings(doc, look.get("atlases", {}), look["expressions"])


def export(source, path, options, *, expressions=None):
    """Write VRM 1.0. An existing VRMC_vrm keeps its expressions, look-at and
    first-person data, and charlook expression sets recorded in the GLB are
    exported. Nothing is inferred from shape names."""
    import glb_animation

    validate(options)
    doc = glb_animation.skin(source)
    extensions = doc.setdefault("extensions", {})
    if "VRM" in extensions:
        raise ValueError("Convert VRM 0.x metadata before VRM 1.0 export")
    if doc.get("extensionsRequired"):
        raise ValueError("Expand required glTF extensions before VRM export")
    previous = extensions.pop("VRMC_vrm", None) or {}
    if "VRMC_vrm" in doc.get("extensionsUsed", []):
        doc["extensionsUsed"].remove("VRMC_vrm")
    if expressions is None:
        expressions = previous.get("expressions") or recorded_expressions(doc)
    bones = human_bones(doc, options.get("bones", {}))
    doc.pop("animations", None)
    doc.pop("cameras", None)
    for node in doc["nodes"]:
        node.pop("camera", None)
    extensions["VRMC_vrm"] = {
        "specVersion": "1.0",
        "meta": {k: v for k, v in options.items() if k != "bones"},
        "humanoid": {"humanBones": {k: {"node": v} for k, v in bones.items()}},
    }
    for key in ("lookAt", "firstPerson"):
        if key in previous:
            extensions["VRMC_vrm"][key] = previous[key]
    if expressions:
        extensions["VRMC_vrm"]["expressions"] = expressions
    doc.setdefault("extensionsUsed", []).append("VRMC_vrm")
    glb_animation.binary_buffer(source, doc).write(path, doc)


def read(path):
    """Reopen the GLB and verify its skin and the required VRM extension fields."""
    import shapes

    report = glbcheck.inspect_glb(path, require_skin=True, check_quality=False)
    doc, _, _ = glbcheck._parse_glb_container(path)
    try:
        ext = doc["extensions"]["VRMC_vrm"]
        if "VRMC_vrm" not in doc["extensionsUsed"] or ext["specVersion"] != "1.0":
            raise ValueError("Expected VRMC_vrm 1.0")
        meta = ext["meta"]
        shapes.check(meta, {"name": "str", "authors": ["str"], "licenseUrl": "str", "*": "any"}, "vrm.meta")
        _check_permissions(meta)
        mapping = {k: v["node"] for k, v in ext["humanoid"]["humanBones"].items() if k in PARENTS}
        check_bones(doc, mapping)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Missing VRM 1.0 metadata or humanoid mapping") from exc
    return doc, report, {"meta": meta, "bones": mapping}
