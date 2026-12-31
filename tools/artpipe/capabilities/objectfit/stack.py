"""Select anatomical supports and keep recoverable pieces in the dressed GLB."""
from copy import deepcopy

import numpy as np

from .regions import REGIONS, joint_regions
from .tuck import ENTRY_MARGIN as OPENING_MARGIN, SHAFT_TUCK


COVERING = {"wrap", "shoulders", "close", "foot", "forearm"}
COVERED_MATERIAL = "__artpipe_stack_covered__"


def region_weights(weights, names):
    return weights @ np.eye(len(REGIONS))[[joint.index() for joint in joint_regions(names)]]


class Surfaces:
    def __init__(self, donor):
        from scipy.spatial import cKDTree

        body, weights, names = donor
        self.labels = region_weights(weights, names).argmax(axis=1)
        self.near = cKDTree(body.vertices)

    def selected(self, mesh, regions):
        """Return only facets whose corners belong to the requested anatomical region."""
        labels = self.labels[self.near.query(mesh.vertices)[1]]
        active = np.isin(labels[mesh.faces], list(regions)).all(axis=1)
        if not active.any():
            return None
        return mesh.submesh([active], append=True, repair=False)

    def supports_region(self, mesh, region_id):
        return bool(np.any(self.labels[self.near.query(mesh.vertices)[1]] == region_id))

    def seat(self, inner, normals, source, layers):
        from .skin_shell import outward_hits

        if source.shape[1] == 12:
            weighted = source.reshape(-1,3,4)
            source = (weighted[:,:,:3]*weighted[:,:,3:]).sum(axis=1)
        labels = self.labels[self.near.query(source)[1]]
        current = ((inner-source)*normals).sum(axis=1)
        required = np.zeros(len(source))
        for layer in layers:
            bounds = layer.bounds + np.array([[-.06],[.06]])
            nearby = ((source >= bounds[0]) & (source <= bounds[1])).all(axis=1)
            for region_id in np.unique(labels[nearby]):
                allowed = {int(region_id)}
                if region_id in (1,2,6,7):
                    allowed |= {int(region_id+5 if region_id<3 else region_id-5)}
                surface = self.selected(layer,allowed)
                if surface is None:
                    continue
                use = np.flatnonzero(nearby & (labels==region_id))
                hits = outward_hits(surface,source[use],normals[use],.055)
                hit = np.isfinite(hits)
                pick = use[hit]
                required[pick] = np.maximum(required[pick],hits[hit]+.002-current[pick])
        raise_mm = np.minimum(.028,required)
        return inner+normals*raise_mm[:,None], {"raised":int((raise_mm>0).sum()),
                                                  "beyond_28_mm":int((required>.028).sum())}


def full_scenes(doc):
    """Publish an alternate, fully skinned scene sharing the original accessors."""
    scene = doc["scenes"][doc.get("scene", 0)]
    scene["name"] = "Dressed"
    materials = doc.get("materials", [])
    covered = {i for i, mat in enumerate(materials)
               if mat.get("name","").startswith(COVERED_MATERIAL)}
    meshes = doc["meshes"]
    full_meshes = {}
    zero_targets = {}
    for i, mesh in enumerate(list(meshes)):
        keep = [p for p in mesh["primitives"] if p.get("material") not in covered]
        target_names = mesh.get("extras",{}).get("targetNames",[])
        tuck = target_names.index(SHAFT_TUCK) if SHAFT_TUCK in target_names else None
        if len(keep) < len(mesh["primitives"]) or tuck is not None:
            full_meshes[i] = len(meshes)
            complete = deepcopy(mesh)
            complete["name"] = "Full " + mesh.get("name", "piece")
            if tuck is not None:
                for primitive in complete["primitives"]:
                    target = primitive["targets"][tuck]
                    for attribute,accessor in target.items():
                        old = doc["accessors"][accessor]
                        key = (old["count"],old["type"])
                        if key not in zero_targets:
                            zero_targets[key] = len(doc["accessors"])
                            doc["accessors"].append({"count":key[0],"type":key[1],"componentType":5126,
                                                     "min":[0.,0.,0.],"max":[0.,0.,0.]})
                        target[attribute] = zero_targets[key]
            meshes.append(complete)
            mesh["primitives"] = keep
    nodes = doc["nodes"]
    offset = len(nodes)
    skin_offset = len(doc.get("skins", []))
    for node in list(nodes):
        complete = deepcopy(node)
        if "mesh" in node:
            index = node["mesh"]
            complete["name"] = "Full " + node.get("name", "piece")
            complete["mesh"] = full_meshes.get(index, index)
            if not meshes[index]["primitives"]:
                node.pop("mesh")
                node.pop("skin", None)
                node.pop("weights", None)
        if "children" in complete:
            complete["children"] = [child+offset for child in complete["children"]]
        if "skin" in complete:
            complete["skin"] += skin_offset
        nodes.append(complete)
    # The cloned skin must refer to the cloned hierarchy, including root motion.
    skins = doc.get("skins", [])
    for skin in list(skins):
        complete = deepcopy(skin)
        complete["joints"] = [i+offset for i in skin["joints"]]
        if "skeleton" in skin:
            complete["skeleton"] += offset
        skins.append(complete)
    for animation in doc.get("animations", []):
        channels = animation["channels"]
        for channel in list(channels):
            if "node" not in channel["target"]:
                continue
            complete = deepcopy(channel)
            i = channel["target"]["node"]
            complete["target"]["node"] += offset
            channels.append(complete)
            if channel["target"]["path"] == "weights" and "mesh" not in nodes[i]:
                channels.remove(channel)
    doc["scenes"].append({"name": "Full pieces for undressing", "nodes":[i+offset for i in scene["nodes"]]})
    # A fully covered piece has no dressed mesh. Keep schema-valid mesh entries.
    for i, mesh in enumerate(meshes):
        if not mesh["primitives"]:
            mesh["primitives"] = deepcopy(meshes[full_meshes[i]]["primitives"])
    return doc


def hand_boundary(points, joints, support):
    """The two wrist half-spaces, limited to the corresponding rig arm."""
    parts = support.labels[support.near.query(points)[1]]
    value = np.full(len(points), -.10)
    for side, arm in (("left", 1), ("right", 2)):
        wrist = joints[side+"Hand"]
        axis = wrist-joints[side+"LowerArm"]
        axis /= np.linalg.norm(axis)
        mask = (parts == arm) | (parts == arm+5)
        value[mask] = ((points[mask]-wrist)@axis)+.006
    return value


def lightness(rgb):
    color = np.asarray(rgb, dtype=float)[...,:3]/255
    linear = np.where(color <= .04045, color/12.92, ((color+.055)/1.055)**2.4)
    y = linear @ np.array([.2126,.7152,.0722])
    return np.where(y > .008856, 116*np.cbrt(y)-16, 903.3*y)


def drawing_tone(paths):
    from PIL import Image

    values = []
    for path in paths:
        if not path or not path.is_file():
            continue
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGBA"))
        pixels = rgb[rgb[...,3]>=240, :3]
        if len(pixels):
            values.append(float(np.median(lightness(pixels))))
    return np.median(values) if values else None


def audit_colour(mesh, reference, *, correct=False):
    """Measure unlit median L*, and match the drawing on corrected rigid paint."""
    import trimesh

    if reference is None:
        return {"status": "unmeasured"}
    visual = mesh.visual
    if isinstance(visual, trimesh.visual.TextureVisuals):
        appearance = visual.to_color()
        rgba = appearance.vertex_colors if appearance.defined else np.broadcast_to(
            visual.material.main_color, (len(mesh.vertices),4))
    else:
        rgba = visual.vertex_colors
    before = float(np.median(lightness(rgba)))
    after = before
    if correct and abs(before-reference) > 6:
        rgba = np.asarray(rgba).copy()
        low, high = 0., 8.
        for _ in range(18):
            scale = (low+high)/2
            middle = float(np.median(lightness(np.clip(rgba[:,:3]*scale,0,255))))
            if middle > reference:
                high = scale
            else:
                low = scale
        rgba[:,:3] = np.rint(np.clip(rgba[:,:3]*(low+high)/2,0,255))
        after = float(np.median(lightness(rgba)))
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh,vertex_colors=rgba)
    return {"status": "pass" if abs(after-reference) <= 6 else "retry",
            "drawing_L": round(float(reference),2), "before_L":round(before,2), "fitted_L":round(after,2),
            "difference_L":round(abs(after-reference),2)}

