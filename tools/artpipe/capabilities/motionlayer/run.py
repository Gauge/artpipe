"""Edit glTF actions independently of the model exporter and of one another."""
import json
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

import contacts
import glb_animation as animation
import glbcheck
import loose_cloth
import spatial
from . import edit, spring, vrma


def keys(layer, doc, fps):
    groups = ("rotations", "translations", "weights")
    knots = [key[0] for field in groups for curve in layer.get(field, {}).values() for key in curve]
    duration = max(knots)
    if layer.get("contacts"):
        if not np.isclose(duration*fps, round(duration*fps), rtol=0, atol=1e-5) or round(duration*fps) < 1:
            raise ValueError("Choose a whole number of frames for a layer with contacts")
        times = np.arange(round(duration*fps)+1) / fps
    else:
        times = np.unique(np.r_[np.arange(0, duration, 1/fps), knots].astype("<f4")).astype(float)

    def sample(curve):
        t = np.array([p[0] for p in curve], dtype="<f4")
        if np.any(np.diff(t) <= 0):
            raise ValueError("Curve times collapse on the glTF clock")
        values = np.array([p[1:] for p in curve])
        i = np.searchsorted(t, times).clip(1, len(t)-1)
        u = ((times - t[i-1]) / (t[i] - t[i-1])).clip(0, 1)[:, None]
        return values[i-1] + (values[i] - values[i-1]) * u**2 * (3 - 2*u)

    weights = {name: sample(curve)[:, 0] for name, curve in layer.get("weights", {}).items()}
    tracks = animation.morph_tracks(doc, weights) if weights else {}
    for name, curve in layer.get("translations", {}).items():
        i = edit.joint(doc, name)
        tracks[i, "translation"] = sample(curve) + doc["nodes"][i].get("translation", [0]*3)
    for name, curve in layer.get("rotations", {}).items():
        i = edit.joint(doc, name)
        rest = Rotation.from_quat(doc["nodes"][i].get("rotation", [0, 0, 0, 1]))
        delta = Rotation.from_euler("xyz", sample(curve), degrees=True)
        tracks[i, "rotation"] = (rest * delta).as_quat()
    return times, tracks


def leg_joints(doc):
    """Joints of the legs of a figure whose skirt or coat hangs from its own joints. Empty for every other model."""
    if not any(str(node.get("name", "")).startswith(loose_cloth.PREFIX) for node in doc["nodes"]):
        return set()
    order, parent = loose_cloth.joint_order(doc)
    found = loose_cloth.legs(doc, loose_cloth.rest_world(doc, order, parent))
    return {i for chain in found[0].values() for i in chain} if found else set()


def warnings(step, dest):
    clips = json.loads((dest / "layers.json").read_text(encoding="utf-8")).get("cloth_left", [])
    return [f"{', '.join(clips)}: the legs move and the skirt or coat does not follow, so a knee can come through it. "
            "Move the legs with retarget or keep them still in these layers."] if clips else []


def run(step, dest, resolve, render):
    source = resolve(step["input"])
    glbcheck.inspect_glb(source, check_quality=False)
    doc = animation.self_contained(source)
    if not doc.get("skins") and (step["attachments"] or step["retime"] or any(
            set(layer) - {"name", "weights"} for layer in step["layers"])):
        raise ValueError("Joint editing needs a skinned GLB")
    buf = animation.binary_buffer(source, doc)
    report = dict(attachments=edit.attach(doc, buf, step["attachments"]), retime=step["retime"], layers=[])
    for row in step["retime"]:
        edit.retime(doc, buf, row)
    payload = dict(specVersion="1.0", springs=[])
    for layer in step["layers"]:
        name, fps = layer["name"], step["fps"]
        record = dict(name=name, replaced=any(a.get("name") == name for a in doc.get("animations", [])))
        if layer.get("springs"):
            times, tracks, record["springs"] = spring.bake(doc, buf, layer, fps, payload)
            record["driver"] = layer["driver"]
        else:
            times, tracks = keys(layer, doc, fps)
        extras = dict(reference="rest", targets=sorted(layer.get("weights", {})))
        action = animation.add_clip(doc, name, replace=True, extras=extras)
        animation.append_tracks(buf, doc, action, fps, tracks, times)
        if layer.get("contacts"):
            record["contacts"], _ = contacts.fit_action(doc, buf, action, dict(layer, fps=fps),
                                                       layer.get("root", "hips"), len(times))
        record.update(seconds=float(times[-1]), samples=len(times), channels=[ch["target"] for ch in action["channels"]])
        report["layers"].append(record)
    if payload["springs"]:
        spatial.write_json(dest / "springs.json", payload)
        # Keep the simulated alternative separate from the baked clips.
        key = "VRMC_springBone"
        if key in doc.get("extensions", {}):
            raise ValueError("Bake springs from the original skin without VRMC_springBone")
        baked = {layer["name"] for layer in step["layers"] if layer.get("springs")}
        live = dict(doc, extensions={**doc.get("extensions", {}), key: payload},
                    extensionsUsed=[*doc.get("extensionsUsed", []), key],
                    animations=[a for a in doc["animations"] if a.get("name") not in baked])
        buf.write(dest / "spring.glb", live)
    report["vrma"] = [vrma.export(doc, buf, row, dest / f"clip{i}.vrma")
                      for i, row in enumerate(step["vrma"], 1)]
    legs = leg_joints(doc) if step["layers"] else set()
    if left := [row["name"] for row in report["layers"] if legs & {t["node"] for t in row["channels"]}]:
        report["cloth_left"] = left
    report["clips"] = [action.get("name") for action in doc.get("animations", [])]
    output = dest / "animated.glb"
    if step["layers"] or step["retime"] or step["attachments"]:
        buf.write(output, doc)
    else:
        shutil.copyfile(source, output)
    glbcheck.inspect_glb(output, require_animation=bool(report["clips"]), check_quality=False)
    spatial.write_json(dest / "layers.json", report)
    return output
