"""Optional model deliveries from the original GLB or the ordered VAT frames."""
from collections import Counter
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import glbcheck

CACHES = ("abc", "usd", "usdz")
FORMATS = (*CACHES, "fbx", "vrm", "stl")
LIMITS = {
    "abc": "Baked mesh and transform samples. No shader graphs, editable skeleton or separate morph controls.",
    "usd": "One timeline. Blender Preview Surface and skin bindings can differ from glTF.",
    "usdz": "One timeline. Texture packing and Preview Surface conversion can change appearance.",
    "fbx": "One baked take. Material graphs, joint axes, interpolation and names may change.",
    "stl": "Static triangles at the first frame. No embedded units, materials, hierarchy or animation.",
    "vrm": "Rest pose. No cameras or clips. No expression, gaze or spring setup is inferred.",
}


def validate_scale(step):
    if "stl_scale" in step:
        value = step["stl_scale"]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("stl_scale needs a positive finite factor")


def validate(step):
    formats = step.get("exchange", [])
    choices = CACHES if step.get("kind") == "vat" else FORMATS
    if any(f not in choices for f in formats) or len(set(formats)) != len(formats):
        raise ValueError(f"Choose unique exchange formats from {choices}")
    validate_scale(step)
    if "stl_scale" in step and "stl" not in formats:
        raise ValueError("stl_scale requires stl in exchange")
    if ("vrm" in step) != ("vrm" in formats):
        raise ValueError("VRM exchange requires both vrm metadata and vrm in exchange")
    if "vrm" in formats:
        import vrm
        vrm.validate(step["vrm"])
    if "stl" in formats and step.get("stl_scale", 1) > 1000:
        raise ValueError("Blender exports STL at up to 1,000,000 mm per metre (stl_scale <= 1000)")


def needs(step):
    return {"group": "blender", "cacheable": False} if set(step.get("exchange", [])) - {"vrm"} else {}


def filename(fmt, sequence):
    if sequence:
        return "cache." + fmt
    return "usd/model.usd" if fmt == "usd" else "model." + fmt


def outputs(step):
    seq = step["kind"] == "vat"
    files = {}
    for fmt in step.get("exchange", []):
        # Keep relative USD texture references intact when bundling.
        folder = fmt == "usd" and not seq
        if folder:
            files["usd"] = dict(type="directory", deliver=True)
        files[filename(fmt, seq)] = dict(type=fmt, deliver=not folder)
        if fmt == "stl":
            files["scale.json"] = dict(type="json", deliver=True)
    if files:
        files["exchange.json"] = dict(type="json", deliver=False)
    return files


def glb_facts(doc, report):
    morphs = []
    for mesh in doc["meshes"]:
        count = max(len(p.get("targets", [])) for p in mesh["primitives"])
        names = mesh.get("extras", {}).get("targetNames", [])
        morphs.extend(names[i] if i < len(names) else f"target_{i}" for i in range(count))
    clips = [dict(name=a["name"], duration_s=a["duration_seconds"]) for a in
             report["action_readiness"]["animations"]]
    return dict(clips=clips, morphs=morphs, materials=report["materials"]["names"], expected_file_up="+Y",
                images=report["images"]["count"], extensions=report["extensions"]["used"],
                skins=report["action_readiness"]["skin_count"], bounds_m=report["bounds"],
                vertex_colors=any("COLOR_0" in p["attributes"] for m in doc["meshes"] for p in m["primitives"]))


def compare(fmt, before, after, scale, evaluated=None):
    """Delta is signed in glTF world axes. Name losses include renames."""
    scene = evaluated or before
    delta = {}
    for key in ("min", "max", "size"):
        delta[key] = [b - a * scale for a, b in zip(scene["bounds_m"][key], after["bounds_m"][key])]
    def names(data, key):
        return Counter(x["name"] if key == "clips" else x for x in data[key])

    missing = {key: sorted((names(before, key) - names(after, key)).elements())
               for key in ("materials", "morphs", "extensions", "clips")}
    changes = {}
    if before["clips"] and after["clips"]:
        changes["duration_delta_s"] = max(c["duration_s"] for c in after["clips"]) - before["clips"][0]["duration_s"]
    if "motion_bounds_m" in scene and "motion_bounds_m" in after:
        import numpy as np
        diff = np.subtract(after["motion_bounds_m"], scene["motion_bounds_m"])
        changes["motion_bounds_max_delta_m"] = np.abs(diff).max(axis=(0, 1)).tolist()
    if evaluated:
        changes["changed_surfaces"] = sorted(k for k in scene["surfaces"].keys() & after["surfaces"].keys()
                                             if scene["surfaces"][k] != after["surfaces"][k])
    return dict(reimport=after, bounds_delta_m=delta, missing_or_renamed=missing, **changes,
                lost_images=max(0, before["images"] - after["images"]),
                lost_vertex_colors=before["vertex_colors"] and not after["vertex_colors"],
                lost_skins=max(0, before["skins"] - after["skins"]), limitations=[LIMITS[fmt]])


def exchange(step, dest, source, *, candidate=None, frames=None, inspection=None):
    """Export all requested companions together, or recheck one existing file."""
    import spatial

    seq = frames is not None
    scale = step.get("stl_scale", 1)
    if candidate is not None:
        fmt = candidate.suffix.lower()[1:]
        if fmt not in FORMATS or ("stl_scale" in step and fmt != "stl"):
            raise ValueError("Compare a supported model and use stl_scale only with STL")
        paths = {fmt: candidate}
    else:
        paths = {fmt: dest / filename(fmt, seq) for fmt in step["exchange"]}
    doc, _, _ = glbcheck._parse_glb_container(source)
    inspection = inspection or glbcheck.inspect_glb(source, require_skin="vrm" in paths, check_quality=False)
    original = glb_facts(doc, inspection)
    results = {}
    report = dict(source=original, formats=results, axes="Right-handed XYZ, +Y up, metres after import",
                  comparison="World bounds at the first sample. Names can change. Check shading and playback visually.")
    if "vrm" in paths:
        import vrm

        path = paths.pop("vrm")
        if candidate is None:
            vrm.export(source, path, step["vrm"])
        model, info, metadata = vrm.read(path)
        imported = glb_facts(model, info)
        imported["vrm"] = metadata
        results["vrm"] = compare("vrm", original, imported, 1)
    if paths:
        if inspection["geometry"]["compressed_primitives"]:
            raise ValueError("Decompress the GLB before Blender exchange")
        with TemporaryDirectory(dir=dest) as folder:
            scratch = Path(folder)
            job = dict(source=str(source), paths={k: str(v) for k, v in paths.items()}, scale=scale,
                       export=candidate is None, scratch=folder)
            if seq:
                import numpy as np

                positions, faces = frames
                job.update(fps=step["fps"], frames=len(positions))
                np.savez(scratch / "frames.npz", positions=positions, faces=faces)
                original["clips"] = [dict(name="sequence", duration_s=(len(positions)-1)/step["fps"])]
                report["comparison"] = "Evaluated positions at every input timestamp. Cache contains geometry only."
            elif len(original["clips"]) > 1:
                import glb_animation

                # Blender imports the rest as NLA tracks. Do not mix takes on a single timeline.
                doc["animations"] = doc["animations"][:1]
                clip = scratch / "first.glb"
                glb_animation.binary_buffer(source, doc).write(clip, doc)
                job["source"] = str(clip)
                report["comparison"] += " Only the first source clip is sampled."
            request = dest / "exchange-job.json"
            spatial.write_json(request, job)
            try:
                spatial.run_blender(dest, "exchange_scene.py")
                data = json.loads((scratch / "measurements.json").read_text())
            finally:
                request.unlink(missing_ok=True)
        report["evaluated_source"] = data["source"]
        for fmt, path in paths.items():
            imported = data[fmt]
            row = results[fmt] = compare(fmt, original, imported, scale if fmt == "stl" else 1, data["source"])
            if seq:
                row["limitations"].append("Flattened vertices and triangles only. Materials and authored normals omitted.")
            if fmt == "stl":
                x, y, z = data["source"]["bounds_m"]["size"]
                expected = [dim * 1000 * scale for dim in (x, z, y)]
                measured = imported["physical"]["size_mm"]
                record = dict(file=path.name, units="mm", up="+Z", source_units="m", scale=scale,
                              mm_per_source_m=1000*scale, source_size_m=[x, y, z],
                              size_mm=measured, expected_size_mm=expected, axes="STL xyz = source x, -z, y",
                              size_delta_mm=[a-b for a, b in zip(measured, expected)])
                row["scale"] = record
                if candidate is None:
                    spatial.write_json(dest / "scale.json", record)
    if candidate is None:
        spatial.write_json(dest / "exchange.json", report)
    return report
