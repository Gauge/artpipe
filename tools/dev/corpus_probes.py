"""Optional execution adapters. Run only when the matching capability is installed."""
import json
import math
from pathlib import Path
import shutil
import tempfile

from paths import code_root
from render_lock import render_lock


def _scratch():
    base = code_root / "data/artpipe/tmp"
    base.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=base)


def _quadruped(tags):
    # Landmarks of the procedural quadruped in Blender world space, including node scale.
    scale = (.4, 1.15, 1.8) if "nonuniform" in tags else (1, 1, 1)

    def bone(name, parent, head, tail):
        return dict(name=name, parent=parent, head=[p*s for p, s in zip(head, scale)],
                    tail=[p*s for p, s in zip(tail, scale)])

    bones = [bone("spine", None, [0,.45,.64], [0,-.45,.64]),
             bone("head", 0, [0,-.45,.64], [0,-.66,1.1]),
             bone("tail", 0, [0,.45,.64], [0,1.1,.79])]
    for x in (-.18, .18):
        for y in (-.45, .45):
            bones.append(bone(f"leg{len(bones)}", 0, [x,y,.60], [x,y,.02]))
    return bones


def binding(case, path):
    """Isolate the historical 5% gate from learned skeleton prediction."""
    import rigging
    import spatial

    results = {}
    for mode in ("heat", "proxy"):
        with _scratch() as directory:
            dest = Path(directory)
            copy = dest / "mesh.glb"
            shutil.copyfile(path, copy)
            opts = dict(rigging.DEFAULTS["rig"], input=str(copy), skeleton="humanoid",
                        skinning=mode, max_fallback_fraction=None)
            if "quadruped" in case["tags"]:
                opts["template"] = _quadruped(case["tags"])
            (dest / "rig.json").write_text(json.dumps(opts))
            with render_lock():
                spatial.run_blender(dest, "rig_scene.py")
            report = json.loads((dest / "skeleton.json").read_text())
            results[mode] = report["binding"]["fallback_fraction"]
    rejected = [mode for mode, value in results.items() if value > .05]
    return not rejected, results, rejected


def stages(case, path):
    import spatial

    with _scratch() as directory:
        dest = Path(directory)
        shutil.copyfile(path, dest / "decoded.glb")
        options = {"faces": 16000, "allow_open": "open" in case["tags"]}
        (dest / "surface.json").write_text(json.dumps(options))
        with render_lock():
            spatial.run_blender(dest, "mesh_scene.py")
        history = json.loads((dest / "stages.json").read_text())
        metrics = {}
        for before, after in zip(history, history[1:]):
            name = after["stage"]
            topo = after["topology"]
            if "intersection_pairs" in topo:
                key = name + "_intersections"
                metrics[key] = max(metrics.get(key, 0), topo["intersection_pairs"])
            if name != "weld_orient":
                ratios = [y/x for x, y in zip(before["bbox_size"], after["bbox_size"]) if x]
                metrics["min_size"] = min(metrics.get("min_size", math.inf), *ratios)
                metrics["max_size"] = max(metrics.get("max_size", 0), *ratios)
                metrics["components"] = max(metrics.get("components", 0),
                                            topo["components"]/before["topology"]["components"])
        return (dest / "surface.glb").is_file(), metrics, [code for s in history for code in s["codes"]]


def mastering(case, path):
    import audiopack

    with _scratch() as directory:
        try:
            result = audiopack.audiopack({"input": str(path)}, Path(directory), Path, None)
        except ValueError as exc:
            if "silent" in str(exc) or "true peak ceiling" in str(exc):
                return False, {}, [str(exc)]
            raise
        data = json.loads(result.read_text())
        metrics = {}
        for name, stream in {"wav": data["qa"], **data["encoded"]}.items():
            metrics[name+"_dbtp"] = stream["true_peak_dbtp"]
            if stream["integrated_lufs"] is not None:
                metrics[name+"_error_lu"] = abs(stream["integrated_lufs"]-data["target_lufs"])
        return True, metrics, data["warnings"]
