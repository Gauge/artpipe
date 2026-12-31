"""Step contracts and subprocess boundaries for Blender and the isolated UniRig worker."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess

import capacity
import glbcheck
import motions
from paths import code_root as ROOT, runtime_home, runtime_path

WEIGHTS = "d8cf9b42d56e7bc316d293597ecf8c4c39a8631cdd44a261ecf388242fabd0f4"
CHECKPOINT = "models/unirig/skeleton.ckpt"
MODEL = ("https://huggingface.co/VAST-AI/UniRig/resolve/36842e2b5947e9e60f89275b83208c8e74071c63/"
         "skeleton/articulation-xl_quantization_256/model.ckpt")
COUNTS = ("skin_count", "animation_count", "morph_target_primitives")
EXPRESSION = "Expected static expression meshes"
CARD_PACKAGE = "packages/unirig-cuda"
CARD_MIB = 7200         # reserved for the prediction on the card
SOURCE_REV = "6793c6640ff01c8fb389f3993434124bb43d2933"
DEFAULTS = {
    "rig": {"skeleton": "unirig", "skinning": "heat", "max_influences": 4,
            "proxy_resolution": 96, "max_fallback_fraction": None, "device": "cuda"},
    "retarget": {"auto_map": True, "reference_pose": "rest", "root_motion": True,
                 "loop": False, "fps": 24, "scale": 1., "strict_topology": False, "cloth": True},
}
FIELDS = {"rig": "input device morph_targets skeleton template rigid_parts skinning max_influences proxy_resolution max_fallback_fraction",
          "retarget": "input contacts motion library clip auto_map bone_map reference_pose root_motion loop trim fps scale stride arms strict_topology cloth"}
OPTIONS = {
    "rig": {"skeleton": ["unirig", "humanoid", "existing"], "skinning": ["heat", "proxy", "distance", "rigid", "island"],
            "device": ["cuda", "cpu"],
            "rigid_parts": "Mesh node name to bone name. Bind the whole named part to this joint only.",
            "morph_targets": "Registered GLBs [{name,input,pairs?}] in neutral vertex order. Optional vertex pairs measure gaps.",
            "proxy_resolution": "16..128 voxels along the longest axis, used for heat repair or proxy",
            "max_fallback_fraction": "Optional limit in 0..1 on distance fallback for heat or proxy binding. Omit to report only.",
            "template": "instead of skeleton, ordered [{name,parent (index or null),head:[x,y,z],tail:[x,y,z]}] in Blender world coordinates",
            "max_influences": "1..8", "seed": "nonnegative 63-bit integer"},
    "retarget": {"contacts": "Hold joint origins [{joint,start,end,target?,blend?}] over inclusive output frames, glTF world metres",
                 "motion": "BVH, FBX or GLB path instead of library", "library": list(motions.CLIPS),
                 "clip": "named GLB or FBX action", "bone_map": "source name to target name overrides",
                 "reference_pose": ["rest", "first"],
                 "strict_topology": "Require zero open and non-manifold edges, including inherited ones",
                 "cloth": "Let a skirt, coat or apron below the hip hang over the legs, by a simulation of 3 to 30 seconds. false leaves it on the bones it was bound to",
                 "arms": ["hang", "clip"],
                 "stride": "0.1..1.5, how far the legs swing against the clip, with the feet kept on the ground. "
                           "The library's walk takes 0.35, an ordinary walk; 1 is its original march. Others take 1",
                 "trim": "[start,end] seconds", "scale": "root displacement multiplier"},
}


def numeric(n):
    return type(n) in (int, float) and math.isfinite(n)


def label(s):
    return isinstance(s, str) and bool(s.strip())


def validate(job):
    if job["kind"] == "rig":
        import shapes
        targets = job.get("morph_targets", [])
        shapes.check(targets, shapes.MORPHS, "morph_targets")
        if (len({t["name"] for t in targets}) != len(targets)
                or any(t["name"] == "Basis" or len(t["name"].encode()) > 63 for t in targets)):
            raise ValueError("Choose unique morph names up to 63 bytes other than Basis")
        if any(min(pair) < 0 for t in targets for pair in t.get("pairs", [])):
            raise ValueError("Morph pairs need nonnegative vertex indices")
        fixed = job.get("rigid_parts", {})
        if not isinstance(fixed, dict) or any(not label(k) or not label(v) for k, v in fixed.items()):
            raise ValueError("rigid_parts maps mesh names to bone names")
        if job.get("skeleton") == "existing" and (
                not targets or job.keys() & {"rigid_parts", "skinning", "max_influences", "proxy_resolution", "max_fallback_fraction"}):
            raise ValueError("Use existing with morph_targets and no binding options")
        for key in ("skeleton", "skinning", "device"):
            if key in job and job[key] not in OPTIONS["rig"][key]:
                raise ValueError(f"Choose {key} from {OPTIONS['rig'][key]}")
        n = job.get("max_influences", 4)
        if type(n) is not int or not 1 <= n <= 8:
            raise ValueError("max_influences must be an integer in 1..8")
        resolution = job.get("proxy_resolution", DEFAULTS["rig"]["proxy_resolution"])
        if type(resolution) is not int or not 16 <= resolution <= 128:
            raise ValueError("proxy_resolution must be an integer in 16..128")
        threshold = job.get("max_fallback_fraction", DEFAULTS["rig"]["max_fallback_fraction"])
        if "max_fallback_fraction" in job and (not numeric(threshold) or not 0 <= threshold <= 1):
            raise ValueError("max_fallback_fraction must be a number in 0..1")
        if "template" in job:
            bones = job["template"]
            if "skeleton" in job or not isinstance(bones, list) or not bones:
                raise ValueError("Use a nonempty template instead of skeleton")
            seen = set()
            for i, bone in enumerate(bones):
                if not isinstance(bone, dict) or set(bone) != {"name", "parent", "head", "tail"}:
                    raise ValueError("Each template bone needs name, parent, head and tail")
                parent, name = bone["parent"], bone["name"]
                if not label(name) or name in seen or len(name.encode()) > 63:
                    raise ValueError("Expected unique template names of at most 63 bytes")
                seen.add(name)
                if (i == 0 and parent is not None) or (i and (type(parent) is not int or not 0 <= parent < i)):
                    raise ValueError("Template parent must be null at root and an earlier bone index otherwise")
                if bone["head"] == bone["tail"] or not all(
                    isinstance(p, list) and len(p) == 3 and all(map(numeric, p))
                    for p in (bone["head"], bone["tail"])
                ):
                    raise ValueError("Expected distinct template head and tail xyz coordinates")
        return

    import contacts
    contacts.validate(job)
    if ("library" in job) == ("motion" in job):
        raise ValueError("Supply either motion or library")
    if "library" in job and (not label(job["library"]) or job["library"] not in motions.CLIPS or "clip" in job):
        raise ValueError("Use a library ID from ./art motions list without clip")
    if "clip" in job and (not label(job["clip"]) or str(job.get("motion")).lower().endswith(".bvh")):
        raise ValueError("Use a nonempty clip name with a GLB or FBX")
    if job.get("reference_pose", "rest") not in OPTIONS["retarget"]["reference_pose"]:
        raise ValueError("Use rest or first for reference_pose")
    for key in ("root_motion", "auto_map", "loop", "strict_topology", "cloth"):
        if key in job and type(job[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    mapping = job.get("bone_map", {})
    if (not isinstance(mapping, dict) or not all(label(k) and label(v) for k, v in mapping.items())
            or len(set(mapping.values())) != len(mapping) or (not job.get("auto_map", True) and not mapping)):
        raise ValueError("Expected a one-to-one bone_map from source to target names")
    if "trim" in job:
        t = job["trim"]
        if not isinstance(t, list) or len(t) != 2 or not all(map(numeric, t)) or not 0 <= t[0] < t[1]:
            raise ValueError("trim must be [start,end] seconds with 0 <= start < end")
    if "fps" in job and (type(job["fps"]) is not int or not 1 <= job["fps"] <= 1000):
        raise ValueError("fps must be an integer in 1..1000")
    if "scale" in job and (not numeric(job["scale"]) or job["scale"] <= 0):
        raise ValueError("scale must be positive")
    if "arms" in job and job["arms"] not in ("hang", "clip"):
        raise ValueError("arms must be hang or clip")
    if job.get("arms") == "hang" and job.get("reference_pose") == "first":
        raise ValueError("arms:hang needs reference_pose rest")
    if "stride" in job and (not numeric(job["stride"]) or not .1 <= job["stride"] <= 1.5):
        raise ValueError("stride must be in 0.1..1.5")


def needs_unirig(job):
    return job["kind"] == "rig" and "template" not in job and job.get("skeleton", "unirig") == "unirig"


def runtime(package="packages/unirig", home=None):
    base = Path(home) if home is not None else None
    pkg = (base / package) if base is not None else runtime_path(package)
    ckpt = (base / CHECKPOINT) if base is not None else runtime_path(CHECKPOINT)
    return pkg / ".venv/bin/python", pkg / "src", ckpt


def pins():
    """Standalone tool assets in the same row format as the model locks."""
    return [{"group": "unirig", "path": CHECKPOINT, "bytes": 1439617174,
             "source": MODEL, "sha256": WEIGHTS, "license": "MIT"},
            {"group": "motions", "path": motions.PACK, "bytes": motions.SIZE,
             "source": motions.SOURCE, "sha256": motions.SHA256, "license": "CC0-1.0"}]


def required_files(steps):
    unirig, pack = pins()
    return [*([unirig] if any(map(needs_unirig, steps)) else []),
            *([pack] if any(step["kind"] == "retarget" and "library" in step for step in steps) else [])]


def complete(python, src):
    site = python.parents[1] / "lib/python3.12/site-packages"
    return (python.is_file() and (src / "src/model/unirig_ar.py").is_file()
            and all((site / name / "__init__.py").is_file() for name in
                    ("torch", "torch_cluster", "transformers", "lightning", "trimesh")))


def problems(steps, home=None):
    methods = {method(step) for step in steps if needs_unirig(step)}
    return [f"{package} ({fix})" for name, package, fix in (
                ("unirig-cuda", CARD_PACKAGE, "run ./art setup --tools --stage unirig-cuda"),
                ("unirig-cpu", "packages/unirig", "run ./art setup --tools --stage unirig"))
            if name in methods and not complete(*runtime(package, home=home)[:2])]


def select_clip(source, dest, job):
    """Keep only the chosen take so Blender never activates an unrelated NLA track."""
    doc, blob, _ = glbcheck._parse_glb_container(source)
    if any("uri" in x and not x["uri"].startswith("data:")
           for kind in ("images", "buffers") for x in doc.get(kind, [])):
        raise ValueError("Motion GLB must have embedded resources")
    clips = [a for a in doc.get("animations", []) if "clip" not in job or a.get("name") == job["clip"]]
    if len(clips) != 1:
        raise ValueError("Expected one GLB action. Select a unique clip by name")
    if clips[0].get("name"):
        job["clip"] = clips[0]["name"]
    doc["animations"] = clips
    write_glb(dest / "motion.glb", doc, blob)


def write_glb(path, doc, blob):
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    binary = b"" if blob is None else struct.pack("<I4s", len(blob), b"BIN\0") + blob
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 20 + len(header) + len(binary),
                                 len(header), b"JSON") + header + binary)


def warnings(dest):
    messages = json.loads((dest / "glbcheck.json").read_text()).get("warnings", [])
    skeleton = dest / "skeleton.json"
    if skeleton.is_file():
        data = json.loads(skeleton.read_text())
        if data["heat_fallback"]:
            messages.append(f"Heat binding used distance weights for {data['heat_fallback']} of "
                            f"{data['vertices']} vertices. Review joint bends.")
        bend = data.get("bend", {})
        from skin_bend import ANGLE, LIMIT
        if torn := {name: v for name, v in bend.get("joints", {}).items() if v > LIMIT}:
            other = "distance" if data["binding"]["counts"].get("proxy") else "proxy"
            messages.append(f"Skin follows the wrong limb: when joints bend by {ANGLE} degrees, up to {max(torn.values()):.0%} of the "
                            f"skin they move comes apart, most at {', '.join(torn)}. A walk may tear it. "
                            f"Try skinning={other}, then look at a walk from the front and the side.")
        if data.get("off_body"):
            messages.append(f"The T-pose template does not fit this figure: {', '.join(data['off_body'])} lie outside it, so "
                            "other bones move its skin. Use skeleton unirig, or a template with this figure's joints.")
    mapping = dest / "mapping.json"
    if mapping.is_file():
        report = json.loads(mapping.read_text())
        messages.extend(report.get("warnings", []))
        cloth = report.get("cloth", {})
        from loose_cloth import LIMITS

        texts = {"leg_through": "Up to {:.1%} of the legs come through the skirt or coat in a frame.",
                 "hem_rise": "The hem of the skirt or coat rises by up to {:.0%} of its length in a frame.",
                 "underside_seen": "Up to {:.0%} of the skirt or coat shows its inner side from the front in a frame."}
        for key, text in texts.items():
            if (worst := cloth.get(key, {}).get("worst", 0)) > LIMITS[key]:
                messages.append(text.format(worst) + " Review the clip from the front and the side.")
    return messages


def check_binding(dest):
    check = json.loads((dest / "skeleton.json").read_text())["binding"]
    if not check["ok"]:
        raise ValueError(f"Distance fallback {check['fallback_fraction']:.2%} exceeds "
                         f"max_fallback_fraction={check['max_fallback_fraction']}. "
                         "Inspect skeleton.json, adjust proxy_resolution or explicitly raise the limit.")
    return check


class CardError(RuntimeError):
    pass


def no_card():
    """Why UniRig cannot use the card here, or None."""
    from setup_settings import configured_gpu_device
    if configured_gpu_device() == "cpu":
        return "gpu_device is set to cpu"
    if not complete(*runtime(CARD_PACKAGE)[:2]):
        return f"{CARD_PACKAGE} is not installed (./art setup --tools --stage unirig-cuda)"


def method(job):
    """What finds the joints. Times differ from seconds to half an hour, so each has its own history."""
    if not needs_unirig(job):
        return "template"
    return "unirig-cpu" if job.get("device") == "cpu" else "unirig-cuda"


def predict_on_card(dest, weights):
    """Run UniRig on the card. Returns None, or why it did not work there."""
    from fit_rule import is_oom
    if reason := no_card():
        return reason
    for last in (False, True):
        try:
            return card_worker(dest, weights)
        except CardError as exc:
            # Programs outside the queue can take the memory for a while. A second turn may find it free.
            if last or not is_oom(exc):
                return f"UniRig failed on the card, see {dest / 'unirig_card.log'}"


def card_worker(dest, weights):
    python, src, _ = runtime(CARD_PACKAGE)
    from broker_runner import gpu
    from comfy_server import make_room
    from gpu_admission import physical_sample
    from step_measure import peak
    from weight_cache import warm
    warm([weights])
    cmd = [python, "-B", Path(__file__).with_name("unirig_predict.py"), dest, weights]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": ""}

    def failed():
        return CardError((dest / "unirig_card.log").read_text(errors="replace")[-2000:])
    with (dest / "unirig_card.log").open("w") as log, subprocess.Popen(
            cmd, cwd=src, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as worker:
        try:
            # The worker loads the model into memory first. The lease covers only the part that uses the card.
            # UniRig prints lines of its own, so wait for the right one.
            if "ready\n" not in worker.stdout:
                raise failed()
            with gpu({"model": "unirig", "transient": True, "starts_short": True, "step": dest.name,
                      "resources": {"vram_mib": CARD_MIB, "estimated": True}}, 0, None):
                make_room(lambda: (physical_sample() or {}).get("free_vram_mib", CARD_MIB), CARD_MIB)
                print("go", file=worker.stdin, flush=True)
                for line in worker.stdout:
                    if line.startswith("peak "):
                        peak(float(line.split()[1]))
                if worker.wait():
                    raise failed()                          # inside the lease, so that the queue learns of it
        except BrokenPipeError:
            raise failed() from None
        finally:
            if worker.poll() is None:
                worker.kill()


def predict(dest, weights, opts):
    """Write the skeleton to prediction.json on the device the step names. A card that fails stops the step."""
    if opts["device"] == "cuda":
        if reason := predict_on_card(dest, weights):
            import ways
            ways.stop({"kind": "rig", **opts}, reason)
        return
    python, src, _ = runtime()
    cmd = [python, "-B", Path(__file__).with_name("unirig_predict.py"), dest, weights]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "PYTHONPATH": ""}
    with (dest / "unirig.log").open("w") as log:
        if subprocess.run(cmd, cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT).returncode:
            raise RuntimeError(f"UniRig failed. See {dest / 'unirig.log'}")


def figure_fault(job, ready):
    """Why this rig step cannot take its figure, or None. ready holds the counts of glbcheck's action_readiness."""
    if job.get("skeleton") == "existing":
        if not ready["skin_count"]:
            return "Supply a GLB with a skin for skeleton=existing"
        if ready["animation_count"] or ready["morph_target_primitives"]:
            return "Supply an unanimated rest skin without existing morphs"
    elif any(ready.values()):
        return "Rig needs a static GLB without skins, animations or morph targets"


def header_counts(path):
    """The counts figure_fault needs from the JSON at the front of a GLB, or None when it cannot be read."""
    from spatial import glb_info

    try:
        doc = glb_info(path)
        return {"skin_count": len(doc.get("skins", [])), "animation_count": len(doc.get("animations", [])),
                "morph_target_primitives": sum(bool(p.get("targets")) for mesh in doc.get("meshes", [])
                                               for p in mesh["primitives"])}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error):
        return None         # the run names what is wrong with the file


def input_fault(job, resolve):
    """What the run would refuse in the files that exist already, or None. resolve gives None for a later file."""
    path = resolve(job["input"])
    if path and (counts := header_counts(path)) and (fault := figure_fault(job, counts)):
        return fault
    for entry in job.get("morph_targets", []):
        path = resolve(entry["input"])
        if path and any((header_counts(path) or {}).values()):
            return EXPRESSION


def execute(job, dest, source, resolve):
    from spatial import run_blender, write_json

    kind = job["kind"]
    animate = kind == "retarget"
    opts = {**DEFAULTS[kind], **job, "input": str(source)}
    existing = job.get("skeleton") == "existing"
    original = glbcheck.inspect_glb(source, require_skin=animate or existing, check_quality=False)
    ready = original["action_readiness"]
    if not animate and (fault := figure_fault(job, {k: ready[k] for k in COUNTS})):
        raise ValueError(fault)
    if animate:
        opts.setdefault("stride", motions.STRIDE.get(job.get("library"), 1))
        opts.setdefault("arms", "hang" if job.get("library") in motions.HANG and opts["reference_pose"] == "rest" else "clip")
        if "library" in job:
            name = job["library"]
            motion = motions.resolve(runtime_home, name)
            opts.update(clip=motions.CLIPS[name], provenance=motions.metadata(name))
        else:
            motion = resolve(job["motion"])
        if motion.suffix.lower() == ".glb":
            select_clip(motion, dest, opts)
        opts["motion"] = str(motion)
    if job.get("morph_targets"):
        opts["morph_targets"] = []
        for entry in job["morph_targets"]:
            path = resolve(entry["input"])
            ready = glbcheck.inspect_glb(path, check_quality=False)["action_readiness"]
            if any(ready[k] for k in COUNTS):
                raise ValueError(EXPRESSION)
            opts["morph_targets"].append(dict(entry, input=str(path)))
    if "template" in opts:
        opts.pop("skeleton")
    if needs_unirig(job):
        from weight_pins import file_digest
        weights = runtime()[2]
        errors = problems([job])
        if not weights.is_file() or file_digest(runtime_home, weights, expected=WEIGHTS)[0] != WEIGHTS:
            errors.append(CHECKPOINT)
        if errors:
            raise ValueError("Missing or changed dependencies: " + ", ".join(errors))
        opts.update(threads=capacity.threads(8), seed=job.get("seed", 42),
                    unirig={"commit": SOURCE_REV, "sha256": WEIGHTS, "weights_license": "MIT"})
    write_json(dest / (kind + ".json"), opts)
    if needs_unirig(job):
        predict(dest, weights, opts)
    prepared = dest / "registered.glb"
    try:
        if job.get("morph_targets"):
            import morph_targets
            opts["morph_report"] = morph_targets.prepare(source, opts["morph_targets"], prepared)
            write_json(dest / "rig.json", opts)
        run_blender(dest, kind + "_scene.py")
        if existing:
            prepared.replace(dest / "rigged.glb")
    finally:
        if job.get("morph_targets"):
            prepared.unlink(missing_ok=True)
        if animate:
            (dest / "motion.glb").unlink(missing_ok=True)
    if not animate:
        check_binding(dest)
    path = dest / ("animated.glb" if animate else "rigged.glb")
    if animate:
        from retarget_skin import check_output
        if job.get("contacts"):
            import contacts
            mapping = dest / "mapping.json"
            report = json.loads(mapping.read_text())
            report["contacts"], _ = contacts.repair(path, opts, report["clip"], report["root"], report["frames"])
            report["source_displacement"] = report["displacement"]
            x, y, z = report["contacts"]["root_displacement_m"]
            report["displacement"] = [x, -z, y]
            write_json(mapping, report)
        if opts["cloth"]:
            import loose_cloth
            mapping = dest / "mapping.json"
            report = json.loads(mapping.read_text())
            report["cloth"] = loose_cloth.repair(path, report["clip"], report["frames"], opts["fps"], opts["loop"])
            write_json(mapping, report)
        check_output(source, original, path, dest, opts["strict_topology"])
        return path
    glbcheck.glbcheck({"input": str(path), "require_skin": True}, dest, Path, None,
                      topology_check=lambda report: glbcheck.new_flaws(report, original["geometry"]["topology"]))
    report = json.loads((dest / "glbcheck.json").read_text())
    if not existing and report["skin"]["max_influences"] > opts["max_influences"]:
        raise ValueError("Export exceeds max_influences")
    return path
