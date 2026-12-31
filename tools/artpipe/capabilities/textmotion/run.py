"""A clip from a sentence: motion file, pictures, and the clip on a figure when one is given."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

from . import skeleton
from .skeleton import FPS

LIMBS = [side + part for side in ("Left", "Right") for part in ("Arm", "ForeArm", "UpLeg", "Leg", "Foot")]


def infer(step, dest):
    """Raw model output [frames, 369]."""
    from step_measure import environment

    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    log = dest / "model.log"
    with log.open("w") as out:
        code = subprocess.run([sys.executable, "-B", "-s", str(Path(__file__).with_name("infer.py")), str(dest)],
                              input=json.dumps(step), text=True, env=environment(env), stdout=out,
                              stderr=subprocess.STDOUT).returncode
    if code:
        lines = log.read_text(errors="replace").split("\n")
        raise RuntimeError("The motion model stopped: " + next((x[:300] for x in reversed(lines) if x.strip()), str(code)))
    path = dest / "motion.npy"
    x = np.load(path, allow_pickle=False)
    path.unlink()
    return x


def tree(doc):
    """Parent of each node and a function that gives a node's rest matrix in the world."""
    import glbcheck

    nodes, errors = doc["nodes"], []
    parents = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    local = [glbcheck._node_local_matrix(n, i, errors) for i, n in enumerate(nodes)]
    if errors:
        raise ValueError(errors[0])

    def world(i):
        return (world(parents[i]) if i in parents else np.eye(4)) @ local[i]

    return parents, world


def hips_height(doc):
    """Height of a rig's hips above its lowest joint, in metres."""
    from glb_animation import joints

    parents, world = tree(doc)
    used = {j for s in doc["skins"] for j in s["joints"]}
    height = {i: world(i)[1, 3] for i in used}
    named = [i for name, i in joints(doc).items() if i is not None
             and re.search(r"(^|[^a-z])(hips?|pelvis)$", name.lower().removeprefix("mixamorig"))]

    def depth(i):
        return 1 + depth(parents[i]) if i in parents else 0

    # Without a known name the hips are the first joint from which several chains start.
    forks = sorted((i for i in used if len(set(doc["nodes"][i].get("children", [])) & used) > 2), key=depth)
    if not named and not forks:
        raise ValueError("No hips found on the figure. It needs a humanoid skeleton with a hips joint")
    size = height[(named or forks)[0]] - min(height.values())
    if size <= 0:
        raise ValueError("The figure's hips are not above its feet")
    return float(size)


def spans(flags):
    """[first, last] frame of each run of true values."""
    edge = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(flags, int), [0]))))
    return [[int(a), int(b) - 1] for a, b in edge.reshape(-1, 2)]


def stay(animated, root, path):
    """Copy of the figure that keeps its place on the floor, so that a film can show it large."""
    import glb_animation
    import spatial

    doc = spatial.glb_info(animated)
    node = next(i for i, n in enumerate(doc["nodes"]) if n.get("name") == root)
    clip = doc["animations"][-1]
    row = doc["accessors"][next(clip["samplers"][c["sampler"]]["output"] for c in clip["channels"]
                                if c["target"] == {"node": node, "path": "translation"})]
    parents, world = tree(doc)
    around = world(parents[node])[:3, :3] if node in parents else np.eye(3)
    buffer = glb_animation.binary_buffer(animated, doc)
    at = doc["bufferViews"][row["bufferView"]].get("byteOffset", 0) + row.get("byteOffset", 0)
    size = row["count"] * 12
    moves = np.frombuffer(bytes(buffer.data[at:at + size]), "<f4").reshape(-1, 3).astype(float)
    along = (moves - moves[0]) @ around.T * (1, 0, 1)
    moves = (moves - along @ np.linalg.inv(around).T).astype("<f4")
    buffer.data[at:at + size] = moves.tobytes()
    row.update(min=moves.min(0).tolist(), max=moves.max(0).tolist())
    buffer.write(path, doc)


def dress(step, dest, rig, scale):
    """Put motion.bvh on the figure and film it. Returns the names of limbs that found no joint."""
    import rigging
    import spatial

    animated = rigging.execute(dict(kind="retarget", motion=str(dest / "motion.bvh"), fps=FPS, scale=scale,
                                    rest_height=skeleton.HIPS), dest, rig, Path)
    found = json.loads((dest / "mapping.json").read_text())
    folder = dest / "film"
    folder.mkdir()
    stay(animated, found["root"], folder / "stay.glb")
    spatial.bake(dict(kind="dirsprite", directions=1, angle=35, clips=[found["clip"]], fps=FPS // 3,
                      frames=step["frames"] // 3, size=256, samples=4, elevation=10, seed=step["seed"]),
                 folder, folder / "stay.glb")
    shutil.move(folder / "preview.webp", dest / "preview.webp")
    shutil.rmtree(folder)
    return [name for name in ["Hips", *LIMBS] if name not in found["map"]]


def run(step, dest, resolve, render):
    import spatial

    rig = resolve(step["rig"]) if step.get("rig") else None
    if rig:  # find a figure that cannot work before the model runs
        from glb_animation import skin
        scale = hips_height(skin(rig)) / skeleton.HIPS
    step = dict(step, frames=round(step["seconds"] * FPS))
    features = infer(step, dest)
    if np.shape(features) != (step["frames"], 369):
        raise ValueError(f"The motion model returned {np.shape(features)}, expected ({step['frames']}, 369)")
    hips, turns, contacts = skeleton.decode(features)
    at = skeleton.places(hips, turns)
    skeleton.write_bvh(dest / "motion.bvh", hips, turns, FPS)
    skeleton.sheet(at, dest / "poses.png")
    report = {"prompt": step["prompt"], "seed": step["seed"], "fps": FPS, "frames": len(at),
              "travel_m": np.round((hips[-1] - hips[0])[[0, 2]], 3).tolist(),
              "foot_slip_m_s": skeleton.slip(at, contacts, FPS),
              "foot_contacts": {"LeftFoot": spans(contacts[:, :2].any(1)), "RightFoot": spans(contacts[:, 2:].any(1))}}
    if rig:
        report["scale"] = round(scale, 4)
        report["unmapped"] = dress(step, dest, rig, scale)
    else:
        skeleton.film(at, FPS, dest / "preview.webp")
    spatial.write_json(dest / "motion.json", report)
    return dest / "motion.bvh"


def measure(step, path):
    return {"limbs_mapped": not json.loads((path.parent / "motion.json").read_text()).get("unmapped")}
