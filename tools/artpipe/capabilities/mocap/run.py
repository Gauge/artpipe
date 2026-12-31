"""Video to raw landmarks, local skeletal animation, review metrics and viewport clip."""
import shutil

import spatial
import glb_animation as animation
from . import tracking, retarget
from .plan import LIMBS


def run(step, dest, resolve, render):
    rig = resolve(step["rig"])
    doc = animation.skin(rig)
    roles = retarget.bind(doc, step["mapping"])
    frames = tracking.estimate(step, resolve(step["input"]), dest)
    data = dict(schema="artpipe.mocap.v1", fps=step["fps"], source_start_s=step["start"],
                landmarks="MediaPipe Pose 0-32", space="metres, hip origin, +Y up, +Z toward camera",
                uv="normalized from top left", frames=frames)
    spatial.write_json(dest / "tracks.json", data)
    poses = tracking.interpolate(frames, step["confidence"], step["smoothing"])
    data["driving_xyz"] = poses.tolist()
    spatial.write_json(dest / "tracks.json", data)
    unseen = tracking.legs_unseen(frames)
    still = [r for r in LIMBS if r.startswith(("upperleg", "lowerleg"))] if unseen else []
    tracks, positions = retarget.solve(doc, roles, poses, still)
    primary = dest / "animated.glb"
    animation.animate(rig, doc, primary, [("Capture", step["fps"], tracks)])
    qa = retarget.diagnose(step, positions)
    if step.get("contacts"):
        import contacts
        report, positions = contacts.repair(primary, step, "Capture", doc["nodes"][roles["hips"]]["name"],
                                            len(poses), roles)
        qa = dict(retarget.diagnose(step, positions), contacts=report, before=qa)
    qa["mapping"] = {role: doc["nodes"][i].get("name") for role, i in sorted(roles.items())}
    if unseen:
        qa["warnings"].insert(0, dict(kind="legs_unseen", note="The picture ends below the hips. The legs keep their "
                                                              "rest pose. Film the whole body to capture them."))
    qa["interpolated"] = [i for i, f in enumerate(frames) if f["interpolated"]]
    spatial.write_json(dest / "motionqa.json", qa)
    folder = dest / "preview"
    folder.mkdir()
    job = dict(kind="dirsprite", directions=1, clips=["Capture"], fps=step["fps"], frames=len(poses),
               size=step["size"], samples=step["samples"], elevation=0, seed=step["seed"])
    spatial.bake(job, folder, primary)
    shutil.move(folder / "preview.webp", dest / "preview.webp")
    return primary
