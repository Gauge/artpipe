import json
import shutil

import glbcheck
import spatial


def facts(path):
    report, _ = glbcheck._inspect(path, allow_open=True, check_quality=False)
    topo = report["geometry"]["topology"]
    return {"triangles": report["geometry"]["triangles"], "parts": topo["components"],
            **{k: topo[k] for k in ("open_edges", "nonmanifold_edges", "winding_conflicts",
                                    "degenerate_triangles", "duplicate_triangles")}}, report


def recolour(closed, path, size, seed=0):
    """Paint the rebuilt surface with the colours of the model it was made from. Returns whether that model has any."""
    from types import SimpleNamespace

    import numpy as np
    from scipy.spatial import cKDTree
    from capabilities.retexture import mesh, paint, run as retexture

    source, target = mesh.load(closed), mesh.load(path)
    if not any(p.colour is not None or mesh.picture(source, p.material)[0] is not None
               or (mesh.picture(source, p.material)[1] != 1).any() for p in source.parts):
        return False
    corners = np.concatenate([p.pos[p.tris] for p in source.parts])
    across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area, rng = np.linalg.norm(across, axis=1), np.random.default_rng(seed)
    face = np.sort(rng.choice(len(area), 1_500_000, p=area / area.sum()))
    s, t = rng.random((2, len(face)))
    s, t = np.where(s + t > 1, 1 - s, s), np.where(s + t > 1, 1 - t, t)
    bary = np.stack((1 - s - t, s, t), -1).astype(np.float32)[..., None]
    spots = (corners[face] * bary).sum(1)
    part = np.concatenate([np.full(len(p.tris), i) for i, p in enumerate(source.parts)])
    seen = retexture.current(source, SimpleNamespace(p=spots, parts=source.parts, part=part, f=face, bary=bary))[:, :3]
    uv, at = retexture.unwrap(target.parts, path.parent, size), 0
    for p in target.parts:
        p.atlas, p.corner_uv, p.moved = 0, uv[at:at + len(p.tris)], True
        at += len(p.tris)
    surface = paint.Surface(target, [(size, size)])
    lean = surface.extent * .02  # of two skins close together, the one that faces the same way
    tree = cKDTree(np.column_stack((spots, across[face] / area[face, None] * lean)))
    _, near = tree.query(np.column_stack((surface.p, surface.n * lean)), k=3, workers=4)
    mesh.save(target, path, [{"picture": surface.pictures(seen[near].mean(1))[0], "finish": {"metallic": 0, "roughness": .7}}])
    return True


def run(step, dest, resolve, render):
    source = resolve(step["input"])
    before, report = facts(source)
    action = report["action_readiness"]
    if action["animation_count"] or action["skin_count"] or action["morph_target_primitives"]:
        raise ValueError("meshfix needs a model without rig, clips or morphs. Repair it before rig")
    spatial.write_json(dest / "request.json", dict(step, input=str(source)))
    spatial.run_blender(dest, "capabilities/meshfix/scene.py")
    out = dest / "model.glb"
    spatial.plain_surface_file(out)
    after, _ = facts(out)
    painted = False
    if (dest / "closed.glb").is_file():
        if after["triangles"]:
            painted = recolour(dest / "closed.glb", out, step.get("texture_size") or 2048)
            shutil.rmtree(dest / "work", ignore_errors=True)
        (dest / "closed.glb").unlink()
    if not after["triangles"]:
        raise ValueError("Nothing is left of the model. Lower min_part")
    done = json.loads((dest / "done.json").read_text())
    (dest / "done.json").unlink()
    spatial.write_json(dest / "fix.json", {"before": before, "after": after, **done, **({"colours": painted} if step["solid"] else {}), "remaining": [
        k for k in ("open_edges", "nonmanifold_edges", "winding_conflicts", "degenerate_triangles",
                    "duplicate_triangles") if after[k]]})
    return out
