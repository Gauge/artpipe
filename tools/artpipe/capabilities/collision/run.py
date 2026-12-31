"""Export one named GLB mesh per fitted shape and a matching inventory."""
import json

import glbcheck
import spatial


def run(step, dest, resolve, render):
    import numpy as np
    import trimesh as tm
    from .geometry import parts, fit, metrics

    rng = np.random.default_rng(step["seed"])
    scene = tm.Scene()
    hulls, measurements = [], []
    for index, (node, part) in enumerate(parts(resolve(step["input"]), surfaces=True)):
        shapes = []
        for shape, parameters in fit(part, step):
            if not shape.is_volume or not shape.is_convex:
                raise ValueError("Invalid collision hull")
            name = f"hull_{len(hulls):04d}"
            scene.add_geometry(shape, node_name=name, geom_name=name)
            hulls.append(dict(name=name, part=index, source=node, type=step["mode"],
                              volume=float(shape.volume), **parameters))
            shapes.append(shape)
        if not shapes:
            raise ValueError(f"No hulls for {node}")
        coverage, error = metrics(part, shapes, step["samples"], rng)
        closed = part.is_volume
        measurements.append(dict(source=node, closed=bool(closed),
                                 volume=float(part.volume if closed else sum(s.volume for s in shapes)),
                                 volume_coverage=coverage, max_deviation=error))
    if not hulls:
        raise ValueError("No triangle meshes in scene")
    volume = sum(m["volume"] for m in measurements)
    report = dict(hull_count=len(hulls), hulls=hulls, parts=measurements, units="m",
                  samples=step["samples"], seed=step["seed"],
                  method="Sampled interior coverage (surface coverage for open parts, whose volume is that of their hulls) and symmetric surface distance including hull seams",
                  source_volume=volume, hull_volume_ratio=sum(h["volume"] for h in hulls) / volume,
                  volume_coverage=sum(m["volume"] * m["volume_coverage"] for m in measurements) / volume,
                  max_deviation=max(m["max_deviation"] for m in measurements))
    path = dest / "collision.glb"
    scene.export(path, tree_postprocessor=spatial.plain_surface)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return path


def measure(step, path):
    report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    doc, _, _ = glbcheck._parse_glb_container(path)
    nodes = {n["name"] for n in doc["nodes"] if "mesh" in n}
    valid = (0 < len(nodes) == report["hull_count"] == len(report["hulls"])
             and nodes == {h["name"] for h in report["hulls"]})
    return {"hulls": valid, "volume_coverage": report["volume_coverage"],
            "max_deviation": report["max_deviation"]}
