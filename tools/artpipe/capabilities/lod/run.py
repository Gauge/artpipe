"""Measure the actual exports in one shared glTF frame."""
import json
import shutil

import glbcheck
import spatial


def geometry(path):
    import numpy as np
    doc, data, _ = glbcheck._parse_glb_container(path)

    def array(idx):
        result = glbcheck._read_accessor_array(idx, doc["accessors"], doc["bufferViews"], [data])
        if result is None or "sparse" in doc["accessors"][idx]:
            raise ValueError("LOD checks need dense embedded mesh data")
        return result

    roots = doc["scenes"][doc.get("scene", 0)]["nodes"]
    stack = [(idx, np.eye(4)) for idx in roots]
    while stack:
        idx, parent = stack.pop()
        node = doc["nodes"][idx]
        world = parent @ glbcheck._node_local_matrix(node, idx, [])
        stack.extend((c, world) for c in node.get("children", []))
        if "mesh" not in node:
            continue
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            attrs = prim["attributes"]
            pos = array(attrs["POSITION"])
            ids = array(prim["indices"]) if "indices" in prim else np.arange(len(pos))
            faces = glbcheck._triangle_indices(prim.get("mode", 4), ids)
            uv = array(attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else None
            yield pos @ world[:3, :3].T + world[:3, 3], faces, uv


def project(path, bounds, size):
    import numpy as np
    from PIL import Image, ImageDraw
    images = [Image.new("L", (size, size)) for _ in range(3)]
    center = (np.array(bounds["min"]) + bounds["max"]) / 2
    total = missing = flat = 0
    for pos, faces, uv in geometry(path):
        total += len(faces)
        if uv is None:
            missing += len(faces)
        else:
            a, b, c = uv.astype(float)[faces].transpose(1, 0, 2)
            u, v = b - a, c - a
            flat += int(np.count_nonzero(u[:, 0] * v[:, 1] == u[:, 1] * v[:, 0]))
        xyz = (pos - center) * ((size - 6) / max(bounds["size"]))
        for image, axes in zip(images, ((0, 1), (2, 1), (0, 2))):
            draw = ImageDraw.Draw(image)
            xy = np.rint(xyz[:, axes] * [1, -1] + size / 2).astype(int)
            for tri in xy[faces].reshape(-1, 6).tolist():
                draw.polygon(tri, fill=255)
    return images, {"triangles": total, "missing_uv": missing, "flat_uv_triangles": flat}


SIDES = [(yaw, 0) for yaw in (0, 90, 180, 270)] + [(0, 90), (0, -90)] + [(yaw, pitch) for yaw in (45, 135, 225, 315) for pitch in (30, -30)]


def looks(path, points=None, size=160):
    """The depth a model shows from 14 sides, as [(camera, picture)]. The cameras fit `points`, or else the model itself."""
    import numpy as np
    from capabilities.retexture.raster import Camera, fill
    corners = np.concatenate([pos[faces] for pos, faces, _ in geometry(path)]).astype(float)
    points = corners.reshape(-1, 3) if points is None else points
    found = []
    for side in SIDES:
        x, y, z = Camera(*side, points, size).project(corners)
        found.append(fill(np.stack((x, y), -1), (size, size), z)[3])
    return points, found


OPENED = .15                                # the share of one side a level may change by default


def opened(before, after, extent):
    """Largest share of a side where the shape changed: gone, new, or a surface that now lies deeper by a twentieth of the model."""
    import numpy as np
    from scipy import ndimage
    worst = 0
    for old, new in zip(before, after):
        there, now = np.isfinite(old), np.isfinite(new)
        off = there != now
        both = there & now
        off[both] = new[both] - old[both] > extent * .05
        off = ndimage.binary_opening(off, iterations=1)  # an outline may move by a pixel
        worst = max(worst, float(off.sum() / max(1, there.sum())))
    return worst


def run(step, dest, resolve, render):
    from PIL import Image, ImageChops
    source = resolve(step["input"])
    # Most game models have open undersides, loose cards or shared edges. A level may keep such flaws, not add any.
    original = glbcheck.inspect_glb(source, allow_open=True, check_quality=False)
    keep = step.get("preserve_materials", [])
    if keep:
        names = [m.get("name") for m in spatial.glb_info(source).get("materials", [])]
        for name in keep:
            if names.count(name) != 1:
                raise ValueError(f"Expected one material named {name!r}")
    action = original["action_readiness"]
    if action["animation_count"] or action["skin_count"] or action["morph_target_primitives"]:
        raise ValueError("LOD needs a static mesh without skins or morphs")
    shutil.copyfile(source, dest / "lod0.glb")
    spatial.write_json(dest / "request.json", dict(step, input=str(source)))
    spatial.run_blender(dest, "capabilities/lod/scene.py")
    moved = json.loads((dest / "moved.json").read_text())
    (dest / "moved.json").unlink()
    points, whole = looks(source)
    rows = []
    size = 192
    sheet = Image.new("L", (size * 3, size * (1 + len(step["levels"]))))
    for i, (ratio, distance) in enumerate([[1, 0], *step["levels"]]):
        name = f"lod{i}.glb"
        info, errors, _ = glbcheck.inspect_kept(dest / name, [source], allow_open=True)
        if errors:
            raise ValueError(f"{name}: " + "; ".join(errors))
        views, row = project(dest / name, original["bounds"], size)
        row.update(path=name, bounds=info["bounds"], ratio=ratio, distance_m=distance,
                   open_edges=info["geometry"]["topology"]["open_edges"],  # these two only report
                   nonmanifold_edges=info["geometry"]["topology"]["nonmanifold_edges"])
        for j, view in enumerate(views):
            sheet.paste(view, (j * size, i * size))
        if i == 0:
            reference = views
        elif not 0 < row["triangles"] < rows[-1]["triangles"]:
            raise ValueError(f"{name} did not reduce triangles. Change ratios or supply more detail")
        if row["missing_uv"] and (step["require_uv"] or (i and not rows[0]["missing_uv"])):
            raise ValueError(f"Missing UVs in {name}")
        row["iou"] = [ImageChops.darker(a, b).histogram()[255] / ImageChops.lighter(a, b).histogram()[255]
                      for a, b in zip(reference, views)]
        row["opened"] = round(opened(whole, looks(dest / name, points)[1], max(original["bounds"]["size"])), 4) if i else 0
        row["moved"] = moved[i - 1] if i else 0
        if row["opened"] > (OPENED if step.get("max_opened") is None else step["max_opened"]):
            raise ValueError(f"{name} opens or loses {row['opened']:.0%} of the shape seen from one side. Use a larger ratio, or raise max_opened")
        rows.append(row)
    sheet.save(dest / "silhouettes.png")
    report = {"levels": rows}
    if keep:
        report["preserve_materials"] = keep
    spatial.write_json(dest / "lod.json", report)
    return dest / "lod0.glb"


def measure(step, path):
    rows = json.loads(path.with_name("lod.json").read_text())["levels"]
    return {"silhouette_iou": min(min(r["iou"]) for r in rows),
            "opened": max(r["opened"] for r in rows),
            "flat_uv_triangles": max(r["flat_uv_triangles"] for r in rows)}
