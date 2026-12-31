"""Trees, conifers, bushes and vines as separate limbs with leaf clusters."""
import json

import depth_map
from capabilities.branching import crown
from capabilities.modular import kit


def proportions(s):
    """Stem and leaf radius, following the size of the plant unless given."""
    kind = crown.habit(s)
    thick = .055 if kind == "bush" else .08
    return s.get("radius", thick*crown.size(s)/3), crown.cluster_size(kind, s, s.get("count", crown.COUNTS[kind]))


def skeleton(s, rng, count=None):
    """Return joints, the parent of each later joint, the wood radius at every joint, and the joints with leaves."""
    import numpy as np

    wood = crown.grow(s, rng, count or s.get("count", crown.COUNTS[crown.habit(s)]))
    points, parents = np.array(wood.points), wood.parents
    # Wood thins with the number of tips it supports, and on the way to the farthest one.
    loads = np.zeros(len(points))
    for i in range(len(points)-1, 0, -1):
        loads[i] = max(1, loads[i])
        loads[parents[i-1]] += loads[i]
    reach, ahead = np.array(wood.reach), np.zeros(len(points))
    for i in range(len(points)-1, 0, -1):
        parent = parents[i-1]
        ahead[parent] = max(ahead[parent], ahead[i] + reach[i]-reach[parent])
    thin = .3 + .7*ahead/(ahead+reach)
    return points, parents, proportions(s)[0] * (loads/loads[0])**.42 * thin, wood.leafy


def limb_bases(parents, radii):
    """Radius where each limb leaves its parent: the thickest child carries the wood on, others start as side shoots."""
    bases, heir = [], {}
    for i, parent in enumerate(parents, 1):
        if parent not in heir or radii[i] > radii[heir[parent]]:
            heir[parent] = i
    for i, parent in enumerate(parents, 1):
        bases.append(radii[parent] if heir[parent] == i else min(radii[parent], 1.4*radii[i]))
    return bases


def upright(way):
    """Turn +Z to `way` by way of +Y without a roll, so the sides of limbs that follow each other line up."""
    import numpy as np

    x, y, z = way
    turn = np.eye(4)
    if y > -.999:
        turn[:3, :3] = np.array([[1 - x*x/(1+y), x, -x*z/(1+y)], [-x, y, -z], [-x*z/(1+y), z, 1 - z*z/(1+y)]])
    else:
        turn[:3, :3] = np.diag([1, -1, -1])
    turn[:3, :3] = turn[:3, :3] @ [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    return turn


def bark_uv(limb, radius, density, pixels):
    """Cut the angular seam before orienting a Z-up tapered segment."""
    import numpy as np

    limb.unmerge_vertices()
    x, y, z = limb.vertices.T
    theta = (np.arctan2(y, x) % (2*np.pi)).reshape(-1, 3)
    theta[(np.ptp(theta, axis=1)[:, None] > np.pi) & (theta < np.pi)] += 2*np.pi
    uv = np.column_stack([theta.ravel()*radius, z])
    cap = np.repeat(abs(limb.face_normals[:, 2]) > .999999, 3)
    uv[cap] = limb.vertices[cap, :2]
    return uv * density / pixels


def fit(step, solid=True):
    """Grow the plant, with fewer leaves, sides and then clusters until it keeps the triangle budget."""
    import numpy as np

    budget = step.get("max_triangles")
    full = step.get("count", crown.COUNTS[crown.habit(step)])
    least = None
    for leaves, shares in ((crown.LEAFLETS, (1, .8, .6)), (10, (1, .8, .6, .45, .33, .25)), (6, (.33, .25, .18, .12, .08, .05, .02))):
        for share in shares:
            rng = np.random.default_rng(step["seed"])
            count = max(1, round(full*share))
            points, parents, radii, leafy = skeleton(step, rng, count)
            bases = limb_bases(parents, radii)
            sides = step["sides"] if leaves > 6 else min(step["sides"], 5)
            around = [sides if r > .3*radii[0] else max(3, sides-2) for r in bases]
            kept = sorted(leafy)
            if step["leaves"] < 1:
                kept = [i for i in kept if rng.random() < step["leaves"]]
            each = 4 if not solid else 4*max(leaves, 5) if crown.habit(step) == "conifer" else 20 + 4*leaves
            total = sum(4*n for n in around) + (4*around[0] if flares(step) else 0) + each*len(kept)
            least = min(least or total, total)
            if not budget or total <= budget:
                return points, parents, radii, bases, around, kept, leaves, count, rng
    raise ValueError(f"max_triangles is too low: this plant needs at least {least}")


def flares(step):
    return crown.habit(step) in ("tree", "conifer")


def cards(end, angle, radius, texture, material):
    import numpy as np
    import trimesh as tm

    quads, faces = [], []
    for i, tilt in enumerate((.4, -.65)):
        yaw = angle + i*np.pi/2
        across = np.array([np.cos(yaw), 0, np.sin(yaw)]) * radius * texture.width / texture.height
        up = np.array([-np.sin(yaw)*np.sin(tilt), np.cos(tilt), np.cos(yaw)*np.sin(tilt)]) * 2*radius
        quads.extend([end-across, end+across, end+across+up, end-across+up])
        faces.extend((np.array([[0, 1, 2], [0, 2, 3]]) + 4*i).tolist())
    mesh = tm.Trimesh(vertices=quads, faces=faces, process=False)
    uv = [[0, 0], [1, 0], [1, 1], [0, 1]]*2
    mesh.visual = tm.visual.TextureVisuals(uv=uv, material=material)
    return mesh


def silhouette(mesh, size, quads=(), mask=None):
    import numpy as np
    from PIL import Image, ImageDraw, ImageChops

    preview = Image.new("L", (size*2, size))
    scores = []
    for view, axis in enumerate([0, 2]):
        vertices = np.vstack((mesh.vertices, np.asarray(quads).reshape(-1, 3)))
        coords = vertices[:, [axis, 1]] * [1, -1]
        span = np.ptp(coords, axis=0)
        coords = (coords-coords.min(axis=0)-span/2) * ((size-2)/span.max()) + size/2

        def raster(scale):
            image = Image.new("L", (size*scale, size*scale))
            draw = ImageDraw.Draw(image)
            for triangle in (coords[mesh.faces]*scale).reshape(-1, 6).tolist():
                draw.polygon(triangle, fill=255)
            # Composite the silhouette of each card in the same projected frame.
            for a, b, _, d in (coords[len(mesh.vertices):]*scale).reshape(-1, 4, 2):
                matrix = np.column_stack(((b-a)/mask.width, (a-d)/mask.height))
                if abs(np.linalg.det(matrix)) > 1e-12:
                    inv = np.linalg.inv(matrix)
                    affine = np.column_stack((inv, -inv @ d)).ravel()
                    card = mask.transform(image.size, Image.Transform.AFFINE, affine)
                    image = ImageChops.lighter(image, card)
            return image

        low = raster(1)
        preview.paste(low, (view*size, 0))
        actual = np.array(low) > 0
        ref = np.array(raster(4).resize(low.size, Image.Resampling.BOX)) >= 128
        scores.append(float((actual & ref).sum() / (actual | ref).sum()))
    return preview, scores


def run(step, dest, resolve, render):
    import numpy as np
    import trimesh as tm
    from PIL import Image
    from trimesh.visual.material import PBRMaterial

    report = dict(units="m", up="+Y")
    kit.settings(step, resolve, report)
    density = report["texels_per_meter"]
    bark = foliage = mask = None
    if "bark" in step:
        with Image.open(resolve(step["bark"])) as im:
            bark = depth_map.eight_bit(im).convert("RGB")
    wood = PBRMaterial(name="branch", metallicFactor=0., baseColorTexture=bark,
                       baseColorFactor=None if bark else [*np.rint(crown.linear([112, 86, 62])).astype(int).tolist(), 255])
    if "foliage" in step:
        with Image.open(resolve(step["foliage"])) as im:
            foliage = depth_map.eight_bit(im).convert("RGBA")
        mask = foliage.getchannel("A").point(lambda v: 255 if v >= 128 else 0)
        if not mask.getbbox():
            raise ValueError("No visible foliage above the alpha cutoff")
        leaves = PBRMaterial(name="foliage", baseColorTexture=foliage, alphaMode="MASK",
                             doubleSided=True, alphaCutoff=.5, metallicFactor=0.)

    points, parents, radii, bases, around, leafy, leaflets, count, rng = fit(step, foliage is None)
    kind = crown.habit(step)
    leaf_radius = crown.cluster_size(kind, step, count)
    leafy, joints = set(leafy), set(parents)
    height = max(np.ptp(points[:, 1]), 1e-9)
    middle = points[:, ::2].mean(axis=0)
    usual = np.median([np.linalg.norm(points[i]-points[parents[i-1]]) for i in leafy]) if leafy else 1
    wide = max(np.linalg.norm(points[:, ::2]-middle, axis=1).max(), 1e-9)
    scene = tm.Scene()
    branches, solids, quads = [], [], []
    for i, parent in enumerate(parents, 1):
        start, end = points[parent], points[i]
        delta = end-start
        length = np.linalg.norm(delta)
        r = bases[i-1]
        profile = [[0, 0], [r, 0], [radii[i], length], [0, length]]
        if i == 1 and flares(step):                        # the foot widens into the ground
            foot = min(2.5*r, .5*length)
            profile[1:2] = [[1.55*r, 0], [1.12*r, .4*foot], [r + (radii[i]-r)*foot/length, foot]]
        # trimesh drops triangles under 1e-8 square metres, which thin twigs of a small plant have. A power of two is exact.
        larger = 2.**max(0, np.ceil(-np.log2(min(r, radii[i], length))))
        limb = tm.creation.revolve(np.multiply(profile, larger), sections=around[i-1])
        limb.vertices /= larger
        uv = bark_uv(limb, r, density, bark.size if bark else (512, 512))
        transform = upright(delta/length)
        transform[:3, 3] = start
        cap = (limb.vertices[:, 2] == length) & (limb.vertices[:, :2] == 0).all(axis=1)
        limb.apply_transform(transform)
        limb.vertices[cap] = end
        limb.visual = tm.visual.TextureVisuals(uv=uv, material=wood)
        solids.append(limb)
        name = f"branch_{i}"
        scene.add_geometry(limb, node_name=name, geom_name=name)
        row = dict(id=i, parent=parent, pivot=start.tolist(), end=end.tolist(), node=name)
        if i in leafy:
            row["leaves"] = f"cluster_{i}"
            grown = leaf_radius*rng.uniform(.72, 1.28)
            if foliage:
                leaf = cards(end, rng.uniform(0, 2*np.pi), grown, foliage, leaves)
                quads.extend(leaf.vertices)
            else:
                # Clusters inside and below the crown get less light.
                inside = np.linalg.norm(end[::2]-middle)/wide
                light = (.72 + .24*(end[1]-points[:, 1].min())/height + .14*inside)*rng.uniform(.88, 1.12)
                colour = np.array(crown.LEAVES[kind])
                if kind == "conifer":
                    more = 1 if step.get("max_triangles") else np.clip(3*length/usual, 1, 6)
                    v, f, rgb, normals = crown.frond(start, end, light, round(leaflets*more), colour, rng)
                else:
                    v, f, rgb, normals = crown.clump(end, grown, light, leaflets, colour, rng)
                leaf = tm.Trimesh(v, f, vertex_normals=normals, process=False)
                leaf.visual.vertex_colors = np.column_stack((np.clip(np.rint(rgb), 0, 255), np.full(len(v), 255))).astype(np.uint8)
                solids.append(leaf)
            scene.add_geometry(leaf, node_name=row["leaves"], geom_name=row["leaves"])
        branches.append(row)
    path = dest / "plant.glb"

    def name_clusters(doc):
        if foliage or not leafy:
            return
        # Keep the individual vertex colours under a named neutral material.
        index = len(doc["materials"])
        doc["materials"].append(dict(name="foliage", pbrMetallicRoughness=dict(metallicFactor=0)))
        for mesh in doc["meshes"]:
            if mesh["name"].startswith("cluster_"):
                mesh["primitives"][0]["material"] = index

    scene.export(path, tree_postprocessor=name_clusters, include_normals=True)
    vertices, faces = tm.util.append_faces([m.vertices for m in solids], [m.faces for m in solids])
    geometry = tm.Trimesh(vertices=vertices, faces=faces, process=False)
    preview, iou = silhouette(geometry, step["distance_px"], quads, mask)
    preview.save(dest / "distance.png")
    report.update(shape=kind, clusters=len(leafy), triangles=sum(len(g.faces) for g in scene.geometry.values()),
                  branches=branches, root=points[0].tolist(), anchors={"root": points[0].tolist()},
                  size=scene.extents.tolist(), silhouette_iou=iou, views=["+Z", "+X"],
                  material_ids={name: "branch" if name.startswith("branch_") else "foliage"
                                for name in scene.graph.nodes_geometry},
                  foliage_texels_per_meter=foliage.height/(2*leaf_radius) if foliage else None)
    kit.record(path, report)
    return path


def measure(step, path):
    import numpy as np
    import trimesh as tm

    report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    scene = tm.load_scene(path, process=False)
    ends = {0: report["root"]}
    for row in report["branches"]:
        mesh = scene.geometry[scene.graph[row["node"]][1]]
        if (row["pivot"] != ends.get(row["parent"]) or row["id"] in ends
                or not all(np.any(np.all(mesh.vertices == np.float32(row[key]), axis=1))
                           for key in ("pivot", "end"))
                or ("leaves" in row and row["leaves"] not in scene.graph.nodes_geometry)):
            return {"connected": False}
        ends[row["id"]] = row["end"]
    return {"connected": len(ends) > 1, "silhouette_iou": min(report["silhouette_iou"]),
            "triangles": sum(len(g.faces) for g in scene.geometry.values())}
