"""Measure and paint a rigid maker solid from its isolated drawings."""

import json

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
import trimesh as tm
from PIL import Image
from scipy.spatial import cKDTree
from capabilities.retexture.raster import fill
from capabilities.objectfit.wrap_module.grown_field import transform


def contour(mask):
    curves = cv2.findContours(
        mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]
    if not curves:
        raise ValueError("No visible outline. Check alpha and orientation.")
    return np.vstack(curves)[:, 0, :].astype(float)


def trace(xy, faces):
    origin = np.floor(xy.min(0)).astype(int) - 3
    points = np.rint(xy - origin).astype("int32")
    mask = np.zeros(tuple(points.max(0)[::-1] + 4), np.uint8)
    for tri in points[faces]:
        cv2.fillConvexPoly(mask, tri, 1)
    return contour(mask) + origin


def axes(i):
    return transform(-np.pi * i / 2, 1) * [1, -1, 1]


def measure(cards, mesh):
    boxes = np.array([a.size for a in cards])
    w, h, d = mesh.extents
    expected = (
        np.array([boxes[:, 1].mean(), boxes[::2, 0].mean()]) / boxes[1::2, 0].mean()
    )
    actual = np.array([h, w]) / d
    p95 = []
    for i, im in enumerate(cards):
        ref = contour(np.asarray(im)[:, :, 3] > 127)
        xy = ((mesh.vertices - mesh.bounds.mean(0)) @ axes(i))[:, :2]
        length = boxes[1::2, 0].mean()
        edge = trace(xy * (length / d) + (boxes[i] - 1) / 2, mesh.faces)
        p95.append(
            max(
                np.percentile(cKDTree(a).query(b)[0], 95)
                for a, b in ((ref, edge), (edge, ref))
            )
            / length
        )
    error = actual / expected - 1
    longest = np.maximum(expected.max(), 1.0)
    relative = np.asarray(p95) / longest
    issues = []
    for i, j, axis, place in [(0, 2, 0, "width"), (1, 3, 0, "depth"), (0, 2, 1, "height"), (1, 3, 1, "height")]:
        values = boxes[[i, j], axis]
        difference = float(np.ptp(values) / values.mean())
        if difference > .03:
            issues.append(dict(views=[f"{n*90:03}" for n in (i,j)], place=place,
                               difference=difference*100, unit="%", limit=3.,
                               what="Opposite cards disagree on the extent of the piece."))
    return dict(
        card_hw_over_depth=expected.tolist(),
        mesh_hw_over_depth=actual.tolist(),
        relative_error=error.tolist(),
        p95=p95,
        p95_longest=relative.tolist(),
        drawings_disagree=issues, needs_review=bool(issues),
        passed=bool(issues or (max(relative) <= 0.03 and max(abs(error)) <= 0.03)),
    )


def render(scene, i, size=1500):
    v = np.vstack([m.vertices for m in scene.geometry.values()])
    mid = (v.max(0) + v.min(0)) / 2
    scale = 0.91 * size / np.ptp(v, axis=0).max()
    z = np.full((size, size), np.inf)
    pix = np.full((size, size, 3), 224, np.uint8)
    for m in scene.geometry.values():
        xyz = (m.vertices - mid) @ axes(i)
        xy = xyz[:, :2] * scale + size / 2
        f, b, _, depth = fill(xy[m.faces], (size, size), -xyz[m.faces, 2])
        visible = (f >= 0) & (z > depth)
        z[visible] = depth[visible]
        ids = m.faces[f[visible]]
        wt = b[visible, :, None]
        normal = tm.unitize((m.vertex_normals[ids] * wt).sum(1) @ axes(i))
        light = 0.93 + 0.07 * np.clip(normal @ [-0.42, -0.43, 0.8], -1, 1)
        mat = getattr(m.visual, "material", None)
        if getattr(mat, "baseColorTexture", None) is not None:
            rgb = mat.to_color((m.visual.uv[ids] * wt).sum(1))[:, :3]
        elif mat is not None and getattr(mat, "baseColorFactor", None) is not None:
            rgb = 255 * (np.array(mat.baseColorFactor[:3]) / 255) ** (1 / 2.2)
        else:
            rgb = np.array([162, 162, 162])
            light = 0.72 + 0.28 * normal @ [-0.42, -0.43, 0.8]
        pix[visible] = np.clip(rgb * light[:, None], 0, 255)
    return Image.fromarray(pix), np.isfinite(z)


def split_cards(folder, dest):
    """Make registered, separately masked cards for a detected lap joint."""
    import item_overlap

    cards = [
        Image.open(folder / f"{a:03}.png").convert("RGBA") for a in range(0, 360, 90)
    ]
    reading = item_overlap.inspect(cards)
    if reading["plates"] != 2:
        raise ValueError("No matching transverse shadows in opposite views.")
    for side in ("upper", "lower"):
        d = dest / side
        d.mkdir(exist_ok=True, parents=True)
        for i, (im, info) in enumerate(zip(cards, reading["views"])):
            x, y, r, b = im.getbbox()
            h, w = b - y, r - x
            u = np.arange(w)
            v = np.arange(h)[:, None]
            base = h * (info["fraction"] + info["slope"] * (u / w - 0.5))
            rgba = np.array(im)
            patch = rgba[y:b, x:r]
            # Refine the line with the strongest nearby continuous shadow.
            grey = cv2.GaussianBlur(patch[:, :, :3].mean(2), (0, 0), max(1, h * 0.006))
            score = (
                grey
                + 100 * ((v - base) / (0.11 * h)) ** 2
                + 500 * (patch[:, :, 3] < 128)
            )
            from scipy.ndimage import gaussian_filter1d

            curve = gaussian_filter1d(score.argmin(0).astype(float), w * 0.038)
            keep = v < curve if side == "upper" else v >= curve - h * 0.035
            patch[~keep] = 0
            Image.fromarray(rgba).save(d / f"{90 * i:03}.png")
    (dest / "split.json").write_text(json.dumps(reading, indent=2))


def register(folder):
    paths = [folder / f"{a:03}.png" for a in range(0, 360, 90)]
    patches = []
    for p in paths:
        im = Image.open(p).convert("RGBA")
        patches.append(im.crop(im.getbbox()))
    height = int(np.median([p.height for p in patches]))
    edge = round(1.2 * max(height, max(p.width for p in patches)))
    for f, p in zip(paths, patches):
        card = Image.new("RGBA", (edge, edge))
        card.paste(
            p.resize((p.width, height), Image.Resampling.LANCZOS),
            ((edge - p.width) // 2, (edge - height) // 2),
        )
        card.save(f)


def card_scale(metrics):
    # Balance correction about the common factor, never beyond four percent.
    h, w = metrics["card_hw_over_depth"]
    H, W = metrics["mesh_hw_over_depth"]
    ratios = np.array([w / W, h / H, 1.0])
    return np.clip(ratios * 2 / (ratios.max() + ratios.min()), 0.96, 1.04)


def contact_weight(angle):
    """A measured contact contributes equally regardless of the camera yaw."""
    return 1


def motif_sides(mesh, xyz, cards, score):
    """Route chart boundaries through plain material on the face graph."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import maximum_flow, breadth_first_order

    points = xyz[mesh.faces].mean(1)
    ink = np.zeros_like(score)
    score = score.copy()
    for i, im in enumerate(cards):
        pix = np.asarray(im)
        x, y = (
            np.rint(((points @ axes(i))[:, :2] + 0.5) * (np.array(im.size) - 1))
            .astype(int)
            .T
        )
        inside = pix[:, :, 3] > 127
        lum = pix[:, :, :3].mean(2)
        dark = (lum < np.median(lum[inside]) - 45) & inside
        ink[:, i] = cv2.dilate(dark.astype("uint8"), np.ones((5, 5), np.uint8))[y, x]
        score[:, i] -= 1.5 * (~inside[y, x])
    front = score[:, ::2].argmax(1) * 2
    side = score[:, 1::2].argmax(1) * 2 + 1
    n = len(front)
    ix = np.arange(n)
    bias = score[ix, front] - score[ix, side]
    marked = np.maximum(ink[ix, front], ink[ix, side])
    a, b = mesh.face_adjacency.T
    cost = 4 + 55 * (marked[a] + marked[b])
    capacity = coo_matrix(
        (
            np.r_[
                cost, cost, np.maximum(bias, 0) * 30, np.maximum(-bias, 0) * 30
            ].astype("int32"),
            (np.r_[a, b, ix * 0 + n, ix], np.r_[b, a, ix, ix * 0 + n + 1]),
        ),
        shape=(n + 2, n + 2),
    ).tocsr()
    residual = capacity - maximum_flow(capacity, n, n + 1).flow
    residual.eliminate_zeros()
    reach = breadth_first_order(residual, n, return_predecessors=False)
    selected = np.zeros(n, bool)
    selected[reach[reach < n]] = True
    return np.where(selected, front, side)


def atlas(mesh, ids, uv, tex, roughness):
    visual = tm.visual.TextureVisuals(
        uv=uv,
        material=tm.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(np.clip(tex, 0, 255).astype("uint8")),
            metallicFactor=0.0,
            roughnessFactor=roughness,
        ),
    )
    return tm.Trimesh(
        mesh.vertices[ids],
        np.arange(len(ids)).reshape(-1, 3),
        vertex_normals=mesh.vertex_normals[ids],
        visual=visual,
        process=False,
    )


def project_cards(
    mesh, cards, pattern=False, blend=False, hollow=False, grounded=False
):
    """Orthographic card charts in local axes. No geometry edits or relief."""
    from scipy.ndimage import distance_transform_edt

    xyz = (mesh.vertices - mesh.bounds.mean(0)) / mesh.extents
    ids = mesh.faces.ravel()
    normals = mesh.vertex_normals[mesh.faces].mean(1)
    heights = []
    field = mesh.vertex_normals
    band, dist = None, None
    adjacency = None
    if pattern:
        # Fine chips in the raw tessellation cannot decide which card owns a face.
        adjacency = tm.smoothing.laplacian_calculation(mesh)
        field = mesh.vertex_normals.copy()
        for _ in range(16):
            field = 0.5 * field + 0.5 * (adjacency @ field)
        normals = tm.unitize(field[mesh.faces].mean(1))
    votes = normals + 0.85 * xyz[mesh.faces].mean(1)
    score = votes @ np.array([[0, 1, 0, -1], [0, 0, 0, 0], [1, 0, -1, 0]])
    side = (
        motif_sides(mesh, xyz, cards, score)
        if pattern or blend
        else np.argmax(score, 1)
    ).repeat(3)
    # Facing is tested independently of the graph cut. A graph label is
    # permission to use one drawing, never to project the back of it.
    owner = side[::3]
    direction = np.array([[0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0]])[owner]
    facing = np.sum(direction * normals, axis=1)
    plain = facing < 0.5
    if hollow:
        # Classify the facing relative to the centre of the concavity.
        # The outer wall never receives the inside strap image.
        inside = np.sum(normals * xyz[mesh.faces].mean(1), axis=1) < 0
        plain |= (owner == 2) & ~inside
        # On an open shell the interior faces the mouth and lies inside
        # its projected rim. The rear drawing cannot reach the outside.
        plain |= (owner == 2) & (mesh.face_normals[:, 2] > -0.5)
    uv = np.zeros((len(ids), 2))
    w, h = np.max([im.size for im in cards], axis=0)
    tex = np.zeros((2 * h, 2 * w, 3), np.uint8)
    samples = np.concatenate(
        [
            np.asarray(c)[:, :, :3][np.asarray(c)[:, :, 3] > 127]
            for c in (cards[:1] if hollow else cards)
        ]
    )
    base_color = np.percentile(samples, 70 if pattern else 50, axis=0)
    if grounded:
        # Track a continuous dark line separating tread and upper. Use the
        # same longitudinal coordinate on every chart, including the toe.
        from scipy.ndimage import gaussian_filter1d

        for i in (1, 3):
            a = np.asarray(cards[i])
            lum = a[:, :, :3].mean(2)
            mask = a[:, :, 3] > 127
            foot = mask.shape[0] - 1 - mask[::-1].argmax(0)
            cols = np.arange(mask.shape[1])
            dark = lum < np.percentile(lum[mask], 65) * 0.34
            search = (foot[None, :] - np.arange(mask.shape[0])[:, None]) / mask.shape[0]
            valid = dark & mask & (search > 0.045) & (search < 0.25)
            body = valid.any(0)
            if body.mean() > 0.6:
                y = np.interp(cols, cols[body], valid.argmax(0)[body])
                line = gaussian_filter1d(y, mask.shape[1] * 0.025) / mask.shape[0]
                heights.append(
                    np.interp(
                        0.5 + (xyz @ axes(i))[:, 0],
                        np.linspace(0, 1, len(line)),
                        0.5 - line,
                    )
                )
    if pattern:
        # Locate the physical fold at the zero of the smoothed normal
        # along the thin axis. Interpolate signed distance across each
        # crossing triangle so a narrow ink line cannot skip a triangle.
        _, axes3 = np.linalg.eigh(np.cov(mesh.vertices.T))
        facing_axis = field @ axes3[:, 0]
        for _ in range(32):
            facing_axis = 0.5 * (facing_axis + adjacency @ facing_axis)
        edges = mesh.edges_unique
        a, b = edges[
            (facing_axis[edges[:, 0]] >= 0) != (facing_axis[edges[:, 1]] >= 0)
        ].T
        if len(a):
            t = facing_axis[a] / (facing_axis[a] - facing_axis[b])
            contour3 = (
                mesh.vertices[a] + (mesh.vertices[b] - mesh.vertices[a]) * t[:, None]
            )
            dist = cKDTree(contour3).query(mesh.vertices)[0] / mesh.extents.max()
            dist *= np.sign(facing_axis)
        else:
            dist = np.ones(len(mesh.vertices))
        band = (dist[mesh.faces].min(1) < 0.012) & (dist[mesh.faces].max(1) > -0.012)
        plain |= band
    centers, labels = (), ()
    if blend:
        # Determine the seam in 3D and project its distance field per chart.
        # The low frequencies meet in the common colour of the shared edge.
        adj = mesh.face_adjacency
        cut = side[3 * adj[:, 0]] != side[3 * adj[:, 1]]
        seam = mesh.face_adjacency_edges[cut]
        centers = xyz[seam].mean(1)
        labels = side[3 * adj[cut]]
    for i, im in enumerate(cards):
        image = np.array(im)
        mask = image[:, :, 3] > 127
        distance = distance_transform_edt(mask)
        safe = distance >= max(1, min(im.size) * 0.012)
        if not safe.any():
            safe = mask
        index = distance_transform_edt(
            ~safe, return_indices=True, return_distances=False
        )
        panel = image[tuple(index)][:, :, :3]
        if (
            blend
            and not pattern
            and not hollow
            and not (grounded and len(heights) == 2)
            and len(centers)
        ):
            selected = np.any(labels == i, 1)
            row = centers[selected]
            if len(row):

                def pixels(j):
                    return np.rint(
                        ((row @ axes(j))[:, :2] + 0.5) * (np.array(cards[j].size) - 1)
                    ).astype(int)

                mates = labels[selected].sum(1) - i
                shared = np.zeros((len(row), 3), float)
                x, y = pixels(i).T
                for j in np.unique(mates):
                    xx, yy = pixels(j)[mates == j].T
                    shared[mates == j] = np.asarray(cards[j])[yy, xx, :3]
                base = cv2.GaussianBlur(
                    panel.astype("f"), (0, 0), max(1, min(im.size) * 0.012)
                )
                gap = shared - base[y, x]
                good = (np.linalg.norm(gap, axis=1) < 85) & safe[y, x]
                if good.any():
                    band = np.zeros_like(base)
                    band[y[good], x[good]] = gap[good] / 2
                    seen = np.zeros_like(mask)
                    seen[y[good], x[good]] = True
                    dist, nearest = distance_transform_edt(~seen, return_indices=True)
                    delta = band[tuple(nearest)]
                    delta = cv2.GaussianBlur(
                        delta, (0, 0), max(1, min(im.size) * 0.015)
                    )
                    weight = np.maximum(0, 1 - dist / (0.08 * max(w, h)))
                    weight *= np.clip(
                        1 - np.linalg.norm(panel - base, axis=2) / 35, 0, 1
                    )
                    panel = np.clip(panel + delta * weight[:, :, None], 0, 255).astype(
                        "uint8"
                    )
        if hollow and i != 2:
            # Retain narrow high-contrast scratches independently of the
            # low frequency lighting and the card's outer silhouette.
            low = cv2.GaussianBlur(
                panel.astype("f"), (0, 0), max(1, min(im.size) * 0.008)
            )
            detail = panel - low
            detail[distance < min(im.size) * 0.04] = 0
            panel = np.clip(base_color + detail, 0, 255).astype("uint8")
        if grounded and len(heights) == 2:
            # Outline ink is already represented by the tread course.
            panel[distance < min(im.size) * 0.045] = base_color
            # The owning chart keeps even a one-view mark at valid incidence.
        if pattern:
            panel[distance < min(im.size) * 0.05] = base_color
            # Leave the far edge unmarked to avoid extruding a stroke
            # across the tangent on narrow faces.
            panel[~safe] = np.median(panel[safe], axis=0)
        ox, oy = w * (i % 2), h * (i // 2)
        tex[oy : oy + im.height, ox : ox + im.width] = panel
        chosen = side == i
        pos = xyz[ids[chosen]] @ axes(i)
        if (pattern or grounded or hollow) and len(pos):
            xx, yy = np.rint((pos[:, :2] + 0.5) * (np.array(im.size) - 1)).astype(int).T
            edge = distance[yy, xx].reshape(-1, 3).mean(1)
            plain[owner == i] |= edge < max(
                1, min(im.size) * (0.031 if pattern else 0.019)
            )
        px = (pos[:, :2] + 0.5) * (np.array(im.size) - 1) + 0.5
        uv[chosen] = ((px + [ox, oy]) / [2 * w, 2 * h]) * [1, -1] + [0, 1]
    if pattern or grounded or hollow:
        bottom, tread = None, base_color
        if grounded:
            bottom = xyz[mesh.faces, 1].mean(1) < -0.4
            # Use a plain sole swatch from the contact strip.
            pixels = []
            for c in cards[1::2]:
                strip = np.asarray(c)[int(0.91 * c.height) :]
                pixels.extend(strip[:, :, :3][strip[:, :, 3] > 127])
            tread = np.median(pixels, 0) if len(pixels) else base_color
        # A separate strip in the atlas supplies plain edge colour. Use
        # interpolated distance for the ink line, independent of triangle size.
        pad = np.full((32, 2 * w, 3), base_color, dtype=np.uint8)
        if pattern:
            pad[:, round(0.43 * w) : round(0.57 * w)] = np.percentile(
                samples, 3, axis=0
            )
        if grounded:
            pad[:, w:] = tread
        flat = plain.repeat(3)
        uv[flat, 0] = 0.35
        if grounded:
            uv[flat & bottom.repeat(3), 0] = 0.75
        if pattern:
            uv[band.repeat(3), 0] = np.clip(
                0.25 + dist[ids[band.repeat(3)]] * 10, 0.01, 0.49
            )
        if grounded and len(heights) == 2:
            level = xyz[:, 1] - np.mean(heights, axis=0)
            around = level[mesh.faces].min(1) < 0.075
            pad[:, int(0.47 * w * 2) : int(0.53 * w * 2)] = np.percentile(
                samples, 1, axis=0
            )
            flat |= around.repeat(3)
            uv[around.repeat(3), 0] = np.clip(
                0.5 - 3 * level[ids[around.repeat(3)]], 0.05, 0.95
            )
        # Pad both rows equally so the two chart boundaries stay at
        # half width and half height even on small drawings.
        row = (uv[:, 1] >= 0.5).astype(int)
        uv[:, 1] = (uv[:, 1] * 2 * h + 16 * (1 + row)) / (2 * h + 32)
        uv[flat, 1] = 8 / (2 * h + 32)
        tex = np.vstack((tex[:h], pad[:16], tex[h:], pad[16:]))
    return atlas(mesh, ids, uv, tex, 0.32 if hollow else 0.44)


def card_images(folder):
    cards = []
    for a in range(0, 360, 90):
        im = Image.open(folder / f"{a:03}.png").convert("RGBA")
        cards.append(im.crop(im.getbbox()))
    return cards


def separate(folder, parts, reference, dest):
    """Register two independent maker solids at the split card centres."""
    split_cards(folder, reference)
    scene = tm.Scene()
    metrics = {}
    for name in ("upper", "lower"):
        partial = parts / name
        cards = card_images(partial)
        mesh = tm.load_scene(partial / "surface.glb", process=False).to_geometry()
        raw = measure(cards, mesh)
        factors = card_scale(raw)
        mesh.apply_translation(-mesh.bounds.mean(0))
        mesh.apply_scale(factors)
        adjusted = measure(cards, mesh)
        offsets = []
        for a in range(0, 360, 90):
            f = f"{a:03}.png"
            x, y, r, b = Image.open(reference / name / f).getbbox()
            full = np.array(Image.open(folder / f).getbbox()).reshape(2, 2).mean(0)
            offsets.append([*((np.array([x + r, y + b]) / 2) - full), r - x])
        offsets = np.array(offsets)
        dx = (offsets[0, 0] - offsets[2, 0]) / 2
        dz = (offsets[3, 0] - offsets[1, 0]) / 2
        mid = np.array([dx, -np.mean(offsets[:, 1]), dz])
        mesh.apply_scale(offsets[1::2, 2].mean() / mesh.extents[2])
        mesh.apply_translation(mid)
        metrics[name] = dict(
            raw=raw,
            adjusted=adjusted,
            axis_factors=factors.tolist(),
            center_px=mid.tolist(),
        )
        scene.add_geometry(project_cards(mesh, cards, pattern=True), geom_name=name)
    (dest / "split.json").write_text(json.dumps(metrics, indent=2))
    scene.export(dest / "local.glb")
    return scene


def compare(plan):
    """Read-only isolated card check, including the bounded scale correction."""
    from pathlib import Path

    cards = card_images(Path(plan["cards"]))
    mesh = tm.load_scene(Path(plan["raw"]) / "color.glb", process=False).to_geometry()
    raw = measure(cards, mesh)
    factors = card_scale(raw)
    scaled = measure(cards, mesh.apply_scale(factors))
    return dict(
        raw=raw,
        axis_factors=factors.tolist(),
        scaled_card=scaled,
        card_passed=scaled["passed"],
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="JSON with cards and raw folder paths")
    args = parser.parse_args()
    try:
        print(json.dumps(compare(json.loads(args.plan.read_text())), indent=2))
    except (OSError, KeyError, ValueError) as error:
        parser.error(
            f"{error}. Check cards/000,090,180,270.png and raw/color.glb. Run python tools/artpipe/item_card_fit.py {args.plan}"
        )
