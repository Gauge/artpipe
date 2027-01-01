"""Straighten a compact flat attachment from registered sheet marks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def corners(mask):
    contours = cv.findContours(
        mask.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )[0]
    if not contours:
        return
    hull = cv.convexHull(max(contours, key=cv.contourArea))
    if cv.contourArea(hull) < 100:
        return
    box = cv.boxPoints(cv.minAreaRect(hull))
    for e in np.arange(0.015, 0.085, 0.005):
        poly = cv.approxPolyDP(hull, e * cv.arcLength(hull, True), True)
        if len(poly) == 4 and cv.contourArea(poly) > 0.76 * cv.contourArea(hull):
            box = poly[:, 0].astype("float32")
            break
    order = np.argsort(box[:, 1])
    top, bottom = box[order[:2]], box[order[2:]]
    return np.vstack((top[np.argsort(top[:, 0])], bottom[np.argsort(-bottom[:, 0])]))


def size(q):
    return np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1).reshape(2, 2).mean(0)


def rectify(image, q, width, height):
    target = np.float32(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    )
    return cv.warpPerspective(
        image,
        cv.getPerspectiveTransform(q, target),
        (width, height),
        flags=cv.INTER_CUBIC,
    )


def between(image, left, right):
    """Look for a closed rim in the intermediate view, using both adjacent colours."""
    a, b = [p[0] for p in (left, right)]
    h, w = np.mean([size(a), size(b)], axis=0)
    if (
        max(h, w) > min(image.shape[:2]) * 0.20
        or min(size(a)[0], size(b)[0]) < 0.8 * h
        or w < 0.5 * h
    ):
        return
    y = (a[:, 1].mean() + b[:, 1].mean()) / 2
    x = (a[:, 0].mean() + b[:, 0].mean()) / 2
    lo = max(0, int(y - h))
    hi = min(len(image), int(y + h))
    shade = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    tones = np.median(
        [np.median(rectify(im, q, 20, 20), axis=(0, 1)) for q, im in (left, right)],
        axis=0,
    )
    if tones.mean() < 1:
        return
    best = -1
    result = None
    for shear in np.linspace(-0.3, 0.3, 5):
        for angle in range(-30, 31, 5):
            for ratio in np.arange(1.0, 1.51, 0.05):
                hh, ww = int(np.ceil(h)), int(w * ratio)
                roi = shade[lo:hi, max(0, int(x - 2 * w)) : int(x + 2 * w)]
                n = int(np.hypot(hh, ww)) + 6
                if n > min(roi.shape):
                    continue
                q = cv.boxPoints(((n / 2, n / 2), (ww, hh), angle))[[1, 2, 3, 0]]
                q[:, 0] -= shear * (q[:, 1] - n / 2)
                template = np.zeros((n, n), np.float32)
                cv.fillConvexPoly(template, q.astype(int), 1)
                cv.polylines(template, [q.astype(int)], True, -2, 1)
                rim = cv.matchTemplate(
                    roi.astype(np.float32),
                    (template < 0).astype(np.float32),
                    cv.TM_CCORR,
                ) / np.sum(template < 0)
                diff = np.minimum(35, np.abs(roi.astype(np.float32) - tones.mean()))
                inner = cv.matchTemplate(
                    diff.astype(np.float32),
                    (template > 0).astype(np.float32),
                    cv.TM_CCORR,
                ) / np.sum(template > 0)
                score = 1 - (rim + 0.45 * inner) / tones.mean()
                _, val, _, loc = cv.minMaxLoc(score)
                candidate = q + np.float32(
                    [loc[0] + max(0, int(x - 2 * w)), loc[1] + lo]
                )
                delta = np.linalg.norm(
                    np.median(rectify(image, candidate, 20, 20), axis=(0, 1)) - tones
                )
                val -= delta / 200 + abs(candidate[:, 0].mean() - x) / (7 * w)
                if abs(candidate[:, 0].mean() - x) > 1.5 * w:
                    continue
                if val > best:
                    best, result = val, candidate
    if result is not None and best > 0:
        # Fit each lateral edge to its own dark outline. A perspective
        # drawing need not have parallel edges even after deskewing.
        low = max(1, round(0.5 * w))
        offsets = np.unique(
            np.linspace(-low, low, min(2 * low + 1, 49)).round().astype(int)
        )
        u, v = np.meshgrid(offsets, offsets)
        u, v = u[abs(u - v) < low], v[abs(u - v) < low]
        d = np.linspace(u, v, 30)[3:-3].round().astype(int)
        for i, j in ((0, 3), (1, 2)):
            line = np.linspace(result[i], result[j], 30)[3:-3].round().astype(int)
            stripe = shade[
                line[:, 1, None].clip(0, len(shade) - 1),
                np.clip(line[:, 0, None] + d, 0, shade.shape[1] - 1),
            ]
            penalty = np.median(stripe, axis=0) + 0.25 * np.mean(abs(d), axis=0)
            index = np.argmin(penalty)
            result[[i, j], 0] += [u[index], v[index]]
        # Intersect the top and bottom rims with the measured side lines.
        for i, j in ((0, 1), (3, 2)):
            line = np.linspace(result[i], result[j], 30)[3:-3].round().astype(int)
            stripe = shade[
                np.clip(line[:, 1, None] + d, 0, len(shade) - 1),
                np.clip(line[:, 0, None], 0, shade.shape[1] - 1),
            ]
            penalty = np.percentile(stripe, 65, axis=0) + 0.4 * np.mean(abs(d), axis=0)
            penalty[np.maximum(abs(u), abs(v)) > h * 0.25] = np.inf
            index = np.argmin(penalty)
            for k, dy in ((i, u[index]), (j, v[index])):
                edge = result[k] - result[3 - k]
                if abs(edge[1]) > 1:
                    result[k] += edge * (dy / edge[1])
        if not cv.isContourConvex(result):
            return
    return result if best > 0 else None


def collect(root, key, labels):
    sheet = root / "1-sheet"
    found = {}
    for path in sorted(labels.glob(f"*/{key}.png")):
        a = int(path.parent.name)
        image = cv.imread(str(sheet / f"view_{a:03}.png"))
        q = corners(cv.imread(str(path), 0) > 127)
        if q is not None and image is not None:
            found[a] = q, image
    if not found:
        # Earlier runs retained the placed alpha only.
        for path in sorted((root / "2-layers" / key).glob("object_???.png")):
            a = int(path.stem[-3:])
            rgba = cv.imread(str(path), cv.IMREAD_UNCHANGED)
            im = cv.imread(str(sheet / f"view_{a:03}.png"))
            if im is not None and rgba.shape == (*im.shape[:2], 4):
                q = corners(rgba[:, :, 3] > 127)
                if q is not None:
                    found[a] = q, im
    for a in list(found):
        mid, b = (a + 45) % 360, (a + 90) % 360
        path = sheet / f"view_{mid:03}.png"
        if mid in found or b not in found or not path.is_file():
            continue
        im = cv.imread(str(path))
        q = between(im, found[a], found[b])
        if q is not None:
            found[mid] = q, im
    return found


def prepare(root, key, out, labels):
    if not key.isidentifier():
        raise ValueError("Expected a layer identifier")
    views = collect(root, key, labels)
    if len(views) < 2:
        raise ValueError("Need two visible marks")
    ordered = sorted(views, key=lambda a: size(views[a][0])[1], reverse=True)[:2]
    height = np.median([size(q)[0] for q, _ in views.values()])
    width = size(views[ordered[0]][0])[1]
    ratio = float(width / height)
    if not 0.04 < ratio < 10:
        raise ValueError("Degenerate attachment")
    out.mkdir(parents=True, exist_ok=True)
    from item_draw import square

    for i, a in enumerate(ordered):
        q, image = views[a]
        patch = rectify(image, q, int(800 * ratio), 800)
        guide = square(np.dstack((patch, np.full(patch.shape[:2], 255, np.uint8))), 840)
        cv.imwrite(str(out / f"guide{i}-mask.png"), guide[:, :, 3])
        guide[guide[:, :, 3] == 0] = 255
        cv.imwrite(str(out / f"guide{i}.png"), guide[:, :, :3])
    report = dict(
        views=ordered,
        aspect=ratio,
        corners={str(a): q.tolist() for a, (q, _) in views.items()},
    )
    (out / "rectified.json").write_text(json.dumps(report, indent=2))
    return report


def guide_pixels(out, index):
    """The rectified field is rectangular, including even pure white material."""
    image = cv.imread(str(out / f"guide{index}.png"))
    path = out / f"guide{index}-mask.png"
    if path.exists():
        mask = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != image.shape[:2] or not mask.any():
            raise ValueError("Invalid guide outline")
    else:
        # Legacy guides have exactly white padding. Keep everything inside
        # its outer rectangle, including white marks or a blank field.
        mask = np.uint8(np.any(image != 255, axis=2))
        if not mask.any():
            return image
    x, y, w, h = cv.boundingRect(mask)
    return image[y : y + h, x : x + w]


def band(out):
    report = json.loads((out / "rectified.json").read_text())
    if 0.1 <= report["aspect"] <= 10:
        return False
    # A narrow hanging end already has a complete lengthwise pattern.
    # Use its actual width here, without stretching the edge view over it.
    strip = guide_pixels(out, 0)
    h, w = strip.shape[:2]
    if h > w:
        strip = cv.rotate(strip, cv.ROTATE_90_COUNTERCLOCKWISE)
    cv.imwrite(str(out / "strip.png"), strip)
    (out / "line.json").write_text(
        json.dumps(dict(form="band", views=report["views"], aspect=report["aspect"]))
    )
    return True


def plan(out, description, seed):
    prompt = (
        f"Restore the two views of {description} as one crisp orthographic front. "
        "Copy the silhouette, colour, fine grain and exact number of fasteners from the first image. "
        "Use the second only to resolve missing detail. Complete the corners and rim. "
        "Nothing else. Isolate on pure white. Smooth rim. No stitching, lettering, shadows or added decoration."
    )
    step = dict(
        id="draw",
        kind="edit",
        engine="klein",
        input=str(out.resolve() / "guide0.png"),
        references=[str(out.resolve() / "guide1.png")],
        seed=seed,
        width=1024,
        height=1024,
        steps=4,
        keep_source=False,
        crop_context=None,
        prompt=prompt,
    )
    (out / "front.json").write_text(
        json.dumps(dict(name="flat-front", steps=[step]), indent=2)
    )


def complete(out, front, seed):
    from item_draw import cutout

    report = json.loads((out / "rectified.json").read_text())
    ratio = report["aspect"]
    raw = cutout(cv.imread(str(front)))
    w = round(880 * min(1, ratio))
    h = round(w / ratio)
    im = cv.resize(raw, (w, h), interpolation=cv.INTER_CUBIC)
    mask = im[:, :, 3] > 127
    pix = cv.cvtColor(im[:, :, :3], cv.COLOR_BGR2Lab).astype(float)
    fields = [cv.cvtColor(guide_pixels(out, i), cv.COLOR_BGR2Lab) for i in range(2)]
    lab = fields[0]
    target = np.mean(
        [np.median(field.reshape(-1, 3), axis=0) for field in fields], axis=0
    )
    target[0] = max(target[0], np.percentile(lab[:, :, 0], 75))
    median = np.median(pix[mask], 0)
    value = target + (pix - median) * [0.86, 0.5, 0.5]
    # Suppress invented dark marks along a smooth reference rim.
    distance = cv.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv.DIST_L2, 5)[
        1:-1, 1:-1
    ]
    if ratio > 0.5 and ratio < 2:
        # Only replace dark periodic cuts where the guide has smooth grain.
        sheet = cv.resize(lab[:, :, 0], (w, h))
        low = cv.GaussianBlur(
            sheet.astype(np.float32), (0, 0), max(1, min(w, h) * 0.012)
        )
        # Only transfer light along the fold. Hardware stays in one position.
        profile = np.median(low, axis=1, keepdims=True)
        broad = cv.GaussianBlur(value[:, :, 0], (0, 0), 0.02 * min(h, w))
        band = (distance > 0.022 * min(w, h)) & (distance < 0.16 * min(w, h))
        value[band, 0] = broad[band]
        value[band, 1:] = target[1:]
        value[:, :, 0] += np.clip(profile - np.median(profile), -20, 35)
    hardware = (pix[:, :, 0] > median[0] + 25) & (
        np.linalg.norm(pix[:, :, 1:] - 128, axis=2) < 10
    )
    value[hardware] = pix[hardware]
    im[:, :, :3] = cv.cvtColor(np.uint8(np.clip(value, 0, 255)), cv.COLOR_Lab2BGR)
    # Continue the quiet grain from the interior. No repeated hardware on the reverse.
    back = im.copy()
    back[:, :, :3] = cv.resize(im[h // 4 : h // 2, w // 4 : 3 * w // 4, :3], (w, h))
    depth = max(4, round(min(w, h) * 0.25))
    edge = cv.resize(back, (depth, h))
    edge[:, depth // 4 : depth // 3, :3] //= 2
    job = dict(
        id="asset",
        kind="mesh",
        resolution=1024,
        seed=seed,
        faces=64000,
        material="pbr",
        matte="alpha",
    )
    for name, a, view in [
        ("front", "000", im),
        ("back", "180", back),
        ("left", "090", edge),
        ("right", "270", edge[:, ::-1]),
    ]:
        canvas = np.zeros((1024, 1024, 4), np.uint8)
        x, y = (1024 - view.shape[1]) // 2, (1024 - h) // 2
        canvas[y : y + h, x : x + view.shape[1]] = view
        path = out.resolve() / (a + ".png")
        cv.imwrite(str(path), canvas)
        job[name] = str(path)
    (out / "shape.json").write_text(
        json.dumps(dict(name="flat-shape", seed=seed, steps=[job]), indent=2)
    )


def retain_body(mesh):
    """Remove detached crumbs only. Weld positions for the test, keeping the UV seams."""
    import trimesh

    welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    welded.merge_vertices()
    groups = trimesh.graph.connected_components(
        welded.face_adjacency, nodes=np.arange(len(mesh.faces)), min_len=1
    )
    area = mesh.area_faces
    largest = max(groups, key=lambda group: area[group].sum())
    dropped = len(area) - len(largest)
    if dropped and area[largest].sum() > 0.995 * area.sum():
        mesh.update_faces(np.sort(largest))
        mesh.remove_unreferenced_vertices()
        return dropped
    return 0


def sheet_grain(rgb, guides):
    """Keep the primary view's grain, with broad pigment from both observations.

    Only the leading guide locates hardware. Secondary views often show a
    different number of fastenings because one is occluded.
    """
    h, w = rgb.shape[:2]
    seen = []
    for guide in guides:
        if guide is None:
            continue
        seen.append(cv.resize(guide, (w, h)).astype(np.float32))
    if not seen:
        return rgb
    primary = seen[0]
    tone = np.mean([np.median(a.reshape(-1, 3), axis=0) for a in seen], axis=0)
    broad = cv.GaussianBlur(primary, (0, 0), max(1, min(w, h) * 0.025))
    detail = primary - broad
    result = 0.18 * rgb + 0.82 * broad + detail
    # Preserve the dark rolled outline where the corners touch ground.
    margin = np.minimum(
        np.minimum(np.arange(w), np.arange(w)[::-1])[None, :] / w,
        np.minimum(np.arange(h), np.arange(h)[::-1])[:, None] / h,
    )
    keep = np.clip(margin / 0.037, 0, 1)[..., None]
    # A rotated silhouette can include a wedge of background at a corner.
    corners = (
        np.minimum(np.arange(w), np.arange(w)[::-1])[None, :] / w
        + np.minimum(np.arange(h), np.arange(h)[::-1])[:, None] / h
    )
    keep *= np.clip((corners - 0.13) / 0.11, 0, 1)[..., None]
    keep[(margin < 0.1) & (primary.mean(2) > tone.mean() * 2.45)] = 0
    result = rgb * (1 - keep) + result * keep
    result += tone - np.median(primary.reshape(-1, 3), axis=0)
    # Neutral compact highlights get their value range from the actual
    # fastening, never from the generated specular reflection.
    light = primary.mean(2)
    neutral = (
        (np.ptp(primary, axis=2) < np.ptp(tone) * 0.65)
        & (light > tone.mean() * 1.24)
        & (margin > 0.06)
    )
    if neutral.any():
        cap = np.percentile(light[neutral], 94)
        result[neutral] = np.minimum(primary[neutral], cap)
    return np.clip(result, 0, 255).astype(np.uint8)


def bake(out, run):
    """Reproject the completed front and reverse without changing generated vertices."""
    import shutil
    import trimesh
    from PIL import Image
    from scipy.ndimage import distance_transform_edt, binary_erosion
    from capabilities.retexture.raster import fill

    folder = out / "_shape"
    folder.mkdir(exist_ok=True)
    mesh = trimesh.load(run / "asset/pass-01.glb", force="mesh", process=False)
    dropped = retain_body(mesh)
    uv = mesh.visual.uv.copy()
    uv[:, 1] = 1 - uv[:, 1]
    resolution = 1024
    faces, bary, *_ = fill(uv[mesh.faces] * resolution, (resolution, resolution))
    live = faces >= 0
    xyz = (mesh.vertices[mesh.faces[faces[live]]] * bary[live, :, None]).sum(1)
    if not live.any() or min(mesh.extents) <= 0:
        raise ValueError("Degenerate flat mesh or missing texture coordinates")
    coords = (xyz - mesh.bounds[0]) / mesh.extents
    atlas = np.zeros((*live.shape, 3), np.uint8)
    pixels = atlas[live]
    for angle in ("000", "090", "180", "270"):
        path = out / f"{angle}.png"
        shutil.copy(path, folder)
        if angle in ("090", "270"):
            continue
        with Image.open(path) as image:
            rgba = np.asarray(image.crop(image.getbbox()))
        solid = binary_erosion(rgba[:, :, 3] > 220, iterations=4)
        rgb = rgba[
            tuple(
                distance_transform_edt(
                    ~solid, return_indices=True, return_distances=False
                )
            )
        ][:, :, :3]
        if angle == "000":
            rgb = sheet_grain(
                rgb,
                [guide_pixels(out, i)[:, :, ::-1] for i in range(2)],
            )
        side = (coords[:, 2] > 0.5) == (angle == "000")
        u, v = coords[side, :2].T
        if angle == "180":
            u = 1 - u
        pixels[side] = rgb[
            np.rint((1 - v) * (len(rgb) - 1)).astype(int),
            np.rint(u * (rgb.shape[1] - 1)).astype(int),
        ]
    atlas[live] = pixels
    atlas = atlas[
        tuple(
            distance_transform_edt(~live, return_indices=True, return_distances=False)
        )
    ]
    mesh.visual.material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(atlas), roughnessFactor=0.9, metallicFactor=0
    )
    mesh.export(folder / "color.glb")
    surface = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    surface.merge_vertices()
    surface.export(folder / "surface.glb")
    (folder / "mesh.json").write_text(
        json.dumps(
            dict(
                vertices=len(mesh.vertices),
                triangles=len(mesh.faces),
                components=surface.body_count,
            )
        )
    )

    report = dict(
        run=run.name,
        seed=json.loads((out / "shape.json").read_text())["seed"],
        faces=len(mesh.faces),
        discarded_faces=dropped,
        components=surface.body_count,
        bounds=mesh.bounds.tolist(),
        watertight=surface.is_watertight,
        paint_kept_triangles=True,
        hand_repairs=[],
        reference=json.loads((out / "rectified.json").read_text()),
    )
    (folder / "shape.json").write_text(json.dumps(report, indent=2))


def queued(job):
    import os
    import subprocess
    from item_draw import ROOT
    from paths import cli_command

    job = job.resolve()
    for command in (["plan", job], ["doctor", "--job", job], ["run", job]):
        with job.with_suffix(".log").open("a") as log:
            result = subprocess.run(
                cli_command(*command, root=ROOT),
                cwd=ROOT,
                encoding="utf-8",
                stdout=subprocess.PIPE,
                stderr=log,
            )
        job.with_suffix("." + command[0]).write_text(result.stdout)
        if result.returncode or not json.loads(result.stdout).get("ok"):
            raise RuntimeError(
                f"{command[0]} failed for {job}. See the saved log and result."
            )
    output = json.loads(job.with_suffix(".run").read_text())
    step = json.loads(job.read_text())["steps"][0]["id"]
    return Path(os.getenv("ARTPIPE_HOME") or ROOT) / output["results"][step]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("key")
    parser.add_argument("out", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--drawing-seed", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--run",
        action="store_true",
        help="Plan, doctor, queue and paint both stages in a fresh output directory",
    )
    mode.add_argument("--front", type=Path)
    mode.add_argument("--bake", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    if args.run and args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a fresh output folder for a new take.")
    from owned_paths import check_tree, empty_folder, unused
    if args.bake or args.front:
        check_tree(args.out)
    else:
        empty_folder(args.out)
    if args.bake:
        unused(args.out / "_shape")
        bake(args.out, args.bake)
    elif args.front:
        unused(*(args.out / name for name in ("000.png", "090.png", "180.png", "270.png", "shape.json")))
        complete(args.out, args.front, args.seed)
    else:
        prepare(
            args.root,
            args.key,
            args.out,
            args.labels or args.root / "2-layers/_work/00-dressed/labels",
        )
        if band(args.out):
            return
        name = args.name
        if not name and (args.root / "character.json").exists():
            layers = json.loads((args.root / "character.json").read_text()).get(
                "layers", []
            )
            name = next(
                (row.get("name") for row in layers if row.get("id") == args.key), None
            )
        plan(
            args.out,
            name or args.key.replace("_", " "),
            args.drawing_seed if args.drawing_seed is not None else args.seed,
        )
        if args.run:
            complete(args.out, queued(args.out / "front.json"), args.seed)
            shape = queued(args.out / "shape.json")
            bake(args.out, shape.parents[1])


if __name__ == "__main__":
    main()
