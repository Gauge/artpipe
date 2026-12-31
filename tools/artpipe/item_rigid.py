"""Card-defined solids for step six. No fitted-body displacement field."""

from pathlib import Path
import json
import re
import cv2
import numpy as np
import trimesh as tm
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree

import item_card_fit as fit
import item_overlap


def enamel(material):
    return bool(
        set(re.findall(r"[a-z]+", (material or "").lower()))
        & {
            "metal",
            "painted",
            "lacquered",
            "lacquer",
            "plastic",
            "glass",
            "ceramic",
            "steel",
        }
    )


def finish_shell(mesh):
    """Diffuse sub-5% detail and roll one closed course on a shallow cap."""
    m = mesh.copy()
    m.merge_vertices(merge_tex=True, merge_norm=True)
    hollow = abs(m.volume / m.convex_hull.volume) < 0.4
    length = m.extents.max()
    scale = 0.05 * length
    edge = np.median(m.edges_unique_length)
    steps = int(np.clip(np.ceil((scale / (np.pi * edge)) ** 2), 4, 48))
    adj = tm.smoothing.laplacian_calculation(m)
    v = m.vertices.copy()
    for _ in range(steps):
        v += 0.55 * (adj @ v - v)
    if hollow:
        # Fair small raised returns on a hollow wall before tracing the rim.
        for _ in range(2):
            v += 0.55 * (adj @ v - v)
    v = m.bounds[0] + (v - v.min(0)) * m.extents / np.ptp(v, 0)
    m.vertices = v
    # Fit the longest two principal directions. The shorter dimension is
    # the dome normal. Do not put a cap rim on a nearly spherical solid.
    _, basis = np.linalg.eigh(np.cov(v.T))
    uvw = (v - v.mean(0)) @ basis
    spans = np.ptp(uvw, 0)
    if spans[0] > 0.68 * spans[-1] and abs(m.volume / m.convex_hull.volume) > 0.4:
        return m, None
    # On a hollow shell, a concavity can make the covariance ambiguous.
    if hollow:
        normal = m.convex_hull
        axis = normal.face_normals[np.argmax(normal.area_faces)]
        axis = axis / np.linalg.norm(axis)
        basis = tm.geometry.align_vectors(axis, [1, 0, 0])[:3, :3].T
        uvw = (v - v.mean(0)) @ basis
    xy = uvw[:, 1:]
    xy -= (xy.max(0) + xy.min(0)) / 2
    phase = np.arctan2(xy[:, 1], xy[:, 0])
    radius = np.linalg.norm(xy, axis=1)
    n = 128
    sector = np.rint(phase * n / (2 * np.pi)).astype(int) % n
    idx = np.arange(n)
    if hollow:
        # Fair the elevated lip along its measured course, compressing
        # isolated spikes without flattening the return into the wall.
        axial = uvw[:, 0]
        peaks = np.full(n, -np.inf)
        np.maximum.at(peaks, sector, axial)
        known = np.isfinite(peaks)
        peaks = np.interp(idx, idx[known], peaks[known], period=n)
        clean = nd.gaussian_filter1d(
            nd.median_filter(peaks, 11, mode="wrap"), n / 12, mode="wrap"
        )
        limit = np.interp(phase * n / (2 * np.pi), idx, clean, period=n)
        # Very short projecting ridges at the return are compressed
        # towards the measured course with continuous first derivative.
        over = np.maximum(0, axial - limit + 0.55 * scale)
        v -= (over - 0.45 * scale * np.tanh(over / (0.45 * scale)))[:, None] * basis[
            :, 0
        ]
        m.vertices = v
        radius = (v - v.mean(0)) @ basis[:, 0] + 0.7 * radius
    samples = np.array(
        [
            np.argmax(np.where(sector == k, radius, -np.inf))
            if np.any(sector == k)
            else -1
            for k in idx
        ]
    )
    ok = samples >= 0
    if ok.sum() < n * 0.7:
        return m, None
    arc = np.column_stack(
        [np.interp(idx, idx[ok], c[samples[ok]], period=n) for c in v.T]
    )
    # A single smooth periodic course suppresses isolated tabs and the
    # small ripples at the ends of the radial sections.
    arc = nd.gaussian_filter1d(arc, 4.2, axis=0, mode="wrap")
    arc = nd.gaussian_filter1d(arc, 1.6, axis=0, mode="wrap")
    # An enclosed volume has no exposed sawtooth. The bead meets the
    # shell along the smoothed boundary and has one radius everywhere.
    # A discontinuous sector offset makes a saw at the silhouette.
    # Interpolate a filtered displacement around the periodic course.
    distance, _ = cKDTree(arc).query(v)
    delta = arc - v[samples.clip(0)]
    delta[~ok] = 0
    delta = nd.gaussian_filter1d(delta, 1, axis=0, mode="wrap")
    offset = np.column_stack(
        [np.interp(phase * n / (2 * np.pi), idx, c, period=n) for c in delta.T]
    )
    weight = np.exp(-((distance / scale) ** 2))
    m.vertices = v + np.clip(offset, -scale * 0.2, scale * 0.2) * weight[:, None]
    tangent = tm.unitize(np.roll(arc, -1, axis=0) - np.roll(arc, 1, axis=0))
    normal = tm.unitize(np.cross(tangent, basis[:, 0]))
    cross = np.cross(normal, tangent)
    t = np.arange(12) * 2 * np.pi / 12
    bead = arc[:, None] + 0.009 * length * (
        normal[:, None] * np.cos(t)[None, :, None]
        + cross[:, None] * np.sin(t)[None, :, None]
    )
    a = np.arange(n * 12).reshape(n, 12)
    b = np.roll(a, -1, axis=1)
    c = np.roll(a, -1, axis=0)
    d = np.roll(b, -1, axis=0)
    faces = np.vstack(
        [np.stack(q, axis=2).reshape(-1, 3) for q in ((a, b, c), (c, b, d))]
    )
    rim = tm.Trimesh(bead.reshape(-1, 3), faces, process=False)
    if rim.volume < 0:
        rim.invert()
    return m, rim


def neutralize(cards):
    """Remove the smooth illuminant while preserving sharp dark detail."""
    result = []
    for card in cards:
        arr = np.array(card)
        mask = arr[:, :, 3] > 127
        rgb = arr[:, :, :3].astype("f")
        # Glints shift the base towards white over a broad, low-contrast
        # region. Estimate the pigment before subtracting any light.
        level = np.median(rgb[mask], axis=0)
        sigma = max(1.0, min(card.size) * 0.013)

        def blur(a):
            return cv2.GaussianBlur(a, (0, 0), sigma)

        low = blur(rgb * mask[:, :, None]) / np.maximum(
            blur(mask.astype("f"))[:, :, None], 0.001
        )
        residual = rgb - low
        sheen = low - level
        vec = 255 - level
        amount = np.clip((sheen @ vec) / (vec @ vec + 1e-5), 0, 1)
        mismatch = np.linalg.norm(sheen - amount[:, :, None] * vec, axis=2)
        # Isolate sharp chips and etched lines even on a lit patch.
        protect = np.clip((np.max(abs(residual), axis=2) - 12) / 24, 0, 1)
        weight = np.exp(-((mismatch / 36) ** 2)) * (1 - protect)
        target = level + residual * 0.78
        rgb += (target - rgb) * weight[:, :, None]
        arr[:, :, :3] = np.clip(rgb, 0, 255)
        result.append(Image.fromarray(arr))
    return result


def sole_edge(m):
    """Fair tiny changes in the tread edge without closing the gaps."""
    n = m.copy()
    n.merge_vertices(merge_tex=True, merge_norm=True)
    v = n.vertices.copy()
    adj = tm.smoothing.laplacian_calculation(n)
    for _ in range(12):
        v += 0.45 * (adj @ v - v)
    delta = v - n.vertices
    weight = np.clip(
        (0.29 - (n.vertices[:, 1] - n.bounds[0, 1]) / n.extents[1]) / 0.09, 0, 1
    )
    peak = m.extents.max() * 0.002
    delta *= np.minimum(weight, peak / np.maximum(1e-9, np.linalg.norm(delta, axis=1)))[
        :, None
    ]
    # An abrupt step at the end of a rounded tread is a local concavity.
    # Fill only that end, leaving the heel break and arch untouched.
    if n.extents[2] > 1.25 * n.extents[0]:
        gap = (n.bounds[1, 2] - n.vertices[:, 2]) / n.extents[2]
        tip = (gap < 0.10) & (weight > 0)
        if tip.any():
            xyz = n.vertices[tip]
            closest, depth, _ = tm.proximity.closest_point(n.convex_hull, xyz)
            strength = np.clip((0.10 - gap[tip]) / 0.04, 0, 1) * weight[tip]
            strength *= np.clip(2 - depth / (0.02 * n.extents[2]), 0, 0.98)
            delta[tip] += strength[:, None] * (closest - xyz - delta[tip])
            for _ in range(4):
                points = n.vertices + delta
                delta[tip] += 0.4 * strength[:, None] * (adj @ points - points)[tip]
    result = m.copy()
    result.vertices += delta[cKDTree(n.vertices).query(m.vertices)[1]]
    return result


def make(raw, cards, material, pattern=False, grounded=False):
    source = tm.load_scene(raw / "color.glb", process=False)
    mesh = source.to_geometry()
    original = fit.measure(cards, mesh)
    scale = fit.card_scale(original)
    smooth = enamel(material)
    rim = None
    if smooth:
        mesh, rim = finish_shell(mesh)
    errors = []
    for i, card in enumerate(cards):
        image, mask = fit.render(source, i, 512)

        def lab(a, valid):
            if not valid.any():
                raise ValueError(
                    "No visible colour sample. Check the card alpha and mesh orientation."
                )
            color = cv2.cvtColor(np.float32(a[:, :, :3]) / 255, cv2.COLOR_RGB2LAB)
            return np.median(color[valid], axis=0)

        arr = np.asarray(card)
        errors.append(
            (lab(np.asarray(image), mask) - lab(arr, arr[:, :, 3] > 127)).tolist()
        )
    retain = (
        not smooth
        and not pattern
        and (abs(np.array(errors)) <= [4, 3, 3]).all()
        and all(
            getattr(getattr(m.visual, "material", None), "baseColorTexture", None)
            is not None
            for m in source.geometry.values()
        )
    )
    if grounded:
        mesh = sole_edge(mesh)
    if retain:
        scene = (
            tm.Scene(sole_edge(next(iter(source.geometry.values()))))
            if grounded and len(source.geometry) == 1
            else source
        )
    else:
        paint = neutralize(cards) if smooth else cards
        scene = tm.Scene(
            fit.project_cards(
                mesh,
                paint,
                pattern,
                blend=True,
                hollow=rim is not None,
                grounded=grounded,
            )
        )
        if rim is not None:
            rgb = np.vstack(
                [np.asarray(c)[:, :, :3][np.asarray(c)[:, :, 3] > 127] for c in paint]
            )
            rim.visual = tm.visual.TextureVisuals(
                uv=np.zeros((len(rim.vertices), 2)),
                material=tm.visual.material.PBRMaterial(
                    baseColorTexture=Image.new(
                        "RGB", (2, 2), tuple(np.median(rgb, axis=0).astype(int))
                    ),
                    metallicFactor=0,
                    roughnessFactor=0.32,
                ),
            )
            scene.add_geometry(rim, geom_name="rolled_edge")
    scene.apply_transform(np.diag([*scale, 1]))
    unit = scene.to_geometry()
    report = dict(
        kind="card_solid",
        raw=original,
        scaled=fit.measure(cards, unit),
        axis_factors=scale.tolist(),
        bounds=unit.bounds.tolist(),
        rolled=rim is not None,
        paint="maker" if retain else "cards",
        lab_error=errors,
        overlap=item_overlap.inspect(cards),
    )
    return scene, report


def finish_layer(root, layer, raw, dest):
    source = root / "2-layers" / layer["id"]
    cards = None
    for folder in (source / "_straight", source / "_large"):
        if all((folder / f"{a:03}.png").is_file() for a in range(0, 360, 90)):
            cards = fit.card_images(folder)
            break
    if cards is None:
        cards = []
        for a in range(0, 360, 90):
            im = Image.open(source / f"object_{a:03}.png").convert("RGBA")
            cards.append(im.crop(im.getbbox()))
    scene, report = make(
        raw,
        cards,
        layer.get("material", ""),
        bool(layer.get("pattern")),
        layer.get("form") == "limb" and layer.get("ends") == "top",
    )
    if report["overlap"]["plates"] == 2 and all(
        (raw / f"{k}.glb").exists() for k in ("upper", "lower")
    ):
        from tempfile import TemporaryDirectory
        import shutil

        with TemporaryDirectory(dir=dest.parent) as scratch:
            parts = Path(scratch)
            for a, im in zip(range(0, 360, 90), cards):
                im.save(parts / f"{a:03}.png")
            fit.split_cards(parts, parts)
            for k in ("upper", "lower"):
                fit.register(parts / k)
                shutil.copyfile(raw / f"{k}.glb", parts / k / "surface.glb")
            height = scene.extents[1]
            scene = fit.separate(parts, parts, parts / "reference", parts)
            scene.apply_scale(height / scene.extents[1])
            report.update(
                parts=json.loads((parts / "split.json").read_text()),
                bounds=scene.bounds.tolist(),
                paint="per-plate cards",
                rolled=False,
                scaled=fit.measure(cards, scene.to_geometry()),
            )
    dest.mkdir(exist_ok=True, parents=True)
    scene.export(dest / "color.glb")
    scene.to_geometry().export(dest / "surface.glb")
    if not report["scaled"]["passed"]:
        report["open"] = [
            "Rigid card difference exceeds 3%. Review the isolated drawings and maker seed."
        ]
    if report["overlap"]["plates"] > 1 and "parts" not in report:
        report.setdefault("open", []).append(
            "Transverse overlap. Check for fused plates and rerun ./art character ROOT with four isolated drawings if fused."
        )
    return report
