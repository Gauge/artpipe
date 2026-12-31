"""Connect supported shell openings to the common silhouette field."""

from dataclasses import replace

import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
)

from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill
from .plate_panels import camera_rays
from . import grown_field


def separate_outline(mesh, camera, evidence):
    """Keep only the turning side of the volume for section measurements."""
    result = {}
    for angle, mark in evidence.items():
        view = camera["views"][angle]
        xy, inv = project(mesh.vertices, camera, view)
        mask, _, _, _ = fill(xy[mesh.faces], mark.seen.shape[::-1], -inv[mesh.faces])
        occupied = mask >= 0
        y, x = np.nonzero(mark.own)
        left = np.argmax(occupied[y], axis=1)
        right = occupied.shape[1] - 1 - np.argmax(occupied[y, ::-1], axis=1)
        centre = (left + right) * .5
        sign = np.where(x < centre, -1., 1.)
        edge = np.where(sign < 0, left, right)
        signed = (x - edge) * sign
        mm = camera["distance_m"] * 1000 / view["focal_pixels"]
        # An exterior edge has face depth on only one side. At an armhole
        # the ray still crosses the uncut volume on both sides.
        backed = occupied[y].any(axis=1) & (signed * mm >= -5.)
        sdf = distance_transform_edt(mark.seen) - distance_transform_edt(~mark.seen)
        dy, dx = np.gradient(gaussian_filter(sdf, 2.0))
        sideways = abs(dx[y, x]) > .70 * abs(dy[y, x])
        # An underlayer may supply the same turning edge in any view.
        # Limit that continuation to its nearby receding silhouette.
        supported = mark.silhouette[y, x] | (signed * mm <= 7.)
        turning = backed & sideways & supported
        silhouette = np.zeros_like(mark.silhouette)
        silhouette[y[turning], x[turning]] = True
        result[angle] = replace(mark, silhouette=silhouette)
    return result


def _thin_outline(mark, above, silhouette, thickness_mm, pixels_per_mm):
    """Offset observed thin-layer silhouettes toward the supported section."""
    joined = mark.seen | above
    y, x = np.nonzero(silhouette & above & ~mark.unknown)
    signed = distance_transform_edt(joined) - distance_transform_edt(~joined)
    dy, dx = np.gradient(gaussian_filter(signed, 1.25))
    inward = np.c_[dx[y, x], dy[y, x]]
    inward /= np.maximum(1e-8, np.linalg.norm(inward, axis=1, keepdims=True))
    return np.c_[x, y] + 0.5 + inward * thickness_mm * pixels_per_mm


def match_sections(mesh, camera, evidence, overlays=None):
    """Seed width and asymmetric depth from cardinal silhouette stations."""
    vertices = mesh.vertices.copy()
    lower, upper = mesh.bounds[:, 1]
    stations = np.linspace(lower, upper, 9)
    spacing = stations[1] - stations[0]
    measured = {(axis, sign): [] for axis in (0, 2) for sign in (-1, 1)}
    for angle, mark in evidence.items():
        view = camera["views"][angle]
        yaw = np.deg2rad(view["turn"])
        across = np.array([np.cos(yaw), -np.sin(yaw)])
        axis = 0 if abs(across[0]) >= abs(across[1]) else 2
        if abs(across[axis // 2]) < np.cos(np.deg2rad(12)):
            continue
        pixels = np.argwhere(mark.silhouette)[:, ::-1] + 0.5
        proxy = (overlays or {}).get(angle)
        if proxy is not None:
            mask, silhouette, thickness = proxy
            scale = view["focal_pixels"] / (1000 * camera["distance_m"])
            pixels = np.vstack(
                (pixels, _thin_outline(mark, mask, silhouette, thickness, scale))
            )
        if not len(pixels):
            continue
        eye, direction = camera_rays(pixels, camera, view)
        transverse = 2 - axis
        hits = eye + direction * (-eye[transverse] / direction[:, transverse, None])
        for sign in (-1, 1):
            distance = hits[:, axis] * sign
            selected = distance > 0.035
            measured[axis, sign].extend(np.c_[hits[selected, 1], distance[selected]])
    for (axis, sign), samples in measured.items():
        if not samples:
            continue
        height, size = np.asarray(samples).T
        scale = np.ones_like(stations)
        weight = np.zeros_like(stations)
        valid_vertices = vertices[:, axis] * sign > 0
        for index, station in enumerate(stations):
            near = abs(height - station) <= spacing
            section = valid_vertices & (abs(vertices[:, 1] - station) <= spacing)
            if near.sum() >= 3 and section.any():
                source = np.quantile(sign * vertices[section, axis], 0.98)
                scale[index] = np.clip(
                    np.quantile(size[near], 0.80) / source, 0.90, 2.5
                )
                weight[index] = 1
        # Extend measured changes by a few sections with a smooth falloff
        # rather than pulling a hidden opening to the end of a card.
        smooth = gaussian_filter(weight, 1.75)
        gain = gaussian_filter((scale - 1) * weight, 1.75) / np.maximum(0.20, smooth)
        taper = PchipInterpolator(stations, gain)
        vertices[valid_vertices, axis] *= 1 + taper(vertices[valid_vertices, 1])
    mesh.vertices = vertices


def fit_shape(
    mesh,
    camera,
    evidence,
    *,
    overlays=None,
    roll_degrees=3.0,
    rim_matches=None,
    steps=16,
):
    """Fit geometry with all views in the same normal equation, in millimetres."""
    center = np.array([0.0, mesh.bounds[:, 1].mean(), 0.0]) * 1000
    local_mesh = trimesh.Trimesh(
        mesh.vertices * 1000 - center, mesh.faces, process=False
    )
    observations = []
    for angle, mark in evidence.items():
        view = camera["views"][angle]
        target = np.argwhere(mark.silhouette)[:, ::-1] + 0.5
        overlay = (overlays or {}).get(angle)
        proxies = np.empty((0, 2))
        if overlay is not None:
            above, silhouette, thickness_mm = overlay
            pixels_per_mm = view["focal_pixels"] / (1000 * camera["distance_m"])
            proxies = _thin_outline(
                mark, above, silhouette, thickness_mm, pixels_per_mm
            )
        trust = np.r_[np.ones(len(target)), np.full(len(proxies), 0.5)]
        original_view = dict(view)
        prior = original_view.pop("image_adjustment", None)
        pivot = project(center[None] * 0.001, camera, original_view)[0][0]
        initial = np.zeros(3)
        if prior is not None:
            initial = np.asarray(prior[:3], dtype=float).copy()
            lever = pivot - prior[3:]
            initial[:2] += lever @ grown_field.rotation(initial[2]) - lever
        observations.append(
            dict(
                angle=int(angle),
                side=0,
                axes=np.eye(3),
                pos=center.copy(),
                edges=mark,
                view=original_view,
                camera=camera,
                silhouette_targets=np.vstack((target, proxies)),
                silhouette_confidence=trust,
                initial_pose=initial,
                roll_degrees=roll_degrees,
                limit=0.02 * view.get("figure_height_px", mark.seen.shape[0]),
                registered=True,
                recenter=False,
                height_intervals=5,
            )
        )
    if rim_matches is None and not any(
        len(o["silhouette_targets"]) for o in observations
    ):
        return {}
    shift = grown_field.fit(
        local_mesh,
        observations,
        steps=steps,
        rim_matches=rim_matches,
        finish_pose=False,
    )
    mesh.vertices += shift * 0.001
    result = {}
    for obs in observations:
        angle = f"{obs['angle']:03}"
        view = camera["views"][angle]
        turn = np.degrees(np.arctan2(obs["axes"][2, 0], obs["axes"][2, 2]))
        view["turn"] -= turn
        view["image_adjustment"] = np.r_[obs["pose"], obs["pivot"]].tolist()
        result[angle] = {
            "silhouette_samples": len(obs["target"]),
            "thin_layer_samples": int(
                np.count_nonzero(obs["silhouette_confidence"] == 0.5)
            ),
            "silhouette_p95_mm": obs["p95"],
            "rim_p95_mm": obs.get("rim_p95"),
        }
    return result
