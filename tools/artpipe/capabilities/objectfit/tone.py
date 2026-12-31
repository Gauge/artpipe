"""Match the tone of an existing atlas using registered drawing zones."""

from colorsys import rgb_to_hsv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill
from capabilities.objectfit.stack import lightness


def rgb(path, mode="RGB"):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def atlas_pixels(image, uv):
    height, width = image.shape[:2]
    xy = np.floor(uv * [width, -height] + [0, height]).astype(int)
    return np.clip(xy[:, 0], 0, width - 1), np.clip(xy[:, 1], 0, height - 1)


def group_owners(owners, specs):
    return {idx: specs[name].get("layer", name) for idx, name in owners.items()}


def samples(data, camera, specifications, owners, atlas):
    """Use only pixels actually won by the corresponding painted object."""
    points, faces = data["points"], data["faces"]
    alpha = data["colors"][:, 3]
    edges = points[faces[:, 1:]] - points[faces[:, 0, None]]
    normals = np.cross(edges[:, 0], edges[:, 1])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-9)
    by_texture = {index: {} for index in owners}
    angles = sorted({angle for item in specifications.values() for angle in item["views"]})
    for angle in angles:
        if angle not in camera["views"]:
            continue
        uv, depth = project(points, camera, camera["views"][angle])
        face, bary, _, _ = fill(
            uv[faces],
            camera["image_size"],
            -depth[faces],
            alpha=alpha[faces] if (alpha < 255).any() else None,
        )
        hit_y, hit_x = np.nonzero(face >= 0)
        hits = face[hit_y, hit_x]
        visible_textures = data["native_face_owner"][hits]
        yaw = np.deg2rad(camera["views"][angle]["turn"])
        light = [np.sin(yaw) * 0.75 - 0.20, 0.55, np.cos(yaw) * 0.75 + 0.15]
        old_shade = 0.93 + 0.11 * np.clip(normals[hits] @ light, 0, 1)
        for index, name in owners.items():
            item = specifications.get(name)
            if item is None or angle not in item["views"]:
                continue
            owned = visible_textures == index
            if not owned.any():
                continue
            entry = item["views"][angle]
            zone_masks = entry["zones"]
            drawn = rgb(entry["picture"])
            alpha_mask = rgb(entry["mask"], "RGBA")[:, :, 3] >= 240
            if entry["picture"] != entry["mask"]:
                from capabilities.objectfit.arm_paint import foreground
                alpha_mask &= foreground(drawn)
            y, x = hit_y[owned], hit_x[owned]
            local = (data["face_uv"][hits[owned]] * bary[y, x, :, None]).sum(axis=1)
            tx, ty = atlas_pixels(atlas[index], local)
            masks = {zone: alpha_mask & (rgb(path, "L") >= 128) for zone, path in zone_masks.items()}
            for zone, mask in (masks or {"whole": alpha_mask}).items():
                use = ndimage.binary_erosion(mask, iterations=2)[y, x]
                if zone_masks and use.sum() < 24:
                    # Tiny inlays may have no interior left after erosion.
                    use = mask[y, x]
                if use.sum() < max(3 if zone_masks else 24, 0.025 * mask.sum()):
                    continue
                reference = drawn[y[use], x[use]]
                by_texture[index].setdefault(zone, {})[angle] = {
                    "x": tx[use],
                    "y": ty[use],
                    "drawn": reference,
                    "old_shade": old_shade[owned][use],
                    "row": y[use],
                    "col": x[use],
                }
    return by_texture


def highlights(values):
    """Roll boosted highlights into the available range before atlas export."""
    excess = np.maximum(values - 200.0, 0.0)
    return np.rint(np.minimum(values, 200.0) + 55.0 * (1.0 - np.exp(-excess / 55.0))).astype(np.uint8)


def lab(pixels):
    rgb = np.ascontiguousarray(pixels.reshape(-1, 1, 3), dtype=np.float32) / 255.0
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab).reshape(pixels.shape)


def balance(image, zones, goals):
    """Remove baked broad shading in UV space with one target per material.

    Neighbourhoods pool all views before correction. A continuous field
    leaves the small-scale painted variation on both sides of a view seam.
    """
    h, w = image.shape[:2]
    cells_per_axis = 64
    votes = np.zeros((cells_per_axis, cells_per_axis, 4))
    for zone, views in zones.items():
        goal = goals[zone]
        for row in views.values():
            x, y = row["x"], row["y"]
            levels = lightness(image[y, x])
            delta = levels - np.median(levels)
            good = (delta >= -8) & (delta <= 15)
            cells = (y[good] * cells_per_axis // h, x[good] * cells_per_axis // w)
            np.add.at(votes[:, :, :3], cells, goal - lab(image[y[good], x[good]]))
            np.add.at(votes[:, :, 3], cells, 1)
    votes = ndimage.gaussian_filter(votes, (1, 1, 0))
    shift = votes[:, :, :3] / np.maximum(votes[:, :, 3:], 0.03)
    field = cv2.resize(shift, (w, h), interpolation=cv2.INTER_LINEAR)
    base = np.clip(image + 2.35 * field[:, :, 0:1], 0, 255)
    corrected = cv2.cvtColor(base.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    corrected[:, :, 1:] += field[:, :, 1:]
    restored = cv2.cvtColor(corrected, cv2.COLOR_Lab2RGB)
    return np.rint(restored * 255).clip(0, 254).astype(np.uint8)


def apply(image, zones, gains):
    """Apply one RGB gain to each zone, blending membership at zone borders."""
    if len(zones) == 1:
        return highlights(image * next(iter(gains.values())))
    height, width = image.shape[:2]
    vote = np.zeros((len(zones), height, width), np.float32)
    for index, views in enumerate(zones.values()):
        for row in views.values():
            np.add.at(vote[index], (row["y"], row["x"]), 1 / np.sqrt(len(row["x"])))
    known = vote.max(axis=0) > 0
    labels = vote.argmax(axis=0)
    if not known.all():
        nearest = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
        labels = labels[tuple(nearest)]
    gain_field = np.zeros((height, width, 3), np.float32)
    for index, gain in enumerate(gains.values()):
        confidence = ndimage.gaussian_filter((labels == index).astype(np.float32), 2.0)
        gain_field += confidence[:, :, None] * gain
    adjusted = image * gain_field
    return highlights(adjusted)


def distinguish_zones(image, zones):
    """Exclude disputed UV pixels from calibration, never from the score."""
    if len(zones) < 2:
        return zones
    owner = np.zeros(image.shape[:2], dtype=np.int32)
    for index, views in enumerate(zones.values(), 1):
        for row in views.values():
            uv = row["y"], row["x"]
            prior = owner[uv]
            owner[uv] = np.where((prior == 0) | (prior == index), index, -1)
    filtered = {}
    for name, views in zones.items():
        kept = {}
        for angle, row in views.items():
            valid = owner[row["y"], row["x"]] > 0
            if valid.any():
                kept[angle] = {key: values[valid] for key, values in row.items()}
        filtered[name] = kept or views
    return filtered


def clean(pixels):
    light = lightness(pixels)
    median = np.median(light)
    kept = pixels[(light >= median - 8) & (light <= median + 15)]
    return kept if len(kept) else pixels


def tone_target(angles, pixels):
    """Use one equally weighted observation per calibrated material view."""
    samples = [clean(group) for group in pixels]
    levels = [lightness(group).mean() for group in samples]
    colors = [np.median(group, axis=0) for group in samples]
    target = np.mean([lab(group).mean(axis=0) for group in samples], axis=0)
    target[0] = np.mean(levels)
    return target, np.mean(colors, axis=0), np.ones(len(angles))


def tune(atlas, observed, owners, painted=None):
    """Estimate one gain per zone from equal calibrated view summaries."""
    corrected, report = {}, {}
    chosen = {index: distinguish_zones(atlas[index], zones) for index, zones in observed.items()}
    pairs = {}
    for index, zones in observed.items():
        for zone, views in zones.items():
            records = pairs.setdefault((owners[index], zone), {})
            for angle, row in views.items():
                source = chosen[index][zone].get(angle)
                selected = None if source is None else atlas[index][source["y"], source["x"]]
                records.setdefault(angle, []).append(
                    (image_samples(atlas[index], row), row["drawn"], selected)
                )
    gains, agreement, priority, goals = {}, {}, {}, {}
    for key, views in pairs.items():
        before, target = [], []
        for rows in views.values():
            kept = [r[2] for r in rows if r[2] is not None]
            before.append(np.median(clean(np.concatenate(kept or [r[0] for r in rows])), axis=0))
            target.append(np.concatenate([r[1] for r in rows]))
        goal, hue, weights = tone_target(list(views), target)
        goals[key] = goal
        agreement[key] = [a for a, w in zip(views, weights) if w]
        priority[key] = "equal views"
        source = np.average(before, axis=0, weights=weights)
        gain = (hue + 1.0) / (source + 1.0)

        def loss(factor):
            return abs(float(lightness(np.clip(source * gain * factor, 0, 255))) - goal[0])

        result = minimize_scalar(loss, bounds=(0.2, 3.0), method="bounded")
        gains[key] = (gain * result.x).clip(0.2, 3.0)
    scored = {}
    for index, zones in observed.items():
        if not zones:
            continue
        name = owners[index]
        image = atlas[index]
        factors = {zone: gains[name, zone] for zone in zones}
        if painted and index in painted:
            # The straight drawing was calibrated by material before baking.
            # Retain the independent score against the registered sheet.
            after, targets = painted[index]
            for zone in zones:
                goals[name, zone] = targets[zone].astype(float)
                gains[name, zone] = np.ones(3)
                priority[name, zone] = "straight drawing and lit sheet"
        else:
            after = apply(image, chosen[index], factors)
            if any("row" in row for views in zones.values() for row in views.values()):
                targets = {zone: goals[name, zone] for zone in zones}
                after = balance(after, zones, targets)
        corrected[index] = after
        for zone, views in zones.items():
            for angle, row in views.items():
                selected = chosen[index][zone].get(angle)
                baseline = image_samples(image, row)
                updated = image_samples(after, row)
                shaded = baseline * row["old_shade"][:, None] if "old_shade" in row else baseline
                calibration = (
                    None if selected is None else (selected["drawn"], image_samples(after, selected))
                )
                scored.setdefault((name, zone, angle), []).append(
                    (row["drawn"], baseline, updated, shaded.clip(0, 255), calibration)
                )
    for (name, zone, angle), rows in scored.items():
        key = (name, zone)
        result = report.setdefault(name, {}).setdefault(
            zone,
            {
                "gain_rgb": gains[key].round(4).tolist(),
                "reference_priority": priority[key],
                "drawing_agreement": agreement[key],
                "views": {},
            },
        )
        drawn, baseline, updated, shaded = [np.concatenate(column) for column in zip(*[r[:4] for r in rows])]
        included = [r[4] for r in rows if r[4] is not None]
        kept = sum(len(r[0]) for r in included)
        draw_L, base_L, fit_L, legacy_L = [
            float(np.median(lightness(v))) for v in (drawn, baseline, updated, shaded)
        ]
        info = {
            "pixels": len(drawn),
            "calibration_pixels": kept,
            "dropped_share": round(1.0 - kept / len(drawn), 4),
            "drawing_L": round(draw_L, 2),
            "before_error_L": round(base_L - draw_L, 2),
            "prior_light_delta_L": round(legacy_L - base_L, 2),
            "after_error_L": round(fit_L - draw_L, 2),
            "drawing_rgb": np.median(drawn, axis=0).round().astype(int).tolist(),
            "before_rgb": np.median(baseline, axis=0).round().astype(int).tolist(),
            "after_rgb": np.median(updated, axis=0).round().astype(int).tolist(),
        }
        if included:
            target, fit = [np.concatenate(column) for column in zip(*included)]
            info["calibration_after_error_L"] = round(
                float(np.median(lightness(fit)) - np.median(lightness(target))), 2
            )
        h0, s0, _ = rgb_to_hsv(*(np.asarray(info["drawing_rgb"]) / 255.0))
        h1, s1, _ = rgb_to_hsv(*(np.asarray(info["after_rgb"]) / 255.0))
        if min(s0, s1) >= 0.12:
            info["hue_error_degrees"] = round(abs(((h1 - h0) * 360 + 180) % 360 - 180), 1)
        result["target_L"] = round(float(goals[key][0]), 2)
        result["target_ab"] = goals[key][1:].round(2).tolist()
        info["target_error_L"] = round(float(lightness(clean(updated)).mean() - goals[key][0]), 2)
        result["views"][angle] = info
    return corrected, report


def image_samples(image, row):
    return image[row["y"], row["x"]]


def rendered_regions(report, positions, proofs):
    """Measure the same visible pixels after the final lighting pass."""
    pictures = {}
    retry = []
    for name, zones in report.items():
        for zone, info in zones.items():
            levels = []
            for angle, row in info["views"].items():
                key = f"{name}/{zone}/{angle}"
                if key not in positions or not positions[key].size:
                    row["render_status"] = "not measured"
                    continue
                if angle not in pictures:
                    pictures[angle] = rgb(proofs / f"turn_{angle}.png")
                y, x = positions[key]
                pixels = pictures[angle][y, x]
                kept = clean(pixels)
                level = float(lightness(kept).mean())
                ab = lab(kept).mean(axis=0)[1:].astype(float)
                row["render_ab"] = ab.round(2).tolist()
                delta = ab - info["target_ab"]
                row["render_error_ab"] = delta.round(2).tolist()
                levels.append(level)
                row["render_L"] = round(level, 2)
                row["render_error_L"] = round(level - info["target_L"], 2)
                if abs(level - info["target_L"]) > 4 or np.max(np.abs(delta)) > 3:
                    retry.append(key)
                    row["render_status"] = "retry"
                else:
                    row["render_status"] = "pass"
            if not levels:
                info["render_status"] = "not measured"
            if levels:
                info["spread_L"] = round(float(np.ptp(levels)), 2)
    return retry


def positions_by_region(observed, owners):
    positions = {}
    for index, zones in observed.items():
        for zone, views in zones.items():
            for angle, row in views.items():
                key = f"{owners[index]}/{zone}/{angle}"
                positions.setdefault(key, []).append(np.array([row["row"], row["col"]], np.int32))
    return {key: np.hstack(arrays) for key, arrays in positions.items()}


def rebuild_groups(data, job, owners, observed, atlas, rebuild):
    """Keep a pair together. An unobserved lining cannot veto a painted shell."""
    groups = group_owners(owners, job["tone"])
    painted, audit = {}, {}
    for index, name in owners.items():
        entry = job["tone"][name]
        if entry.get("kind") != "forearm":
            continue
        group = audit.setdefault(groups[index], {"slots": {}, "reasons": []})
        zones = observed.get(index, {})
        slot = group["slots"][str(index)] = dict(owner=name, zones=sorted(zones))
        if not zones:
            slot["status"] = "not measured"
            continue
        take = rebuild(data,index,job.get("trim_axes",{}).get(name),entry["views"],atlas[index])
        if take is None:
            reason = "no usable projection"
        elif not set(zones).issubset(take[1]):
            reason = "missing targets for " + ", ".join(sorted(set(zones)-set(take[1])))
        else:
            painted[index] = take
            slot["status"] = "rebuilt"
            continue
        slot["status"] = "unavailable"
        group["reasons"].append(f"{name} slot {index} {reason}")
    for label, group in audit.items():
        if group["reasons"]:
            group["status"] = "discarded"
            for index in list(painted):
                if groups[index] == label:
                    group["slots"][str(index)]["status"] = "discarded"
                    del painted[index]
        else:
            group["status"] = ("rebuilt" if any(s["zones"] for s in group["slots"].values())
                               else "not measured")
    return painted, audit


def boot_tone(image, zones, views):
    """Keep native fold and lace contrast on single-material footwear."""
    from capabilities.objectfit.arm_paint import sheet_targets

    if len(zones) != 1:
        return None
    zone, samples_by_view = next(iter(zones.items()))
    targets = sheet_targets(views, distribution=True)
    if not samples_by_view or set(targets) != {zone}:
        return None
    seen = {a:image_samples(image, row) for a,row in samples_by_view.items()}
    return match_range(image, seen, targets[zone]), {zone:targets[zone][:3]}


def match_range(image, seen, target):
    """Match visible midtones and roll off highlights without lifting the dark lines."""
    source = []
    for angle, pixels in seen.items():
        samples = lab(pixels)
        stats = np.r_[np.median(samples, axis=0),np.percentile(samples[:,0],[10,75,90])]
        source.append(stats)
    centre = np.mean(source,axis=0)
    adjusted = lab(image)
    levels = [0, centre[3], centre[0], centre[4], centre[5], 100]
    if min(np.diff(levels)) <= .1:
        adjusted[:,:,0] *= target[0]/max(centre[0],1.)
    else:
        light = adjusted[:,:,0]
        mapped = [0, min(centre[3],target[0]*.35), target[0]*1.035, max(target[0]*1.035, (target[3]+target[4])/2),
                  max(target[3],target[4]), 100]
        adjusted[:,:,0] = np.interp(light, levels, mapped)
    strength = np.clip(adjusted[:,:,0]/max(target[0],1.),0.,1.35)
    warmth = 1. if min(np.diff(levels)) <= .1 else 1.10
    adjusted[:,:,1:] += (target[1:3]*warmth-centre[1:3])*strength[:,:,None]
    rgb = cv2.cvtColor(adjusted.astype(np.float32), cv2.COLOR_Lab2RGB)
    return np.rint(rgb * 255).clip(0, 255).astype(np.uint8)


def run(directory, snapshot, job, owners):
    owners = {int(k): value for k, value in owners.items()}
    atlas = {key: np.load(directory / f"native-colour-{key:03}.npy") for key in owners}
    with np.load(snapshot) as data:
        observed = samples(data, job["camera"], job["tone"], owners, atlas)
        from capabilities.objectfit.arm_paint import rebuild
        painted, audit = rebuild_groups(data, job, owners, observed, atlas, rebuild)
        for index, name in owners.items():
            entry = job["tone"].get(name, {})
            if entry.get("kind") == "foot":
                take = boot_tone(atlas[index], observed.get(index, {}), entry["views"])
                if take is not None:
                    painted[index] = take
    owners = group_owners(owners, job["tone"])
    np.savez(directory / "tone-positions.npz", **positions_by_region(observed, owners))
    corrected, report = tune(atlas, observed, owners, painted)
    for key, image in corrected.items():
        np.save(directory / f"tone-before-{key:03}.npy", atlas[key])
        opacity = directory / f"tone-alpha-{key:03}.npy"
        if opacity.is_file():
            image = np.dstack((image, np.load(opacity)))
        Image.fromarray(image).save(directory / f"tone-colour-{key:03}.png")
    report["_rebuild"] = audit
    (directory / "tone.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    folder, snapshot = map(Path, sys.argv[1:])
    run(
        folder,
        snapshot,
        json.loads((folder / "binding.json").read_text()),
        json.loads((folder / "tone-owners.json").read_text()),
    )
