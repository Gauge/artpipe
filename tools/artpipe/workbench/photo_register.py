"""Estimate and cross-check camera rotations from one to five photographs."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np

from workbench.output_paths import empty_folder
from workbench import photo_features
from workbench.photostart import open_photo
from workbench.sight import Sight


def rotation(cam):
    return np.stack([cam.right, -cam.up, -cam.back])


def from_views(rows, *, seed=False):
    result, intrinsics, allowed = {}, {}, set()
    for i, row in rows.items():
        cam = Sight.read(row, tuple(row["size"]))
        if cam.distance is None:
            continue
        matrix = rotation(cam)
        eye = (cam.at + cam.back * cam.distance) / 1000.
        result[i] = (matrix, -matrix @ eye)
        k = photo_features.intrinsics(cam.size, cam.scale * cam.distance / max(cam.size))
        k[:2, 2] = cam.pixel
        intrinsics[i] = k
        if row.get("provisional") is False or (seed and row.get("seed_fit_supported") is True):
            allowed.add(i)
    return result, intrinsics, allowed


def to_view(path, size, pose, k, *, trusted=False):
    r, t = pose
    eye = -r.T @ t * 1000.
    right, back = r[0], -r[2]
    yaw = float(np.degrees(np.arctan2(back[0], -back[1])))
    pitch = float(np.degrees(np.arcsin(np.clip(back[2], -1., 1.))))
    level = Sight(yaw, pitch, 0., 1., (0., 0., 0.), (0., 0.))
    roll = float(np.degrees(np.arctan2(right @ level.up, right @ level.right)))
    cam = Sight(yaw, pitch, roll, float((k[0, 0] + k[1, 1]) / 2) / 1000.,
                eye - 1000. * back, k[:2, 2], 1000., tuple(size))
    return {"name": Path(path).stem, "image": str(Path(path).resolve()), **cam.told(), "provisional": not trusted}


def external(path, names):
    """Load numeric estimates only. w2c and K describe the original full image."""
    with np.load(path, allow_pickle=False) as src:
        ids, matrices, calibration = src["names"], src["w2c"], src["K"]
    if matrices.shape not in ((len(ids), 3, 4), (len(ids), 4, 4)) or calibration.shape != (len(ids), 3, 3):
        raise ValueError(f"{path} needs names, Nx3x4 w2c and Nx3x3 K")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError(f"{path} contains duplicate image names")
    poses, cameras, rejected = {}, {}, []
    for name, extr, k in zip(ids, matrices, calibration):
        if name not in names:
            continue
        r, t = extr[:3, :3], extr[:3, 3]
        if (not np.isfinite(extr).all() or not np.isfinite(k).all() or np.linalg.det(r) < .99 or
                not np.allclose(r @ r.T, np.eye(3), atol=.005) or min(k[0, 0], k[1, 1]) <= 0):
            rejected.append(str(name))
            continue
        i = names.index(name)
        poses[i], cameras[i] = (r, t), k
    return poses, cameras, set(poses), {"rejected_mirrored_or_invalid": rejected}


def relative(poses, i, j):
    a, ta = poses[i]
    b, tb = poses[j]
    direction = a @ (a.T @ ta - b.T @ tb)
    norm = np.linalg.norm(direction)
    return b @ a.T, direction / norm if norm > 1e-8 else None


def family(key):
    if key.startswith("features-"):
        return "features"
    if key.startswith("seed-") or key == "baseline":
        return "seed"
    return key.removesuffix("-scene").removesuffix("-subject")


def agreement(solutions, count, subject_checks=None):
    """Trust a fully connected set supported by independent complete rigs."""
    pair_facts, certified = {}, {}
    for i, j in combinations(range(count), 2):
        supported, conflicts = [], []
        for (a, (poses_a, _, good_a)), (b, (poses_b, _, good_b)) in combinations(solutions.items(), 2):
            if family(a) == family(b) or not all(k in poses_a and k in poses_b for k in (i, j)):
                continue
            ra, da = relative(poses_a, i, j)
            rb, db = relative(poses_b, i, j)
            off = photo_features.angle(ra, rb)
            baseline = None if da is None or db is None else float(np.degrees(np.arccos(np.clip(da @ db, -1., 1.))))
            certain = {i, j} <= good_a and {i, j} <= good_b
            scene_only = all(n.endswith("-scene") or n == "features-whole" for n in (a, b))
            if scene_only:
                independent_subject = (subject_checks or {}).get(f"{i}:{j}", {})
                certain &= bool(independent_subject.get("static_features") or
                                any(independent_subject.get(n) for n in (a, b) if n.endswith("-scene")))
            check = {"methods": [a, b], "rotation_deg": round(off, 3),
                     "baseline_deg": None if baseline is None else round(baseline, 3),
                     "half_turn_or_reversed": bool(off > 120 or (baseline is not None and baseline > 145))}
            if certain and off <= 3. and baseline is not None and baseline <= 5.:
                supported.append(check)
                for method in (a, b):
                    certified.setdefault(method, {}).setdefault((i, j), []).append(off / 3. + baseline / 5.)
            else:
                conflicts.append(check)
        pair_facts[f"{i}:{j}"] = {"agreement": supported, "disagreement_or_weak": conflicts}

    ranked = []
    for method, edges in certified.items():
        # Transitive links can let a weak middle view join incompatible viewpoints.
        for size in range(2, count + 1):
            for take in combinations(range(count), size):
                pairs = list(combinations(take, 2))
                if all(pair in edges for pair in pairs):
                    evidence = [edges[pair] for pair in pairs]
                    cost = float(np.mean([min(row) for row in evidence]))
                    ranked.append((size, sum(len(row) for row in evidence), -cost,
                                   not method.startswith("features-"), method, take))
    if ranked:
        _, _, _, _, elected, trusted = max(ranked)
    else:
        elected = max(solutions, key=lambda method: (len(solutions[method][0]), not method.startswith("features-")))
        trusted = ()
    return elected, set(trusted), pair_facts


def colour_ratios(pixels):
    pixels = pixels.astype(float) + 6.
    return pixels / pixels.sum(1, keepdims=True)


def scene_subject_checks(file, names, images, masks):
    """A common scene pose can agree perfectly while the subject moves."""
    with np.load(file, allow_pickle=False) as src:
        if "depth" not in src:
            return {}
        ids, depth, matrices, ks = src["names"].tolist(), src["depth"], src["w2c"], src["K"]
    h, w = depth.shape[-2:]
    reduced = {}
    for name, image, mask in zip(names, images, masks):
        if name in ids:
            rgb = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            foreground = cv2.resize(mask.astype("u1"), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            k = ks[ids.index(name)].copy()
            k[:2] *= np.array([w / image.shape[1], h / image.shape[0]])[:, None]
            reduced[name] = rgb, foreground, k

    def supports(a, b):
        rgb_a, own_a, k_a = reduced[a]
        rgb_b, own_b, k_b = reduced[b]
        i, j = ids.index(a), ids.index(b)
        da, db = depth[i], depth[j]
        y, x = np.nonzero(own_a & np.isfinite(da) & (da > 0))
        step = max(1, len(x) // 900)
        y, x = y[::step], x[::step]
        if len(x) < 48:
            return False
        rays = np.column_stack([x + .5, y + .5, np.ones(len(x))]) @ np.linalg.inv(k_a).T
        a_points = rays * da[y, x, None]
        ra, ta = matrices[i, :3, :3], matrices[i, :3, 3]
        rb, tb = matrices[j, :3, :3], matrices[j, :3, 3]
        b_points = (a_points - ta) @ ra @ rb.T + tb
        xy = (b_points @ k_b.T)[:, :2] / np.maximum(b_points[:, 2:], 1e-7)
        in_frame = (b_points[:, 2] > 0) & (xy >= 0).all(1) & (xy < [w, h]).all(1)
        if in_frame.sum() < max(40, .45 * len(y)):
            return False
        u, v = np.floor(xy[in_frame]).astype(int).T
        z, seen = b_points[in_frame, 2], db[v, u]
        depth_band = .08 * np.median(z)
        near = np.abs(z - seen) <= depth_band
        matches = own_b[v, u] & near
        if matches.sum() < max(28, .52 * len(matches)) or own_b[v, u].mean() < .78:
            return False
        a_colour = colour_ratios(rgb_a[y[in_frame][matches], x[in_frame][matches]])
        b_colour = colour_ratios(rgb_b[v[matches], u[matches]])
        return np.median(np.abs(a_colour - b_colour).sum(1)) < .115

    return {f"{i}:{j}": bool(supports(a, b) and supports(b, a))
            for (i, a), (j, b) in combinations(enumerate(names), 2) if a in reduced and b in reduced}


def write_views(path, photos, sizes, model, trusted=()):
    poses, intrinsics, _ = model
    rows = [to_view(photos[i], sizes[i], poses[i], intrinsics[i], trusted=i in trusted) for i in sorted(poses)]
    path.write_text(json.dumps({"views": rows}, indent=2, allow_nan=False) + "\n")


def run(photos, cutouts, out, *, estimates=(), baseline=None, seed_views=()):
    if not 1 <= len(photos) <= 5 or len(photos) != len(cutouts):
        raise ValueError("give one to five photos and one aligned cutout per photo")
    cv2.setNumThreads(1)
    empty_folder(out)
    names = [Path(p).stem for p in photos]
    if len(set(names)) != len(names):
        raise ValueError("use distinct photo stems")
    images = [np.asarray(open_photo(path).convert("RGB")) for path in photos]
    sizes = [im.shape[:2][::-1] for im in images]
    masks = [np.asarray(open_photo(p).convert("RGBA").getchannel("A")) >= 128 for p in cutouts]
    if any(a.shape[:2] != b.shape for a, b in zip(images, masks)):
        raise ValueError("cutouts must align with the original upright photos")
    solutions, notes, checks = {}, {}, {}
    for label, spec in estimates:
        if (label in solutions or Path(label).name != label or not label or
                label in ("baseline", "views") or label.startswith(("features-", "seed-"))):
            raise ValueError("estimates need distinct method names outside the baseline, feature and seed names")
        poses, cameras, good, evidence = external(spec, names)
        solutions[label], notes[label] = (poses, cameras, good), evidence
        if label.endswith("-scene"):
            for pair, stable in scene_subject_checks(spec, names, images, masks).items():
                checks.setdefault(pair, {})[label] = stable
    view_files = [("baseline", baseline)] if baseline else []
    view_files.extend(seed_views)
    for label, file in view_files:
        if label in solutions or (label != "baseline" and
                                  (not label.startswith("seed-") or Path(label).name != label)):
            raise ValueError("generated fits need distinct seed method names")
        known = {v["name"]: v for v in json.loads(Path(file).read_text())["views"]}
        solutions[label] = from_views({i: known[n] for i, n in enumerate(names) if n in known},
                                      seed=label.startswith("seed-"))
    for mode in ("auto", "whole", "object"):
        label = f"features-{mode}"
        poses, cameras, facts = photo_features.estimate(images, masks, mode=mode)
        good = {i for key, row in facts.items() if row["usable"] and row.get("path_valid") and row["cycle_deg"] <= 5.
                for i in map(int, key.split(":"))}
        solutions[label], notes[label] = (poses, dict(enumerate(cameras)), good), facts
        if mode == "auto":
            for pair, proof in facts.items():
                checks.setdefault(pair, {})["static_features"] = proof["motion"] == "static"
    elected, trusted, pairs = agreement(solutions, len(photos), checks)
    for key, solution in solutions.items():
        write_views(out / f"{key}.views.json", photos, sizes, solution)
    write_views(out / "views.json", photos, sizes, solutions[elected], trusted)
    report = {"method": elected, "image_order": names, "trusted": [names[i] for i in sorted(trusted)],
              "provisional_or_missing": [n for i, n in enumerate(names) if i not in trusted],
              "pairs": pairs, "methods": notes, "subject_stability": checks}
    (out / "registration.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--cutouts", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--estimate", action="append", default=[])
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--seed-views", type=Path, action="append", default=[],
                        help="include a fixed-body camera fit; repeat for each generated body")
    args = parser.parse_args(argv)
    try:
        if any("=" not in v for v in args.estimate):
            raise ValueError("use --estimate METHOD=FILE.npz")
        seed_views = [(f"seed-{i}", path) for i, path in enumerate(args.seed_views, 1)]
        answer = run(args.photos, args.cutouts, args.out, estimates=[s.split("=", 1) for s in args.estimate],
                     baseline=args.baseline, seed_views=seed_views)
    except (KeyError, OSError, ValueError, cv2.error) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1
    print(json.dumps({k: answer[k] for k in ("method", "trusted", "provisional_or_missing")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
