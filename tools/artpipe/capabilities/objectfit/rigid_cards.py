"""Rigid placement checks in the sheet frame."""

import numpy as np
import cv2
from PIL import Image
from scipy.spatial import ConvexHull, cKDTree
import trimesh as tm
from capabilities.garmentextract.projection import project
from capabilities.garmentextract.fit import signed_surface


def view(camera, a):
    return camera["views"].get(f"{a:03}", camera["views"].get(str(a)))


def foreground(sheet, angle):
    if sheet is not None:
        for path in (sheet / f"cut_{angle:03}.png", sheet / "cut" / f"{angle:03}.png"):
            if path.is_file():
                return np.asarray(Image.open(path).convert("RGBA"))[:, :, 3] > 127


def contact_edge(fg, mask, cam, angle, side, sheet=None):
    """Walk from the tread to the first occlusion on each side of one foot."""
    import item_card_fit as fit

    if fg is None or not mask.any() or angle % 45:
        return np.empty((0, 2))
    if angle in (90, 270) and (angle == 90) != (side == "left"):
        return np.empty((0, 2))
    half = fg.copy()
    if angle not in (90, 270):
        half &= (np.arange(fg.shape[1]) >= cam["axis_column"])[None, :] == (
            (np.cos(np.radians(cam.get("turn",angle))) > 0) == (side == "left")
        )
    height = np.ptp(np.where(mask)[0]) + 1
    bottom = np.where(half)[0]
    if not len(bottom):
        return np.empty((0, 2))
    top = max(bottom.max() - height, np.where(mask)[0].min())
    # Locate a transverse change of material at the cuff. Its width must
    # span most of the leg, so individual stitches cannot become a hem.
    if sheet is not None and (sheet / f"view_{angle:03}.png").is_file():
        rgb = np.array(Image.open(sheet / f"view_{angle:03}.png").convert("RGB"), float)
        step = max(2, round(0.025 * height))
        scores = []
        for y in range(max(step, top), min(len(fg) - step, int(top + 0.46 * height))):
            cols = np.flatnonzero(half[y - step] & half[y + step])
            if len(cols) > 4:
                diff = np.linalg.norm(rgb[y - step, cols] - rgb[y + step, cols], axis=1)
                scores.append((np.percentile(diff, 40), y))
        if scores and max(scores)[0] > 30:
            top = max(scores)[1] + step
    half[:top] = False
    if not half.any():
        return np.empty((0, 2))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(half.astype("uint8"))
    edge = fit.contour(labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    start = np.argmax(edge[:, 1])
    edge = np.roll(edge, -start, axis=0)
    # Only original foreground/background boundaries count, never the crop.
    from .visible_outline import visible_outline

    outer = visible_outline(fg, labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    portions = []
    for part in (edge, edge[:0:-1]):
        x, y = part.T.astype(int)
        valid = outer[y, x] & (y > top)
        if angle in (90, 270):
            # A farther tread leaves a notch above the nearer toe. Stop
            # before following that ledge into the other shoe.
            toe = x if angle == 90 else -x
            # The contour doubles back after a second tread joins it.
            end = np.flatnonzero(~valid)
            end = end[0] if end.size else len(toe)
            if end > 4 and toe[:end].min() < np.median(edge[:, 0]) * (
                1 if angle == 90 else -1
            ):
                # Stop at a re-entrant toe corner or the start of a
                # second, higher sole. Both patterns hide the instep.
                trough = toe[:end] - np.minimum.accumulate(toe[:end])
                lip = np.flatnonzero(
                    (trough >= max(2, 0.015 * height))
                    & (y[:end] < y[0] - 0.08 * height)
                )
                if lip.size:
                    k = lip[0]
                    if np.any(toe[k:end] < toe[k] - 2):
                        valid[k:] = False
                # A second toe may lie just inside the first in profile.
                for k in range(6, end - 6):
                    if (
                        y[0] - y[k] > 0.12 * height
                        and toe[k] - toe[k - 6] >= 3
                        and toe[k] - toe[k + 6] >= 2
                    ):
                        valid[k:] = False
                        break
                for k in range(3, end - 5):
                    if (
                        y[0] - y[k] > 0.1 * height
                        and y[k] - y[k - 3] < -1
                        and toe[k + 5] - toe[k] <= -4
                        and abs(y[k] - y[k + 5]) <= 2
                    ):
                        valid[k:] = False
                        break
        portions.append(part[: np.flatnonzero(~np.r_[valid, False])[0]])
    return np.unique(np.vstack(portions), axis=0)


def contact_masks(camera, marks, sheet):
    """Use labelled masks where available and the exposed tread zone elsewhere."""
    masks = dict(marks["masks"])
    for a in range(0,360,45):
        key = f"{a:03}"
        if key in masks or not view(camera,a):
            continue
        fg = foreground(sheet,a)
        if fg is not None and fg.any():
            y = np.where(fg)[0]
            masks[key] = fg & (np.arange(len(fg))[:,None] >= y.max()-.07*np.ptp(y))
    return masks


def contact_pose(mesh, transforms, camera, sheet, marks):
    """Fit both contact strips at a shared size before turning about the ankles."""
    from scipy.optimize import least_squares

    hull = mesh.vertices[ConvexHull(mesh.vertices).vertices]
    sides = ["left", "right"]
    transforms = {s: transforms[s] for s in sides}
    pairs = []
    masks = contact_masks(camera,marks,sheet)
    for i,side in enumerate(sides):
        for angle, mask in masks.items():
            a = int(angle)
            cam = view(camera,a)
            if not cam:
                continue
            edge = contact_edge(foreground(sheet,a),mask,cam,a,side,sheet)
            if len(edge) < 6:
                continue
            # One equally sampled contour per observation, independent of its pixel density.
            index = np.linspace(0,len(edge)-1,128).round().astype(int)
            pairs.append((i,angle,cam,edge[index]))
    if any(len({a for k,a,_,_ in pairs if k==i})<2 for i in range(2)):
        return contact_union(mesh, transforms, camera, sheet)
    start = np.mean([np.linalg.norm(np.array(m)[:3, 1]) for m in transforms.values()])
    mid = mesh.bounds.mean(0)
    init = np.concatenate(
        [tm.transform_points(mid[None], np.array(m))[0] for m in transforms.values()]
    )
    angles = [
        np.arctan2(np.array(m)[0, 2], np.array(m)[2, 2]) for m in transforms.values()
    ]
    rays = np.array(
        [[np.cos(a), np.sin(a)] for a in np.linspace(0.04, np.pi - 0.04, 13)]
    ).T

    def matrices(q):
        result = {}
        for i, s in enumerate(sides):
            m = np.array(transforms[s], float)
            m[:3, :3] /= np.linalg.norm(m[:3, 1])
            m[:3, :3] = (
                tm.transformations.rotation_matrix(q[7 + i] - angles[i], [0, 1, 0])[
                    :3, :3
                ]
                @ m[:3, :3]
                * (q[0] * start)
            )
            m[:3, 3] = q[1 + i * 3 : 4 + i * 3] - m[:3, :3] @ mid
            result[s] = m
        return result

    def loss(q):
        poses = matrices(q)
        errors = []
        for i, a, cam, data in pairs:
            xy = project(tm.transform_points(hull, poses[sides[i]]), camera, cam)[0]
            low = xy[:, 1] > xy[:, 1].max() - 0.22 * np.ptp(xy[:, 1])
            edge = data[data[:, 1] >= data[:, 1].max() - 0.22 * np.ptp(xy[:, 1])]
            err = (xy[low] @ rays).max(0) - (edge @ rays).max(0)
            errors.extend(err)
        return np.r_[errors, (q[1:7] - init) * 100, (q[0] - 1) * 25]

    low = np.r_[0.7, init - 0.09, 0, -np.radians(35)]
    high = np.r_[1.3, init + 0.09, np.radians(35), 0]
    q = least_squares(
        loss,
        np.clip(np.r_[1.0, init, angles], low, high),
        bounds=(low, high),
        loss="soft_l1",
        f_scale=4,
        max_nfev=40,
    ).x
    result, stats = contact_union(mesh, matrices(q), camera, sheet)
    stats["size"] = float(q[0] * start)
    # Refine translation and size with a prior on the five-view yaw. Only
    # near-foot silhouette samples constrain height and contact with the sheet.
    import item_card_fit as fit

    ref = {s: np.asarray(m) for s, m in result.items()}
    anchors = [tm.transform_points(mid[None], ref[s])[0] for s in sides]

    def shifted(q):
        out = {}
        for i, s in enumerate(sides):
            m = ref[s].copy()
            m[:3, :3] = (
                tm.transformations.rotation_matrix(q[7 + i], [0, 1, 0])[:3, :3]
                @ m[:3, :3]
                * q[0]
            )
            m[:3, 3] = anchors[i] + q[1 + 3 * i : 4 + 3 * i] - m[:3, :3] @ mid
            out[s] = m
        return out

    x = np.r_[1.0, np.zeros(8)]
    phi = np.array([np.arctan2(ref[side][0, 2], ref[side][2, 2]) for side in sides])
    for _ in range(5):
        obs = []
        for i, a, c, data in pairs:
            xy = project(
                tm.transform_points(mesh.vertices, shifted(x)[sides[i]]), camera, c
            )[0]
            trace = fit.trace(xy, mesh.faces)
            _, nearest = cKDTree(trace).query(data)
            _, ix = cKDTree(xy).query(trace[nearest])
            smooth = cv2.GaussianBlur(trace.reshape(-1, 1, 2), (1, 9), 2).reshape(-1, 2)
            tangent = np.roll(smooth, -3, axis=0) - np.roll(smooth, 3, axis=0)
            normals = tm.unitize(tangent[:, ::-1] * [1, -1])[nearest]
            obs.append(
                (i, a, c, data - trace[nearest] + xy[ix], mesh.vertices[ix], normals)
            )

        def residual(z):
            mats = shifted(z)
            errors = []
            for i, a, c, data, v, n in obs:
                delta = (
                    project(tm.transform_points(v, mats[sides[i]]), camera, c)[0] - data
                )
                errors.append(np.sum(delta * n, 1))
            # Keep the two ends of the tread in view even if the neighbouring
            # silhouette runs parallel to a long flat sole.
            for i, a, c, data in pairs:
                xy = project(tm.transform_points(hull, mats[sides[i]]), camera, c)[0]
                low = xy[xy[:, 1] >= xy[:, 1].max() - 0.25 * np.ptp(xy[:, 1])]
                target = data[data[:, 1] >= data[:, 1].max() - 0.25 * np.ptp(xy[:, 1])]

                def bounds(pts):
                    return np.r_[pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].max()]

                errors.append(
                    np.tile(bounds(low) - bounds(target), max(1, len(data) // 6))
                )
            return np.r_[np.concatenate(errors), 90 * (z[0] - 1), 100 * z[7:]]

        x = least_squares(
            residual,
            x,
            loss="soft_l1",
            f_scale=4,
            bounds=(
                np.r_[0.80, [-0.09] * 6, [0, -np.radians(35)] - phi - 1e-7],
                np.r_[1.20, [0.09] * 6, [np.radians(35), 0] - phi + 1e-7],
            ),
        ).x
    result = shifted(x)
    stats["size"] *= float(x[0])
    stats["initial_union"] = stats.pop("pixels", {})
    stats["turn"] = dict(zip(sides, np.degrees(phi + x[7:])))
    return {k: np.asarray(m).tolist() for k, m in result.items()}, stats


def contact_union(mesh, transforms, camera, sheet):
    """Joint rotation about both openings with a common size and fixed centres."""
    import item_card_fit as fit

    if set(transforms) != {"left", "right"}:
        raise ValueError("A contact fit needs both left and right transforms.")
    height = np.mean(
        [
            np.ptp(tm.transform_points(mesh.vertices, np.asarray(matrix))[:, 1])
            for matrix in transforms.values()
        ]
    )
    angles = np.arange(0, 35.01, 0.5)
    trials = {}
    v = mesh.vertices
    hull = ConvexHull(v).vertices
    for side, pose in transforms.items():
        mat = np.asarray(pose)
        xyz = tm.transform_points(v, mat)
        pivot = xyz[xyz[:, 1] >= xyz[:, 1].max() - 0.25 * height].mean(0)
        initial = np.arctan2(mat[0, 2], mat[2, 2])
        sign = 1 if side == "left" else -1
        trials[side] = np.array(
            [
                tm.transformations.rotation_matrix(
                    np.radians(sign * t) - initial, [0, 1, 0], pivot
                )
                @ mat
                for t in angles
            ]
        )
    scores = {}
    for a in range(0,360,45):
        cam = view(camera, a)
        path = sheet / f"cut_{a:03}.png"
        if not path.is_file():
            path = sheet / "cut" / f"{a:03}.png"
        if not cam or not path.is_file():
            continue
        mask = np.asarray(Image.open(path).convert("RGBA"))[:, :, 3] > 127
        rows = np.nonzero(mask)[0]
        if not len(rows):
            continue
        # The bottom band excludes trousers. Its scale is bounded for tall shafts.
        depth = min(
            0.07 * np.ptp(rows),
            height * 0.61 * cam["focal_pixels"] / camera["distance_m"],
        )
        start = round(rows.max() - depth)
        band = mask[start : round(rows.max() + depth * 0.18) + 1]
        sets = []
        for trial in trials.values():
            bins = []
            for matrix in trial:
                xy = project(tm.transform_points(v[hull], matrix), camera, cam)[0]
                img = np.zeros(band.shape, np.uint8)
                cv2.fillConvexPoly(
                    img, cv2.convexHull(np.rint(xy - [0, start]).astype(np.int32)), 1
                )
                bins.append(img.ravel())
            sets.append(np.asarray(bins, np.float32))
        # |A union B| = A + B - AB. Compare every angle pair at once.
        first, second = sets
        c = 1 - 2 * band.ravel().astype(np.float32)
        scores[a] = (
            band.sum()
            + (first @ c)[:, None]
            + (second @ c)[None, :]
            - (first * c) @ second.T
        )
    if len({a % 180 for a in scores}) < 2:
        return transforms, {}
    cost = sum(fit.contact_weight(a) * s for a, s in scores.items())
    best = np.unravel_index(np.argmin(cost), cost.shape)
    out = {s: trials[s][i].tolist() for s, i in zip(trials, best)}
    return out, dict(
        turn={s: angles[i] * (1 if s == "left" else -1) for s, i in zip(trials, best)},
        pixels={str(a): int(v[best]) for a, v in scores.items()},
    )


LIMIT_MM = 12.


def gate(views, side, turn, deepest, conflicts=()):
    """All measured edges use the same tolerance. Hidden views are informational."""
    from .drawing_agreement import outline_limit
    return bool(turn and deepest <= 2 and views
                and all(error <= outline_limit(a, LIMIT_MM, conflicts) for a, error in views.items()))


def disagreements(offsets, limit=LIMIT_MM):
    """Compare opposing observations of the same physical extremum in millimetres."""
    issues = []
    for angle, row in offsets.items():
        if int(angle)>=180:
            continue
        opposite = f"{int(angle)+180:03}"
        other = offsets.get(opposite,{})
        for edge, value in row.items():
            matching = {"left":"right","right":"left"}.get(edge,edge)
            if matching not in other:
                continue
            difference = abs(value-other[matching])
            if difference > limit:
                issues.append(dict(views=[angle,opposite], place=edge,
                                   difference=round(difference,3), unit="mm", limit=limit,
                                   what="Opposing edge offsets differ."))
    return issues


def extremum_errors(target, curve, unit):
    """Signed departures from the fitted projection, corrected for camera scale."""
    return {key:float(((target[:,i]*sign).max()-(curve[:,i]*sign).max())*unit)
            for key,i,sign in (("left",0,-1),("right",0,1),("top",1,-1),("bottom",1,1))}


def audit(
    piece,
    camera,
    marks,
    supports,
    side=None,
    grounded=False,
    correct_turn=True,
    sheet=None,
):
    import item_card_fit as fit

    views = {}
    offsets = {}
    shares = {}
    outlines, targets, hidden = {}, {}, {}
    sign = 1 if side == "left" else -1
    masks = contact_masks(camera,marks,sheet) if grounded else marks["masks"]
    for angle, mask in masks.items():
        a = int(angle)
        cam = view(camera, a)
        mask = mask.copy().astype(bool)
        if not cam:
            continue
        if side and a not in (90,270):
            mask &= (np.arange(mask.shape[1]) >= cam["axis_column"])[None, :] == (
                (np.cos(np.radians(cam.get("turn",a))) > 0) == (side == "left")
            )
        if not mask.any():
            continue
        xy, inv = project(piece.vertices, camera, cam)
        curve = fit.trace(xy, piece.faces)
        target = (
            contact_edge(foreground(sheet, a), mask, cam, a, side, sheet)
            if grounded
            else fit.contour(mask)
        )
        unknown = marks.get("unknown", {}).get(angle)
        if unknown is not None:
            target = target[
                ~unknown[target[:, 1].astype(int), target[:, 0].astype(int)].astype(
                    bool
                )
            ]
        if not len(target):
            continue
        key = f"{a:03}"
        outlines[key], targets[key] = mask, target + .5
        if unknown is not None:
            hidden[key] = unknown
        shares[key] = dict(
            pixels=len(target),
            outline=len(curve),
            fraction=round(len(target) / len(curve), 4),
        )
        unit = 1000 / (cam["focal_pixels"] * np.median(inv))
        errors = extremum_errors(target, curve, unit)
        if grounded:
            # A covered shaft is not a measured upper edge.
            errors.pop("top")
        offsets[f"{a:03}"] = errors
        views[f"{a:03}"] = float(
            np.percentile(cKDTree(curve).query(target)[0], 95)
            * 1000
            / (cam["focal_pixels"] * np.median(inv))
        )
    deepest = 0.0
    xyz = np.unique(np.vstack([piece.vertices, piece.triangles_center]), axis=0)
    body_depth = 0.0
    for index, support in enumerate(supports):
        low, high = support.bounds
        close = xyz[((xyz >= low) & (xyz <= high)).all(axis=1)]
        if len(close):
            gap, _ = signed_surface(support, close)
            if grounded and index == 0:
                body_depth = max(0.0, float(-1000 * gap.min()))
                continue
            deepest = max(deepest, float(-1000 * gap.min()))
    issues = disagreements(offsets)
    correct = bool(correct_turn and (not side or sign * piece.centroid[0] > 0))
    from .drawing_agreement import drawing_disagreements

    issues.extend(drawing_disagreements(piece.vertices, camera, outlines, targets, hidden, LIMIT_MM))
    return dict(
        p95_mm=views,
        evidence=shares,
        penetration_mm=deepest,
        body_in_shoe_mm=body_depth,
        side_and_turn=correct,
        drawings_disagree=issues,
        needs_review=bool(issues),
        passed=gate(views, side, correct, deepest, issues),
    )
