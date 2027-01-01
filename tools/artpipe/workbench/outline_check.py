"""Check silhouette union error and visible cross-section spans against a registered sheet."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
from scipy import ndimage

from capabilities.retexture.raster import nearest_faces
from workbench.sides import Scene
from workbench.sight import Sight, object_of


def direction(cam):
    if cam.distance:
        return None
    if abs(abs(cam.pitch) - 90) < .2:
        return "overhead" if cam.pitch > 0 else "below"
    yaw = round(cam.yaw / 45) * 45
    if abs(cam.pitch) < .2 and abs(cam.yaw - yaw) < .2:
        return f"{yaw % 360:03}"
    if abs(cam.pitch - 40) < .2 and abs(cam.yaw - yaw) < .2 and yaw % 360 in (45, 225):
        return f"raised_{yaw % 360:03}"
    return None


def location(errors, face, scene):
    regions, _ = ndimage.label(errors)
    counts = np.bincount(regions[errors])
    mask = regions == counts.argmax()
    y, x = np.nonzero(mask)
    near = np.argwhere(face >= 0)
    if len(near):
        index = ((near - [y.mean(), x.mean()]) ** 2).sum(1).argmin()
        part = scene.names[scene.owner[face[tuple(near[index])]]]
    else:
        part = None
    return {"pixel": [round(x.mean()), round(y.mean())], "nearest_part": part,
            "region_pixels": int(len(x))}


def light_through(alpha, build, face, scene, tight_joint_px=()):
    """Find interior openings that disagree even when the total outline passes."""
    solid = alpha > 127
    neighbours = np.ones((3, 3), bool)

    def inside(mask):
        # Close fine cracks connected to the exterior, then include enclosed holes.
        shell = mask | ndimage.binary_closing(mask, structure=neighbours, iterations=2)
        return ndimage.binary_erosion(ndimage.binary_fill_holes(shell), iterations=2)

    def significant(mask):
        regions, _ = ndimage.label(mask, structure=neighbours)
        return mask & (np.bincount(regions.ravel())[regions] >= 8)

    extra = significant((alpha >= 250) & ~build & inside(build))
    blocked = significant((alpha <= 4) & build & inside(solid))
    witnesses = []
    for x, y in tight_joint_px:
        status = "not checked"
        if 0 <= x < build.shape[1] and 0 <= y < build.shape[0] and alpha[y, x] >= 250:
            status = "pass" if build[y, x] else "fail"
        witnesses.append({"pixel": [x, y], "status": status})
    failed = extra.any() or blocked.any() or any(w["status"] == "fail" for w in witnesses)
    unchecked = any(w["status"] == "not checked" for w in witnesses)
    result = {"status": "fail" if failed else ("not checked" if unchecked else "pass"),
              "extra_light_pixels": int(extra.sum()), "blocked_light_pixels": int(blocked.sum())}
    for key, errors in (("extra_light", extra), ("blocked_light", blocked)):
        if errors.any():
            result[key] = location(errors, face, scene)
    if witnesses:
        result["tight_joint_witnesses"] = witnesses
    return result


def raw_spans(mask):
    return np.where(mask.any(1), mask.shape[1] - mask.argmax(1) - mask[:, ::-1].argmax(1), 0)


def spans(mask):
    return ndimage.median_filter(raw_spans(mask), size=5, mode="nearest")


def cross_sections(want, got, cam, tolerance, requested=(), *, coordinate="row_px"):
    """Compare measured image chords. Silhouettes cannot show the interior of a section."""
    measured, modeled = raw_spans(want), raw_spans(got)
    reference, build = [ndimage.median_filter(widths, size=5, mode="nearest")
                        for widths in (measured, modeled)]
    valid = reference >= max(8, .08 * reference.max())
    shifts = build - reference
    bad = valid & (abs(shifts) > np.maximum(3, reference * tolerance / 100))
    # Keep a persistent span, so a single aliased end or a hole tip cannot decide the result.
    labels, count = ndimage.label(bad)
    persistent = np.bincount(labels, minlength=count + 1)
    witnesses = set(requested)
    rows = np.flatnonzero(bad & (persistent[labels] >= 5))
    rows = rows[~np.isin(rows, list(witnesses))]
    auto = [int(rows[abs(shifts[rows]).argmax()])] if len(rows) else []
    out = []
    for y in sorted(set(auto) | witnesses):
        want_width = measured if y in witnesses else reference
        got_width = modeled if y in witnesses else build
        if not 0 <= y < len(want_width) or not want_width[y]:
            out.append({coordinate: y, "status": "not checked"})
            continue
        limit = max(3, want_width[y] * tolerance / 100)
        out.append({coordinate: y, "sheet_mm": round(want_width[y] / cam.scale, 2),
                    "build_mm": round(got_width[y] / cam.scale, 2),
                    "status": "fail" if abs(got_width[y] - want_width[y]) > limit else "pass"})
    return {"status": "fail" if any(r["status"] == "fail" for r in out) else
            ("not checked" if not out or any(r["status"] == "not checked" for r in out) else "pass"),
            "spans": out}


def proposed_chords(scene, face, reference, names, *, vertical=False):
    """Suggest chords where a named part reaches the model's visible boundary."""
    if vertical:
        face, reference = face.T, reference.T
    hit = face >= 0
    rows = np.flatnonzero(hit.any(1) & (spans(reference) >= 8))
    left = scene.owner[face[rows, hit[rows].argmax(1)]]
    right = scene.owner[face[rows, face.shape[1] - 1 - hit[rows, ::-1].argmax(1)]]
    coordinate = "column_px" if vertical else "row_px"
    result = []
    for name in names:
        if name not in scene.names:
            continue
        owner = scene.names.index(name)
        reaches = rows[(left == owner) | (right == owner)]
        if len(reaches):
            for row in np.unique(reaches[np.rint((len(reaches) - 1) * np.array([.2, .5, .8])).astype(int)]):
                result.append({"part": name, coordinate: int(row)})
    return result


def opposed_references(references):
    """Lower bounds on silhouette error for opposing, pixel-aligned orthographic cameras."""
    rows = []
    sample = np.array([[.5, .5], [1.5, .5], [.5, 1.5]])
    for (first_name, first, a), (second_name, second, b) in combinations(references, 2):
        if first.distance or second.distance or np.linalg.norm(first.back + second.back) > 1e-8:
            continue
        origin, x, y = second.project(first.rays(sample)[0])[0]
        offset = origin - .5
        steps = np.stack([x - origin, y - origin])
        move, turn = np.rint(offset).astype(int), np.rint(steps).astype(int)
        if not (np.allclose(move, offset, atol=1e-8, rtol=0)
                and np.allclose(turn, steps, atol=1e-8, rtol=0)
                and np.array_equal(turn @ turn.T, np.eye(2))):
            continue

        a_pixels, b_pixels = np.argwhere(a)[:, ::-1], np.argwhere(b)[:, ::-1]
        in_b = a_pixels @ turn + move
        in_a = (b_pixels - move) @ turn.T
        if not ((in_b >= 0).all() and (in_b < b.shape[::-1]).all()
                and (in_a >= 0).all() and (in_a < a.shape[::-1]).all()):
            continue
        shared = int(b[in_b[:, 1], in_b[:, 0]].sum())
        union = len(a_pixels) + len(b_pixels) - shared
        if union:
            # Jaccard distance satisfies the triangle inequality, so at least one
            # model-to-reference error must be at least half this discrepancy.
            apart = 100 * (1 - shared / union)
            rows.append({"views": [first_name, second_name],
                         "reference_error_pct": round(apart, 6),
                         "minimum_worst_error_pct": round(apart / 2, 6)})
    return sorted(rows, key=lambda row: -row["reference_error_pct"])


def check(model, sheet, *, limit=3., section_limit=8., parts=None, view_names=None):
    if not 0 < limit <= 100 or not 0 < section_limit <= 100:
        raise ValueError("percentage limits must be greater than zero and at most 100")
    scene = Scene(model)
    sheet = Path(sheet)
    doc = json.loads(sheet.read_text())
    if parts is None:
        parts = doc.get("parts_list", ())
    if isinstance(parts, dict):
        parts = parts["parts"]
    if not isinstance(parts, (tuple, list)) or not all(isinstance(name, str) and name for name in parts):
        raise ValueError("the section proposal parts list needs exported part names")
    required = {f"{a:03}": "not checked" for a in range(0, 360, 45)}
    required["overhead"] = "not checked"
    required["below"] = "not checked"
    required.update(raised_045="not checked", raised_225="not checked")
    if view_names is not None:
        required.clear()
    reports, references = [], []
    for entry in doc["views"]:
        name = entry.get("name") or Path(entry.get("image", "view")).stem
        if view_names is not None and name not in view_names:
            continue
        if entry.get("reference", True) is False:
            reports.append({"view": name, "status": "not checked", "why": "view is generated from the build or inferred"})
            continue
        try:
            with Image.open(sheet.parent / entry["image"]) as image:
                size = image.size
                alpha = object_of(image)[..., 3]
            reference = alpha > 127
            if not reference.any() or reference.all():
                raise ValueError("need an object mask with a transparent background")
            cam = Sight.read(entry, size)
        except (KeyError, OSError, TypeError, ValueError) as error:
            reports.append({"view": name, "status": "not checked", "why": str(error)})
            continue
        references.append((name, cam, reference))
        key = direction(cam)
        xy, depth = cam.project(scene.points)
        face = nearest_faces(xy, scene.faces, depth, size)
        build = face >= 0
        different = reference ^ build
        error = 100 * int(different.sum()) / (reference | build).sum()
        row = {"view": name, "direction": key, "error_pct": round(error, 3),
               "status": "fail" if error > limit else "pass"}
        witnesses = entry.get("tight_joint_px", ())
        if not isinstance(witnesses, (tuple, list)) or any(
                not isinstance(p, (tuple, list)) or len(p) != 2 or any(type(value) is not int for value in p)
                for p in witnesses):
            raise ValueError("tight_joint_px needs pairs of integer pixel coordinates")
        row["through_light"] = light_through(alpha, build, face, scene, witnesses)
        if row["through_light"]["status"] == "fail":
            row["status"] = "fail"
        if different.any():
            row["where"] = location(different, face, scene)
            # Name the kind of correction from the largest region, even if its centroid is in a hole.
            for side, area in (("missing", reference & ~build), ("excess", build & ~reference)):
                if area.any():
                    row[side] = location(area, face, scene)
            row["where"]["suggestion"] = "check the adjacent part against the reference crop"
        section_view = key and not key.startswith("raised_")
        requests = entry.get("section_rows_px", ())
        row["sections"] = (cross_sections(reference, build, cam, section_limit, requests) if section_view else
                           {"status": "not checked", "why": "camera is oblique to the section planes"})
        if key in ("overhead", "below") or (section_view and entry.get("section_columns_px")):
            vertical = cross_sections(reference.T, build.T, cam, section_limit,
                                      entry.get("section_columns_px", ()), coordinate="column_px")
            row["sections"]["spans"] += vertical["spans"]
            rank = {"pass": 0, "not checked": 1, "fail": 2}
            row["sections"]["status"] = max((row["sections"]["status"], vertical["status"]), key=rank.get)
        if parts and section_view:
            row["proposed_sections"] = proposed_chords(scene, face, reference, parts)
            if key in ("overhead", "below"):
                row["proposed_sections"] += proposed_chords(scene, face, reference, parts, vertical=True)
        for span in row["sections"].get("spans", []):
            if span["status"] == "fail":
                band = np.zeros_like(build)
                cut = (span["row_px"], slice(None)) if "row_px" in span else (slice(None), span["column_px"])
                band[cut] = different[cut]
                if not band.any():
                    band[cut] = reference[cut] | build[cut]
                span.update(location(band, face, scene))
        if key in required and (required[key] != "fail" or row["status"] == "fail"):
            required[key] = row["status"]
        reports.append(row)
    measured = [r for r in reports if "error_pct" in r]
    failure = any(r["status"] == "fail" or r["sections"]["status"] == "fail" for r in measured)
    partial = (not measured or "not checked" in required.values()
               or any(r["status"] == "not checked" for r in reports)
               or any(r["through_light"]["status"] == "not checked" for r in measured)
               or any(r["sections"]["status"] == "not checked" and r["direction"] and
                      not r["direction"].startswith("raised_") for r in measured))
    return {"status": "fail" if failure else ("not checked" if partial else "pass"),
            "worst": max(measured, key=lambda r: r["error_pct"], default=None),
            "directions": required, "views": reports,
            "opposed_reference_masks": opposed_references(references),
            "missing_proposal_parts": sorted(set(parts) - set(scene.names))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("sheet")
    parser.add_argument("--limit", type=float, default=3.)
    parser.add_argument("--section-limit", type=float, default=8.)
    parser.add_argument("--parts", type=Path, help="JSON parts list for proposing visible section witnesses")
    args = parser.parse_args()
    try:
        parts = json.loads(args.parts.read_text()) if args.parts else None
        result = check(args.model, args.sheet, limit=args.limit, section_limit=args.section_limit, parts=parts)
    except (OSError, ValueError, KeyError) as error:
        result = {"status": "not checked", "why": str(error)}
    print(json.dumps(result))
    return {"pass": 0, "fail": 1, "not checked": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
