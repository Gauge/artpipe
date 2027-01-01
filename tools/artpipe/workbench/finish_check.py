"""Compare per-material export colour and finish against registered reference pictures."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from capabilities.retexture.mesh import unit
from workbench.check_surface import Surface, picture, registered_details
from workbench import finish_jumps
from workbench.sheet_render import matched_renders
from workbench.sight import object_of


def lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)


def differences(build, ref):
    difference = build - ref
    return {"colour_distance": round(float(np.median(np.linalg.norm(difference, axis=1))), 1),
            "lightness": round(float(np.mean(difference[:, 0])), 1)}


def patch_location(preview, target, x, y, scale):
    error = np.linalg.norm(preview - target, axis=1)
    positions = np.column_stack((x, y))[error >= np.percentile(error, 85)]
    middle = np.median(positions, axis=0)
    nearest = positions[((positions - middle) ** 2).sum(1).argmin()]
    return np.rint(nearest * scale).astype(int).tolist()


def local_difference(view, comparable, limit):
    """Find a persistent patch above the same limit used for the whole material."""
    lit, target = view["lit"][comparable], view["target"][comparable]
    y, x = view["y"][comparable], view["x"][comparable]
    error = np.linalg.norm(lit - target, axis=1)
    hot = np.zeros(view["index"].shape, bool)
    hot[y, x] = error > limit
    # Ignore single-pixel shifts at a painted edge and small isolated render noise.
    hot = ndimage.binary_opening(hot, structure=np.ones((3, 3), bool))
    regions, _ = ndimage.label(hot)
    sizes = np.bincount(regions[hot])
    minimum_area = max(12, round((max(hot.shape) / 64) ** 2))
    if not len(sizes) or sizes.max() < minimum_area:
        return None
    use = regions[y, x] == sizes.argmax()
    return {**differences(lit[use], target[use]), "view": view["name"],
            "pixel": patch_location(lit[use], target[use], x[use], y[use], view["source_scale"]),
            "support_pixels": int(use.sum())}


class Coverage:
    """Track exported triangles that have a sufficiently frontal, unoccluded reference."""

    def __init__(self, surface):
        self.surface = surface
        tri = surface.position
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.area = np.linalg.norm(cross, axis=1) / 2
        self.normal = unit(cross)
        self.seen = np.zeros(len(tri), bool)

    def update(self, cam, visible):
        ids, pixels = np.unique(visible, return_counts=True)
        take = ~self.seen[ids] & (self.area[ids] > 0)
        ids, pixels = ids[take], pixels[take]
        tri = self.surface.position[ids]
        view = unit(cam.at + cam.distance * cam.back - tri.mean(1)) if cam.distance else cam.back
        frontal = (self.normal[ids] * view).sum(1) >= .5
        ids, pixels = ids[frontal], pixels[frontal]
        xy, _ = cam.project(tri[frontal])
        a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
        area = abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
        self.seen[ids[pixels >= np.maximum(1, area * .5)]] = True

    def report(self):
        parts, start = [], 0
        for index, part in enumerate(self.surface.parts):
            end = start + len(part.tris)
            missing = ~self.seen[start:end]
            ids = np.flatnonzero(missing)
            if len(ids):
                runs = np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
                area = self.area[start:end]
                parts.append({"part": part.name, "instance": index, "mesh": part.mesh, "primitive": part.index,
                              "face_count": len(ids), "face_ranges": [[int(run[0]), int(run[-1])] for run in runs],
                              "area_mm2": round(float(area[missing].sum()), 2)})
            start = end
        return {"status": "not checked" if parts else "pass",
                "minimum_facing_cosine": .5, "minimum_projected_area_share": .5,
                "face_count": int((~self.seen).sum()), "parts": parts}


def capture(surface, entry, folder, size, *, matched=None, coverage=None):
    cam, reference = picture(folder, entry, size)
    face, weight, depth = surface.rasterize(cam, cam.size)
    safe = face >= 0
    if reference[..., 3].min() >= 250:      # no transparency: where the picture shows its even ground beside the model, nothing is compared
        try:
            clear = ndimage.distance_transform_edt(~safe) > .02 * max(cam.size)
            reference = object_of(Image.fromarray(reference), clear)
        except ValueError:                  # a close-up that the object fills, or a ground that cannot be told from it
            pass
    if coverage is not None:
        coverage.update(cam, face[safe & (reference[..., 3] >= 250)])
    material = np.where(safe, surface.material[face], -2)
    # Edges, mixed glass pixels and silhouette mismatches do not indicate wrong paint.
    inside = ndimage.minimum_filter(material, size=5) == ndimage.maximum_filter(material, size=5)
    valid = safe & inside & (reference[..., 3] >= 250)
    if not valid.any():
        return None
    y, x = np.where(valid)
    ids = face[valid]
    w = weight[valid]
    base, rm, _, normal, _, _ = surface.samples(ids, w)
    point = (surface.position[ids] * w[..., None]).sum(1)
    target = lab(reference[valid, :3] / 255)
    if matched is None:
        lit, rendered = None, np.zeros(len(y), bool)
    else:
        lit = lab(matched[valid, :3] / 255)
        rendered = matched[valid, 3] >= 250
    index = np.full(face.shape, -1, np.int32)
    index[y, x] = np.arange(len(x))
    return {"name": entry.get("name", Path(entry["image"]).stem), "points": point, "normal": normal,
            "base": lab(base), "base_rgb":base, "geometry_normal":surface.mesh_normals(ids,w),
            "lit": lit, "rendered": rendered, "material": material[valid], "owner": surface.owner[ids],
            "target": target, "rm": rm,
            "cam": cam, "x": x, "y": y, "index": index, "depth": depth,
            "source_scale": cam.source_scale / cam.scale}


def fixed_highlights(views):
    """A bright base-colour patch agrees with a bright reference view and disagrees with another view of the same surface."""
    found = {}
    for view in views:
        for material in np.unique(view["material"]):
            own = view["material"] == material
            if own.sum() < 30:
                continue
            y, x = view["y"][own], view["x"][own]
            lightness = view["base"][own, 0]
            ink = np.zeros(view["index"].shape, np.float32)
            hits = np.zeros_like(ink)
            ink[y, x], hits[y, x] = lightness, 1.
            surround = ndimage.gaussian_filter(ink, 7) / np.maximum(ndimage.gaussian_filter(hits, 7), 1e-5)
            peak = lightness - surround[y, x]
            # Use compact bright patches with a confirmed darker view, rather than flagging a pale whole material.
            reflect = (view["rm"][own, 1] >= .25) | (view["rm"][own, 0] <= .35)
            candidates = np.flatnonzero(own)[(peak >= 11) & (lightness >= 63) & reflect]
            if not len(candidates):
                continue
            point = view["points"][candidates]
            base = view["base"][candidates, 0]
            observed = view["target"][candidates, 0]
            bright = observed.copy()
            dark = observed.copy()
            supported = np.zeros(len(point), bool)
            for other in views:
                if other is view or other["cam"].back @ view["cam"].back > .97:
                    continue
                loc, _ = other["cam"].project(point)
                x, y = np.floor(loc).astype(int).T
                h, w = other["index"].shape
                use = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                where = np.flatnonzero(use)
                ix = other["index"][y[use], x[use]]
                where, ix = where[ix >= 0], ix[ix >= 0]
                if not len(where):
                    continue
                delta = np.linalg.norm(other["points"][ix] - point[where], axis=1)
                agree = (other["material"][ix] == material) & (delta < 2.5 / other["cam"].scale)
                agree &= (view["normal"][candidates[where]] @ other["cam"].back > .25)
                where, ix = where[agree], ix[agree]
                val = other["target"][ix, 0]
                dark[where] = np.minimum(dark[where], val)
                bright[where] = np.maximum(bright[where], val)
                supported[where] = True
            contrasts = (bright - dark >= 13) & (abs(base - bright) <= 10) & (base - dark >= 12) & supported
            if contrasts.sum() >= 5:
                order = np.argmax(np.where(contrasts, base - dark, -1))
                i = candidates[order]
                strength = float(base[order] - dark[order])
                if material not in found or strength > found[material]["lightness_excess"]:
                    found[material] = {"view": view["name"], "pixel": [round(view[a][i] * view["source_scale"]) for a in "xy"],
                                       "lightness_excess": round(strength, 1), "support_pixels": int(contrasts.sum())}
    return found


def check(path, sheet, *, size=512, colour_limit=14., threads=4):
    if not 32 <= size <= 2048 or not 0 < colour_limit <= 100 or threads < 1:
        raise ValueError("use a preview size from 32 to 2048, a positive colour limit up to 100 and at least one thread")
    surface = Surface(path)
    sheet = Path(sheet)
    doc = json.loads(sheet.read_text())
    entries = [entry for entry in doc["views"] if entry.get("reference", True)]
    entries.extend(entry for pair in registered_details(doc) for entry in pair)
    renders, unavailable = matched_renders(path, surface, doc, sheet.parent, entries, size, threads)
    coverage = Coverage(surface)
    views = []
    for i, entry in enumerate(entries):
        try:
            view = capture(surface, entry, sheet.parent, size, matched=renders.get(i), coverage=coverage)
        except (OSError, ValueError, KeyError) as error:
            unavailable[i] = str(error)
            continue
        if view is None:
            unavailable[i] = "no overlapping opaque interior pixels"
        else:
            views.append(view)
    observed = defaultdict(list)
    for view in views:
        for material in np.unique(view["material"]):
            seen = view["material"] == material
            if seen.sum() >= 20:
                patch = {key: view[key][seen] for key in ("base", "target", "rm")}
                comparable = seen & view["rendered"]
                if comparable.sum() >= 20:
                    lit, reference = view["lit"][comparable], view["target"][comparable]
                    where = patch_location(lit, reference, view["x"][comparable], view["y"][comparable], view["source_scale"])
                    patch.update(lit=lit, reference=reference, pixel=where,
                                 local=local_difference(view, comparable, colour_limit))
                observed[material].append(patch | {"view": view["name"]})
    highlights = fixed_highlights(views)
    jumps = finish_jumps.find(views,finish_jumps.atlas_probes(surface,size))
    report = []
    names = doc.get("materials", {})
    part_rules = doc.get("part_finish", {})
    owner_names = np.array([part.name for part in surface.parts])
    for i in sorted(set(surface.material)):
        row, mat = surface.rows[i], surface.docs[i]
        parts = sorted({p.name for p in surface.parts if (p.material if p.material is not None else -1) == i})
        covered = observed[i]
        rule = names.get(row["name"], {})
        rules_by_part = {name: part_rules[name] for name in parts if name in part_rules}
        extensions = mat.get("extensions", {})
        alpha = mat.get("alphaMode", "OPAQUE")
        transmission = extensions.get("KHR_materials_transmission", {})
        transmits = transmission.get("transmissionFactor", 0) > 0
        out = {"material": row["name"], "parts": parts, "alpha_mode": alpha,
               "transmission": transmits, "issues": [], "not_checked": []}
        out["issues"].extend({key:value for key,value in issue.items() if key != "material"}
                             for issue in jumps["issues"] if issue["material"] == i)
        stored = row["maps"].get("base_color")
        factor_alpha = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])[3]
        colour_opaque = factor_alpha >= .999 and (stored is None or stored.shape[2] < 4 or stored[..., 3].min() >= .999)
        glass_rules = ([{}] if rule.get("glass") else []) + [
            {"part": name} for name, part_rule in rules_by_part.items() if part_rule.get("glass")]
        if not transmits and (alpha != "BLEND" or (colour_opaque and "base_color" not in row["unread"])):
            out["issues"].extend({"what": "glass exported as opaque", **scope} for scope in glass_rules)
        if not glass_rules:
            out["glass_expected"] = "unspecified"
        if row["unread"]:
            out["not_checked"].append({"maps": row["unread"]})
        if not covered:
            out["not_checked"].append({"what": "no registered interior pixels for this material"})
        else:
            group = {key: np.concatenate([item[key] for item in covered]) for key in ("base", "target", "rm")}
            out["stored_colour"] = differences(group["base"], group["target"])
            comparable = [item for item in covered if "lit" in item]
            out["view_differences"] = [{"view": item["view"], "pixel": item["pixel"],
                                        **differences(item["lit"], item["reference"])} for item in comparable]
            unchecked_views = [item["view"] for item in covered if "lit" not in item]
            if unchecked_views:
                out["not_checked"].append({"what": "no matched-light comparison for these views", "views": unchecked_views})
            if comparable:
                out["matched_light"] = differences(np.concatenate([item["lit"] for item in comparable]),
                                                   np.concatenate([item["reference"] for item in comparable]))
                worst = max(out["view_differences"], key=lambda row: row["colour_distance"])
                if worst["colour_distance"] > colour_limit:
                    out["issues"].append({"what": "visible finish differs under the recorded light", **worst})
                patches = [item["local"] for item in comparable if item["local"] is not None]
                if patches:
                    patch = max(patches, key=lambda item: item["support_pixels"])
                    out["issues"].append({"what": "local finish differs under the recorded light", **patch})
            out["pixels"] = len(group["target"])
            for k, name in enumerate(("roughness", "metallic")):
                q = np.percentile(group["rm"][:, k], [10, 50, 90])
                out[name] = np.round(q, 3).tolist()
                if name in rule:
                    low, high = rule[name]
                    if q[1] < low or q[1] > high:
                        out["issues"].append({"what": name + " outside declared range", "range": [low, high]})
            targets = [rule, *rules_by_part.values()]
            declarations = sorted({str(target["from"]) for target in targets if "from" in target})
            if declarations:
                out["calibrated_properties"] = f"as declared in {', '.join(declarations)}, not measured"
            if not any(key in target for target in targets for key in ("roughness", "metallic")):
                out["calibrated_properties"] = "not checked"
                out["not_checked"].append({"what": "sheet gives no calibrated roughness or metalness target"})
        for part, target in rules_by_part.items():
            properties = [(k, name) for k, name in enumerate(("roughness", "metallic")) if name in target]
            if not properties:
                continue
            samples = []
            for view in views:
                seen = (view["material"] == i) & (owner_names[view["owner"]] == part)
                if seen.sum() >= 20:
                    samples.append(view["rm"][seen])
            if not samples:
                out["not_checked"].append({"part": part, "what": "no registered interior pixels for this part"})
                continue
            medians = np.median(np.concatenate(samples), axis=0)
            for k, name in properties:
                low, high = target[name]
                if not low <= medians[k] <= high:
                    out["issues"].append({"what": name + " outside declared range", "part": part,
                                          "range": [low, high]})
        if i in highlights:
            out["fixed_highlight"] = {"status": "candidate", **highlights[i]}
        else:
            view_count = len({v["view"] for v in covered})
            out["fixed_highlight"] = "none confirmed" if view_count >= 2 else "not checked"
        out["status"] = "fail" if out["issues"] else ("not checked" if out["not_checked"] else "pass")
        report.append(out)
    unused = sorted(set(names) - {r["material"] for r in report})
    missing_parts = sorted(set(part_rules) - {p.name for p in surface.parts})
    names_by_entry = [entry.get("name", Path(entry["image"]).stem) for entry in entries]
    covered_faces = coverage.report()
    incomplete = (unavailable or unused or missing_parts or covered_faces["status"] != "pass"
                  or jumps["status"] == "not checked"
                  or any(r["not_checked"] for r in report))
    return {"status": "fail" if any(r["issues"] for r in report) else
            ("not checked" if incomplete else "pass"),
            "colour_jumps": jumps,
            "lighting": {"matched": [names_by_entry[i] for i in renders if i not in unavailable],
                         "not_checked": [{"view": names_by_entry[i], "why": reason}
                                         for i, reason in unavailable.items()]},
            "coverage": covered_faces,
            "missing_material_rules": unused, "missing_part_rules": missing_parts, "materials": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("sheet")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--colour-limit", type=float, default=14.)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    try:
        result = check(args.model, args.sheet, size=args.size, colour_limit=args.colour_limit, threads=args.threads)
    except (OSError, ValueError, KeyError) as error:
        result = {"status": "not checked", "why": str(error)}
    print(json.dumps(result))
    return {"pass": 0, "fail": 1, "not checked": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
