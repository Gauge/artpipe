"""Partition oversized solids with keyed cuts and a subassembly order."""

from itertools import combinations

import manifold3d as mf
import numpy as np

from workbench.printprep_geometry import EPS, check_solid, closed_components, from_solid, significant, union
from workbench.printprep_ops import axes, anchor_sites, joint_geometry, keyed_angle, profile


def fit_limits(bed, max_z, gap):
    if bed is None:
        return np.array([np.inf, np.inf, max_z])
    dims = np.r_[np.asarray(bed) - gap, max_z]
    if min(dims) <= 0:
        raise ValueError("bed width and depth must exceed the plate gap")
    return dims


def fits(solid, settings, limits, *, assembly_height=True):
    lo, hi = np.reshape(solid.bounding_box(), (2, 3))
    size = hi - lo
    if assembly_height and size[2] > limits[2] + EPS:
        return False
    if np.all(size <= limits + EPS):
        return True
    if not np.isfinite(limits[:2]).all():
        return False
    from workbench.printprep_export import orientation

    try:
        return bool(orientation(from_solid(solid), settings, limits[:2], limits[2]))
    except ValueError:
        return False


def named_seams(regions, axis, lo, hi):
    lateral = np.arange(3) != axis
    for (a, box_a), (b, box_b) in combinations(regions.items(), 2):
        first, second = sorted([box_a, box_b], key=lambda box: np.mean(box, axis=0)[axis])
        low, high = np.asarray(first), np.asarray(second)
        overlap = np.minimum(np.minimum(low[1], high[1]), hi) - np.maximum(np.maximum(low[0], high[0]), lo)
        thickness = min(low[1, axis] - low[0, axis], high[1, axis] - high[0, axis])
        if (not np.all(overlap[lateral] > EPS) or thickness <= EPS
                or overlap[axis] < -thickness*.12 or overlap[axis] > thickness*.4):
            continue
        yield float((high[0, axis] + low[1, axis])/2), [a, b]


def planes(solid, regions, limits, reserves, key):
    lo, hi = np.reshape(solid.bounding_box(), (2, 3))
    size = hi - lo
    exceed = size / limits
    order = list(np.argsort(-exceed, kind="stable"))
    if exceed[2] > 1 and order[0] != 2:
        order.remove(2)
        order.insert(0, 2)
    depth = key["depth_mm"] + key["play_mm"]
    for i in order:
        if not np.isfinite(limits[i]):
            continue
        basis = axes(np.eye(3)[i])
        local = solid.transform(np.column_stack((basis.T, np.zeros(3))))
        target = limits[i] - depth - EPS
        if target <= 0:
            continue
        blocks = max(2, int(np.ceil(size[i]/target)))
        ratio = np.arange(1, blocks) / blocks
        ideal = lo[i] + size[i] * ratio
        clearance = min(0.25 * size[i], max(2 * depth, key["radius_mm"] * 3))
        visited = set()

        def possible(at):
            return (lo[i] + clearance < at < hi[i] - clearance and
                    not any(box[0, i] - EPS <= at <= box[1, i] + EPS for box in reserves)
                    and round(at, 4) not in visited)

        named = [(at, pair) for at, pair in named_seams(regions, i, lo, hi)
                 if possible(at) and np.min(np.abs(ideal-at)) <= min(.16*size[i], .26*target)]
        named.sort(key=lambda row: (float(np.min(np.abs(ideal-row[0]))), row[0], row[1]))
        for at, pair in named[:10]:
            if possible(at):
                visited.add(round(at, 4))
                yield basis, at, pair
        # Try balanced steps and nearby section minima, including an offset
        # that leaves room for the new peg in a build-height-sized layer.
        positions = np.r_[ideal, lo[i]+target, hi[i]-target, lo[i]+size[i]*np.linspace(.2, .8, 13)]
        ordinary = []
        for at in sorted(set(positions)):
            if possible(at):
                area = local.slice(float(at)).area()
                if area > EPS:
                    remaining = int(np.ceil((at - lo[i])/target) + np.ceil((hi[i] - at)/target))
                    ordinary.append((remaining, float(np.min(np.abs(ideal-at))) / size[i],
                                     area * (1 + .15 * (at-lo[i])/size[i]), float(at)))
        ordinary.sort(key=lambda row: (row[0], round(row[1], 1), row[2], row[1]))
        for _, _, _, at in ordinary:
            if possible(at):
                visited.add(round(at, 4))
                yield basis, at, None


def key_options(section, key, turn):
    pad = profile(key["radius_mm"]).offset(key["play_mm"] + key["keep_mm"], mf.JoinType.Miter, 4.0).rotate(turn)
    inradius = min(np.linalg.norm(np.diff(np.vstack((p, p[0])), axis=0), axis=1).min()
                   for p in pad.to_polygons())
    space = section.offset(-min(inradius / 4, key["radius_mm"]), mf.JoinType.Round, circular_segments=20)
    if space.is_empty():
        return
    # Cross-sections of wall shells are rings or thin strips. Sample along
    # their boundaries as well as around the centre of the whole section.
    options = []
    contours = space.to_polygons()
    for contour in contours:
        segments = (contour + np.roll(contour, -1, axis=0))/2
        options.append(contour.mean(axis=0))
        for hop in (.35, .65, 1.0):
            tangent = np.roll(contour, -1, axis=0) - contour
            towards = np.column_stack((-tangent[:, 1], tangent[:, 0]))
            towards /= np.maximum(np.linalg.norm(towards, axis=1)[:, None], EPS)
            options.extend((segments + hop*key["radius_mm"]*towards)[::max(1, len(contour)//22)])
    options.extend(anchor_sites(section, key["radius_mm"]))
    seen = set()
    for site in options:
        coord = tuple(np.round(site, 3))
        if coord not in seen:
            seen.add(coord)
            if (pad.translate(tuple(site)) - section).area() <= 1e-7:
                yield site


def prepared_joint(section, low, high, basis, at, key, blocked):
    normal = basis[:, 2]
    for turn in (0, 45, 90, 135):
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        rotated = basis @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        for site in key_options(section, key, turn):
            centre = basis @ np.r_[site, at]
            record = {**key, "basis": rotated.tolist(), "centre_mm": centre.tolist(), "offset_mm": at,
                      "section_mm2": section.area()}
            pin, opening, reserve = joint_geometry(record)
            if any(significant(reserve ^ other) for other in blocked):
                continue
            if (significant(reserve.trim_by_plane(tuple(-normal), -at) - low)
                    or significant(reserve.trim_by_plane(tuple(normal), at) - high)):
                continue
            return record, pin, opening, reserve
    return None


def cut_solid(solid, basis, at, key):
    normal = basis[:, 2]
    upper, lower = solid.split_by_plane(tuple(normal), at)
    if upper.is_empty() or lower.is_empty():
        raise ValueError("plane does not cut a volume on both sides")
    low, _ = closed_components(lower, "lower cut side")
    high, _ = closed_components(upper, "upper cut side")
    delta = min(.01, key["depth_mm"] / 50)
    transform = np.column_stack((basis.T, np.zeros(3)))
    before = [body.transform(transform).slice(at - delta) for body in low]
    after = [body.transform(transform).slice(at + delta) for body in high]
    contacts = []
    for i, left in enumerate(before):
        for j, right in enumerate(after):
            area = left ^ right
            if area.area() > EPS:
                contacts.append((area.area(), i, j, area))
    # A spanning tree is enough to register the two cut sides. Tiny contacts
    # with no room for a key can ride with a larger connected neighbour.
    links = list(range(len(low)+len(high)))

    def root(index):
        while links[index] != index:
            index = links[index]
        return index

    made, blocked, fills = [], [], []
    for _, i, j, area in sorted(contacts, key=lambda row: (-row[0], row[1], row[2])):
        ri, rj = root(i), root(len(low)+j)
        if ri == rj:
            continue
        joint = prepared_joint(area, low[i], high[j], basis, at, key, blocked)
        if joint is None:
            continue
        record, pin, opening, reserve = joint
        removed = (opening ^ high[j]) - pin
        if significant(removed):
            fills.append(removed)
        low[i] = check_solid(low[i] + pin, "fit peg")
        high[j] = check_solid(high[j] - opening, "fit socket")
        made.append((i, j, record))
        blocked.append(reserve)
        links[rj] = ri
    if len({root(i) for i in range(len(links))}) != 1:
        raise ValueError("one or more cut fragments have no supported key across the plane")
    return low, high, made, fills


def apply_cut(job, name, low, high, made, fills, source_joint, source_names):
    children = [f"{name}--{i:02d}" for i in range(1, 1+len(low)+len(high))]
    if any(child in job.pieces for child in children):
        raise ValueError("generated piece names would duplicate existing stock")
    child_solids = dict(zip(children, [*low, *high]))
    replaced = []
    for record in job.joints:
        if name not in record["pieces"]:
            continue
        reserve = joint_geometry(record)[2]
        owners = [child for child, solid in child_solids.items() if significant(reserve ^ solid)]
        if len(owners) != 1:
            raise ValueError("an earlier joint would straddle the new cut")
        replaced.append((record, owners[0]))
    cuts = job.history["fit"]["cuts"]
    for cut in cuts:
        for key in ("lower", "upper"):
            if name in cut[key]:
                cut[key].remove(name)
                cut[key].extend(children)
    for record, owner in replaced:
        record["pieces"] = [owner if old == name else old for old in record["pieces"]]
    cut_id = len(cuts) + 1
    low_names, high_names = children[:len(low)], children[len(low):]
    cuts.append({"id": cut_id, "source_piece": name, "lower": low_names, "upper": high_names,
                 "basis": made[0][2]["basis"], "offset_mm": made[0][2]["offset_mm"],
                 "source_joint": source_joint,
                 "selection": "named joint" if source_joint else "restricted build size and small cross section"})
    for i, j, record in made:
        job.joints.append({**record, "pieces": [low_names[i], high_names[j]], "source_piece": name,
                           "cut_id": cut_id, "source_joint": source_joint})
    job.fills.extend(fills)
    del job.pieces[name]
    job.pieces.update(child_solids)
    by_piece = job.history["source_parts_by_piece"]
    by_piece.pop(name, None)
    by_piece.update({child: source_names for child in children})
    return children


def split_to_fit(job, *, max_z, bed, gap, radius, depth, play):
    if job.joints or job.hollows:
        raise ValueError("plan the build-size cuts before adding other keys or hollowing")
    limits = fit_limits(bed, max_z, gap)
    peg = profile(radius)
    socket = peg.offset(play, mf.JoinType.Miter, 4.)
    key = {"radius_mm": radius, "depth_mm": depth, "play_mm": play,
           "keep_mm": job.settings["min_wall_mm"], "root_mm": min(depth/2, radius),
           "possible_yaw_within_degrees": keyed_angle(peg, socket, radius)}
    job.history["fit"] = {"bed_xy_mm": bed, "max_z_mm": max_z, "gap_mm": gap, "cuts": [],
                          "assembly_order": "Assemble each cut's descendants before joining its two sides, "
                                            "working from the last cut back to the first."}
    queue = list(job.pieces)
    while queue:
        name = queue.pop(0)
        solid = job.pieces[name]
        if fits(solid, job.settings, limits):
            continue
        if len(job.history["fit"]["cuts"]) >= 128:
            raise ValueError("more than 128 build-size cuts would be needed")
        sources = job.history["source_parts_by_piece"].get(name, [])
        regions = {part: job.regions[part] for part in sources if part in job.regions}
        reserves = [np.reshape(joint_geometry(row)[2].bounding_box(), (2, 3))
                    for row in job.joints if name in row["pieces"]]
        rejected = {}
        for basis, at, seam in planes(solid, regions, limits, reserves, key):
            try:
                low, high, made, fills = cut_solid(solid, basis, at, key)
                children = apply_cut(job, name, low, high, made, fills, seam, sources)
            except ValueError as error:
                message = str(error)
                rejected[message] = rejected.get(message, 0) + 1
                continue
            queue.extend(children)
            break
        else:
            size = np.ptp(np.reshape(solid.bounding_box(), (2, 3)), axis=0)
            reasons = ", ".join(f"{reason} ({total})" for reason, total in rejected.items())
            raise ValueError(f"{name} ({size.round(2).tolist()} mm) has no keyed cut that fits: {reasons}")
    return job


def verify_subassemblies(job):
    """Check straight motion within each hierarchical cut, assembled leaf-first."""
    for cut in job.history.get("fit", {}).get("cuts", []):
        lower = union(job.pieces[name] for name in cut["lower"])
        upper = union(job.pieces[name] for name in cut["upper"])
        normal = np.asarray(cut["basis"])[:, 2]
        at = cut["offset_mm"]
        pins = []
        for record in job.joints:
            if record.get("cut_id") != cut["id"]:
                continue
            pin, opening, _ = joint_geometry(record)
            exposed = pin.trim_by_plane(tuple(normal), at)
            if (significant(pin - job.pieces[record["pieces"][0]]) or significant(exposed - opening)
                    or significant(opening ^ upper)):
                raise ValueError(f"fit cut {cut['id']} no longer has complete, clear keys")
            pins.append(exposed)
        if (significant(lower.trim_by_plane(tuple(normal), at) - union(pins))
                or significant(upper.trim_by_plane(tuple(-normal), -at))):
            raise ValueError(f"stock on fit cut {cut['id']} crosses the insertion plane")
