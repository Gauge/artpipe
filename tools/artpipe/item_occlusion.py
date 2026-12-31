"""Local depth in a registered dressed view, independent of global peel order."""
from itertools import chain
from pathlib import Path

import cv2 as cv
import numpy as np

import item_crossings
import item_isolate
import item_order
import item_profile
import item_wrap_marks


STACK = ("behind.png", "object.png", "front.png")
GENERATED = "generated.png"
BACK_GENERATED = "behind-generated.png"
ASSETS = (*STACK, GENERATED, BACK_GENERATED)


def candidates(folder, row, angle, target):
    """A crossing can separate two banks without sharing any marked pixel."""
    directory = item_profile.labels(folder, angle)
    skip = {"figure", "dummy", *item_isolate.HEAD_LABELS, *item_isolate.SKIN,
            *item_wrap_marks.SKIN_LABELS, row["id"], *row.get("take_off", {}).get("parts", {})}
    x, y, w, h = cv.boundingRect(target.astype(np.uint8))
    # Compare the same pair of measured surfaces in both rows, including
    # parts that have separate labels but share a single drawing.
    owners = row.get("_part_owners", {})
    groups = {}
    for path in sorted(directory.glob("*.png")):
        if path.stem not in skip and owners.get(path.stem, path.stem) is not None:
            groups.setdefault(owners.get(path.stem, path.stem), []).append(path.stem)
    for labels in groups.values():
        mark = np.zeros_like(target)
        for label in labels:
            part = item_isolate.mask(directory, label, target.shape)
            if part is not None:
                mark |= part
        if mark[y:y+h, x:x+w].any():
            yield labels, mark


def shared_pieces(target, mark):
    """Whole separate pieces of a layer that another mark names as well."""
    count, groups, stats, _ = cv.connectedComponentsWithStats(target.astype(np.uint8))
    both = np.bincount(groups[target & mark], minlength=count)
    size = stats[:, cv.CC_STAT_AREA]
    return [[int(v) for v in stats[i, :4]] for i in range(1, count)
            if size[i] >= 80 and both[i] >= .9*size[i] and size[i] <= .6*target.sum()]


def crossings(folder, row, angle, sheet, depth):
    """Orders at every place where this layer meets another, and the splits they rest on."""
    from occlusion_split import split_occlusion

    target = sheet["labelled"]
    rows, splits = [], {}
    if not target.any():
        return rows, splits
    owners = row.get("_part_owners", {})
    rgb = cv.cvtColor(sheet["rgb"], cv.COLOR_BGR2RGB)
    source = cv.imread(str(item_profile.sheet_path(folder, angle)), cv.IMREAD_UNCHANGED)
    present = source[..., 3] > 0 if source is not None and source.ndim == 3 and source.shape[2] == 4 else np.ones_like(target)
    for labels, mark in candidates(folder, row, angle, target):
        if next(item_crossings.places(target, mark), None) is None:
            continue
        for box in shared_pieces(target, mark):
            sheet.setdefault("shared", []).append(dict(peer=owners.get(labels[0], labels[0]), xywh=box))
        pair = split_occlusion(rgb, target & present, mark & present), split_occlusion(rgb, mark & present, target & present)
        splits[labels[0]] = pair
        peer = owners.get(labels[0], labels[0])
        rows += item_crossings.compare(rgb, row["id"], target & present, peer, mark & present, split=pair[0], reverse=pair[1],
                                       depth=depth, under=item_crossings.linked(row, peer))
    return rows, splits


def masks(result, names, shape):
    for name in names:
        mark = result[name]
        if mark.shape != shape or mark.dtype != bool:
            raise ValueError(f"Invalid occlusion mask {name}")
        yield mark


def measured_support(sheet, visible):
    """Pixels of the observed cut that carry a registered ownership mark.

    The split judged the crossing from these marks alone. The isolation stage
    can add visible pixels that no mark names, such as a silhouette bridged
    between two marked parts or an inset taken from unclaimed sheet. They stay
    in the cut as observed pixels, but they are neither a donor of colour nor
    part of the footprint a fill measures, so a completion rests on the same
    evidence as the split that located the gap. Recovered samples can not be
    told from the surrounding sheet by colour alone, and a neighbouring layer
    that is completed from the same marks must be able to agree with this one.
    """
    measured = sheet["labelled"] & visible
    return measured, dict(measured_pixels=int(measured.sum()), unmarked_pixels=int((visible & ~measured).sum()))


def continue_under(rgb, visible, hidden, layer, record):
    """Only generated, opaque pixels may replace a hole in an observed cut."""
    from occlusion_fill import complete_occlusion

    fill = complete_occlusion(rgb, visible, hidden)
    record["fill"] = dict(status=fill["status"], evidence=fill["evidence"])
    if fill["status"] != "complete":
        return False
    generated, = masks(fill, ("generated",), visible.shape)
    rgba = fill["rgba"]
    if rgba.shape != layer.shape or rgba.dtype != np.uint8:
        raise ValueError("Invalid completed occlusion image")
    if not np.array_equal(generated, hidden) or (rgba[generated, 3] != 255).any():
        record["reason"] = "Completion does not cover exactly the hidden area"
        return False
    layer[generated] = rgba[generated][:, [2, 1, 0, 3]]
    record.update(status="complete", generated_pixels=int(generated.sum()))
    return True


def continue_backing(rgb, observed, visible, backing, piece, record):
    """The first split says nothing about what continues under the middle.

    `visible` is the middle object's supported pixels, never recovered sheet
    that could not lend colour to its own completion."""
    from occlusion_split import split_occlusion

    evidence = record["backing"] = dict(status="uncertain", generated_pixels=0)
    empty = np.zeros_like(visible)
    owners = {c.get("layer", c["label"]) for c in record["candidates"] if c["status"] == "confirmed"}
    if not observed.any() or len(owners) != 1:
        evidence["reason"] = "No single observed backing supplies the material"
        return empty
    reverse = split_occlusion(rgb, observed, visible)
    evidence["split"] = dict(status=reverse["status"], evidence=reverse["evidence"])
    if reverse["status"] != "confirmed":
        return empty
    near, far, gap = masks(reverse, ("front", "behind", "hidden"), observed.shape)
    if (not gap.any() or (near & far).any() or (gap & ~(near & visible)).any()
            or (piece[gap, 3] != 255).any()):
        evidence["reason"] = "The observed object does not cover the proposed backing"
        return empty
    return gap if continue_under(rgb, observed, gap, backing, evidence) else empty


def stack(folder, row, angle, sheet, splits=None):
    """Return JSON evidence, public cuts and any separate ordinary drawing inputs."""
    # A recovered inset might itself be the crossing. Use measured labels
    # before any gap is claimed as part of this object.
    target = sheet["labelled"]
    if not sheet["visible"].any():
        return None
    marks = candidates(folder, row, angle, target)
    first = next(marks, None)
    if first is None:
        return None

    from occlusion_split import split_occlusion

    source = cv.cvtColor(sheet["rgb"], cv.COLOR_BGR2BGRA)
    path = item_profile.sheet_path(folder, angle)
    original = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if original.ndim == 3 and original.shape[2] == 4:
        alpha = original[..., 3]
        source[..., 3] = alpha//257 if alpha.dtype == np.uint16 else alpha
    rgb = cv.cvtColor(source, cv.COLOR_BGRA2RGB)
    present = source[..., 3] > 0
    forbidden = sheet["opening"] | (source[..., 3] != 255)
    owners = row.get("_part_owners", {})
    shared = any(owners.get(part, row["id"]) is None for part in row.get("take_off", {}).get("parts", {}))
    candidates_seen = []
    front, behind, hidden, selected = (np.zeros_like(target) for _ in range(4))
    all_front, all_behind, all_gaps = (np.zeros_like(target) for _ in range(3))
    for labels, mark in chain((first,), marks):
        label = labels[0]
        result, reverse = (splits or {}).get(label) or (split_occlusion(rgb, target & present, mark & present), None)
        if result["status"] == "none":
            continue
        entry = dict(label=label, status=result["status"], evidence=result["evidence"])
        if len(labels) > 1:
            entry["labels"] = labels
        if label in owners:
            entry["layer"] = owners[label]
        candidates_seen.append(entry)
        if result["status"] != "confirmed":
            continue
        if shared:
            entry.update(status="uncertain", reason="Multiple layers claim an object label")
            continue
        near, far, gap = masks(result, ("front", "behind", "hidden"), target.shape)
        if not (gap & ~forbidden).any() or (gap & ~near).any() or (near & far).any():
            entry.update(status="uncertain", reason="Hidden area lacks exclusive opaque foreground support")
            continue
        keep, usable = item_order.select(rgb, target & present, mark & present, result, entry, forbidden, reverse)
        all_front |= near & usable
        all_behind |= far & usable
        all_gaps |= gap & usable
        if not keep.any():
            entry.update(status="uncertain", reason="No unique supported middle surface")
            continue
        selected |= keep
        front |= near & keep
        behind |= far & keep
        hidden |= gap & keep
        entry["hidden_pixels"] = int((gap & keep).sum())
    if not candidates_seen:
        return None
    record = dict(status="uncertain", source=str(path.relative_to(folder.parents[1])), layer=row["id"],
                  candidates=candidates_seen)
    if not all_gaps.any():
        return record, {}, {}
    if (all_front & all_behind).any():
        record["reason"] = "Crossing labels disagree on foreground ownership"
        return record, {}, {}

    def cut(mask):
        layer = np.zeros_like(source)
        layer[mask] = source[mask]
        return layer

    visible = sheet["visible"] & present & ~all_front
    observed = behind & present & ~visible
    piece = cut(visible)
    # Every fill sees only evidence that belongs to the object it completes.
    support, record["donors"] = measured_support(sheet, visible)
    if not observed.any() or not (visible & selected).any():
        # A supported repair of the ordinary drawing is still useful without
        # a three-rank order. Keep it private, outside the exported stack.
        record["reason"] = "No independently supported backing for this order"
        ordinary = record["ordinary"] = dict(status="uncertain")
        if continue_under(rgb, support, all_gaps, piece, ordinary):
            return record, {}, {"object.png": piece, GENERATED: all_gaps.astype(np.uint8)*255}
        return record, {}, {}
    if not continue_under(rgb, support, hidden, piece, record):
        return record, {}, {}
    backing = cut(observed)
    back_gap = continue_backing(rgb, observed, support & selected, backing, piece, record)
    drawing = {}
    if (visible & ~selected).any():
        # The public cuts are local. Preserve disconnected material in the drawing.
        drawing = {"object.png": piece.copy(), GENERATED: hidden.astype(np.uint8)*255}
        piece[~selected] = 0
    images = {"behind.png": backing, "object.png": piece, "front.png": cut(front),
              GENERATED: hidden.astype(np.uint8)*255, BACK_GENERATED: back_gap.astype(np.uint8)*255}
    record.update(bottom_to_top=list(STACK),
                  generated_masks={"behind.png": BACK_GENERATED, "object.png": GENERATED})
    return record, images, drawing


def exports(report):
    """Use this attempt's records only. An old stack may still be on disk."""
    views = {a: data["occlusion"] for a, data in report.items() if "occlusion" in data}
    files = []
    for view in views.values():
        files.append(view["record"])
        if view["status"] == "complete":
            files.extend(str(Path(view["record"]).with_name(name)) for name in ASSETS)
    return views, files
