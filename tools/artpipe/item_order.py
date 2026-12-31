"""Choose a middle surface independently for each connected crossing."""
import cv2 as cv
import numpy as np


def part_owners(rows):
    """An alias shared by multiple drawings cannot identify a unique peer."""
    owners = {name: name for name in rows}
    for name, row in rows.items():
        for part in row.get("take_off", {}).get("parts", {}):
            if part not in rows and owners.setdefault(part, name) != name:
                owners[part] = None
    return owners


def _bracketed(middle, far):
    """An observed backing can flank a span even when its colours cannot be filled."""
    for surface, banks in ((middle, far), (middle.T, far.T)):
        # Pair the two ends of each unbroken run. Never bridge separate objects.
        delta = np.diff(np.pad(surface.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        row, first = np.nonzero(delta > 0)
        _, end = np.nonzero(delta < 0)
        valid = (first > 0) & (end < surface.shape[1]) & (end - first >= 2)
        r = row[valid]
        if (banks[r, first[valid]-1] & banks[r, end[valid]]).sum() >= 3:
            return True
    return False


def _support(target, split, opposite, box, region):
    """The interrupted middle must itself interrupt the *back* of the peer."""
    if split is None:
        return 0
    gap = region & split["hidden"][box]
    if not gap.any():
        return 0
    front = region & split["front"][box]
    surface = region & ((target[box] & ~front) | gap)
    _, groups = cv.connectedComponents(surface.astype(np.uint8))
    middle = np.isin(groups, np.unique(groups[gap]))
    far = region & split["behind"][box] & ~surface
    if not far.any():
        return 0
    if opposite is not None:
        # An opposite span from front to back is *not* a continuation
        # underneath. Both banks must be independent of our front cut.
        spans = opposite["hidden"][box] & middle
        _, labels = cv.connectedComponents(spans.astype(np.uint8))
        backed = labels[cv.dilate(far.astype(np.uint8), None) > 0]
        mixed = labels[cv.dilate(front.astype(np.uint8), None) > 0]
        if np.setdiff1d(backed[backed > 0], mixed).size:
            return 2
    return int(_bracketed(middle, far))


def select(rgb, target, peer, split, entry, forbidden, reverse=None):
    """Compare the same two hypotheses in either row, without consulting its outputs."""
    from occlusion_split import split_occlusion

    # A kept mark without an object row has no competing exporter. Its
    # backing still needs bilateral support and a separate continuation test.
    known, reverse = reverse, None
    joint = target | peer | split["hidden"]
    if "layer" in entry:
        reverse = known or split_occlusion(rgb, peer, target)
        entry["reverse"] = dict(status=reverse["status"], evidence=reverse["evidence"])
        if reverse["status"] == "confirmed":
            joint |= reverse["hidden"]
        else:
            reverse = None

    _, labels, stats, _ = cv.connectedComponentsWithStats(joint.astype(np.uint8))
    keep = np.zeros_like(target)
    usable = np.zeros_like(target)
    contacts = entry["contacts"] = []
    for i in np.unique(labels[split["hidden"]]):
        x, y, w, h = map(int, stats[i, :4])
        box = np.s_[y:y+h, x:x+w]
        region = labels[box] == i

        if (region & forbidden[box] & split["hidden"][box]).any():
            contacts.append(dict(xywh=[x, y, w, h], reason="Opening or translucent cover"))
            continue
        usable[box] |= region
        own = _support(target, split, reverse, box, region)
        rival = _support(peer, reverse, split, box, region)
        strength = ("unsupported", "bracketed", "continued")
        contacts.append(dict(xywh=[x, y, w, h], middle=strength[own], peer=strength[rival],
                             selected=own > rival))
        if own > rival:
            keep[box] |= region
    return keep, usable
