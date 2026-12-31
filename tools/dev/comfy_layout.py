"""Place ComfyUI nodes in stacked bands and route their native link reroutes."""

from collections import defaultdict
from heapq import heappop, heappush
from itertools import pairwise
import re
from textwrap import wrap

WIDTH = 286
COLUMN = WIDTH + 74
TITLE = 30
MARGIN = 18
SLOT = 20
TRACK = 9       # distance between wires that run beside each other


def port(node, slot, *, output=False):
    x, y = node["pos"]
    return x + (node["size"][0] - 9 if output else 10), y + 14 + SLOT * slot


def bounds(node, margin=0):
    x, y = node["pos"]
    w, h = node["size"]
    return x - margin, y - TITLE - margin, x + w + margin, y + h + margin


def note_size(note, *, markdown=False):
    width = 1120 if markdown else 860
    entries = re.sub(r"\]\([^)]*\)", "]", note).splitlines()     # the address of a link is not shown
    lines = sum(max(1, len(wrap(line, width=width // 8))) for line in entries)
    # The pinned editor gives both note widgets at least 88 pixels of body.
    return [width, max(88, 20 + lines * (15 if markdown else 18))]


def place(nodes, links, groups, notes):
    """Layout each stage left to right, then fold the next stage beneath it."""
    source_by_target = defaultdict(set)
    target_by_source = defaultdict(set)
    for _, source, _, target, _, _ in links:
        source_by_target[target].add(source)
        target_by_source[source].add(target)
    y = 0
    nodes[notes[0] - 1]["pos"] = [0, y]
    y += nodes[notes[0] - 1]["size"][1] + 58
    for group, note_id in zip(groups, notes[1:]):
        stage_ids = group.pop("members")
        stage = set(stage_ids)
        note = nodes[note_id - 1]
        note["pos"] = [0, y + 65]
        first = note["pos"][1] + note["size"][1] + 64

        length = {}
        for i in reversed(stage_ids):
            length[i] = max((length[j] + 1 for j in target_by_source[i] & stage), default=0)
        columns = max(5, max(length.values()) + 1)
        floor, col = [first] * columns, {}
        # Leave a horizontal gap between stages for the wires returning left.
        for i in stage_ids:
            parents = source_by_target[i] & stage
            low = max((col[parent] + 1 for parent in parents), default=0)
            high = columns - 1 - length[i]
            column = min(range(low, high + 1), key=lambda n: (floor[n] + 32 * (n - low), n))
            node = nodes[i - 1]
            node["pos"] = [column * COLUMN, floor[column]]
            floor[column] += node["size"][1] + 64
            col[i] = column
        extent = max(max(col.values()) * COLUMN + WIDTH, note["size"][0])
        end = max(floor) - 36
        group["bounding"] = [-22, y, extent + 44, end - y]
        y = end + 72


def intersects(start, end, rect):
    """Whether a segment crosses the open interior of a rectangle."""
    a, b, c, d = rect
    low, high = 0.0, 1.0
    for origin, target, left, right in zip(start, end, (a, b), (c, d)):
        delta = target - origin
        if delta == 0:
            if not left < origin < right:
                return False
            continue
        first, last = sorted(((left - origin) / delta, (right - origin) / delta))
        low, high = max(low, first), min(high, last)
        if low >= high:
            return False
    return True


def group_titles(groups):
    for group in groups:
        x, y, _, _ = group["bounding"]
        yield (x - 4, y - 9, x + 300, y + 32)


def routed_links(nodes, links, groups):
    """Use obstacle-edge rails with editable LiteGraph reroute points."""
    rectangles = [bounds(node, MARGIN) for node in nodes]
    leaving, entering, leads, tails = {}, {}, {}, {}
    for edge, source, slot, target, place, _ in links:
        leaving[edge] = port(nodes[source - 1], slot, output=True)
        entering[edge] = port(nodes[target - 1], place)
        leads[edge] = (rectangles[source - 1][2], leaving[edge][1])
        tails[edge] = (rectangles[target - 1][0], entering[edge][1])
    rectangles.extend(group_titles(groups))
    xs = {point[0] for point in (*leads.values(), *tails.values())}
    ys = {point[1] for point in (*leads.values(), *tails.values())}
    for a, b, c, d in rectangles:
        # Extra tracks beside each box keep wires of different sources apart.
        xs.update((a - 2 * TRACK, a - TRACK, a, c, c + TRACK, c + 2 * TRACK))
        ys.update((b - 2 * TRACK, b - TRACK, b, d, d + TRACK, d + 2 * TRACK))
    xs, ys = sorted(xs), sorted(ys)

    # Spacing two adjacent points on a rail uses the same test as an entire
    # segment because all rectangle edges also lie on the rails.
    neighbors = defaultdict(list)
    for along, across, horizontal in ((xs, ys, True), (ys, xs, False)):
        rects = rectangles if horizontal else [(b, a, d, c) for a, b, c, d in rectangles]
        axis = 0 if horizontal else 1
        for rail in across:
            covered = [(a, c) for a, b, c, d in rects if b < rail < d]
            for a, b in pairwise(along):
                if any(left < b and a < right for left, right in covered):
                    continue
                first, second = ((a, rail), (b, rail)) if horizontal else ((rail, a), (rail, b))
                neighbors[first].append((second, axis, b - a))
                neighbors[second].append((first, axis, b - a))

    points, extensions, existing, taken = [], [], {}, defaultdict(set)
    for edge, source, slot, *_ in links:
        wire = source, slot
        plan = route(leads[edge], tails[edge], neighbors, lambda a, b: taken[min(a, b), max(a, b)] - {wire})
        for a, b in pairwise(plan):
            taken[min(a, b), max(a, b)].add(wire)
        path = [leaving[edge], *plan, entering[edge]]
        parent = None
        for before, current, after in zip(path, path[1:], path[2:]):
            # A waypoint is only needed where the rail changes direction.
            if before[0] == current[0] == after[0] or before[1] == current[1] == after[1]:
                continue
            key = (parent, current)
            if key not in existing:
                item = {"id": len(points) + 1, "pos": list(current), "linkIds": []}
                if parent is not None:
                    item["parentId"] = parent
                existing[key] = item
                points.append(item)
            item = existing[key]
            item["linkIds"].append(edge)
            parent = item["id"]
        if parent is not None:
            extensions.append({"id": edge, "parentId": parent})
    return points, extensions


def route(start, goal, neighbors, busy=lambda a, b: False):
    """Find a short rail path with a cost for each turn and for each stretch another wire already uses."""
    first = (start, 0)
    frontier = [(0, 0, first)]
    distances, previous = {first: 0}, {}
    while frontier:
        _, distance, state = heappop(frontier)
        if distances[state] != distance:
            continue
        point, direction = state
        if point == goal:
            path = [point]
            while state in previous:
                state = previous[state]
                path.append(state[0])
            return list(reversed(path))
        for following, axis, length in neighbors[point]:
            cost = distance + length + (46 if axis != direction else 0) + (length + 30 if busy(point, following) else 0)
            step = (following, axis)
            if cost < distances.get(step, float("inf")):
                distances[step], previous[step] = cost, state
                remaining = abs(following[0] - goal[0]) + abs(following[1] - goal[1])
                heappush(frontier, (cost + remaining, cost, step))
    raise ValueError(f"No open rail between {start} and {goal}")


def wire_intrusions(doc):
    """List each serialized link that passes through a third node."""
    by_id = {n["id"]: n for n in doc["nodes"]}
    reroutes = {r["id"]: r for r in doc["extra"].get("reroutes", ())}
    parents = {e["id"]: e["parentId"] for e in doc["extra"].get("linkExtensions", ())}
    crossings = []
    for edge, source, slot, target, place, _ in doc["links"]:
        points = []
        route_id = parents.get(edge)
        while route_id is not None:
            record = reroutes[route_id]
            points.append(record["pos"])
            route_id = record.get("parentId")
        path = [port(by_id[source], slot, output=True), *reversed(points), port(by_id[target], place)]
        for node_id, node in by_id.items():
            if node_id not in (source, target) and any(intersects(a, b, bounds(node)) for a, b in pairwise(path)):
                crossings.append((edge, node_id))
    return crossings
