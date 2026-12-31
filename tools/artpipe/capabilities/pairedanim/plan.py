"""Check frame correspondences and contact point syntax during planning."""
import math


def validate(step):
    if not step["contacts"]:
        raise ValueError("Supply at least one shared contact")
    last = (-1, -1)
    for key in step["contacts"]:
        if not isinstance(key, dict) or set(key) != {"a", "b", "points"}:
            raise ValueError("Each contact needs a, b and points")
        pair = key["a"], key["b"]
        if (any(type(i) != int or i < 0 or i < prev for i, prev in zip(pair, last))
                or pair == last):
            raise ValueError("Contact frame pairs must advance in order without repeats")
        last = pair
        if not isinstance(key["points"], list) or not key["points"]:
            raise ValueError("Supply one or more pairs of contact points")
        for points in key["points"]:
            if not isinstance(points, list) or len(points) != 2:
                raise ValueError("Each contact needs one point per clip")
            for p in points:
                if isinstance(p, str) and p.strip():
                    continue
                if (not isinstance(p, list) or len(p) != 2
                        or not all(type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1 for x in p)):
                    raise ValueError("Use socket names or normalized [x, y] points")
