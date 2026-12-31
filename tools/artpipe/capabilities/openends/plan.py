"""The cutting library is the one of fracture."""
from capabilities.fracture.plan import needs  # noqa: F401


def validate(step):
    import math

    guide = step.get("neckline")
    if not guide:
        return
    if step.get("ends", "both") != "top":
        raise ValueError("Use ends=top for the drawn neckline.")
    rows = guide.get("rows")
    depth = guide.get("depth")

    def fraction(x):
        return type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1

    if not fraction(depth) or not 0 < depth < 1:
        raise ValueError("Supply the neckline depth from front to back as a fraction.")
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("Supply at least two levels of the neckline.")
    prev = -1
    for row in rows:
        if (not isinstance(row, list) or len(row) != 3 or not all(map(fraction, row))
                or not prev < row[0] < 1 or row[1] > row[2]):
            raise ValueError("Give increasing neckline rows [down, left, right] as fractions.")
        prev = row[0]
