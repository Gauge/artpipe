"""Convert marked orthographic reference spans to the precision readings file."""

import argparse
import json
import sys
from math import dist
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from startup_env import disable_reporting
    disable_reporting()

if __package__:
    from .inside.measurement_json import decode_measurements, finite_number
else:
    from inside.measurement_json import decode_measurements, finite_number


def value(number):
    if not finite_number(number) or number < 0:
        raise ValueError("use a finite nonnegative number")
    return number


def point(coordinates):
    if not isinstance(coordinates, list) or len(coordinates) != 2:
        raise ValueError("image point must be [x, y] in pixels")
    return tuple(map(value, coordinates))


def convert(spec):
    scale = value(spec["pixels_per_mm"])
    scale_error = value(spec["relative_scale_uncertainty"])
    source = spec["source"]
    if scale <= 0 or scale_error >= 1 or not isinstance(source, str) or not source.strip():
        raise ValueError("require positive orthographic scale, fractional scale uncertainty below 1, and a source")
    rows, seen = [], set()
    for mark in spec["spans"]:
        start, end = point(mark["from_px"]), point(mark["to_px"])
        span = dist(start, end)
        error_px = 2 * value(mark["endpoint_uncertainty_px"])
        name, where = mark["name"], mark["where"]
        if not isinstance(name, str) or not name.strip() or name in seen or name.endswith(".volume"):
            raise ValueError("span names must be unique length dimensions")
        if span <= error_px or not isinstance(where, str) or not where.strip():
            raise ValueError(f"{name}: span needs distinct marks beyond their uncertainty and a location")
        seen.add(name)
        nominal = span / scale
        low, high = (span - error_px) / (scale * (1 + scale_error)), (span + error_px) / (scale * (1 - scale_error))
        tolerance = mark["tolerance"]
        if isinstance(tolerance, list):
            if (len(tolerance) != 2 or not all(map(finite_number, tolerance))
                    or tolerance[0] > tolerance[1] or nominal + tolerance[0] < 0):
                raise ValueError(f"{name}: use ascending finite signed tolerances")
        elif value(tolerance) > nominal:
            raise ValueError(f"{name}: the tolerance would allow a negative size")
        rows.append({"name": name, "value": nominal, "tolerance": tolerance, "where": where,
                     "kind": "reference", "source": source, "uncertainty_mm": max(nominal - low, high - nominal)})
    if not rows:
        raise ValueError("mark at least one image span")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("marks", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        rows = convert(decode_measurements(args.marks.read_text(encoding="utf-8")))
        result = json.dumps(rows, indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as file:
            file.write(result + "\n")
    except (OSError, TypeError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
