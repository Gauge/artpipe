"""Thin backward-compatible contour exports delegating to the unified vectorise block."""

import vectorise

rings = vectorise.contour_rings
intersections = vectorise.contour_intersections
read_paths = vectorise.read_contour_paths
svg = vectorise.write_contour_svg


def build(step, src, dest, temp, rasterize=None):
    return vectorise.build_contours(step, src, dest, temp, rasterize_fn=rasterize, svg_filename="vector.svg")
