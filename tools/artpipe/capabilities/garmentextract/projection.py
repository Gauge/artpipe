"""Project a model through the calibrated drawing cameras."""
import numpy as np


def image_adjustment(pixels, view, *, inverse=False):
    """Apply a calibrated view's optional in-plane shift and roll."""
    adjustment = view.get("image_adjustment")
    if adjustment is None:
        return pixels
    dx, dy, turn, x, y = adjustment
    pivot = np.array([x, y])
    delta = np.array([dx, dy])
    cosine, sine = np.cos(turn), np.sin(turn)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    if inverse:
        return (pixels - pivot - delta) @ rotation + pivot
    return (pixels - pivot) @ rotation.T + pivot + delta


def project(vertices, camera, view):
    yaw, tilt = np.deg2rad([view["turn"], view["tilt_down_degrees"]])
    cos, sin = np.cos(yaw), np.sin(yaw)
    ct, st = np.cos(tilt), np.sin(tilt)
    x, y, z = vertices.T
    right, toward = x*cos-z*sin, x*sin+z*cos
    up, away = y-camera["height_m"], camera["distance_m"]-toward
    depth = away*ct-up*st
    if any(depth <= .001):
        raise ValueError("The supplied camera is inside the shape or looks away from it")
    f = view["focal_pixels"]
    middle=view["middle_row"] if "middle_row" in view else camera["middle_row"]
    pixels = np.c_[view["axis_column"]+f*right/depth, middle-f*(up*ct+away*st)/depth]
    return image_adjustment(pixels, view), 1/depth
