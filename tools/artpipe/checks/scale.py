"""Scale pixel widths, Gaussian sigmas, and areas from a named reference image size."""
REF_SIDE = 1024  # Reference longer side (px) where tuned pixel values stay exact.


def factor(shape_or_side, ref: int = REF_SIDE) -> float:
    side = max(shape_or_side[:2]) if isinstance(shape_or_side, (tuple, list)) else int(shape_or_side)
    return max(side, 1) / float(ref)


def px(value: float, shape_or_side, *, floor: int = 1, ref: int = REF_SIDE) -> int:
    return max(floor, round(value * factor(shape_or_side, ref)))


def odd_px(value: float, shape_or_side, *, floor: int = 3, ref: int = REF_SIDE) -> int:
    return max(floor, round(value * factor(shape_or_side, ref))) | 1


def sigma(value: float, shape_or_side, *, floor: float = 0.5, ref: int = REF_SIDE) -> float:
    return max(floor, value * factor(shape_or_side, ref))


def area(value: float, shape_or_side, *, floor: int = 1, ref: int = REF_SIDE) -> int:
    k = factor(shape_or_side, ref)
    return max(floor, round(value * k * k))
