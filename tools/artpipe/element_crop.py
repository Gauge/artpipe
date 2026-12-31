"""Thin pointer to Building Block 6 (`repaint`).

All cropped-element repaint, reference cutting, seam/paste checks, and backdrop/edge matching now live in `repaint.py`.
"""

from repaint import (  # noqa: F401
    KEYS,
    PASTE_LIMITS,
    REFERENCE_CROP_KEYS,
    WORK_PIXELS,
    _border_rgb,
    _crop_clamped_or_padded,
    _number,
    _valid_box,
    box,
    cut_reference,
    keep_backdrop,
    match_edge,
    measure_leak,
    paste_check,
    paths,
    ramp,
    rgb2lab,
    run_cropped as run,
    soften,
    validate_crop_options as validate,
    wanted,
    work_size,
)
