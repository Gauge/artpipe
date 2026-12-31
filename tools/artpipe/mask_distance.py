"""Stable Euclidean distances on the pixel grid."""

def precise_distance(mask):
    """Return the distance to the nearest nonzero pixel at every canvas position."""
    import cv2
    import numpy as np

    outside = (np.asarray(mask) == 0).astype(np.uint8)
    # IPP's precise single-thread kernel rounds differently in its scalar
    # and vector lanes. Keep the output aligned so thresholds see the same
    # distances regardless of the address NumPy would otherwise allocate.
    alignment = 64
    storage = np.empty(outside.size + alignment // np.dtype(np.float32).itemsize, np.float32)
    offset = (-storage.ctypes.data % alignment) // storage.itemsize
    result = storage[offset:offset + outside.size].reshape(outside.shape)
    return cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE, dst=result)


def near(m, r):
    """Include every pixel within radius r of the selection m."""
    if r == 0 or not m.any():
        return m.copy()
    return precise_distance(m) <= r
