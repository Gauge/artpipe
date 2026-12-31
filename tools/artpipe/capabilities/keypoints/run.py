"""Runtime for `keypoints` (keypoints.run_step)."""
import keypoints


def run(step, dest, resolve, render):
    return keypoints.run_step(step, dest, resolve)
