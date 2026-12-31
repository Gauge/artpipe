"""Runtime for `partsplit` (part_split.run_step)."""
import part_split


def run(step, dest, resolve, render):
    return part_split.run_step(step, dest, resolve)


def warnings(step, dest):
    return part_split.warnings(dest)
