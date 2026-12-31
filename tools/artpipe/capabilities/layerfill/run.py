"""Runtime for `layerfill` (layer_steps.run_fill)."""
import layer_steps


def run(step, dest, resolve, render):
    return layer_steps.run_fill(step, dest, resolve, render)


def warnings(step, dest):
    return layer_steps.warnings(dest)
