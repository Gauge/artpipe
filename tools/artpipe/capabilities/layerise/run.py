"""Runtime for `layerise` (layer_steps.run_layerise)."""
import layer_steps


def run(step, dest, resolve, render):
    return layer_steps.run_layerise(step, dest, resolve, render)


def warnings(step, dest):
    return layer_steps.warnings(dest)
