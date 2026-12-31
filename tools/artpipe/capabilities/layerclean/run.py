"""Runtime for `layerclean` (layer_steps.run_clean)."""
import layer_steps


def run(step, dest, resolve, render):
    return layer_steps.run_clean(step, dest, resolve)
