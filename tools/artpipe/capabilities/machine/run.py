"""Build, move, check and show one machine."""
from . import make


def run(step, dest, resolve, render):
    options = {k: step[k] for k in ("film", "views", "alone", "frames", "limit", "look") if step.get(k) is not None}
    make.make(resolve(step["input"]), dest, **options)
    return dest / "machine.glb"
