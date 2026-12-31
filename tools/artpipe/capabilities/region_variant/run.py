"""Runtime for `region_variant` (region_variant.run_variants)."""
import region_variant


def run(step, dest, resolve, render):
    return region_variant.run_variants(step, dest, resolve, render)


def measure(step, path):
    del step
    return region_variant.measure(path)
