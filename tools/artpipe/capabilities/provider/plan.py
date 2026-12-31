"""Declare provider outputs without invoking the provider."""

import re

from capabilities.comfygraph.plan import TYPES


def validate(step):
    outputs(step)


def outputs(step):
    result = {}
    for leaf, kind in step["save"].items():
        if leaf == "provider.json" or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,80}\.[a-z0-9]{2,5}", leaf):
            raise ValueError(f"invalid provider output {leaf}: use a plain file name with an extension, not provider.json")
        expected = TYPES.get("." + leaf.rsplit(".", 1)[-1], "file")
        if kind != expected:
            raise ValueError(f"invalid provider output {leaf}: {kind}. This extension has the type {expected}")
        result[leaf] = {"type": kind, "deliver": True}
    if not result:
        raise ValueError("save must declare at least one output")
    return result
