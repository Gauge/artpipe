"""Decode measurement inputs without allowing a later field to replace an earlier one."""

import json
from math import isfinite


def finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def decode_measurements(source):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate measurement field {key!r}")
            result[key] = value
        return result

    return json.loads(source, object_pairs_hook=unique)
