import math

import impostor


def validate(step):
    if step["height"] <= 0 or step["wind_power"] <= 0:
        raise ValueError("Height and wind_power must be positive")
    limits = step["transition"]
    if not (len(limits) == 2 and all(type(v) in (int, float) and math.isfinite(v) for v in limits)
            and 0 <= limits[0] < limits[1]):
        raise ValueError("Use increasing [begin,end] transition distances in metres")
    impostor.validate({"grid": step["views"], "size": step["size"], "padding": 1})
