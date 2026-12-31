"""Planning validation for gltfpack compression (stdlib only)."""
import model_exchange
import vrm

needs = model_exchange.needs
outputs = model_exchange.outputs
NESTED = {"vrm": {**vrm.META, "bones?": {"*": "str"}}}


def validate(step):
    model_exchange.validate(step)
    if step.get("compression") == "meshopt" and not step.get("quantize", True):
        raise ValueError("meshopt compression requires quantize=true")
