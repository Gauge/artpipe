"""Optional setting to hide 3D kinds, goals, chains and character steps 4-6.

3D is offered by default (see tools/artpipe/areas.py). Set three_d=false
(or ARTPIPE_THREE_D=0) to hide it. docs/dev/HELD-3D.md documents the setting.
"""
from contextlib import contextmanager

import art_config
import areas

SAID = "3D is hidden (three_d=false)"
SETTING = "three_d"
KINDS = areas.THREE_D
GOALS = areas.THREE_D_GOALS
CHAINS = areas.THREE_D_CHAINS
NAMES = KINDS | GOALS | CHAINS
# A step that works inside others when 3D is hidden. It runs, but nobody is offered it as a way of its own.
INNER = {"greybody": "greybody works inside steps 2-layers and 3-base of ./art character"}
# Weights and tools that only 3D steps use, except one file of group mesh that checks of pictures read too.
MODELS = frozenset("mesh mesh-bf16 pixal3d meshdetail splatgen unirig kimodo motions".split())
SHARED = "comfyui/models/clip_vision/dino_v3_vit_l.safetensors"
STAGES = frozenset("unirig unirig-cuda collision".split())  # manifold stays offered for 2D contours in trace/vectorise
STEPS = 3      # so many steps of a character folder are drawn; the body, the bones and the fitting are 3D

_opened = 0


class Held(ValueError):
    code = "not_in_release"
    fix_cmd = "./art config --set three_d=true"


@contextmanager
def opened():
    """Look at everything all the same: ./art check tests hidden 3D steps too. It runs nothing."""
    global _opened
    _opened += 1
    try:
        yield
    finally:
        _opened -= 1


def on():
    """True when 3D is offered on this machine (the default)."""
    return bool(_opened or art_config.load().get(SETTING, True))


def names():
    """Kinds, goals and chains that are not offered now."""
    return frozenset() if on() else NAMES | INNER.keys()


def refuse(asked, among=NAMES):
    """Stop with one plain sentence when a held name was asked for."""
    if any(isinstance(name, str) and name in among for name in asked) and not on():
        raise Held(SAID)


def named(doc):
    """Every kind and goal that a brief, batch or job names."""
    if not isinstance(doc, dict):
        return
    yield doc.get("goal")
    yield doc.get("kind")
    for group in ("steps", "assets"):
        for row in doc[group] if isinstance(doc.get(group), list) else ():
            if isinstance(row, dict):
                yield row.get("goal")
                yield row.get("kind")


def offered(found, hidden=None):
    """The same dict or list without held names; one level of nesting, as in lists of kinds by group."""
    hidden = names() if hidden is None else hidden
    if isinstance(found, dict):
        return {key: offered(value, hidden) for key, value in found.items() if key not in hidden}
    if isinstance(found, (list, tuple)):
        return [value for value in found if not isinstance(value, str) or value not in hidden]
    return found
