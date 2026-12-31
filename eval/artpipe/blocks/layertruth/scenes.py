"""The scenes. Each builder fills a `Scene` with named parts, back to front as far as it matters to a reader."""
import importlib

import numpy as np

import kit


class Part:
    def __init__(self, name, objs, title, parent, group, joint, role, over):
        self.name, self.objs, self.title, self.parent = name, objs, title, parent
        self.group, self.joint, self.role, self.over = list(group), joint, role, over


class Scene:
    def __init__(self, title, style, grade=None):
        self.title, self.style, self.grade, self.parts = title, style, grade or {}, []
        self.twin, self.roles = [], {}  # role of a group when it is no object

    def add(self, name, objs, title=None, parent=None, group=(), joint=None, role=None, over=None):
        """objs: one object, a list, or None for the sky."""
        if objs is not None and not isinstance(objs, (list, tuple)):
            objs = [objs]
        role = {"background": "scene", None: "object"}.get(role, role)
        self.parts.append(Part(name, objs, title or name.replace("_", " "), parent,
                               [group] if isinstance(group, str) else group, joint, role, over or []))
        return objs

    def twins(self, names, step):
        """Parts that repeat each other, one step in degrees apart, in the order of a positive turn as seen."""
        self.twin.append({"names": list(names), "step": step})


def turn(at, axis, lo=-180, hi=180, **k):
    return {"kind": "turn", "at": tuple(at), "axis": tuple(axis), "plane": tuple(axis), "range": [lo, hi], **k}


def swing(at, axis, plane, lo, hi, **k):
    """A leaf on an edge: axis along the hinge, plane = normal of the leaf."""
    return {"kind": "hinge", "at": tuple(at), "axis": tuple(axis), "plane": tuple(plane), "range": [lo, hi], **k}


def pendulum(at, axis, deg=12, **k):
    return {"kind": "swing", "at": tuple(at), "axis": tuple(axis), "plane": tuple(axis), "range": [-deg, deg], **k}


def slide(at, to, lo=0.0, hi=1.0, **k):
    """`to` is where the place goes at 1."""
    return {"kind": "slide", "at": tuple(at), "to": tuple(to), "range": [lo, hi], **k}


def bend(line, lo, hi, **k):
    """Something long that bends as a whole; line runs from root to tip."""
    return {"kind": "bend", "at": tuple(line[0]), "line": [tuple(p) for p in line], "range": [lo, hi], **k}


SCENES = {}
MODULES = ("scenes_mills", "scenes_rooms", "scenes_yard", "scenes_works", "scenes_people")


def scene(fn):
    SCENES[fn.__name__] = fn
    return fn


def names():
    for m in MODULES:
        try:
            importlib.import_module(m)
        except ModuleNotFoundError as e:
            if e.name != m:
                raise
    return list(SCENES)


def build(name):
    names()
    kit.seed(sum(map(ord, name)))
    return SCENES[name]()
