"""The order in which a job loads its models.

A kind whose plan has `stages(step)` can do its work one model at a time. Where several independent steps of a job are of such a
kind, `arrange` puts the stages of the same model side by side, so that the edit model is loaded once, then the finder, then the
mattes. It does so only when that saves loads, never moves a step before one whose output it reads, and keeps the ID of each step
on its last stage. A job without such steps keeps the caller's order."""
from __future__ import annotations

import re

import registry

# Loaded once for steps that follow each other: ComfyUI and the helper for searches keep their model. Others start with each step.
STARTS_EACH_TIME = ("vitmatte_base", "pixelmatte")
NAMES = {"klein-4b": "klein"}


def loads(step):
    """The models a step loads, in their order."""
    import steer

    if step.get("kind") in registry.PLUGINS and (told := registry.hook(step["kind"], "loads")):
        return [NAMES.get(name, name) for name in told(step)]
    group = steer.backend(step)
    if group.startswith("comfy/"):
        return [group.removeprefix("comfy/")]
    if group in ("cuda", "sam3"):
        engine = step.get("engine")
        return ["sam3" if group == "sam3" or step["kind"] in ("segment", "layerfind") and engine in (None, "sam3") else engine or step["kind"]]
    return []


def turns(steps):
    """[(model, [step IDs])] in the order of the job: each row is one load, or one per step for `STARTS_EACH_TIME`."""
    rows = []
    for step in steps:
        for model in loads(step):
            if not rows or rows[-1][0] != model:
                rows.append((model, []))
            rows[-1][1].append(step["id"])
    return rows


def count(steps):
    """{model: how often it is loaded}."""
    out = {}
    for model, ids in turns(steps):
        out[model] = out.get(model, 0) + (len(ids) if model in STARTS_EACH_TIME else 1)
    return out


def _reads(value, known):
    """IDs of steps of this job that a step's fields refer to."""
    if isinstance(value, dict):
        return set().union(*(_reads(v, known) for v in value.values()))
    if isinstance(value, (list, tuple)):
        return set().union(*(_reads(v, known) for v in value))
    if isinstance(value, str) and value.startswith("@"):
        return {value[1:].partition("/")[0]} & known
    return set()


def _in_stages(step, taken):
    rows = registry.hook(step["kind"], "stages")(step)
    names = {}
    for ending, _ in rows[:-1]:
        name, number = f"{step['id'][:50]}_{ending}", 2
        while name in taken:
            name, number = f"{step['id'][:50]}_{ending}{number}", number + 1
        taken.add(name)
        names[ending] = name

    def put(value):
        return re.sub(r"^@\{(\w+)\}", lambda m: "@" + names[m[1]], value) if isinstance(value, str) else value
    out = [{"id": names.get(ending, step["id"]), **{k: put(v) for k, v in fields.items()}} for ending, fields in rows]
    out[-1].update({k: step[k] for k in ("integrity", "health") if k in step})
    return out


def _grouped(steps):
    """The steps with as few changes of model as their references allow, else in their own order."""
    known = {s["id"] for s in steps}
    left = [(s, _reads({k: v for k, v in s.items() if k != "id"}, known), loads(s)) for s in steps]
    done, out, last = set(), [], None
    while left:
        ready = [row for row in left if row[1] <= done]
        if not ready:
            return steps                                # a reference to a later step: validation names it
        waiting = {model for row in left if row not in ready for model in row[2][:1]}
        row = (next((r for r in ready if not r[2]), None)                       # no model: as soon as it can
               or next((r for r in ready if r[2][0] == last), None)
               or next((r for r in ready if r[2][0] not in waiting), None)      # a model whose steps are all ready
               or ready[0])
        left.remove(row)
        out.append(row[0])
        done.add(row[0]["id"])
        last = row[2][-1] if row[2] else last
    return out


def arrange(doc):
    """The job with its stages grouped by model, or `doc` itself where that saves no load."""
    steps = doc["steps"]
    if doc.get("carried") or not all(isinstance(s, dict) and isinstance(s.get("id"), str) and isinstance(s.get("kind"), str) for s in steps):
        return doc
    if len({s["id"] for s in steps}) != len(steps) or not any(_hook(s) for s in steps):
        return doc
    try:
        return _arranged(doc, steps)
    except (AttributeError, KeyError, TypeError, ValueError):       # a step with a fault: validation comes next and names it
        return doc


def _hook(step):
    return registry.hook(step["kind"], "stages") if step["kind"] in registry.PLUGINS else None


def _arranged(doc, steps):
    parts = [i for i, s in enumerate(steps) if (hook := _hook(s)) and hook(s)]
    staged = [s for i, s in enumerate(steps) if s.get("stop_at") and i not in parts]
    if len(parts) + len(staged) < 2:
        return doc
    taken = {s["id"] for s in steps}
    split = _grouped([one for i, s in enumerate(steps) for one in (_in_stages(s, taken) if i in parts else [s])])
    plain = _grouped(steps)
    best = min((steps, plain, split), key=lambda one: sum(count(one).values()))
    return doc if best is steps else {**doc, "steps": best}


def told(steps):
    """What the plan says about the loads of a job with stages, or None."""
    if not any(_hook(s) for s in steps):
        return None
    rows = turns(steps)
    if not rows:
        return None
    return {"loads": count(steps), "order": [{"model": model, "steps": ids} for model, ids in rows],
            "note": "One row is one load while no other job takes the card in between. "
                    + "A matte model starts with each step."}
