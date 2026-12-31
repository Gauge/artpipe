"""The model and settings of every step that generates a picture from words or repairs one with words.

Artpipe has no default for them, so each sample names them: the middle of the liked ranges, and the recommended
checkpoints take turns. A recipe that names a model or a setting keeps it."""
from collections import Counter

import chain_recipes
import choice
import model_profiles as profiles
import repair_families
import steer
import ways


def recommended():
    return ["klein", *(name for name, note in choice._notes().items() if note.get("recommended"))]


def settings(kind, fields, step=()):
    """The settings the liked pictures of the model in `fields` use, for those that `step` leaves open."""
    own = {"kind": kind, **dict(step), **fields}
    sized = {"size", "width", "height", "input", "pad"} & set(own)
    middle = choice.middle(kind, {k: own[k] for k in ("engine", "model", "variant", "method", "pad") if k in own}, size=not sized)
    return {k: v for k, v in middle.items() if k not in own}


def _open(job):
    """(step, what a repair does to its picture) for every step that needs a model."""
    for step in steer.expand(job)["steps"]:
        if choice.generates(step):
            yield step, None
        elif (step.get("kind") in repair_families.KINDS and step.get("prompt") and "recolor" not in step
              and step.get("method") in (None, "paint", "fill") and not str(step.get("engine")).startswith("graph:")):
            yield step, choice._work(step)


def _pick(step, work, used):
    """Of the models that can make the step, the recommended one that had the fewest samples. A brief that asks for
    a style takes turns among the models for that style and klein."""
    found = choice.candidates(step, work)
    if step.get("method") == "fill":  # only klein fills
        found = [row for row in found if row[0] == "klein"]
    pool = [row for row in found if row[0] in recommended()] or found
    if not pool:
        return None, {}
    notes, style = choice._notes(), choice.asked_style(step)
    pool = [row for row in pool if not notes.get(row[0], {}).get("only") or style in notes[row[0]].get("styles", ())] or pool
    fit = [row for row in pool if style in notes.get(row[0], {}).get("styles", ())]
    if fit:
        pool = fit + [row for row in pool if row[0] == "klein"]
    order = recommended()
    return min(pool, key=lambda row: (used[row[0]], order.index(row[0]) if row[0] in order else len(order)))


def _merge(target, fields):
    for key, value in fields.items():
        if isinstance(value, dict) and isinstance(target.get(key, {}), dict):
            _merge(target.setdefault(key, {}), value)
        else:
            target.setdefault(key, value)


def name_models(sample, used):
    """Write model and settings into the steps of the sample. `used` counts the samples each model has had."""
    steps = sample["steps"]
    goal = steps[0].get("goal") if steps else None
    job = dict({k: v for k, v in steps[0].items() if k != "id"}, seed=1) if goal else dict(steps=steps)
    named = []
    for step, work in list(_open(job)):
        if choice.named(step):
            name, fields = profiles.model_id(step), {}
            if step.get("look"):
                continue
        else:
            name, fields = _pick(step, work, used)
            if not name:
                continue
        fields = {**fields, **settings(step["kind"], fields, step)}
        if goal in chain_recipes.RECIPES and "model" in fields:  # a chain has an engine of its own for its picture
            fields.setdefault("engine", profiles.metadata(name)["family"])
        if goal:
            at = ways.where(goal, step)
            if at is None:
                continue
            _merge(steps[0], ways.nested(at, fields))
        else:
            _merge(next(s for s in steps if s.get("id") == step["id"]), fields)
        used[name] += 1
        named.append(name)
    if named:
        sample["checkpoints"] = named


def counter():
    return Counter()
