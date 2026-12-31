"""Recipes, briefs and fresh inputs of the sample report (docs/dev/SAMPLE_RECIPES.md)."""
import hashlib
import contextlib
import functools
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3

from paths import code_root
import samples_lead
import samples_models

FOLDER = code_root / "eval/artpipe/samples"
CATEGORIES = ("image", "edit", "layers", "sprites", "3d", "rig", "video", "voice", "sound", "music", "delivery", "check")
FIELDS = {"category", "look_for", "inputs", "steps", "awkward", "samples", "where", "skip", "show", "say", "lead", "for"}
PLACES = ("laptop", "desktop")
WORD = re.compile(r"\{(\w+)\}")
MODEL = {"of", "is", "not", "min_triangles", "max_triangles", "max_width", "same", "clip"}  # what picks a model of the pool (samples_models.py)
MAKERS = {  # name: options, all optional
    "picture": {"of", "background", "size", "prompt", "from"}, "shape": {"size", "background"},
    "speech": {"text"}, "tone": {"seconds", "of"}, "model": MODEL, "clip": {"seconds", "fps", "size", "of", "ground", "move", "background"},
    "frames": {"count", "size", "of", "move", "flip", "as", "background", "fault"}, "text": {"name", "body"}, "subject": {"of", "size", "background"}, "panel": {"size"},
    "film": {"seconds", "fps", "size", "count"}, "drop": {"seconds", "fps", "size", "of", "background"},
}
SUBJECTS = {"any", "alive", "character", "creature", "prop", "plant", "room"}
# Colours that things really have. A drawn colour is one of these, moved a little.
COLOURS = {
    "stone": ("#8E8A82", "#A39B8B", "#6F7274", "#B8AE9A", "#7D7468", "#99948F"), "wood": ("#8A5A36", "#A9764A", "#6B4429", "#C29A6B", "#7A5B42"),
    "metal": ("#8F969C", "#B0B4B6", "#6A7076", "#A8814B", "#8C5B3F"), "cloth": ("#7A2E2E", "#2F4A5E", "#5C6B3F", "#C8A45C", "#6A4A66", "#B8694A", "#D9CDB8"),
    "dye": ("#D81E5B", "#1FA34A", "#F2C014", "#7B2FBE", "#E8651A", "#12A5B8"), "earth": ("#7B5E3F", "#9A7B52", "#5F4A35", "#B59A6D"), "leaf": ("#5E7A3C", "#3F5E33", "#7F9450", "#486B4A"), "sand": ("#D2BC8E", "#C4A878", "#E0D0A8"),
    "water": ("#3F6E82", "#2F5566", "#5B8C99"), "brick": ("#9C5140", "#84432F", "#B0705A"), "plaster": ("#E2DACA", "#D3C8B4", "#CBD0CC"),
    "fire": ("#FF9A3C", "#FFC861", "#E8622A", "#FFE3A0"), "magic": ("#6FC6E8", "#8FA8F0", "#A6E3D2", "#C9A6F0"),
    "backdrop": ("#C9CDC8", "#D8CFBF", "#B9C4CC", "#C7BBAE", "#BCC6B4"), "ui_dark": ("#26303A", "#2E2A3A", "#23352F", "#3A2D26", "#1F2A44"),
    "ui_light": ("#F4EFE2", "#E9EEF2", "#FFF4D6", "#EDE7DA"), "ui_accent": ("#D9A441", "#5FA8A0", "#C8604A", "#7FA05A", "#6C8FC4")}
COLOURS["any"] = tuple(c for name in ("stone", "wood", "metal", "cloth", "leaf", "water", "brick") for c in COLOURS[name])
POOLED = {"subject", "frames", "clip", "film", "drop"}  # show a subject of the report's own pool (samples_pool.py)
PICTURE, SOUND = {"picture", "shape", "subject"}, {"speech", "tone"}
NAMED = {"odd_size": PICTURE, "transparent": PICTURE, "tiny": PICTURE | {"frames", "clip"}, "large": PICTURE | {"frames", "clip"}, "busy": PICTURE,
         "dark": PICTURE, "quiet": SOUND, "clipped": SOUND, "long_text": None, "thin": {"model"}}
PHRASES = {"tiny", "large", "busy", "dark"}  # also work on the prompt of a step that draws from text
# A last guard over whatever the word lists, a recipe or a stock prompt brings in.
UNSAFE = re.compile(r"\b(nude|naked|nsfw|sexy|sexual|erotic|lingerie|bikini|swimsuit|underwear|topless|cleavage|breasts?|"
                    r"child(?:ren)?|kids?|boys?|girls?|teens?|teenage\w*|toddler|baby|babies|infant|schoolgirl|loli|shota|"
                    r"young|gore|corpse|blood\w*|suicide|disney|marvel|pokemon|nintendo|celebrity|lego)\b", re.I)
MISSING = object()


class Seen(ValueError):
    """The draw repeats something a report, the corpus, the battery or a bench has used."""


def rng(*parts):
    return random.Random(hashlib.sha256(":".join(map(str, parts)).encode()).digest())


def settle(files):
    """Wait until files are on the disk, so that a note written after them never outlives them in a power cut."""
    for path in files:
        with contextlib.suppress(OSError), open(path, "rb") as file:
            os.fsync(file.fileno())


def digest(path):
    path = Path(path)
    if path.is_dir():
        joined = "".join(p.name + digest(p) for p in sorted(path.iterdir()) if p.is_file())
        return hashlib.sha256(joined.encode()).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def words():
    return json.loads((FOLDER / "words.json").read_text(encoding="utf8"))


class Brief(dict):
    """Words of one sample. A public word stays the same within the sample; `_parts` are drawn each time."""
    def __init__(self, key, lists=None):
        super().__init__()
        self.key, self.lists, self.count = key, lists or words(), 0

    def __missing__(self, name):
        if name not in self.lists:
            raise ValueError(f"unknown brief word {{{name}}}")
        self.count += name.startswith("_")
        pick = rng(self.key, name, self.count if name.startswith("_") else "").choice(self.lists[name])
        value = self.fill(pick)
        if not name.startswith("_"):
            self[name] = value
        return value

    def fill(self, text):
        return WORD.sub(lambda m: self[m[1]], text)


def expand(value, brief, key, inputs=(), at=None):
    """Draw every `$` value and fill every brief word. `at` is the place 0..1 inside a $list."""
    if isinstance(value, list):
        items = (expand(v, brief, f"{key}.{i}", inputs, at) for i, v in enumerate(value))
        return [v for v in items if v is not MISSING]
    if isinstance(value, str):
        if value[:1] == "$":
            if value[1:] not in inputs:
                raise ValueError(f"{key}: no input named {value}")
            return value
        return brief.fill(value)
    if not isinstance(value, dict):
        return value
    if "$with" in value:  # fields that belong together, such as a pattern and its colours
        more = expand(value["$with"], brief, key + ".with", inputs, at)
        value = {**{k: v for k, v in value.items() if k != "$with"}, **more}
    op = next((k for k in value if k[:1] == "$"), None)
    if op is None:
        out = {k: expand(v, brief, f"{key}.{k}", inputs, at) for k, v in value.items()}
        return {k: v for k, v in out.items() if v is not MISSING}
    if len(value) != 1:
        raise ValueError(f"{key}: {op} must stand alone")
    arg, r = value[op], rng(brief.key, key)
    if op == "$as" and isinstance(arg, list) and len(arg) == 2:  # one draw for every place with this name; equal long lists go together
        return expand(arg[1], brief, f"as.{arg[0]}", inputs, at)
    if op == "$pick" and isinstance(arg, list) and arg:
        return expand(r.choice(arg), brief, key + ".pick", inputs, at)
    if op == "$range" and isinstance(arg, list) and len(arg) in (2, 3) and arg[0] <= arg[1]:
        if all(type(v) is int for v in arg):
            return r.randrange(arg[0], arg[1] + 1, *arg[2:])
        if len(arg) == 3:
            return round(arg[0] + arg[2] * r.randint(0, int((arg[1] - arg[0]) / arg[2] + 1e-6)), 6)
        return round(r.uniform(*arg), 4)
    if op == "$colour" and (arg is True or arg in COLOURS):
        return "#{:02X}{:02X}{:02X}".format(*colour(r, "any" if arg is True else arg))
    if op == "$unlike" and isinstance(arg, list) and len(arg) == 2 and arg[0] in (inputs or {}) and arg[1] in COLOURS:
        return f"$unlike {arg[0]} {arg[1]}"  # `draw` fills it in when the model is known
    if op == "$ramp" and isinstance(arg, list) and len(arg) == 2:
        if at is None:
            raise ValueError(f"{key}: $ramp works only inside $list")
        exact = arg[0] + (arg[1] - arg[0]) * at
        return round(exact) if all(type(v) is int for v in arg) else round(exact, 6)
    if op == "$maybe":
        return expand(arg, brief, key + ".maybe", inputs, at) if r.random() < .5 else MISSING
    if op == "$list" and isinstance(arg, dict) and set(arg) == {"n", "of"}:
        n = arg["n"] if type(arg["n"]) is int else r.randint(*arg["n"])
        return [expand(arg["of"], brief, f"{key}.{i}", inputs, i / max(n - 1, 1)) for i in range(n)]
    raise ValueError(f"{key}: cannot read {op}")


def makers():
    """Built-in makers plus extra ones in makers_CATEGORY.py."""
    return _makers(FOLDER)


@functools.cache
def _makers(folder):
    import importlib.util
    import samples_make
    found = {name: getattr(samples_make, name) for name in MAKERS if name != "picture"}
    for path in sorted(folder.glob("makers_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name, function in vars(module).items():
            if callable(function) and not name.startswith("_") and getattr(function, "__module__", "") == path.stem:
                if name in found or name == "picture":
                    raise ValueError(f"{path.name}: maker {name} already exists")
                found[name] = function
    return found


def check(kind, recipe):
    """Raise ValueError with a plain reason when a recipe does not follow the format."""
    if not isinstance(recipe, dict) or recipe.keys() - FIELDS:
        raise ValueError(f"unknown fields {sorted(recipe.keys() - FIELDS)}")
    if recipe.get("category") not in CATEGORIES:
        raise ValueError(f"category must be one of {', '.join(CATEGORIES)}")
    if not isinstance(recipe.get("look_for"), str) or not recipe["look_for"].strip():
        raise ValueError("look_for is missing")
    if "skip" in recipe:
        if not isinstance(recipe["skip"], str) or "steps" in recipe:
            raise ValueError("skip is one sentence and stands instead of steps")
        return
    if not all(isinstance(g, str) for g in recipe.get("show", [])) or not isinstance(recipe.get("show", []), list):
        raise ValueError("show is a list of file name patterns, most telling first")
    if "lead" in recipe:
        samples_lead.check(recipe["lead"])
    if not isinstance(recipe.get("for", ""), str):
        raise ValueError("for is one sentence")
    if not isinstance(recipe.get("say", ""), str):
        raise ValueError("say is one sentence")
    steps, inputs = recipe.get("steps"), recipe.get("inputs", {})
    under = [s for s in steps or [] if isinstance(s, dict) and s.get("id") == "sample"]
    if len(under) != 1 or under[0].get("goal", under[0].get("kind")) != kind:
        raise ValueError(f"steps need one step with id sample and kind {kind}, or one goal {kind}")
    if "goal" in under[0] and (len(steps) > 1 or "kind" in under[0]):
        raise ValueError("a goal is a brief of its own: no kind and no steps beside it")
    if any("seed" in s and (s in under or "$range" not in (s["seed"] if isinstance(s["seed"], dict) else {})) for s in steps):  # takes of one sound draw their own
        raise ValueError("do not pin a seed")
    if (not isinstance(recipe.get("samples", 3), int) or not 1 <= recipe.get("samples", 3) <= 12
            or not recipe.get("where", ["desktop"]) or set(recipe.get("where", [])) - set(PLACES)):
        raise ValueError("samples is 1 to 12 and where lists laptop or desktop (the tool itself says what needs the card)")
    known = makers()
    for name, spec in inputs.items():
        if not isinstance(spec, dict) or spec.get("make") not in {"picture", *known}:
            raise ValueError(f"input {name}: unknown maker")
        if extra := spec.keys() - {"make"} - MAKERS.get(spec["make"], spec.keys()):
            raise ValueError(f"input {name}: unknown options {sorted(extra)}")
        if spec["make"] in POOLED and spec.get("of", "any") not in SUBJECTS:
            raise ValueError(f"input {name}: of is one of {', '.join(sorted(SUBJECTS))}")
        if "as" in spec and (spec["as"] == name or inputs.get(spec["as"], {}).get("make") not in POOLED
                             or list(inputs).index(spec["as"]) > list(inputs).index(name)):
            raise ValueError(f"input {name}: as names an earlier input that shows a subject")
        if "on" in spec and spec["on"] not in list(inputs)[:list(inputs).index(name)]:
            raise ValueError(f"input {name}: on names an earlier input")
    makes = {spec["make"] for spec in inputs.values()}
    for case in recipe.get("awkward", []):
        if isinstance(case, dict):
            if not isinstance(case.get("name"), str) or case.keys() - {"name", "set", "inputs"} \
                    or case.get("inputs", {}).keys() - inputs.keys():
                raise ValueError("an awkward case has name, set and inputs")
            if any("of" in own and "prompt" not in own and "prompt" in inputs[n] for n, own in case.get("inputs", {}).items()):
                raise ValueError(f"awkward case {case['name']} changes what the picture shows but keeps the written prompt")
        elif case not in NAMED:
            raise ValueError(f"unknown awkward case {case}")
        elif NAMED[case] and not NAMED[case] & makes and not (case in PHRASES and "prompt" in under[0]):
            raise ValueError(f"awkward case {case} has no input to act on")
    for where, text in texts(dict(steps=steps, inputs=inputs)):
        if where == "prompt" and not WORD.search(text):
            raise ValueError(f"a fixed prompt would repeat: {text[:60]!r}")
    for i in range(12):  # every branch of a few draws must expand
        draw(kind, recipe, f"check:{i}", i)


def load(kind=None):
    """{kind: recipe}. A broken recipe becomes {"error": reason} so that it cannot stop the rest."""
    found = {}
    for path in sorted(FOLDER.glob("*.json")):
        if path.stem in ("words", "models.lock") or kind and path.stem != kind:
            continue
        try:
            recipe = json.loads(path.read_text(encoding="utf8"))
            check(path.stem, recipe)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            recipe = {"category": "check", "look_for": "", "error": f"recipe: {exc}"}
        found[path.stem] = recipe
    return found


def texts(value, name=""):
    """Every (field, string) below a value whose field is a prompt or spoken or shown text."""
    if isinstance(value, dict):
        for k, v in value.items():
            if k == "$as":  # its first item is a name
                v = v[1:]
            yield from texts(v, k if k in ("prompt", "text") else name if isinstance(v, (list, dict)) else "")
    elif isinstance(value, list):
        for v in value:
            yield from texts(v, name)
    elif isinstance(value, str) and name and value[:1] not in "$@":
        yield name, value


def picture_prompt(spec, brief):
    of = spec.get("of", "any")
    if "prompt" in spec:
        return spec["prompt"]
    if of == "pattern":
        return f"Seamless flat surface filled edge to edge with {brief['pattern']}, evenly lit, {brief['style']}."
    elif of == "scene":
        text = f"{brief['scene']}, {brief['mood']} mood"
    elif spec.get("background", "scene") == "plain":
        what = brief[of if of != "any" else "subject"]
        text = f"{what}, {brief['view']}, whole subject visible and centred, on a plain empty {brief['colour']} background"
    elif of == "any":
        text = f"{brief['any']}, {brief['light']}, {brief['view']}"
    else:
        text = f"{brief[of]} {brief['setting']}, {brief['light']}, {brief['view']}"
    return f"{text}. {brief['style']}."


def without(drawn, names):
    """The same choice without these fields."""
    if "$pick" in drawn:
        return {"$pick": [without(d, names) for d in drawn["$pick"]]}
    return {k: v for k, v in drawn.items() if k not in names}


def draw(kind, recipe, key, index, offset=0, shown=None):
    """One sample: brief, inputs and steps, all fixed by `key`. `index` decides whether it is an awkward one.
    `shown` names the 3D models of older reports."""
    brief = Brief(key)
    cases = recipe.get("awkward", [])
    count = recipe.get("samples", 3)
    hard = count > 1 and (index == count - 1 or index % 3 == 2)  # the plain cases come first, a lone sample is a plain one
    case = cases[(offset + index // 3) % len(cases)] if cases and hard else None
    name = case["name"] if isinstance(case, dict) else case
    if case == "long_text":
        brief["line"] = brief["longline"]
        brief["title"] = f"{brief['title']} and the {brief.fill('{_ta} {_tb}')} of {brief.fill('{_ta} {_tc}')}"
    specs = json.loads(json.dumps(recipe.get("inputs", {})))
    steps = json.loads(json.dumps(recipe["steps"]))
    under = next(s for s in steps if s["id"] == "sample")
    if isinstance(case, dict):
        under.update(case.get("set", {}))
        if under.get("$with"):  # what the case sets wins over the fields drawn together
            under["$with"] = without(under["$with"], case.get("set", {}))
        for k in [k for k, v in under.items() if v is None]:  # null leaves a field out
            del under[k]
        for k, fields in case.get("inputs", {}).items():
            specs[k].update(fields)
        if None in case.get("set", {}).values():  # an input that only such a field used is not made
            used = json.dumps([steps, *specs.values()])
            specs = {k: v for k, v in specs.items() if f'"${k}' in used or f'"as": "{k}"' in used}
    inputs = {k: expand(v, brief, f"inputs.{k}") for k, v in specs.items()}
    steps = [expand(s, brief, f"steps.{s['id']}", inputs) for s in steps]
    for spec in inputs.values():
        if spec["make"] == "picture":
            spec["prompt"] = picture_prompt(spec, brief)
            spec.setdefault("size", [1024, 1024])
        elif spec["make"] == "speech":
            spec.setdefault("text", brief["line"])
    if isinstance(case, str) and NAMED[case]:
        target = next((s for s in inputs.values() if s["make"] in NAMED[case]), None)
        if target is None:
            under = next(s for s in steps if s["id"] == "sample")
            under["prompt"] = f"{under['prompt'].rstrip('.')}, {brief['_' + case]}."
        else:
            target["awkward"] = case
            if case in PHRASES and "prompt" in target:
                target["from"] = "new"  # words cannot change a stock picture
                target["prompt"] = f"{target['prompt'].rstrip('.')}, {brief['_' + case]}."
            if case == "odd_size":
                r = rng(key, "odd")
                target["size"] = [2 * r.randint(170, 640) + 1, 2 * r.randint(170, 640) + 1]
    known = makers()
    solid = [(s, known[s["make"]].models) for s in inputs.values() if hasattr(known.get(s["make"]), "models")]
    taken = set()
    for spec, usual in solid:
        wish = {**usual, **spec}
        spec["size"] = round(rng(key, "size").uniform(.94, 1.06), 6)  # one for all models of a sample, new in every report
        if spec.get("awkward") == "thin":
            wish["is"] = [*([wish["is"]] if isinstance(wish.get("is"), str) else wish.get("is", [])), "thin"]
            wish["not"] = [t for t in wish.get("not", []) if t != "thin"]
        spec["id"] = inputs[spec["same"]]["id"] if "same" in spec else samples_models.choose(wish, rng(key.rsplit(":", 2)[0], "models"), index, count, taken, shown, kind)
        taken.add(spec["id"])
    wears = {row["id"]: row["wears"] for row in samples_models.rows() if "wears" in row} if solid else {}
    fill = lambda v: ({k: fill(x) for k, x in v.items()} if isinstance(v, dict) else [fill(x) for x in v] if isinstance(v, list) else v if not str(v).startswith("$unlike ")
                      else unlike(rng(key, v), wears[inputs[v.split()[1]]["id"]], v.split()[2]))
    steps = fill(steps)
    for _, text in texts(dict(steps=steps, inputs=inputs)):
        if bad := UNSAFE.search(text):
            raise ValueError(f"unsafe word {bad[0]!r} in {text[:80]!r}")
    return dict(awkward=name, inputs=inputs, steps=steps, words=dict(brief),
                seed=rng(key, "seed").randrange(1, 2 ** 31))


def colour(r, family="any"):
    """One colour of a family as (r, g, b), moved a little so that no two reports share it."""
    base = r.choice(COLOURS[family])
    return tuple(min(255, max(0, int(base[i:i + 2], 16) + r.randint(-9, 9))) for i in (1, 3, 5))


def unlike(r, old, family):
    """A strong new colour for something that has the colour `old`: one of the three of the family whose tint is furthest from it."""
    def tint(text):
        red, green, blue = (int(text[i:i + 2], 16) for i in (1, 3, 5))
        return red - green, (red + green) / 2 - blue
    far = sorted(COLOURS[family], key=lambda c: -math.dist(tint(c), tint(old)))[:3]
    base = r.choice(far)
    return "#{:02X}{:02X}{:02X}".format(*(min(255, max(0, int(base[i:i + 2], 16) + r.randint(-9, 9))) for i in (1, 3, 5)))


def text_key(text):
    return "t:" + hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


class Ledger:
    """What was used before: append-only rows {key, owner}. An owner may see its own rows again (a replay)."""
    def __init__(self, path, outside=(), dry=False):
        self.path, self.rows, self.outside, self.dry = path, {}, set(outside), dry
        self.notes, self.models = {}, {}  # `models`: the 3D models that older reports showed
        try:
            lines = path.read_text(encoding="utf8").splitlines()
        except FileNotFoundError:
            lines = []
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a power loss can cut the last line
            self.rows.setdefault(row["key"], row["owner"])
            if "note" in row:
                self.notes.setdefault(row["owner"], {}).update(row["note"])

    def used(self, key, owner):
        return key in self.outside or self.rows.get(key, owner) != owner

    def add(self, keys, owner, note=None):
        keys = sorted(set(keys))
        for key in keys:
            if self.used(key, owner):
                raise Seen(key)
        rows = [dict(key=k, owner=owner) for k in keys if k not in self.rows]
        if note and self.notes.get(owner, {}) != {**self.notes.get(owner, {}), **note}:
            rows = rows or [dict(key=keys[0] if keys else "o:" + owner, owner=owner)]
            rows[0]["note"] = note
            self.notes.setdefault(owner, {}).update(note)
        if rows and not self.dry:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            torn = self.path.is_file() and self.path.stat().st_size and not self.path.read_bytes().endswith(b"\n")
            with self.path.open("a", encoding="utf8") as out:
                out.write("\n" * bool(torn) + "".join(json.dumps(r) + "\n" for r in rows))
        self.rows.update((r["key"], r["owner"]) for r in rows)


def used_elsewhere(home):
    """Prompts and file hashes of the corpus, the battery and the benches, read from their manifests only."""
    keys = set()

    def walk(value, name=""):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, k)
        elif isinstance(value, list):
            for v in value:
                walk(v, name)
        elif isinstance(value, str) and value.strip():
            if name in ("prompt", "text"):
                keys.add(text_key(value))
            elif name == "sha256":
                keys.add("f:" + value)

    paths = [*(code_root / "eval/artpipe/corpus").glob("*.json"), code_root / "eval/artpipe/battery/battery.json",
             *(home / "data/artpipe/validation").glob("*/manifest.json")]
    for path in paths:
        try:
            walk(json.loads(path.read_text(encoding="utf8")))
        except (OSError, ValueError):
            continue
    return keys


def fresh(kind, recipe, seed, index, ledger):
    """Draw until nothing in the sample was used before, and record it. A replay finds its own draw again."""
    owner = f"{seed}:{kind}:{index}"
    first = ledger.notes.get(owner, {}).get("attempt", 0)
    made = makers()
    for attempt in range(first, first + 50):
        sample = draw(kind, recipe, f"{owner}:{attempt}", index, rng(seed, kind).randrange(1000), ledger.models)
        content = json.dumps([sample["steps"], sample["inputs"]], sort_keys=True)
        # Files made for the sample are new by their own hash, so its settings may come round again.
        new_file = any(i.get("make") in POOLED or not getattr(made.get(i.get("make")), "repeats", False) for i in sample["inputs"].values())
        keys = [*([] if new_file else [text_key(content)]), *(text_key(t) for _, t in texts([sample["steps"], sample["inputs"]]))]
        try:
            ledger.add(keys, owner, {"attempt": attempt})
        except Seen:
            continue
        return dict(sample, owner=owner, attempt=attempt)
    raise ValueError("every draw was used before: the recipe varies too little")


NO_PICTURE = re.compile(r"\b(grid|collage|comparison|chart|infographic|screenshot|(?:sprite|contact|reference|model|character) sheet|xy plot|"
                        r"text|lettering|typography|logo|poster|flyer|magazine|book cover|menu|user interface|ui|turnaround|panels?|comic|manga|"
                        r"meme|watermark|diagram|label|sign)\b|\bsaying\b|\bwords?\b|\bversus\b|\bvs\b", re.I)


# The stock is other people's work: only prompts that open with a plain thing or place, and none that name a known figure.
THINGS = re.compile(r"\b(landscape|forest|jungle|mountains?|valley|desert|beach|lake|river|waterfall|ocean|sea|island|garden|field|meadow|sky|"
                    r"castle|house|cottage|village|street|city|bridge|tower|temple|room|kitchen|library|ship|boat|train|car|bicycle|"
                    r"cat|dog|lion|tiger|leopard|fox|wolf|bear|bird|owl|parrot|fish|turtle|horse|elephant|butterfly|snail|frog|"
                    r"flowers?|plants?|trees?|mushrooms?|cactus|fruit|bread|cake|teapot|cup|vase|bottle|lamp|clock|still life)\b", re.I)
KNOWN = re.compile(r"\b(star ?wars|jedi|sith|yoda|vader|light ?saber|stormtrooper|harry potter|hogwarts|gryffindor|zootopia|zootropolis|pony|"
                   r"minecraft|warhammer|transformers|batman|superman|spider-?man|hulk|ghibli|totoro|simpsons|pixar|dreamworks|"
                   r"zelda|mario|sonic|pikachu|sailor moon|naruto|one piece|dragon ball|ferrari|porsche|bmw|volkswagen|vw|tesla|toyota|audi|lamborghini|bugatti|mustang|coca|"
                   r"barbie|godzilla|cthulhu|joker|alien|predator|he|she|his|her|him|girl|boy|anime|score_\w+|cosplay|trump|president)\b", re.I)


# Nobody chose the clothes of a figure in the stock, so a prompt that names or dresses one is left out.
PEOPLE = re.compile(r"\b(\d?(?:girl|boy)s?|(?:\w+)?wom[ae]n|(?:\w+)?m[ae]n|lady|ladies|persons?|people|humans?|humanoids?|(?:fe)?males?|"
                    r"portraits?|characters?|actors?|actress\w*|singers?|dancers?|artists?|models?|figures?|faces?|body|bodies|skin|legs?|hips?|"
                    r"hair\w*|\w+-haired|wear\w*|dress\w*|clad|aliens?|anthro\w*|furry|mermaids?|elf|elves|fair(?:y|ies)|angels?|demons?|succub\w+|"
                    r"vampires?|witch\w*|wizards?|sorcer\w+|goddess\w*|gods?|queens?|kings?|princess\w*|knights?|warriors?|soldiers?|marines?|"
                    r"couples?|lovers?|bride|nymphs?|sensual|seductive|intimate)\b", re.I)


def sheet_like(path):
    """True for grids, screenshots, sheets and pages of text: even lines from edge to edge, or many small dark-light strokes."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        a = np.asarray(image.convert("L").resize((512, 512), Image.Resampling.BOX)).astype(np.int16)
    for lines in (a, a.T):
        even = lines.max(axis=1) - lines.min(axis=1) < 24  # a gutter, a bar or an empty page strip
        inner = even[16:-16]
        if inner.any() and not inner.all() and (~inner[: inner.argmax()]).any() and (~inner[inner.argmax():]).any():
            return True
        # Gutters of a grid with pictures of different sizes: long straight jumps between two neighbouring lines.
        jump = np.abs(np.diff(lines, axis=0)) > 40
        if (jump.mean(axis=1)[8:-8] > .8).sum() >= 1:
            return True
    # Text: rows that switch between light and dark very often.
    switches = (np.abs(np.diff(a, axis=1)) > 90).mean(axis=1)
    return (switches > .12).mean() > .35


# A picture after a named artist may carry their name as a signature.
ARTIST = re.compile(r"\b(?:[Bb]y|[Ss]tyles? of|[Aa]rtists?:?) (?:the )?(?:[Aa]rtist )?\(*[A-Z][\w.'-]+ (?:[a-z]{2,3} ){0,2}\(*[A-Z]\w+"
                    r"|\b(?i:matisse|van gogh|monet|picasso|rembrandt|klimt|mucha|warhol|hokusai|rutkowski|artgerm|moebius|giger)\b")


def stock(database, home, ledger, owner, count=400):
    """An unused picture of the local stock, from its safe lane and rated safe, without people in its prompt. Returns (path, sha256, id)."""
    known = ledger.notes.get(owner, {}).get("stock")
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=20) as db:
        # The newest downloads came after every label set and bench was drawn.
        rows = db.execute("SELECT id,file,sha256,record FROM candidates WHERE tier='unliked' AND file IS NOT NULL "
                          "ORDER BY rowid DESC LIMIT 20000").fetchall()
        mine = db.execute("SELECT id,file,sha256,record FROM candidates WHERE tier='unliked' AND id=? AND file IS NOT NULL", (known,)).fetchall()
    rng(owner, "stock").shuffle(rows)
    for key, name, sha, record in mine + rows:  # the picture it had before, unless the rules of today refuse it
        info = json.loads(record)
        prompt = info.get("prompt") or ""
        path = home / "output/review/unliked_sweep" / name
        if key != known and (NO_PICTURE.search(prompt) or KNOWN.search(prompt) or not THINGS.search(prompt[:90]) or not path.is_file() or sheet_like(path)):
            continue
        if (info.get("nsfw_level") != "None" or len(prompt) < 20 or PEOPLE.search(prompt) or UNSAFE.search(prompt) or ARTIST.search(prompt)
                or ledger.used("f:" + sha, owner) or ledger.used(series := "s:" + text_key(prompt[:60]), owner) or not path.is_file()):
            continue
        ledger.add(["f:" + sha, series], owner, {"stock": key})  # pictures of one series open with the same words
        return path, sha, key
    raise ValueError("no unused picture left in the local stock")
