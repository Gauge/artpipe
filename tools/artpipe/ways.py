"""The ways to reach a goal: what each is good for, what it costs, and doctor's verdict for this machine.

workflows/artpipe/ways/KIND.json lists the ways of a kind, the default first (a kind that
generates a picture from words has none: see choice.py). A row has `set` (the fields that choose it)
or `goal` (another kind that reaches the same aim), `good`, `weak`, and where measured `quality` and `time` by card size.
`brief` rows are only named in the short answer. A last row `see` names kinds for neighbouring wishes.
Memory, licence, download and verdict come from doctor, the model registry and the installer. Nothing here chooses.

A kind with modes or fields that serve another aim names that aim's file: {"aim": "music", "when": {"mode": ["music"]}},
where `true` means the field is given. An `aim` without `when` stands for every other step. A kind without a file of its
own uses the one of the tool it is an alias of.

A block whose default cannot run calls `stop(step, why)`. A helper that only adds something calls `left_out`.
"""
from functools import cache
import json
import re

from paths import code_root
import repair_families

FOLDER = code_root / "workflows/artpipe/ways"
UNFIT = "never"
SHORT = 6      # with more ways than this, the unmeasured ones are only named


@cache
def _file(kind):
    import model_profiles
    names = (kind, model_profiles.ALIAS_OF.get(kind))
    path = next((p for name in names if name and (p := FOLDER / f"{name}.json").is_file()), None)
    return json.loads(path.read_text(encoding="utf-8")) if path else []


def table(kind):
    """The rows a caller can take, the default first. A repair also lists the families that nobody described for it yet."""
    found = [row for row in _file(kind) if "aim" not in row and "see" not in row]
    if found and kind in repair_families.WORKS:
        told = {row.get("set", {}).get("engine") for row in found}
        found += [{"set": {"engine": name}, "good": f"pictures that {name} made", "weak": "not known", "quality": "not measured"}
                  for name in repair_families.PICTURES if name not in told]
    return found


# Kinds that paint in a picture. They take the model that made it (own_model), so no way is their default.
REPAIRS = repair_families.KINDS


def neighbours(kind):
    """Kinds for wishes this one does not serve, in the words of the job list."""
    import block_jobs
    import contract
    names = next((row["see"] for row in _file(kind) if "see" in row), ())
    words = {name: text for area in block_jobs.listing(contract.FIELDS)[0].values() for name, text in area.items()}
    return {name: words[name] for name in names if name in words}


def goal_of(step):
    """The ways file that serves what this step is for: its kind, or the aim that its mode or a field gives it."""
    for row in _file(step["kind"]):
        if "aim" in row and ("when" not in row or any(
                step.get(field) is not None if values is True else step.get(field) in values
                for field, values in row["when"].items())):
            return row["aim"]
    return step["kind"]


def options(step):
    """The rows that serve what this step is for, and those only its own kind takes."""
    goal = goal_of(step)
    rows = table(goal) + (table(step["kind"]) if goal != step["kind"] else [])
    if goal == "inpaint" and step["kind"] == "repair":
        # The repair alias keeps paint even when the prompt describes a new object.
        rows.sort(key=lambda row: row.get("set") != {"engine": "sdxl"})
    if goal == "refset" and step.get("style") and not step.get("style_file"):
        import refset
        engine = refset.load_style(step["style"])["engine"]
        rows.sort(key=lambda row: row.get("set", {}).get("engine") != engine)
    return rows


def aims(kind):
    """What a kind with several aims is for, each with the setting that asks for it and the goal that lists its ways."""
    found = []
    for row in _file(kind):
        if "aim" in row:
            when = [f"{field} given" if values is True else f"{field}={' or '.join(values)}"
                    for field, values in row.get("when", {}).items()]
            found.append({"when": " or ".join(when) or "otherwise", "route": row["aim"]})
    return found


def _same_mode(step, rows):
    """The rows for the mode of this step, where a table serves several modes. Another mode is another wish."""
    if not any("mode" in row.get("set", {}) for row in rows):
        return rows
    import registry
    usual = registry.PLUGINS[step["kind"]]["options"]["mode"]["default"]
    return [row for row in rows if row.get("set", {}).get("mode", usual) == step.get("mode", usual)]


def chosen(step):
    """The row a step uses: the one whose fields it names, most fields first, else the default."""
    rows = options(step)
    if step["kind"] == "mesh" and "front" in step and step.keys() & {"left", "back", "right"}:
        return next(row for row in rows if "front" in row.get("set", {}))
    rows = _same_mode(step, rows)
    if step.get("engine") and any("engine" in row.get("set", {}) for row in rows) and not any(
            row.get("set", {}).get("engine") == step["engine"] for row in rows):
        return {"set": {"engine": step["engine"]}}
    named = [row for row in rows if row.get("set") and all(step.get(k) == v for k, v in row["set"].items())]
    return max(named, key=lambda row: len(row["set"])) if named else rows[0] if rows else None


def label(row, at=()):
    """How a caller asks for this way. `at` is where a brief takes the step's fields."""
    return "./art route " + row["goal"] if "goal" in row else ", ".join(
        f"{'.'.join((*at, k))}={v}" for k, v in row["set"].items())


def where(goal, step):
    """Where a brief for this goal takes the step's fields: () for the brief itself, ("mesh",) for a nested object,
    or None for a step that Artpipe adds and nobody sets."""
    import chain_recipes
    import finishing
    import flow
    import steer

    name = step["id"]
    if goal in chain_recipes.RECIPES:
        return ("overrides", name)
    if goal == "video" and step["kind"] != "video":
        return ("picture",)
    if any(name.endswith("_" + kind) and kind == step["kind"] for kind, *_ in steer.FLOWS.get(goal, ("", {}, []))[2]):
        return (step["kind"],)
    if goal in flow.GOALS and step["kind"] == "upscale":
        return ("upscale",)
    return None if goal in finishing.GOALS and name.endswith(("_review", "_touchup", "_deliverable")) else ()


def nested(at, fields):
    """The fields at their place in a brief."""
    for name in reversed(at):
        fields = {name: fields}
    return fields


def others(step):
    """The rows a caller could take instead."""
    own = chosen(step)
    return [row for row in _same_mode(step, options(step)) if row is not own]


def switched(step, row):
    """The caller's step with another way chosen, or that way's own example."""
    if "goal" in row:
        import steer
        return steer.example(row["goal"])
    fields = {key for item in options(step) for key in item.get("set", {})}
    if step["kind"] == "mesh":
        if "front" in row["set"]:
            fields.add("input")
        else:
            fields.difference_update(("front", "left", "right", "back"))
    if row["set"].get("engine", step.get("engine")) != step.get("engine"):
        # They belong to the engine that is given up.
        fields |= {"model", "variant", "steps", "cfg", "sampler", "scheduler"} if step["kind"] in REPAIRS else {"model", "variant"}
        fields.add("checkpoint")
    return {**{k: v for k, v in step.items() if k not in fields}, **row["set"]}


def refused(step):
    """Whether this way does not take the step's other fields. Any other error is a fault and stays one."""
    import contract
    try:
        contract.settings(step)
    except ValueError:
        return True
    return False


def helper_notes(steps):
    """What steps would do without because a helper that only adds something is missing, for plan, doctor and install."""
    import pose_check
    import registry
    return [note for step in steps for note in (
        pose_check.plan_notes(step) if step["kind"] == "pose" else
        registry.hook("layerise", "plan_notes")(step) if step["kind"] == "layerise" else ())]


def absent(packages):
    from importlib.util import find_spec
    return [name for name in packages if find_spec(name) is None]


def to_install(step, home=None, *, models=None, packages=None):
    """What a step lacks here, files, Python packages and tools: None when it is installed, else the commands,
    or "" when no command brings it."""
    import installation
    import model_registry
    import registry

    step = dict(step)
    registry.select_engine(step)
    home = home or installation.paths.runtime_home
    inventory = installation.Plan(home, models if models is not None else model_registry.Registry(), [step], packages or absent)
    return " and ".join(inventory.fixes()) if inventory.problems else None


def message(step, why, install=None, judge=None, at=(), *, home=None):
    """Why this way cannot run here, every other way with its setting, what it loses and whether it is installed
    (those first), and how to install this one. `judge` adds doctor's verdict for each way."""
    own = chosen(step)
    name = label(own, at) if own else step["kind"]
    lines = [f"{step.get('id', step['kind'])}: {name} cannot run here: {why}."]
    ready, lacking, unfit = [], [], []
    target_home = home or (judge.home if judge else None)
    for row in others(step):
        other = switched(step, row)
        if refused(other) or (judge and judge.word(step, row) == UNFIT):
            unfit.append(label(row, at))
            continue
        command = (to_install(other, home=target_home, models=judge.models if judge else None,
                              packages=judge.packages if judge else None)
                   if target_home is not None else to_install(other))
        text = f"{label(row, at)} (good for {row['good']}" + (f"; loses: {row['weak']}" if row.get("weak") else "") + ")"
        if command is None:
            ready.append(text)
        else:
            lacking.append(f"{text}, with {command}" if command else f"{text}, with files your user has to supply")
    if ready:
        lines.append("Installed ways you can name instead: " + "; ".join(ready) + ".")
    if lacking:
        lines.append("Ways to install first: " + "; ".join(lacking) + ".")
    if not ready and not lacking and options(step):
        lines.append("No other way runs here.")
    if unfit:
        lines.append("Not possible for this step here: " + ", ".join(unfit) + ".")
    if install:
        lines.append(f"To install {name}: {install}")
    return " ".join(lines)


class CannotRun(RuntimeError):
    code = "way_cannot_run"


CPU_TOOLS_NOTE = (
    "This machine has no NVIDIA GPU, so GPU steps cannot run here. "
    "CPU tools still work without a GPU, including fx, atlaspack, spritesheet, "
    "recolour, compose, finish, uisound, airnoise, audioloop and voice (Kokoro); see ./art route."
)


def stop(step, why, install=None):
    """Stop before any work, with the other ways named. Artpipe never takes one of them by itself."""
    raise CannotRun(message(step, why, install))


def require_ram(steps, hardware=None):
    """Stop before any work when a step was measured to take more main memory than this machine has."""
    import host_info
    import job_fit

    installed = (hardware or {}).get("ram_mib") or host_info._physical_ram_mib()
    for step in steps:
        if why := job_fit.ram_refusal(step, installed):
            raise CannotRun(f"{step.get('id', step['kind'])}: {why}")


def require_card(steps, hardware, costs):
    """Stop before any work when a step needs a card that this machine does not have."""
    import comfy_server
    import job_fit
    import steer

    for step in steps:
        if step["kind"] == "mesh":
            need = job_fit.mesh_finishing_mib(step)
            installed = hardware.get("ram_mib")
            if installed is not None and installed < need:
                raise ValueError(f"mesh finishing needs {need} MiB of main RAM. Only {installed} MiB installed.")
    if (hardware.get("device_resolution") or {}).get("device"):
        return
    for step, row in zip(steps, job_fit.rows(steps, hardware, costs, steer.backend)):
        if row["reason"].startswith("no GPU detected"):
            if not comfy_server.LOCAL:
                stop(step, row["reason"])           # the card may be in the other machine
            own = chosen(step)
            name = label(own) if own else step["kind"]
            cpu_ways = []
            for alt in others(step):
                other = switched(step, alt)
                if not refused(other) and job_fit.rows([other], hardware, (), steer.backend)[0]["verdict"] != UNFIT:
                    cpu_ways.append(f"{label(alt)} (good for {alt['good']})")
            parts = [f"{step.get('id', step['kind'])}: {name} cannot run here: {row['reason']}."]
            if cpu_ways:
                parts.append("CPU ways you can name instead: " + "; ".join(cpu_ways) + ".")
            parts.append(CPU_TOOLS_NOTE)
            err = CannotRun(" ".join(parts))
            err.fix_cmd = err.next = "./art route"
            raise err


def left_out(step, helper, effect, install=None):
    """The warning, for plan and result, that a helper which only adds something is missing."""
    return f"{step.get('id', step['kind'])}: {helper} is not installed, so {effect}." + (f" To install it: {install}" if install else "")


class Judge:
    """Doctor's verdict for a step on this machine. `idle` counts memory that other Artpipe jobs hold as free,
    because a busy card only means waiting."""

    def __init__(self, home, hardware, pinned, models, missing_packages, *, cache=None, idle=False):
        from broker import Broker
        self.peers = [] if idle else Broker.ram_peers(home)
        self.home, self.pinned, self.models, self.packages = home, pinned, models, missing_packages
        self.hardware, self.cache = (idle_host(hardware), None) if idle else (hardware, cache)

    def __call__(self, step):
        """Doctor's row for this step and its install inventory."""
        import capacity
        import installation
        import job_fit
        import model_profiles
        import registry
        import steer
        import step_measure

        from copy import copy
        step = copy(step)
        registry.select_engine(step)
        inventory = installation.Plan(self.home, self.models, [step], self.packages)
        costs = capacity.selections([step], self.pinned)
        issues = capacity.fit_options(self.hardware, costs, self.pinned, selected=model_profiles.selected([step]))
        identity, = step_measure.identities([step], steer.backend, self.home)
        samples = step_measure.history(self.home, [identity]).get(identity, ())
        _, peak = step_measure.summary(samples, False)
        row = job_fit.rows([step], self.hardware, costs, steer.backend, issues=issues, inventory=inventory,
                           measurements=[{"id": step.get("id", step["kind"]), **peak}],
                           comfy_cache_mib=self.cache,
                           ram_known=job_fit.ram_known([step], steer.backend, self.home, self.pinned, self.hardware))[0]
        if inventory.problems and row["verdict"] == "now":
            row.update(verdict="here", reason=inventory.unregistered_only(step) or "install required files or tools")
        if self.peers:
            from broker import Broker
            Broker.mark_ram_waits(self.home, [row], peers=self.peers)
        return row, inventory

    def word(self, step, row):
        """The verdict for another way of the same step."""
        other = switched(step, row)
        return UNFIT if refused(other) else self(other)[0]["verdict"]


def idle_host(hardware):
    """The same machine with its card and memory free."""
    resolution = hardware.get("device_resolution") or {}
    if not (device := resolution.get("device")):
        return hardware
    return {**hardware, "ram_available_mib": hardware.get("ram_mib"),
            "device_resolution": {**resolution, "device": {**device, "free_mib": device.get("vram_mib")}}}


def warnings(steps, judge, briefs=None):
    """For each step whose way cannot run here or is not installed: why, and the ways that can. `briefs` holds the
    brief each step comes from, so a setting is named where that brief takes it."""
    found = []
    for step in steps:
        if not options(step):
            continue
        row, inventory = judge(step)
        if row["verdict"] != UNFIT and inventory.problems and (said := inventory.unregistered_only()):
            found.append(f"{step.get('id', step['kind'])}: {said}.")     # the way itself runs, so no other is named
        elif row["verdict"] == UNFIT or inventory.problems:
            elsewhere = row["verdict"] != UNFIT and set(inventory.problems) == set(inventory.missing_packages) and inventory.other_python()
            why = (row["reason"] if row["verdict"] == UNFIT else inventory.packages_note() if elsewhere else ": ".join(
                filter(None, ("it is not installed", inventory.packages_note()))))
            install = (" and ".join(inventory.fixes()) if inventory.problems and not elsewhere
                       and not why.startswith("no GPU detected") else None)
            found.append(message(step, why, install, judge,
                                 where(briefs[step["id"]].get("goal"), step) or () if step.get("id") in (briefs or {}) else ()))
    return found


def size(mib):
    """Memory of a card or a computer, in the unit its size is named in."""
    return f"{round(mib)} MiB" if 0 < mib < 1024 else f"{mib / 1024:.1f} GiB".replace(".0 GiB", " GiB")


def download_size(count):
    """Bytes on disk or to download: 1 GB is 1000 MB here and in the notes."""
    if count < 10**6:
        return f"{max(1, round(count / 1000))} KB"
    return f"{round(count / 10**6)} MB" if count < 10**9 else f"{count / 10**9:.1f} GB"


def _records(step, row):
    """(least, most) MiB of GPU memory on record: a run on a small card, and what the model takes when it is free."""
    import acestep
    import job_fit
    import model_records
    import steer

    group = steer.backend(step)
    model = job_fit.drawn_by(step, group) if group.startswith("comfy/") else None
    if step["kind"] == "cutout":
        model = None
    ran = (model_records.video_ran_on(step) if step["kind"] in ("video", "guidedvideo")
           else model_records.shipped().get(model, {}).get("requires", {}).get("ran_on", ()) if model_records.default_size(step) else ())
    most = [m for m in (*(r["peak_mib"] for r in ran), acestep.ENGINE_CHOICES.get(step.get("engine", model), {}).get("vram_mib"), job_fit.measured_need(model)[0],
                        row["vram_mib"]) if m]
    return ran, min((r["peak_mib"] for r in ran), default=None), max(most, default=row["vram_mib"])


def _span_of(seconds):
    return f"{seconds:.1f} s" if seconds < 10 else f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.0f} min"


def measured_here(step, home):
    """How long this kind of step with this model took on this machine, or None. Never a figure from another one."""
    import steer
    import step_measure

    found = step_measure.typical(home, step, steer.backend) if home else None
    if not found:
        return None
    where = "on this card" if steer.backend(step).startswith("comfy/") else "on this machine"
    warm, first = found.get("warm"), found.get("first")
    text = f"{_span_of(warm)} {where}" if warm else f"{_span_of(first)} {where}, loading included"
    if warm and first and first > warm * 1.2:
        text += f", {_span_of(first)} with loading"
    count = f"{found['runs']} run{'s' * (found['runs'] != 1)}"
    engine, model = step.get("engine"), step.get("model")
    of = f" of {engine} models" if engine and model not in (None, engine) else ""
    return f"{text} ({count}{'' if found['alike'] else of + ' with other settings'})"


def cost(step, row, way, *, home=None):
    """GPU memory from the records and the time measured on this machine. A time of another card misleads, so it is not told
    here: `reference_times` names it with its card."""
    ran, least, most = _records(step, row)
    if least and min(r["vram_gib"] for r in ran) > 12:
        memory = f"took {size(most)} GPU memory on a {min(r['vram_gib'] for r in ran)} GiB card, a smaller one was not tried"
    elif least and most and most > least * 1.05:
        memory = f"from {size(least)} GPU memory, uses more if free"
    else:
        memory = f"{size(most)} GPU memory" if most else "no GPU" if most == 0 else "GPU memory not measured"
    estimate = row["vram_mib"]
    if estimate is not None and (estimate != most or (least and most and most > least * 1.05)):
        current = f"{size(estimate)} GPU memory" if estimate else "no GPU" if estimate == 0 else "GPU memory not measured"
        memory = f"{current} estimated here ({memory} on record)"
    timed = measured_here(step, home) or "time not measured here"
    if "not measured" in timed and (elsewhere := way.get("time", {}).get("cpu")) and _on_processor(step, row, way):
        timed += f", {elsewhere} on another machine's processor"
    return f"{memory}; {timed}"


def _on_processor(step, row, way):
    """Whether the block would put this step on the processor here."""
    import registry

    if len(way["time"]) < 2:
        return True
    place = registry.hook(step["kind"], "place") if step["kind"] in registry.PLUGINS else None
    return place(step)[0] == "cpu" if place else not row["vram_mib"]


def reference_times(step, way):
    """{card or processor: time} of our test machines, for the full answer."""
    import model_profiles

    ran = _records(step, {"vram_mib": None})[0]
    drawn = step["kind"] in (*model_profiles.DRAW, "video", "mesh", "music")     # those runs timed a plain draw, not a repair
    times = {**{str(r["vram_gib"]): f"{r['cold_seconds']} s, first run" for r in ran if drawn and "cold_seconds" in r},
             **way.get("time", {})}
    return {"processor" if key == "cpu" else f"{key} GiB card": text for key, text in times.items()}


def _use(item, models=None):
    """Use both reviewed rights columns. A licence label alone is not a review."""
    use = item.info["commercial_use"]
    if models is not None and models.term(item.row):
        import model_registry

        return min(use, item.info.get("commercial_outputs", "unknown"), key=model_registry.RIGHTS.index)
    return use


@cache
def _plugin_pins(kind):
    import registry
    lock = registry.BASE / kind / "install.lock.json"
    if not lock.is_file():
        return set()
    return {(row["path"], row["sha256"], row.get("license")) for row in json.loads(lock.read_text(encoding="utf-8"))}


def commercial(inventories, steps):
    """Whether the result may be used commercially: yes, no, unknown, or the condition in a few words. With several
    steps, or a part nobody knows, it names what decides."""
    import model_registry
    import registry

    rights, worst, cause, conditions = model_registry.RIGHTS, "yes", "", []
    for inventory, step in zip(inventories, steps):
        hook_fn = registry.hook(step["kind"], "licence") if step["kind"] in registry.PLUGINS else None
        hook_facts = (hook_fn(step) if hook_fn else None) or {}
        known_by_license = {}
        for row in hook_facts.values():
            if isinstance(row, dict) and row.get("license"):
                vals = [v for v in (row.get("commercial_use"), row.get("commercial_outputs")) if v in rights and v != "unknown"]
                if vals and row["license"] not in known_by_license:
                    known_by_license[row["license"]] = min(vals, key=rights.index)
        uses = []
        conditioned_licenses = set()
        models = getattr(inventory, "models", None)
        for item in inventory.required:
            u = _use(item, models)
            if (u == "unknown" and not (models and models.term(item.row))
                    and item.info["license"] in known_by_license
                    and (item.row["path"], item.row.get("sha256"), item.info["license"]) in _plugin_pins(step["kind"])):
                u = known_by_license[item.info["license"]]
            uses.append((u, item))
        fact = (registry.PLUGINS.get(step["kind"], {}).get("engines") or {}).get(step.get("engine"), {}).get("commercial_use")
        for use, item in [*uses, *([(fact, None)] if fact in rights else ())]:
            if rights.index(use) < rights.index(worst):
                parts = [step["id"]] if len(steps) > 1 else []
                if use == "unknown":
                    parts.append(f"{item.row['path'].rsplit('/', 1)[-1]}, licence {item.info['license']}" if item
                                 else f"engine {step.get('engine')}")
                worst, cause = use, ": " + ": ".join(parts) if parts else ""
            if use == "conditional" and item and inventory.models is not None:
                term = inventory.models.term(item.row)
                cond = term.get("condition") or term.get("threshold")
                if cond:
                    conditions.append(cond)
                    conditioned_licenses.add(item.info["license"])
                elif not any(isinstance(r, dict) and r.get("license") == item.info["license"] for r in hook_facts.values()):
                    conditions.append("with conditions")
        for row in hook_facts.values():
            if not isinstance(row, dict):
                continue
            vals = [v for v in (row.get("commercial_use"), row.get("commercial_outputs")) if v in rights]
            if not vals:
                continue
            use = min(vals, key=rights.index)
            if rights.index(use) < rights.index(worst):
                parts = [step["id"]] if len(steps) > 1 else []
                if use == "unknown":
                    parts.append(f"engine {row.get('engine') or step.get('engine')}")
                worst, cause = use, ": " + ": ".join(parts) if parts else ""
            if use == "conditional" and row.get("license") not in conditioned_licenses:
                conditions.append(row.get("condition") or row.get("notes") or "with conditions")
    if worst != "conditional":
        return worst + cause
    hard = [c for c in dict.fromkeys(conditions) if not c.startswith("yes")]
    return "; ".join(hard or dict.fromkeys(conditions)) or "with conditions"


def licences(inventories):
    return sorted({item.info["license"] for inventory in inventories for item in inventory.required})


def main_step(goal, steps):
    """The step that makes what the goal asks for: the one of its main block, else the first."""
    import block_jobs
    import flow
    import steer

    if goal in flow.GOALS:
        return len(steps) - 1       # the generation pass; before it the picture may only be enlarged
    # Material, pixel and videosprite are catalogued by their finishing steps,
    # but their selectable ways belong to the generating step that supplies the input.
    block = steer.FLOWS[goal][0] if goal in ("material", "pixel", "videosprite") else block_jobs.main_block(goal)
    return next((i for i, step in enumerate(steps) if step["kind"] in (goal, block)), 0)


def choices(goal, steps):
    """One line for every other step that has a choice: its default at its place in the brief, and where its ways are.
    A step that generates a picture has no default, so its line names where the choice goes."""
    import chain_recipes
    import choice

    main = None if goal in chain_recipes.RECIPES else main_step(goal, steps)
    return [{"step": step["id"], **({"choose": nested(at, "a model and its settings")} if choice.generates(step) else
                                    {"default": nested(at, chosen(step)["set"])}), "ways": f"./art route {step['kind']}"}
            for i, step in enumerate(steps)
            if i != main and (at := where(goal, step)) is not None
            and (choice.generates(step) or len(options(step)) > 1 and "set" in chosen(step))]


def whole(steps, judge):
    """One verdict and one commercial answer for all steps: the hardest step decides."""
    judged = [judge(step) for step in steps]
    inventories = [inventory for _, inventory in judged]
    download = sum({item.row["path"]: item.download for inv in inventories for item in inv.required}.values())
    return {"verdict": _verdict([row for row, _ in judged], inventories, download),
            "download_bytes": download, "commercial": commercial(inventories, steps)}


def _verdict(rows, inventories, download):
    """One verdict for all steps of a way. `here` says only what the caller has to do."""
    def of(row):
        return f"{row['id']}: " if len(rows) > 1 else ""

    if bad := next((row for row in rows if row["verdict"] == UNFIT), None):
        return f"never: {of(bad)}{bad['reason']}"
    lacking = [i for i in inventories if i.problems]
    if lacking:
        fixes = list(dict.fromkeys(filter(None, (cmd for i in lacking for cmd in i.fixes()))))
        return "here: " + (f"download {download_size(download)}" if download else "install") + " with " + (
            " and ".join(fixes) or "files your user has to supply, see --full")
    waits = next((row for row in rows if row["verdict"] == "here"), None)
    return f"here: {of(waits)}{waits['reason']}" if waits else "now"


def rows(goal, steps, judge, *, full=False):
    """The ways to make the main step of a goal whose default steps are given, each judged by itself."""
    import choice
    import steer

    main = steps[main_step(goal, steps)]
    at, fixed = where(goal, main) or (), steer.FLOWS.get(goal, ("", {}))[1]
    if choice.generates(main):
        # The example's own settings would rule out models that do not take them.
        return choice.rows({k: v for k, v in main.items() if k not in choice.SETTINGS}, judge, at=at, full=full)
    if main["kind"] in REPAIRS:
        main = {key: value for key, value in main.items() if key not in choice.SETTINGS}
    import registry
    if mode_ways := registry.hook(main["kind"], "mode_ways"):
        choices = mode_ways()
    else:
        choices = [way for way in options(main) if not any(fixed.get(k, v) != v for k, v in way.get("set", {}).items())] or [{}]
    kind = goal_of(main)
    fields = {key for way in choices for key in way.get("set", {})}
    # Mark the example when a non-default row also matches. For overlapping
    # settings (Klein and Klein fill), only the most specific row gets the mark.
    selected = chosen(main)
    mark_example = any(row.get("set") and all(main.get(k) == v for k, v in row["set"].items())
                       for row in choices[1:])
    result, brief = [], []
    for index, way in enumerate(choices):
        if way.get("not_in_version"):
            row = {"set": nested(at, way["set"]), "download_bytes": 0, "verdict": "never: not in this version",
                   "good": way["good"]}
            result.append(row)
            continue
        own = steer.example(way["goal"]) if "goal" in way else (
            {**{k: v for k, v in main.items() if index == 0 or k not in fields}, **way.get("set", {})})
        if not index and selected is way:
            # Keep the example's actual settings for the local measurement lookup.
            own = main
        if refused(own) and main["kind"] != kind:      # the example of a kind that serves this aim through its own fields
            own = {**steer.example(kind), **way.get("set", {})}
        import registry
        own = dict(own)
        registry.select_engine(own)
        verdict, inventory = judge(own)
        row = {"route": way["goal"]} if "goal" in way else {"set": nested(at, way["set"])} if way else {}
        if index == 0 and way and not mode_ways and main["kind"] not in REPAIRS:      # a repair takes the model of its picture
            row["default"] = True
        if mark_example and selected is way:
            row["example"] = True
        row["download_bytes"] = inventory.download
        row["verdict"] = _verdict([verdict], [inventory], inventory.download)
        if not full and not row.get("example") and (way.get("brief") or index and len(choices) > SHORT and way.get("quality") == "not measured"):
            brief.append(f"{label(way, at)} {row['verdict']}")
            continue
        row.update({key: way[key] for key in ("good", "weak", "quality", "also") if key in way})
        row["cost"] = cost(own, verdict, way, home=getattr(judge, "home", None))
        row["commercial"] = commercial([inventory], [own])
        if full:
            row["licences"] = licences([inventory])
            row["doctor"] = [verdict]
            if times := reference_times(own, way):
                row["times_elsewhere"] = times
        result.append(row)
    return result, "; ".join(brief)
