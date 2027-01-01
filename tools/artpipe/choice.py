"""Which model and settings generate a picture from words: the caller chooses, nothing here is a default.

A brief that names no model gets the ways as an answer instead of a job, each with the range its liked pictures use
(workflows/artpipe/tuning/civitai_defaults.json), our own results (picture_models.json and this machine's tuned profiles),
licence, verdict and the field to set. A brief that names the model but not its settings gets that model's ranges.
A range is a recommendation: a value outside it is told in one line and runs.
"""
import copy
import re

import flow
import model_profiles as profiles
import repair_families

REPAIRS = repair_families.KINDS
KINDS = (*profiles.DRAW, "pose", "skybox")
NAMES = ("engine", "model", "variant", "look")
RULE = ("No default. Name the model and its steps, cfg (guidance for flux1), sampler, scheduler and size; ./art route KIND lists the models with the "
        "ranges their liked pictures use.")
SETTINGS = ("steps", "guidance", "cfg", "sampler", "scheduler", "size")
NUMBERS = ("steps", "guidance", "cfg")
SHOWN = 4       # ways told in full in a short answer
RARE = 0.03     # a sampler of fewer pictures than this share is not told
LISTED = 3      # samplers and sizes told per way
NOTES_PATH = profiles.CIVITAI_DEFAULTS_PATH.with_name("picture_models.json")
CONSTRUCTION_PATH = profiles.CIVITAI_DEFAULTS_PATH.with_name("picture_construction.json")
# Names the pinned ComfyUI knows. The survey also holds names of other programs and custom nodes.
SAMPLERS = frozenset(
    "euler euler_cfg_pp euler_ancestral euler_ancestral_cfg_pp heun heunpp2 exp_heun_2_x0 exp_heun_2_x0_sde dpm_2 dpm_2_ancestral "
    "lms ab3 dpm_fast dpm_adaptive dpmpp_2s_ancestral dpmpp_2s_ancestral_cfg_pp dpmpp_sde dpmpp_sde_gpu dpmpp_2m dpmpp_2m_cfg_pp "
    "dpmpp_2m_sde dpmpp_2m_sde_gpu dpmpp_2m_sde_heun dpmpp_2m_sde_heun_gpu dpmpp_3m_sde dpmpp_3m_sde_gpu ddpm lcm ipndm ipndm_v deis cfgpp_ud10_ab "
    "res_multistep res_multistep_cfg_pp res_multistep_ancestral res_multistep_ancestral_cfg_pp gradient_estimation "
    "gradient_estimation_cfg_pp er_sde seeds_2 seeds_3 sa_solver sa_solver_pece ddim uni_pc uni_pc_bh2".split())
SCHEDULERS = frozenset("simple sgm_uniform karras exponential ddim_uniform beta normal linear_quadratic kl_optimal".split())


def check_names(step):
    """Refuse a sampler or scheduler that ComfyUI does not have. The run would only find out after the models are loaded."""
    if str(step.get("engine", "")).startswith("graph:"):
        return
    for key, known in (("sampler", SAMPLERS), ("scheduler", SCHEDULERS | {"flux2"})):
        value = step.get(key)
        if isinstance(value, str) and value not in known:
            import civitai_survey
            # A caller may have copied a liked pair such as "euler normal" into one field or into both, or joined it as other programs do.
            words = f"{step.get('sampler', '')} {step.get('scheduler', '')}".split()
            sampler = next((word for word in words if word in SAMPLERS), None)
            scheduler = next((word for word in reversed(words) if word in SCHEDULERS | {"flux2"}), None)
            if not sampler:
                sampler, implied = civitai_survey.normalize_sampler_scheduler(step.get("sampler"))
                scheduler = scheduler or (implied if str(step.get("sampler")).lower().endswith(str(implied)) else None)
            meant = f' Write "sampler":"{sampler}","scheduler":"{scheduler}".' if sampler in SAMPLERS and scheduler else ""
            problem = ValueError(f"there is no {key} {value!r}.{meant}")
            problem.field, problem.valid = key, sorted(known)
            raise problem


# Fixed-vocabulary style IDs for model ranking and tuning pass-rates (never scraped from prompt prose).
STYLE_TUNING = {
    "anime": "cel_anime", "lettering": None, "pixel art": "pixel_art", "photo": "photoreal",
    "flat vector": "flat_vector", "line art": "line_art", "3d": "toon_3d", "painting": "painterly",
}
STYLE_FIELD = {
    "anime": "anime", "cel_anime": "anime", "comic_manga": "anime", "chibi_cute": "anime",
    "lettering": "lettering", "typography_poster": "lettering",
    "pixel_art": "pixel art", "photo": "photo", "photoreal": "photo", "semi_real": "photo",
    "flat_vector": "flat vector", "line_art": "line art", "pencil_sketch": "line art",
    "3d": "3d", "toon_3d": "3d", "iso_lowpoly": "3d",
    "painting": "painting", "painterly": "painting", "watercolor": "painting", "oil_painting": "painting", "ink_wash": "painting",
}


class ChoiceNeeded(ValueError):
    """The caller has to name a model or its settings. `answer` is what the command replies."""

    def __init__(self, answer):
        super().__init__(answer["error"])
        self.answer, self.code = answer, answer["code"]


def _notes():
    import json
    return json.loads(NOTES_PATH.read_text(encoding="utf-8"))["models"]


def construction():
    """Measured hard-construction data, scope caveat, licences and unmeasured models from one data file."""
    import json
    return json.loads(CONSTRUCTION_PATH.read_text(encoding="utf-8"))


def construction_note(name, data=None):
    """(good, weak, licence) for one model from the construction data file, or (None, None, None)."""
    data = construction() if data is None else data
    if row := (data.get("models") or {}).get(name):
        good = f"hard construction: {row['facts_pct']} % of facts right ({row['pictures']} pictures) — {row['good']}"
        weak = f"hard construction: {row['weak']}"
        return good, weak, row.get("licence")
    if row := (data.get("not_measured_yet") or {}).get(name):
        return None, f"hard construction: {row['status']} ({row['memory']})", row.get("licence")
    return None, None, None


def construction_report(data=None):
    """Structured hard-construction block for route and describe, generated from the single data file."""
    data = construction() if data is None else data
    measured = {
        name: {
            "facts_right": f"{row['facts_pct']} % ({row['pictures']} pictures)",
            "good": row["good"],
            "weak": row["weak"],
            "licence": row["licence"],
            **({key: row[key] for key in ("invoke", "memory") if key in row}),
        }
        for name, row in (data.get("models") or {}).items()
    }
    unmeasured = {
        name: {
            "status": row["status"],
            "memory": row["memory"],
            "licence": row["licence"],
            **({"invoke": row["invoke"]} if "invoke" in row else {}),
        }
        for name, row in (data.get("not_measured_yet") or {}).items()
    }
    return {
        "date": data["date"],
        "source": data["source"],
        "note": data["caveat"],
        "measured": measured,
        "not_measured_yet": unmeasured,
    }


def generates(step):
    """Whether this step makes a new picture from words with a model."""
    return (step.get("kind") in KINDS and "recolor" not in step and not step.get("outline_only")
            and not (isinstance(step.get("engine"), str) and step["engine"].startswith("graph:"))
            and (bool(step.get("prompt")) or "views" in step))


def named(step):
    return any(step.get(key) for key in NAMES)


def asked_style(step):
    """The fixed style ID from the step's `style` field, never scraped from prompt prose."""
    raw = step.get("style")
    if not isinstance(raw, str):
        return None
    key = "_".join(raw.strip().lower().replace("-", " ").split())
    return STYLE_FIELD.get(key) or STYLE_FIELD.get(key.replace("_", " "))


# Liked pictures

def entry(name, family=None, doc=None):
    """The survey row for a model: one of its own when there is one, else that of its family."""
    doc = profiles.load_civitai_defaults() if doc is None else doc
    families = doc.get("families") or {}
    if row := _checkpoint(name, families):
        return row
    linked = (doc.get("by_artpipe_model") or {}).get(name)
    own = [key for key, row in families.items() if row.get("artpipe_models") == [name] and key != linked]
    exact = next((key for key in own if key == name or linked and linked in families
                  and families[linked].get("artpipe_models") != [name]), None)
    if exact:
        return families[exact]
    return profiles.community_priors_for(name, family=family, civitai_doc=doc)


def _checkpoint(name, families):
    """The survey row of the very weight file of a model, found by its hash, or None."""
    try:
        profile = profiles.metadata(name)
    except ValueError:
        return None
    pins = profile.get("pins") or {}
    digest = str((pins.get("checkpoint") or pins.get("denoiser") or {}).get("sha256") or "")[:10]
    return next((row for family in families.values() for row in (family.get("checkpoints") or {}).values()
                 if digest and digest in (row.get("hashes") or ())), None)


def _span(row, key):
    """(low, middle, high) of nearly all liked pictures: the 10th to the 90th percentile."""
    spread = (row.get("distributions") or {}).get(key) or {}
    if spread.get("p10") is not None and spread.get("p90") is not None:
        return spread["p10"], spread.get("p50"), spread["p90"]
    seen = row.get("candidate_defaults") or {}
    if bounds := seen.get(f"{key}_iqr"):
        return bounds[0], seen.get(f"{key}_median"), bounds[1]
    return None


def _pairs(row, klein=False):
    """[(sampler, scheduler, share of pictures)] that ComfyUI knows, most used first."""
    found = []
    for item in (row.get("distributions") or {}).get("sampler_scheduler") or ():
        sampler, _, scheduler = str(item["value"]).partition(":")
        if sampler in SAMPLERS and (scheduler in SCHEDULERS or klein and scheduler == "flux2"):
            found.append((sampler, scheduler, item.get("count_share", item.get("weight_share", 0))))
    seen = row.get("candidate_defaults") or {}
    if not found and seen.get("top_sampler") in SAMPLERS:
        found = [(seen["top_sampler"], seen.get("top_scheduler"), seen.get("top_sampler_scheduler_share") or 0)]
    return sorted(found, key=lambda pair: -pair[2])


def _sizes(row):
    """[(width, height)] a step can take, most used first."""
    found = []
    for item in sorted((row.get("distributions") or {}).get("resolution") or (), key=lambda item: -item.get("count", 0)):
        width, _, height = str(item["value"]).partition("x")
        rare = item.get("count", 1) < RARE * (row["distributions"].get("resolution_n") or 0)
        if width.isdigit() and height.isdigit() and not rare and not (int(width) % 16 or int(height) % 16):
            found.append((int(width), int(height)))
    top = (row.get("candidate_defaults") or {}).get("top_resolution")
    return found or ([tuple(top)] if top else [])


def pictures(row):
    """How many liked pictures with complete settings stand behind the ranges."""
    count = re.search(r"n=(\d+)", str((row.get("candidate_defaults") or {}).get("basis", "")))
    return int(count.group(1)) if count else row.get("survey_n")


def _range(span):
    low, middle, high = span
    if low == high:
        return f"{low:g}"
    return f"{low:g} to {high:g}" + (f", middle {middle:g}" if middle is not None else "")


def takes(step):
    """The settings this step's model takes from the caller."""
    import contract
    fields = contract.FIELDS[step["kind"]].split()
    found = [key for key in SETTINGS if key in fields]
    if not (name := _name(step)):
        return []
    family = profiles.metadata(name)["family"]
    if step["kind"] in REPAIRS or step["kind"] == "edit":
        import repaint
        if step["kind"] == "edit":
            import remove_shared
            if remove_shared.wanted(step):
                return []       # the shared fill's drafts have settings of their own
        if step["kind"] in REPAIRS and step.get("method") not in (None, "paint") and not repaint.native_fill(step):
            return []       # a named method is a way with its own settings
        row = repair_families.ROWS.get(family, {})
        way = row.get("edit" if step["kind"] == "edit" else _work(step))
        found = [key for key in found if isinstance(way, dict) and key in way["takes"]]
    guided = "guidance" in repair_families.PICTURES.get(family, {}).get("takes", ())
    # A model with the guidance built in runs at cfg 1, in liked pictures without exception.
    return [key for key in found if not (key == "guidance" and not guided or key == "cfg" and (guided or profiles.is_distilled(step)))]


def _work(step):
    """What a repair does to its picture, whatever model it names."""
    if step["kind"] == "repaint":
        return "outpaint" if step.get("pad") else "fill" if step.get("method") == "fill" else "inpaint"
    mode = profiles.repair_mode(step)
    return "fill" if mode == "inpaint" and step.get("method") == "fill" else mode


def _edit_own_liked(step, name):
    """Edit steps use the edit model's own measured settings, never picture-making survey ranges."""
    family = profiles.metadata(name)["family"]
    wanted = takes(step)
    if family == "klein":
        if profiles.is_distilled(step):
            ans = {}
            if "steps" in wanted:
                ans["steps"] = "4"
            if "sampler" in wanted:
                ans["sampler + scheduler"] = "euler flux2"
            return ans or None
        ans = {}
        if "steps" in wanted:
            ans["steps"] = "20 to 28, middle 28"
        if "cfg" in wanted:
            ans["cfg"] = "4"
        if "sampler" in wanted:
            ans["sampler + scheduler"] = "euler flux2"
        return ans or None
    if family == "qwenedit":
        if "steps" in wanted:
            return {"steps": "4"}
    return None


def liked(step, name):
    """The ranges of the liked pictures of this model, for the settings the step takes."""
    if step.get("kind") == "edit":
        if edit_own := _edit_own_liked(step, name):
            return edit_own
    row = entry(name, profiles.metadata(name)["family"])
    if not row:
        return f"no liked pictures on record; name {', '.join(takes(step))}"
    wanted, answer = takes(step), {"pictures": pictures(row)}
    for key in NUMBERS:
        if key in wanted and (span := _span(row, key)):
            answer[key] = _range(span)
    if "sampler" in wanted and (pairs := _pairs(row, profiles.metadata(name)["family"] == "klein")):
        answer["sampler + scheduler"] = ", ".join(f"{a} {b} {share:.0%}" for n, (a, b, share) in enumerate(pairs[:LISTED])
                                                  if not n or share >= RARE)
    if "size" in wanted and (sizes := _sizes(row)):
        answer["size"] = ", ".join(f"{w}x{h}" for w, h in sizes[:LISTED])
    return answer


OWN = ("Leave engine out and the repair takes the model, LoRAs and settings that made the picture, when they are on record or in "
       "the file. Otherwise plan asks for a model and its settings.")


def middle(kind, set_fields, *, size=True):
    """One set of values from inside the ranges, for an example brief."""
    step = {"kind": kind, **set_fields}
    name = profiles.model_id(step)
    family = profiles.metadata(name)["family"]
    row, wanted, chosen = entry(name, family) or {}, takes(step), dict(set_fields)
    for key in NUMBERS:
        if key in wanted and (span := _span(row, key)):
            value = span[1] if span[1] is not None else span[0]
            chosen[key] = round(value) if key == "steps" else value
    if "sampler" in wanted and (pairs := _pairs(row, family == "klein")):
        chosen.update(sampler=pairs[0][0], scheduler=pairs[0][1])
    if size and "size" in wanted:
        chosen["size"] = list(profiles.default_canvas_size({"kind": kind, "engine": family}))
    return chosen


def settings_form(step, name, missing_fields):
    """Show suggested values using the job's field names and JSON types."""
    own = _edit_own_liked(step, name) if step["kind"] == "edit" else None
    if own:
        values = {key: float(own[key].split()[-1]) for key in NUMBERS if key in own}
        values = {key: int(value) if key == "steps" else value for key, value in values.items()}
        values.update(zip(("sampler", "scheduler"), own.get("sampler + scheduler", "").split()))
    else:
        selected = {key: step[key] for key in (*NAMES, "checkpoint") if key in step}
        values = middle(step["kind"], selected) if entry(name, profiles.metadata(name)["family"]) else {}
    return {key: values[key] for key in missing_fields if key in values}


def open_brief(brief, at=()):
    """An example brief with its model and settings left open: they are the caller's to fill, not an example to copy."""
    brief = copy.deepcopy(brief)
    place = brief
    for key in at:
        place = place.get(key) if isinstance(place, dict) else None
    if isinstance(place, dict):
        place.update({key: "?" for key in place if key in (*NAMES, *SETTINGS)})
    return brief


# Our own results

def tested(step, name):
    """The settings our own tests of this model used, in one line, or that there are none."""
    family = profiles.metadata(name)["family"]
    if family in repair_families.PICTURES or step.get("checkpoint") or _notes().get(name, {}).get("recommended") and name != family:
        return "no tests of our own yet"
    return _values(step, name)


def _values(step, name):
    """The settings this model runs with when none are named, in one line."""
    from model_records import graph_defaults
    family = profiles.metadata(name)["family"]
    base, distilled = graph_defaults(family), profiles.is_distilled(step)
    if not distilled:
        base.update({key: base[f"base_{key}"] for key in ("steps", "cfg") if f"base_{key}" in base})
    values = {"sampler": "euler", **base, **profiles.profile_sampling(step)}
    wanted = takes(step)
    parts = [f"{key} {values[key]:g}" for key in ("steps", "cfg") if key in wanted and values.get(key) is not None]
    if "sampler" in wanted and values.get("sampler"):
        parts.append(" ".join(filter(None, (values.get("sampler"), values.get("scheduler")))))
    return ", ".join(parts)


def _rate(name):
    return ((profiles.load_tuned_profile(name) or {}).get("ranking") or {}).get("single_seed_pass_rate")


def _measured_here(name, style):
    """What a tuning run on this machine found, or None."""
    ranking = (profiles.load_tuned_profile(name) or {}).get("ranking") or {}
    count, rate = ranking.get("n_cells"), ranking.get("single_seed_pass_rate")
    if not count or rate is None:
        return None
    text = f"{round(count * rate)} of {count} right in a tuning run here"
    part = (ranking.get("per_style") or {}).get(STYLE_TUNING[style]) if style else None
    return text + (f", {round(part['n'] * part['pass_rate'])} of {part['n']} in {style}" if part else "")


# The ways

def _bare(step):
    return {key: value for key, value in step.items() if key not in ("engine", "model", "variant")}


def _accepts(step):
    """Whether this model takes the other fields of the brief."""
    import contract
    step = dict(step)
    if step["kind"] in REPAIRS:
        import repaint
        try:
            if step["kind"] == "repaint":
                repaint.check_repaint_capabilities(step)
            contract.settings(step)
            profiles.bind(step)
        except ValueError:
            return False
        return True
    if step["kind"] == "edit":
        import remove_shared
        if remove_shared.wanted(step):
            try:
                remove_shared.edit_model(step)
            except ValueError:
                return False
    try:
        contract.settings(step)
        profiles.bind(step)
        family = profiles.metadata(profiles.model_id(step))["family"]
    except ValueError:
        return False
    if family != "klein" and step["kind"] in profiles.DRAW and any(step.get(key) for key in ("input", "references", "pose", "keypoints")):
        return False
    if family == "klein" and profiles.is_distilled(step) and step.keys() & {"cfg", "negative"}:
        return False
    return not (family in ("zimage", "anime") and any("reference" in part or "control" in part for part in step.get("regions") or ()))


def candidates(step, work=None):
    """The models that can make this step: [(profile, fields that choose it)]. `work` is what a repair does."""
    import contract
    import own_model
    kind, doc, notes = step["kind"], profiles.load_civitai_defaults(), _notes()
    engines = [name for name in profiles.FAMILIES[kind] if not work or name in repair_families.serving(kind, work)
               and not repair_families.cannot(name, work, own_model.needs(step))]
    direct = kind in profiles.DRAW or work
    found = [(name, {"engine" if direct else "model": name}) for name in engines]
    base_rows = [(doc.get("by_artpipe_model") or {}).get(name) for name in engines]
    listed = {name for row in (doc.get("families") or {}).values() for name in row.get("artpipe_models") or ()}
    for name in sorted({*(doc.get("by_artpipe_model") or {}), *listed} - set(engines)):
        try:
            family = profiles.metadata(name)["family"]
        except ValueError:
            continue        # known to the survey, not installed or registered here
        own = (doc.get("by_artpipe_model") or {}).get(name)
        # A row its engine shares is the same model in another precision.
        if family in engines and (own not in base_rows or notes.get(name, {}).get("recommended")):
            found.append((name, {"model": name}))
    if work:
        takes_here = contract.FIELDS[kind].split()
        loras = bool(step.keys() & {"lora", "loras"})
        found = [(name, {**fields, **{key: value for key, value in repair_families.fields(
            profiles.metadata(name)["family"], name, work, loras).items() if key in takes_here}}) for name, fields in found]
    return [(name, fields) for name, fields in found if _accepts({**_bare(step), **fields})]


def _rank(name, note, style, row, step_row, forbidden):
    """What comes first: see `order`."""
    fits = not row["verdict"].startswith("never") and not forbidden
    own, klein, _ = note.get("first_try") or (*(_rate(profile) for profile in (name, "klein")), 0)
    score = own / klein if own and klein else 0
    return (not fits, bool(note.get("only")) and style not in note["styles"], not (style and style in note.get("styles", ())),
            not (style and note.get("recommended")), -score, -(pictures(step_row) or 0 if step_row else 0), name)


ORDER = ("no set default and no single best-to-worst order for everything; weigh what the wish needs. "
         "Listed by asked style, then our first-try result against klein, then number of liked pictures; "
         "last what cannot run here or breaks your user's commercial_use answer")


def leading_by_style():
    """{style: the recommended models for it}, for a brief that names no style."""
    found = {}
    for name, note in _notes().items():
        for style in note.get("styles", ()) if note.get("recommended") else ():
            found.setdefault(style, []).append(name)
    return {style: ", ".join(names) for style, names in found.items()}


def _repair_note(listed, name, work):
    """What the ways table of a repair says about an engine, and its place there."""
    row = repair_families.ROWS.get(name, {}).get(work)
    way = {"method": "fill"} if isinstance(row, dict) and "fill" in row["set"].values() else {}
    found = [row for row in listed if row["set"].get("engine") == name and row["set"].get("method") == way.get("method")]
    return {key: found[0][key] for key in ("quality", "good", "weak") if key in found[0]} if found else {}


def rows(step, judge, *, at=(), full=False, work=None):
    """(ways told in full, the others in one line): every model for this step with its facts, best first. `work` is what a
    repair does to its picture; its facts come from the ways of that repair."""
    import art_config
    import ways

    style, notes, found = asked_style(step), _notes(), []
    cdata = None if work else construction()
    business = art_config.load(judge.home).get("commercial_use") == "yes" if hasattr(judge, "home") else False
    timing = {next(iter(row["set"].values())): row for row in ways.table("image") if "set" in row}
    if work:
        listed = [row for row in ways.options(step) if "set" in row]
        notes = {name: _repair_note(listed, name, work) for name in repair_families.ENGINES}
    for name, fields in candidates(step, work):
        own = {**_bare(step), **fields}
        profiles.bind(own)
        verdict, inventory = judge(own)
        note = notes.get(name, {})
        row = {"set": ways.nested(at, fields), "liked": liked(own, name), "tested": tested(own, name)}
        row.update({key: note[key] for key in ("quality", "good", "weak") if key in note})
        if not work:
            c_good, c_weak, c_licence = construction_note(name, cdata)
            if c_good:
                row["good"] = "; ".join(filter(None, (row.get("good"), c_good)))
            if c_weak:
                row["weak"] = "; ".join(filter(None, (row.get("weak"), c_weak)))
            if c_licence:
                row["licence"] = c_licence
        if not work and (here := _measured_here(name, style)):
            row["quality"] = "; ".join(filter(None, (row.get("quality"), here)))
        row.setdefault("quality", "not measured")
        if not work and step["kind"] in profiles.DRAW and (cannot := [goal for goal in flow.GOALS if flow.refused(goal, name)]):
            row["later"] = f"no {' or '.join(cannot)} on this model itself, another one has to do it"
        row["commercial"] = ways.commercial([inventory], [own])
        row["verdict"] = ways._verdict([verdict], [inventory], inventory.download)
        row.update(licences=ways.licences([inventory]), download_bytes=inventory.download)
        timed = timing.get(name, {}) if step["kind"] in profiles.DRAW else {}
        cost = ways.cost(own, verdict, timed, home=getattr(judge, "home", None))
        row["cost"] = cost if full else re.sub(r" estimated here \(.*? on record\)", "", cost)
        if full:
            row["doctor"] = [verdict]
            if times := ways.reference_times(own, timed):
                row["times_elsewhere"] = times
        survey = entry(name, profiles.metadata(name)["family"])
        found.append((_rank(name, note, style, row, survey, business and row["commercial"].startswith("no")), row))
    found = [row for _, row in sorted(found, key=lambda pair: pair[0])]
    leading = sum(1 for name, note in notes.items() if style and style in note.get("styles", ()) and note.get("recommended")) if not work else 0
    shown = found if full else found[:max(SHOWN, leading)]
    rest = []
    for row in found[len(shown):]:
        fields = row["set"]
        for key in at:
            fields = fields[key]
        count = row["liked"]["pictures"] if isinstance(row["liked"], dict) else 0
        rest.append(f"{', '.join(f'{k}={v}' for k, v in fields.items())} ({row['verdict'].split(':')[0]}, {count} liked, "
                    f"commercial {row['commercial'].split(':')[0]})")
    return shown, "; ".join(rest)


# What a brief leaves open

def missing(step):
    """The settings a step with a named model leaves open."""
    if step.get("look"):
        return []       # a look fixes model and settings together
    return [key for key in takes(step) if key not in step
            and not (key == "size" and {"width", "height"} <= step.keys())]


def _name(step):
    try:
        name = profiles.model_id(step)
        profiles.metadata(name)
        return name
    except ValueError:
        return None     # validation says what is wrong with the name


def outside(step):
    """One line on the values that liked pictures do not use, or None."""
    name = _name(step)
    if not name or step.get("look"):
        return None
    if step.get("kind") == "edit" and _edit_own_liked(step, name):
        return None
    row = entry(name, profiles.metadata(name)["family"])
    if not row:
        return None
    wanted, found = takes(step), []
    for key in NUMBERS:
        value, span = step.get(key), _span(row, key)
        if key in wanted and span and type(value) in (int, float) and not span[0] <= value <= span[2]:
            found.append(f"{key} {value:g} ({_range((span[0], None, span[2]))})")
    pairs = _pairs(row, profiles.metadata(name)["family"] == "klein")
    if "sampler" in wanted and pairs and any(isinstance(step.get(key), str) for key in ("sampler", "scheduler")):
        asked = step.get("sampler"), step.get("scheduler")
        if not any(all(want in (None, have) for want, have in zip(asked, pair)) for pair in pairs):
            found.append(f"{' '.join(filter(None, asked))} ({', '.join(' '.join(pair[:2]) for pair in pairs[:LISTED])})")
    sampling_outside = bool(found)
    span = _span(row, "megapixels")
    if "size" in wanted and span:
        try:
            width, height = profiles.canvas_size(step)
        except ValueError:
            return None
        given = "size" in step or {"width", "height"} & step.keys()
        area = round(width * height / 1e6, 3)
        lo, _, hi = span
        long, short = sorted((width, height), reverse=True)
        if 0.9 <= lo <= hi <= 1.1 and short > 0 and long / short <= 2.0:
            lo, hi = .9, 1.4
        if given and not lo <= area <= hi:
            found.append(f"size {width}x{height}, {area:.2f} megapixels ({_range((round(span[0], 2), None, round(span[2], 2)))})")
    if not found:
        return None
    ours = tested(step, name) if sampling_outside else ""
    suffix = "" if not ours or ours.startswith("no ") else f" Our own tests used {ours}."
    return (f"{step['id']}: outside what {pictures(row)} liked pictures of {name} use: {'; '.join(found)}. "
            f"It runs all the same.{suffix}")


def _open(steps, repairs=False):
    """The generating steps, with the user's own settings for their kind filled in. `repairs` adds repairs that name a model."""
    import art_config
    import own_model
    cfg = art_config.load()
    for step in steps:
        if isinstance(step, dict) and isinstance(step.get("id"), str) and isinstance(step.get("kind"), str):
            step = {**cfg.group(f"defaults.{step['kind']}."), **step}
            if generates(step) or repairs and own_model.uses_picture_model(step) and named(step) and "recolor" not in step and not (
                    str(step.get("engine")).startswith("graph:")):
                yield step


def needed(doc, make_judge, *, brief=None, check=None, find=None):
    """The answer for a job that leaves a model or, in a brief, its settings open, or None. See `settle`."""
    return settle(doc, make_judge, brief=brief, check=check, find=find)[0]


def _tile_redraw_proxy(step):
    """Map a tile(redraw=true) step onto an edit proxy so model/settings use liked ranges."""
    proxy = {"id": step["id"], "kind": "edit", "input": step.get("input", ""),
             "prompt": step.get("prompt", "")}
    if step.get("edit_engine"):
        proxy["engine"] = step["edit_engine"]
    for key in ("model", "steps", "cfg", "sampler", "scheduler"):
        if key in step:
            proxy[key] = step[key]
    return proxy


def _tile_redraw_missing(step):
    proxy = _tile_redraw_proxy(step)
    name = _name(proxy)
    if not name:
        return None, []
    left = [k for k in takes(proxy) if k != "size" and k not in step]
    return name, left


def into(doc, step):
    """Where the fields of an answer belong: in a brief, or in the step of a job file, whose `briefs` only record the order."""
    if not isinstance(doc.get("steps"), list):
        return "into the brief, next to `goal`"
    own = (doc.get("briefs") or {}).get(step["id"])
    unread = [name for name in ("engine", "model") if isinstance(own, dict) and name in own and name not in step]
    return (f"into the step {step['id']} under `steps`, next to its `kind`"
            + (f" (`briefs` only records the order, so its {' and '.join(unread)} did nothing)" if unread else ""))


def unfold(doc):
    """The job with a pasted `set` read as the fields it holds, in a brief, a step or a recorded brief."""
    import contract

    def one(row):
        if not isinstance(row, dict) or not isinstance(row.get("set"), dict) or "set" in contract.FIELDS.get(row.get("kind"), "").split():
            return row
        rest = {key: value for key, value in row.items() if key != "set"}
        if twice := [key for key, value in row["set"].items() if key in rest and rest[key] != value]:
            raise ValueError(f"{row.get('id') or row.get('goal') or 'The brief'}: {', '.join(twice)} stands both in `set` and next to it, "
                             "with two values. Keep one of them, outside `set`.")
        return {**rest, **row["set"]}

    if not isinstance(doc, dict):
        return doc
    doc = {**one(doc), **{key: [one(row) for row in doc[key]] for key in ("steps", "assets") if isinstance(doc.get(key), list)}}
    if isinstance(doc.get("briefs"), dict):
        doc["briefs"] = {key: one(row) for key, row in doc["briefs"].items()}
    return doc


def settle(doc, make_judge, *, brief=None, check=None, find=None):
    """(answer, job, lines). `answer` is what the command replies when a model or, in a brief, its settings are open, else None.
    A repair without a model takes that of its picture through `find` (own_model.Finder): then `job` holds the filled steps
    and `lines` says per step what was taken.

    `make_judge` is only called when there is something to ask. `brief` marks a job that a caller wrote as one, such as the
    fields of make. `check` gets the job with a fitting model filled in and raises on any other mistake, so a caller is not
    asked about a brief that can never run."""
    import art_config
    import chain_recipes
    import contract
    import own_model
    import steer
    import user_extensions
    import ways

    doc = flow.unfilled(doc)
    if answer := flow.needed(doc, find):
        return answer, doc, {}
    expanded = steer.expand(doc)
    if not isinstance(expanded, dict) or not isinstance(expanded.get("steps"), list):
        return None, doc, {}
    import repaint
    for step in expanded["steps"]:
        if isinstance(step, dict) and step.get("kind") in ("repaint", *profiles.REPAIR):
            if step.get("method") == "remove":
                repaint.check_method(step)
    goal = doc.get("goal")
    brief = isinstance(goal, str) or "assets" in doc if brief is None else brief
    briefs = expanded.get("briefs") or {}
    cfg = art_config.load()

    def place(step):
        own = goal if goal in chain_recipes.RECIPES else (briefs.get(step["id"]) or {}).get("goal")
        return (ways.where(own, step) or ()) if own else ()

    def ask(step, open_steps, error, work=None):
        """The models for the first open step. `open_steps` is [(step, work)]."""
        if not candidates(step, work):
            return None     # its fields contradict each other, and validation says how
        if check:
            fill = {item["id"]: fits[0][1] for item, what in open_steps if (fits := candidates(item, what))}
            check({**copy.deepcopy(expanded), "steps": [{**copy.deepcopy(item), **fill.get(item.get("id"), {})} for item in expanded["steps"]]})
        shown, rest = rows(step, make_judge(), at=place(step), work=work)
        more = [item["id"] for item, _ in open_steps[1:]]
        style = asked_style(step)
        return {"ok": False, "code": "choose_model", "step": step["id"], "kind": step["kind"], **({"style": style} if style else {}),
                "error": f"{step['id']}: {error}, so no job was made. Write the fields of one `set` {into(doc, step)}, with a value for "
                         "each setting in its `liked`. Other values run too.",
                "write_them": into(doc, step), "order": ORDER, **({} if style or work else {"leading_by_style": leading_by_style()}),
                **({} if work else {"hard_construction_guide": "Hard-construction numbers, scope limits and licences: ./art route image"}),
                "ways": shown, **({"also_possible": rest} if rest else {}),
                **({"same_choice_for": more} if more else {}), **guide(step), "retryable": False}

    def guide(step):
        return {"read_first": flow.PATH} if step["kind"] in profiles.DRAW else {}

    steps = list(_open(expanded["steps"]))
    if any(set(step) - set(contract.FIELDS.get(step["kind"], "").split()) - {"id", "seed", "kind"} for step in steps):
        return None, doc, {}        # validation names the unknown field
    try:
        user_extensions.role_config("generate", cfg, comfy=True)
    except art_config.ConfigProblem:
        return None, doc, {}        # no ComfyUI model can run: plan names the setting, and an own service has its own models
    if unnamed := [step for step in steps if not named(step)]:
        return ask(unnamed[0], [(step, None) for step in unnamed], "no model is named"), doc, {}
    for step in expanded["steps"]:
        if isinstance(step, dict) and step.get("kind") == "tile" and step.get("redraw") is True:
            if not (step.get("edit_engine") or step.get("model")):
                proxy = _tile_redraw_proxy({**step, "edit_engine": "klein"})
                return {"ok": False, "code": "choose_model", "step": step["id"], "kind": "tile",
                        "error": f"{step['id']}: tile redraw=true names no edit_engine or model, so no job was made. "
                                 "Set edit_engine (e.g. klein) and values from its liked ranges.",
                        "set": ways.nested(place(step), {"edit_engine": "klein", "steps": "?", "sampler": "?", "scheduler": "?"}),
                        "liked": liked(proxy, "klein"), "tested": tested(proxy, "klein"), "retryable": False}, doc, {}
            name, left = _tile_redraw_missing(step)
            if name and left:
                proxy = _tile_redraw_proxy(step)
                chosen = {k: step[k] for k in ("edit_engine", "model") if k in step}
                form = settings_form(proxy, name, left)
                return {"ok": False, "code": "choose_settings", "step": step["id"], "kind": "tile",
                        "error": f"{step['id']}: {name} is named for tile redraw, still to set: {', '.join(left)}. "
                                 "No job was made. Other values than the liked ones run too.",
                        "set": ways.nested(place(step), {**chosen, **dict.fromkeys(left, "?")}),
                        **({"form": ways.nested(place(step), {**chosen, **form})} if form else {}),
                        "liked": liked(proxy, name), "tested": tested(proxy, name), "retryable": False}, doc, {}
    import whole_edit
    for step in expanded["steps"]:
        if not isinstance(step, dict) or not isinstance(step.get("id"), str):
            continue
        if repaint.needs_method(step):
            return {"ok": False, "code": "choose_method", "step": step["id"],
                    "error": f"{step['id']}: set `method` on this masked {step['kind']} step ({', '.join(repaint.METHODS)}). "
                             "Prompt words never choose the method. No job was made.",
                    "field": "method", "choices": dict(repaint.METHODS),
                    "set": ways.nested(place(step), {"method": "?"}), "retryable": False}, doc, {}
        if question := whole_edit.needs_operation(step):
            return {"ok": False, "code": "choose_operation", "step": step["id"],
                    **question, "set": ways.nested(place(step), question["set"]), "retryable": False}, doc, {}
    lines, changes = {}, {}
    if find and any(isinstance(step, dict) and (own_model.uses_picture_model(step) or own_model._whole_edit(step))
                    for step in expanded["steps"]):
        expanded = copy.deepcopy(expanded)
        lines, unknown, changes = own_model.apply(expanded["steps"], find, lambda kind: cfg.group(f"defaults.{kind}."))
        if lines:
            doc = expanded
        if unknown:
            step, work, why = unknown[0]
            answer = ask({**cfg.group(f"defaults.{step['kind']}."), **step}, [(item, what) for item, what, _ in unknown],
                         f"no model is named and the picture's own cannot be taken ({why})", work)
            if answer:
                return answer, doc, lines
    for step in _open(expanded["steps"], repairs=True):
        changed = changes.get(step["id"])
        if step["id"] in lines and not changed:
            continue
        name = _name(step)
        check_step = step
        if step.get("use_tuned_profile") is True:
            check_step = dict(step)
            profiles.apply_tuned_overlay(check_step)
        if name and (left := missing(check_step)):
            if check:
                check(copy.deepcopy(expanded))
            chosen = {key: step[key] for key in ("engine", "model", "variant", "checkpoint") if key in step}
            form = settings_form(step, name, left)
            return {"ok": False, "code": "choose_settings", "step": step["id"], "kind": step["kind"],
                    "error": f"{step['id']}: {name} is named, still to set: {', '.join(left)}. No job was made. Other values than "
                             "the liked ones run too." + (" `form` shows how a job writes them, with values from the liked ranges." if form else ""),
                    "set": ways.nested(place(step), {**chosen, **dict.fromkeys(left, "?")}),
                    **({"form": ways.nested(place(step), {**chosen, **form})} if form else {}),
                    **({"not_transferred": changed} if changed else {}),
                    "liked": liked(step, name), "tested": tested(step, name), **guide(step), "retryable": False}, doc, lines
    return None, doc, lines


def notes(doc):
    """Plan's lines for named models: values outside the liked range, and what a job of explicit steps leaves open."""
    import steer
    expanded, found = steer.expand(doc), []
    for step in _open(expanded["steps"]):
        name = _name(step)
        if not named(step) or not name or step.get("look"):
            continue
        if left := missing(step):
            found.append(f"{step['id']}: {', '.join(left)} not named, so {name} runs with its set values ({_values(step, name)}). "
                         f"./art route image lists the ranges of liked pictures.")
        if line := outside(step):
            found.append(line)
        takes_here = repair_families.PICTURES.get(profiles.metadata(name)["family"], {}).get("takes", ())
        cfg = step.get("cfg", 1)
        if "guidance" in takes_here and type(cfg) in (int, float) and cfg > 1:
            found.append(f"{step['id']}: cfg {cfg:g} is the real cfg of {name}, which doubles the time. What other programs call cfg "
                         "for this model is guidance.")
        if step.get("negative") and cfg == 1 and repair_families.PICTURES.get(profiles.metadata(name)["family"], {}).get("zero_negative"):
            found.append(f"{step['id']}: {name} does not read negative at cfg 1. Say in the prompt what should be there.")
    return found
