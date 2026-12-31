import layer_fill_model
import layer_steps
import registry
import removal_drafts


def _as_fill(step):
    return step if step.get("kind") == "layerfill" else {**step, "kind": "layerfill"}


def _shared_weights(edit_model, locks):
    name = layer_steps.shared_fill_spec(edit_model)["edit_model"]
    return layer_steps.shared_fill_spec(name)["engine"], removal_drafts.weights([name], locks)


def named_models(step):
    """The models of the drafts where the caller names them, else nothing: the usual one is looked for when a layer needs it."""
    if layer_steps.is_readonly_fill_replay(step) or not removal_drafts.named(step):
        return []
    return removal_drafts.models(step, layer_steps._effective_edit_model(step))


def _budget(edit_model, locks):
    from model_records import vram_baselines

    name, files = _shared_weights(edit_model, locks)
    w_mib = (sum(row.get("bytes", 0) for row in files) + 2**20 - 1) // 2**20
    measured = removal_drafts.vram_mib([name]) or vram_baselines().get(name, {}).get("value") or max(
        (row.get("vram_mib") or 0 for row in files), default=0)
    memory = w_mib + 2048 if w_mib else 8192
    return measured or memory, max(memory, measured)


def classify_resume(step, earlier):
    """Follow a same-job proposal producer during validation: pick-only reserves no GPU; multi-target carries edit_model."""
    if not layer_steps.fill_replay(step):
        return step
    producer = step["proposals"].partition("/")[0]
    if not producer.startswith("@") or ":" in producer:
        return step
    prior = earlier.get(producer[1:], {}).get("step", {})
    if prior.get("kind") == "layerfill" and not isinstance(prior, registry.FillResume) and not layer_steps._uses_shared_fill(prior, "engine"):
        raise ValueError("Saved fill proposals cannot resume from a layerfill step that used a non-shared engine.")

    if isinstance(prior, registry.FillResume):
        remaining = max(0, prior.remaining - 1) if prior.remaining is not None else None
        prior_em = (prior.generator or {}).get("edit_model")
        pending = prior.pending_model
    elif prior.get("kind") == "layerfill":
        n_targets = len(prior.get("layers") or ())
        remaining = max(0, n_targets - 1)
        prior_em = layer_steps._effective_edit_model(prior)
        pending = False
    else:
        remaining, prior_em, pending = None, None, True

    edit_model = step.get("edit_model") or prior_em
    generator = {"kind": "layerfill", "edit_model": edit_model, "seed": step.get("seed", 17)}
    if remaining == 0:
        return registry.FillResume(step, generator, (0, 8192), False, remaining=0)
    from model_registry import load_locks

    budget = _budget(edit_model, load_locks())
    return registry.FillResume(step, generator, budget, pending, remaining=remaining)


def chosen(step):
    if isinstance(step, registry.FillResume) and not layer_steps.is_readonly_fill_replay(step):
        return licence(step)["fill"]["engine"]
    return step.get("engine")


def vram_mib(step):
    if layer_steps.is_readonly_fill_replay(step):
        return 0
    return step.budget[0] if isinstance(step, registry.FillResume) else removal_drafts.vram_mib(named_models(step))


def ram_mib(step):
    return step.budget[1] if isinstance(step, registry.FillResume) else registry.PLUGINS["layerfill"]["resources"]["ram_mib"]


def no_hidden_pixels(step, resolve):
    """A single layer has no layer above it. The guarded fill never calls a drawing engine."""
    import json
    if layer_steps.fill_replay(step):
        return False
    if step.get("engine", "auto") not in ("auto", "shared", "source") or step.get("recipe"):
        return False
    try:
        path = resolve(step["layerset"])
    except (KeyError, ValueError):
        return False
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return False
    except ValueError as exc:
        raise ValueError(f"unreadable layerset {path.name}: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(layers := doc.get("layers"), list):
        raise ValueError(f"unreadable layerset {path.name}: expected a layers list")
    return len(layers) == 1


def missing_model_groups(step):
    """The chosen fill's model where it is not installed, with the other ways by name; run stops on it."""
    missing = layer_steps.fill_plan(step)["missing_step"]
    return () if missing is None else layer_steps.not_here(missing, "engine")


def weights(step, locks):
    missing = layer_steps.fill_plan(step)["missing_step"]
    return [] if missing is None else layer_steps.weights(missing, "engine", locks)


def licence(step):
    out = {"fill": layer_steps.fill_plan(step)["licence"]}
    others = [name for name in named_models(step) if name != out["fill"].get("edit_model")]
    out.update({f"fill_{number}": facts for number, facts in enumerate(removal_drafts.licences(others).values(), 2)})
    return out


def validate(step):
    layer_steps.check_fill(_as_fill(step), "engine")


def needs(step):
    return layer_steps.fill_plan(step)["needs"]


def outputs(step):
    return {
        "layerset.json": {"type": "layerset", "deliver": True},
        "layers": {"type": "directory", "deliver": True},
        "masks": {"type": "directory", "deliver": True},
        "composite.png": {"type": "image", "deliver": True},
        "fill.json": {"type": "json", "deliver": True},
        "choice_sheet.png": {"type": "image", "deliver": True, "optional": True},
        **layer_steps.set_extras(),
    }


def plan_notes(step):
    return layer_steps.fill_plan(step)["notes"]


def engines():
    """Registered fill engines, listed beside the manifest's built-ins."""
    return layer_fill_model.engine_rows()


def route():
    return {"required": ["layerset"]}
