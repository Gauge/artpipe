"""Keep local matte and direct engine dependencies separate from the ComfyUI profile."""

from model_records import lock_rows

import cutout
import cutout_opinion
import cutout_places
import soft_matte

DEPRECATED = {"matting": "Use engine ('birefnet', 'birefnet_matting', 'birefnet_dynamic', 'lucida', 'ben2', 'feynobg', 'pixelmatte', 'flat', 'backdrop', 'alpha')."}


def field_hints():
    from registry import PLUGINS

    colours = PLUGINS["cutout"]["options"]["backdrop_colour"]["enum"]
    return {
        "backdrop_colour": "Choose " + ", ".join(colours) + ". Hex values belong in spill.",
        "despill": "true, false, strands, rims on a follow-up engine=alpha step (with hard_alpha=true it takes a pale rim off in whole cells), or cells with hard_alpha=true",
    }


_WEIGHT_GROUPS = {
    "feynobg": {"FeyNobg", "nobg"},
    "pixelmatte": {"pixelmatte"},
    "birefnet_matting": {"birefnet_matting"},
    "birefnet_dynamic": {"birefnet_dynamic"},
    "lucida": {"lucida"},
    "ben2": {"ben2"},
}


def uses_profile(step):
    return cutout.resolve_engine(step) == "birefnet" and step.get("device") != "cpu"


def backdrop_draws(step):
    return cutout.resolve_engine(step) == "backdrop" and not step.get("backdrop_drafts")


def backdrop_refines(step):
    return cutout.resolve_engine(step) == "backdrop" and not step.get("hard_alpha") and step.get("backdrop_edge") != "draft"


def find_step(step):
    """The finder's own step for the things a named cutout names."""
    subject = {key: step[key] for key in ("things", "without", "within") if step.get(key) is not None}
    return {"kind": "segment", "input": step["input"], "parts": {"subject": subject}, "device": step.get("device", "auto")}


NAMED = ("things", "without", "within")
# A named cutout settles these itself. Everything else is asked of a finished cutout, in a follow-up engine=alpha step.
NAMED_LATER = ("places", "correction", "corrections", "spill", "refine", "edge_radius", "resolution", "first_matte", "lines", "soft_matte")


def validate(step):
    eng = cutout.resolve_engine(step)
    if eng == "named":
        from capabilities.segment import plan as segment_plan

        if not step.get("things"):
            raise ValueError('engine=named needs things: a list with everything that belongs to the cutout, such as ["ship", "anchor"]')
        segment_plan.validate(find_step(step))
        if step.get("despill") is False:
            raise ValueError("engine=named handles edge colours itself. Leave despill out.")
        if step.get("clean_haze") is False:
            raise ValueError("engine=named handles edge haze itself. Leave clean_haze out.")
        if late := [key for key in NAMED_LATER if step.get(key)]:
            raise ValueError(f"Set {', '.join(late)} on a follow-up engine=alpha step of the named cutout.")
        if step.get("second_opinion") not in (None, "off"):
            raise ValueError("A named cutout already compares an outline with a matte, so leave second_opinion out.")
    elif own := [key for key in NAMED if step.get(key)]:
        raise ValueError(f"{', '.join(own)} needs engine=named, which finds each thing by its name. Leave engine out or set it so.")
    soft_matte.validate(step)
    backdrop_options = {"subject", "omit", "backdrop_drafts", "backdrop_colour", "backdrop_edge", "draft_pick"}
    if eng == "backdrop":
        if backdrop_draws(step) and not (step.get("subject") or "").strip():
            raise ValueError("engine=backdrop requires subject in words")
        count = len(step["backdrop_drafts"]) if "backdrop_drafts" in step else 2
        if count not in (1, 2) or (step.get("draft_pick") or 1) > count:
            raise ValueError("Supply one or two backdrop drafts and choose an available draft_pick")
        if step.get("clean_haze") is False or step.get("radius", 2) != 2:
            raise ValueError("For a backdrop rim use backdrop_edge, which fits its band from the draft scale.")
        if step.get("places") or step.get("correction") or step.get("corrections"):
            raise ValueError("Apply places and corrections to the chosen cutout in a follow-up engine=alpha step")
        if step.get("second_opinion") not in (None, "off") and not cutout_opinion.external(step):
            raise ValueError("For backdrop, second_opinion must be a finished cutout of the original.")
        if step.get("resolution") or step.get("refine") or step.get("edge_radius") or step.get("spill"):
            raise ValueError("For engine=backdrop choose backdrop_edge=source or backdrop_edge=draft")
    elif backdrop_options.intersection(key for key, value in step.items() if value is not None):
        raise ValueError("Backdrop draft options require engine=backdrop")
    if not uses_profile(step) and step.get("model", "cutout") != "cutout":
        raise ValueError("Custom cutout profiles require engine=birefnet through ComfyUI, without device=cpu")
    if not uses_profile(step) and (own := cutout.comfy_settings(step)):
        raise ValueError(f"{' and '.join(own)} requires engine=birefnet through ComfyUI, without device=cpu")
    if step.get("first_matte") and eng != "pixelmatte":
        raise ValueError("first_matte requires engine=pixelmatte")
    opinion = cutout_opinion.engine_for(step, eng)
    if opinion in {eng, step.get("first_matte") or ("feynobg" if eng == "pixelmatte" else None)} and opinion:
        raise ValueError("second_opinion must use a different model from the main matte and its first_matte")
    if eng == "alpha" and opinion and not step.get("opinion_source"):
        raise ValueError("An imported alpha needs opinion_source for a second matte")
    if step.get("opinion_source") and eng != "alpha":
        raise ValueError("opinion_source is only for engine=alpha")
    if cutout_opinion.external(step) and eng not in {"alpha", "backdrop"}:
        raise ValueError("Compare a saved second cutout in a follow-up engine=alpha step")
    numbered, named = cutout_places.answers(step.get("places"))
    if step.get("hard_alpha") and (step.get("despill") == "strands" or any(o.get("despill") == "strands" for o in named)):
        raise ValueError("Despill 'strands' requires a soft matte, so turn hard_alpha off.")
    if step.get("despill") in ("strands", "cells", "rims") and step.get("spill"):
        raise ValueError(f"Choose either despill={step['despill']!r} or a known backing in spill.")
    if cutout_places.asks_rims(step.get("despill"), named):
        if eng != "alpha":
            raise ValueError("Despill 'rims' works on a finished cutout: use it on a follow-up engine=alpha step.")
        if step.get("despill") in ("strands", "cells") or any(o.get("despill") in (True, "strands") for o in named):
            raise ValueError("Beside despill 'rims' a place takes despill 'rims' to work there or false to be left out. Answer other despill places in another step.")
    if step.get("lines") and (eng != "alpha" or step.get("hard_alpha")):
        raise ValueError("lines='ink' works on a finished soft cutout: use it on a follow-up engine=alpha step without hard_alpha.")
    if step.get("despill") == "cells" and not step.get("hard_alpha"):
        raise ValueError("Despill 'cells' needs hard_alpha=true.")
    if eng == "alpha" and (numbered or named):
        if opinion:
            raise ValueError("Generate the second matte first, then answer places in a separate alpha step.")
        ignored = [field for field in ("correction", "corrections", "spill", "refine", "edge_radius") if step.get(field)]
        if ignored or step.get("radius", 2) != 2 or step.get("clean_haze") is False:
            raise ValueError("Apply stroke, spill, radius, edge or haze settings in a separate step before answering places.")
    if named and eng != "alpha":
        raise ValueError("Caller-named places go on a follow-up engine=alpha cutout")
    res = step.get("resolution")
    if res is not None:
        if eng in cutout.CPU_ENGINES:
            raise ValueError(f"resolution applies to model engines, not engine={eng!r}")
        if res % 32 != 0:
            raise ValueError("resolution must be a multiple of 32 between 256 and 4096")


def needs(step):
    eng = cutout.resolve_engine(step)
    result = {}
    packages = ["PIL"]
    if eng == "named":
        return {"group": "cpu" if step.get("device") == "cpu" else "cuda", "cacheable": False, "nodes": [],
                "packages": ["PIL", "numpy", "scipy", "cv2", "transformers", "torch", "torchvision", "safetensors"]}
    opinion = cutout_opinion.engine_for(step, eng)
    find_places, repairs = cutout_places.uses_models(step)
    if eng == "backdrop":
        refines = backdrop_refines(step) or repairs
        group = "cuda" if refines and step.get("device") != "cpu" else "cpu"
        if backdrop_draws(step):
            group = "comfy/klein"
        packages.extend(["numpy", "scipy", "cv2"])
        if refines:
            packages.extend(["transformers", "torch", "torchvision", "safetensors"])
        return {"group": group, "cacheable": False, "nodes": [], "packages": packages}
    if not uses_profile(step):
        group = "cuda" if (eng in cutout.MODEL_ENGINES or opinion or find_places or repairs) and step.get("device") != "cpu" else "cpu"
        result.update(group=group, nodes=[])
        packages.extend(["numpy", "scipy", "cv2"])
        if eng in cutout.MODEL_ENGINES:
            packages.extend(["transformers", "torch", "torchvision", "safetensors"])
    if opinion or find_places or repairs or step.get("rim_walk"):
        packages.extend(["numpy", "scipy", "cv2"])
    if opinion or find_places or repairs:
        packages.extend(["transformers", "torch", "torchvision", "safetensors"])
    if step.get("refine"):
        packages.extend(["numpy", "scipy"])
    if soft_matte.enabled(step) or step.get("despill") or step.get("hard_alpha") or step.get("places"):
        packages.extend(["numpy", "cv2"])
    dedup = list(dict.fromkeys(packages))
    if len(dedup) > 1:
        result.update(cacheable=False, packages=dedup)
    elif uses_profile(step):
        result["packages"] = ["PIL", "numpy", "scipy"]
    return result


def preflight(step):
    if backdrop_draws(step):
        import cutout_backdrop
        from comfy_graphs import _preflight_path
        from visual import visual

        dummy = cutout_backdrop.draft_step(step["input"], step["subject"], step.get("omit"),
                                           step.get("backdrop_colour", "magenta"), step.get("seed", 42))
        return visual(dummy, None, _preflight_path, lambda graph: graph)
    if uses_profile(step):
        from comfy_graphs import _preflight_path
        from visual import visual

        return visual(step, None, _preflight_path, lambda graph: graph)
    return None


def inputs(step):
    if cutout_opinion.external(step):
        yield step, "second_opinion", "input"


def outputs(step):
    extra = {}
    if cutout.resolve_engine(step) == "named":
        extra["finder"] = {"type": "directory", "deliver": False}
    if cutout.resolve_engine(step) == "backdrop":
        extra["backdrop-preview.png"] = {"type": "image", "deliver": False}
        for i in range(1, len(step.get("backdrop_drafts") or (1, 2)) + 1):
            extra[f"draft-{i}.png"] = {"type": "image", "deliver": False, "optional": backdrop_draws(step)}
            extra[f"cutout-{i}.png"] = {"type": "image", "deliver": True, "optional": backdrop_draws(step)}
    if step.get("rim_walk"):
        from cutout_review import PAGES, WHOLE

        extra.update({name: {"type": "image", "deliver": False, "optional": True} for name in (WHOLE, *PAGES)})
    return {
        **extra,
        **{name: {"type": "mask", "deliver": False, "optional": True} for name in (cutout_places.MASKS, cutout_places.MATTE, cutout_places.SETTLED, cutout_places.NUMBERS)},
        **soft_matte.outputs(step),
        "pockets-preview.png": {"type": "image", "deliver": False, "optional": True},
        "despill-preview.png": {"type": "image", "deliver": False, "optional": True},
        "offers-masks.png": {"type": "mask", "deliver": False, "optional": True},
        "places-source.png": {"type": "image", "deliver": False, "optional": True},
        "places-other.png": {"type": "mask", "deliver": False, "optional": True},
        "rims-before.png": {"type": "image", "deliver": False, "optional": True},
        "rims-done.png": {"type": "mask", "deliver": False, "optional": True},
    }


def weights(step, locks):
    eng = cutout.resolve_engine(step)
    rows = lock_rows("tools/artpipe/capabilities/cutout/matte.lock.json")
    groups = set() if uses_profile(step) else set(_WEIGHT_GROUPS.get(eng, ()))
    if eng == "named":
        import named_cut

        groups |= set().union(*(_WEIGHT_GROUPS[one] for one in named_cut.MATTES))
    if eng == "pixelmatte":
        groups |= _WEIGHT_GROUPS[step.get("first_matte") or cutout.FIRST_MATTES[0]]
    if opinion := cutout_opinion.engine_for(step, eng):
        groups |= _WEIGHT_GROUPS[opinion]
    _, named = cutout_places.answers(step.get("places"))
    if step.get("refine") or step.get("despill") in ("strands", "rims") or any(o.get("despill") in ("strands", "rims") for o in named):
        groups.update({"pymatting", "numba", "llvmlite"})
    files = [r for r in rows if r["group"] in groups]
    if backdrop_draws(step):
        import model_profiles

        files.extend(model_profiles.weight_rows({"klein": model_profiles.metadata("klein")}, locks))
    if eng == "birefnet" and step.get("device") == "cpu":
        import model_profiles
        files.extend(model_profiles.weight_rows({"cutout": model_profiles.metadata("cutout")}, locks))
    find_places, repairs = cutout_places.uses_models(step)
    if eng == "named":
        find_places = repairs = True
    if find_places:
        from capabilities.segment import plan as segment_plan

        files.extend(segment_plan.weights({"engine": "sam3"}, locks))
    if repairs or backdrop_refines(step):
        files.extend(lock_rows("tools/artpipe/capabilities/layeredge/matte.lock.json"))
    return files


def plan_notes(step, resolve):
    """Validate source-bound values whenever the original exists at plan time."""
    _, named = cutout_places.answers(step.get("places"))
    saved = step.get("backdrop_drafts")
    if not (named or saved):
        return []
    source = resolve(step["input"]) if step.get("input") else None
    if source is None:
        return []
    if named:
        from PIL import Image

        with Image.open(source) as im:
            size = im.size[::-1] if im.getexif().get(274) in (5, 6, 7, 8) else im.size
        cutout_places.validate_bounds(named, size)
    if saved:
        import cutout_backdrop

        tag = cutout_backdrop.source_tag(cutout_backdrop.read_rgba(source))
        for value in saved:
            if path := resolve(value):
                cutout_backdrop.check_draft(path, tag)
    return []


def licence(step):
    from layer_steps import LICENCES

    engine = cutout.resolve_engine(step)
    finds, refits = cutout_places.uses_models(step)
    finds, refits = finds or engine == "named", refits or engine == "named"
    result = {}
    if finds:
        from capabilities.segment import plan as segment_plan

        rows = segment_plan.weights({"engine": "sam3"}, lock_rows("tools/artpipe/capabilities/segment/install.lock.json"))
        result["find"] = {"engine": "sam3", **LICENCES["find"]["sam3"]}
        if rows:
            result["find"]["license"] = rows[0]["license"]
    if refits or backdrop_refines(step):
        result["edge"] = {"engine": "vitmatte_base", **LICENCES["edge"]["vitmatte_base"]}
    if backdrop_draws(step):
        result["draft"] = {"engine": "klein", "license": "Apache-2.0", "commercial_use": "yes"}
    if (opinion := cutout_opinion.engine_for(step, engine)) is not None:
        facts = cutout.ENGINES[opinion]
        result["second_opinion"] = {key: facts[key] for key in ("license", "commercial_use", "commercial_outputs")}
    return result


def install_options():
    return [
        {"engine": "birefnet"},
        {"engine": "birefnet_matting"},
        {"engine": "birefnet_dynamic"},
        {"engine": "pixelmatte"},
        {"engine": "lucida"},
        {"engine": "ben2"},
        {"refine": True},
        {"engine": "alpha", "despill": "strands"},
        {"engine": "backdrop", "subject": "subject"},
        {"engine": "named", "things": ["subject"]},
        {"engine": "alpha", "places": [{"drop": "foreign object"}]},
        {"engine": "feynobg", "second_opinion": "auto"},
    ]
