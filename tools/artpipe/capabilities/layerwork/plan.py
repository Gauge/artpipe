import math

import layer_work
import removal_drafts
import seam_option

DRAWS = {"apart": "ming", "clear": "ming", "whole": "klein", "hidden": "klein", "under": "klein"}
CARD_FINDERS = ("creature",)


DRAFTED = ("whole", "hidden", "under")          # the work that takes something away and draws what then shows


STAGES = {"whole": ("regions", "drafts", "outline"), "hidden": ("drafts",), "under": ("drafts",)}
AFTER = {"regions": ("pick", "places", "include", "exclude", "openings"), "drafts": ("pick", "places", "include", "exclude", "openings")}


def models(step):
    """The models that draw the removals of this work, in the caller's order."""
    return removal_drafts.models(step) if draws(step) == "klein" else []


def _check_drafts(step):
    do = step.get("do")
    given = [key for key in removal_drafts.FIELDS if step.get(key) is not None]
    if step.get("redraw") is not None:
        if do not in DRAFTED:
            raise ValueError("`redraw` goes with do=whole, hidden or under and `emptied`.")
        if step.get("cover_preview") or step.get("behind"):
            raise ValueError("`redraw` draws, so leave out cover_preview and behind.")
        removal_drafts.check({**step, "kind": "layerwork"})
        return
    if do not in DRAFTED and given:
        raise ValueError(f"`{'`, `'.join(given)}` goes with do=whole, under or hidden, where a draft takes something away.")
    if do not in DRAFTED:
        return
    names = ()
    if do == "under":
        from joint_under import removal_names

        cover = None if step.get("joint_kind") == "divided" else step.get("cover_say") or step.get("say")
        names = removal_names(cover, step.get("behind_say") if not step.get("behind") else None, step.get("behind_parts"), step.get("opening_say"))
        if given and not names:
            raise ValueError(f"`{'`, `'.join(given)}` needs a draft to draw: say with behind_say, cover_say, behind_parts or opening_say what is taken away.")
    elif do == "whole" and all(isinstance(c, str) or isinstance(c, dict) and (c.get("name") or c.get("layer")) for c in step.get("covers") or ()):
        leave = set(step.get("leave_covers") or ())
        names = [c if isinstance(c, str) else c.get("name") or c["layer"] for c in step.get("covers") or ()]
        names = [n for n in names if n not in leave]
        if len(names) < 2:
            names = ()              # the order may add covers that were not named: the run says so before it draws
    removal_drafts.check(step, removals=names)


def _check_stages(step):
    do, stop = step.get("do"), step.get("stop_at")
    if stop:
        if stop not in STAGES.get(do, ()):
            raise ValueError(f"stop_at={stop} goes with do={' or do='.join(k for k, v in STAGES.items() if stop in v)}.")
        if step.get("behind") or step.get("cover_preview") or step.get("mask"):
            raise ValueError("stop_at goes without behind, mask and cover_preview, which need no such stage.")
        if step.get("emptied") and stop != "outline" and not (step.get("redraw") and stop == "drafts"):
            raise ValueError(f"The drafts in emptied are already drawn, so stop_at={stop} has nothing to do.")
        if later := [k for k in AFTER.get(stop, ()) if step.get(k)]:
            raise ValueError(f"`{'`, `'.join(later)}` comes after the drafts. Leave it out with stop_at={stop} and give it with emptied.")
        if do == "under" and not (step.get("behind_say") or step.get("emptied")):
            raise ValueError("do=under draws drafts to choose from when behind_say says what lies behind the moving part.")
    if step.get("regions") and (do != "whole" or step.get("emptied") or stop == "regions"):
        raise ValueError("`regions` goes with do=whole before its drafts are drawn.")
    if step.get("outline") and (do != "whole" or not step.get("emptied") or stop or step.get("mask")):
        raise ValueError("`outline` goes with do=whole and the drafts it was found on (emptied).")


def _layer_names(source):
    """The names of a set that is there already, written plainly. A set of an earlier step has none yet."""
    import json
    from pathlib import Path

    if not isinstance(source, (str, Path)) or not Path(source).is_file():
        return set()
    return {" ".join(la["name"].casefold().replace("_", " ").split()) for la in json.loads(Path(source).read_text(encoding="utf-8")).get("layers", ())}


def _region_words(step):
    """Whether something named for the drafts has to be found in the picture first."""
    names = _layer_names(step.get("layerset"))
    loose = lambda item: not (isinstance(item, dict) and item.get("mask")) and not (  # noqa: E731
        isinstance(item, (list, tuple)) and len(item) == 4 or isinstance(item, dict) and item.keys() <= {"box", "name"})
    return any(loose(item) and not (isinstance(item, str) and " ".join(item.casefold().replace("_", " ").split()) in names) for k in ("neighbours", "goes_too") for item in step.get(k) or ()) or any(
        isinstance(c, dict) and c.keys() & {"words", "phrases", "box", "boxes", "point", "points"} for c in step.get("covers") or ())


def loads(step):
    """The models this work loads, in their order."""
    if step.get("do") != "whole" or step.get("cover_preview"):
        joint = _joint_mattes(step) if not step.get("stop_at") else ()
        drawn = ["minglayer"] if draws(step) == "ming" else models(step)
        return [*drawn, *(["sam3"] if finds(step) or step.get("do") in CARD_FINDERS else []), *joint]
    stop, drawn = step.get("stop_at"), models(step)
    before = (drawn or stop == "regions") and not (step.get("regions") or step.get("emptied")) and _region_words(step)
    after = finds(step) and stop not in ("regions", "drafts")
    edge = _whole_edge(step)
    return [*(["sam3"] if before else []), *drawn, *(["sam3"] if after else []), *([edge["engine"]] if edge else [])]


def stages(step):
    """[(ending, fields)] of a do=whole that loads several models, one stage per model, or []. The last row is the work itself."""
    if step.get("do") != "whole" or step.get("stop_at") not in (None, "drafts") or not models(step) or step.get("mask") or step.get("redraw"):
        return []
    if step.get("stop_at") and (step.get("regions") or not _region_words(step)):
        return []                                       # one model draws, and there is nothing to find before it
    own = {k: v for k, v in step.items() if k not in ("id", "integrity", "health")}
    early = {k: v for k, v in own.items() if k not in AFTER["drafts"]}
    rows, regions = [], {}
    if not step.get("regions") and _region_words(step):
        rows.append(("regions", {**early, "stop_at": "regions"}))
        regions = {"regions": "@{regions}/work/whole/regions.json"}
    rows.append(("drafts" if not step.get("stop_at") else None, {**early, **regions, "stop_at": "drafts"}))
    if step.get("stop_at"):
        return rows
    late = {k: v for k, v in own.items() if k not in (*removal_drafts.FIELDS, "regions")}
    late["emptied"] = "@{drafts}/work/whole/peel_state.json"
    rows.append(("outline", {**late, "stop_at": "outline"}))
    rows.append((None, {**late, "outline": "@{outline}/work/whole/outline.png"}))
    return rows


def validate(step):
    do = step.get("do")
    if says := layer_work.missing(do):
        raise ValueError(says)
    if do == "give" and not step.get("piece"):
        raise ValueError("do=give needs `piece`: the layerset.json that comes in the place of the layer")
    if do == "back" and not step.get("before"):
        raise ValueError("do=back needs `before`: the layerset.json as it was before the work")
    if do == "apart" and not step.get("into"):
        raise ValueError("do=apart needs `into`: the parts it should come apart into, front to back, in plain words")
    if do == "whole" and step.get("covers"):
        _check_whole_covers(step["covers"], step.get("layerset"))
    if whole_plate(step):
        if not step.get("behind") or not step.get("covers"):
            raise ValueError("Name the covers and give the accepted picture in behind when piece is the set split from it.")
        if step.get("cover_preview"):
            raise ValueError("Use cover_preview on the original set before supplying the accepted piece.")
        if any(step.get(k) for k in ("along", "before", "emptied", "mask", "pick", "places", "include", "exclude",
                                     "openings", "goes_too", "give_to", "neighbours", "stands_on")):
            raise ValueError("Apply outline and removal answers before passing the finished set as piece.")
        if drawing := [k for k in ("regions", *removal_drafts.FIELDS) if step.get(k)]:
            raise ValueError(f"`{'`, `'.join(drawing)}` goes with drafts, and nothing is drawn when piece and behind are given. Leave it out.")
    if do != "gaps" and any(step.get(k) not in (None, False) for k in ("way", "compare", "from_candidates")):
        raise ValueError("`way`, `compare`, and `from_candidates` go with do=gaps only")
    if do != "gaps" and step.get("peeled"):
        raise ValueError("`peeled` goes with do=gaps only")
    if do not in ("gaps", "whole") and any(step.get(k) not in (None, False) for k in ("neighbours", "places", "goes_too")):
        raise ValueError("`neighbours`, `places`, and `goes_too` go with do=gaps or do=whole only")
    if isinstance(places := step.get("places"), dict):
        from cutout import normalize_places, split_places_sheet

        if do != "gaps":
            raise ValueError("Numbered `places` go with do=gaps. do=whole takes a list of {box|mask, candidate}.")
        cleaned, _sheet = split_places_sheet(places)
        if not cleaned:
            raise ValueError('`places` cannot be empty; give numbered places such as {"ALL": "drop"} or leave `places` out.')
        if "other" in normalize_places(cleaned).values():
            raise ValueError("A numbered place takes drop, so that the ground shows, or keep.")
        if given := [k for k in ("way", "compare", "from_candidates", "peeled", "neighbours", "goes_too") if step.get(k)]:
            raise ValueError(f"`{'`, `'.join(given)}` finds openings, and numbered `places` are found already. Leave it out.")
    if do != "whole" and any(step.get(k) is not None for k in ("stands_on", "show_target", "matte")):
        raise ValueError("`stands_on`, `show_target`, and `matte` go with do=whole only")
    _check_drafts(step)
    if step.get("emptied") and do not in DRAFTED:
        raise ValueError("`emptied` goes with do=whole, hidden or under.")
    _check_stages(step)
    if step.get("cover_preview") and do != "whole":
        raise ValueError("cover_preview goes with do=whole only.")
    if step.get("leave_covers") is not None:
        if do != "whole":
            raise ValueError("`leave_covers` goes with do=whole only")
        lc = step["leave_covers"]
        if not isinstance(lc, list) or not all(isinstance(n, str) and n for n in lc):
            raise ValueError("`leave_covers` must be a list of layer names")
    if step.get("behind") and do not in ("gaps", "whole", "under"):
        raise ValueError("`behind` goes with do=gaps, do=whole or do=under.")
    if (seam := step.get("seam")) is not None:
        seam_option.check(seam)
        if do not in ("whole", "under", "hidden") and seam != "auto":
            raise ValueError("`seam` goes with do=whole, under or hidden")
    if do == "under":
        about = step.get("about")
        if about is not None and (not _finite_list(about, (2, 3)) or (len(about) == 3 and about[2] <= 0)):
            raise ValueError("about must be [x, y] or [x, y, half] with a positive half-width.")
        extent = step.get("range")
        if extent is not None and (not _finite_list(extent, (2,)) or extent[0] > extent[1]):
            raise ValueError("range must be [lo, hi] in degrees with lo no greater than hi.")
        if step.get("cover") and step.get("parent") and step["cover"] not in (step.get("layer"), step["parent"]):
            raise ValueError("cover must name either the moving layer or its parent.")

    eyewear_only = ("eyewear", "eyewear_mode", "lens_mask")
    if do != "eyewear" and any(step.get(k) is not None for k in eyewear_only):
        raise ValueError("eyewear, eyewear_mode and lens_mask go with do=eyewear.")
    if do == "eyewear":
        if not step.get("eyewear") or step.get("eyewear_mode") not in ("clear", "dark"):
            raise ValueError("Name the eyewear layer and say clear or dark in eyewear_mode.")
        if step["eyewear_mode"] == "clear" and not step.get("lens_mask"):
            raise ValueError("Clear eyewear needs lens_mask. Give only the lens apertures.")
        if step["eyewear_mode"] == "dark" and step.get("lens_mask"):
            raise ValueError("Dark eyewear stays whole, so leave out lens_mask or say clear in eyewear_mode.")


def _check_whole_covers(covers, source):
    import json
    from pathlib import Path

    names = whole_cover_names(covers)
    if isinstance(source, (str, Path)) and Path(source).is_file():
        data = json.loads(Path(source).read_text(encoding="utf-8"))
        if missing := names - {la["name"] for la in data.get("layers", ())}:
            raise ValueError(f"Name existing cover layers in covers. No layer named {', '.join(sorted(missing))}.")


def whole_cover_names(covers):
    names = []
    for spec in covers:
        if isinstance(spec, str) and spec.strip():
            names.append(spec)
            continue
        if not isinstance(spec, dict) or not (spec.get("layer") or spec.get("layers")):
            raise ValueError("Name a cover layer in each covers entry so its resting correction can follow it.")
        if spec.get("layer"):
            names.append(spec["layer"])
        names.extend(spec.get("layers") or ())
    return set(names)


def inputs(step):
    for owner, key in seam_option.files(step):
        yield owner, key, "mask"
    yield from region_inputs(step)


def region_inputs(step):
    if step.get("do") == "whole":
        keys = ("covers", "neighbours", "goes_too", "include", "exclude", "openings", "places")
        regions = [item for key in keys for item in step.get(key) or ()]
        if isinstance(pick := step.get("pick"), dict):
            regions.extend(pick.get("places") or ())
        for item in regions:
            if isinstance(item, dict) and isinstance(item.get("mask"), str):
                yield item, "mask", "mask"


def _finite_list(values, lengths):
    return (isinstance(values, (list, tuple)) and len(values) in lengths
            and all(type(v) in (int, float) and math.isfinite(v) for v in values))


def whole_plate(step):
    return step.get("do") == "whole" and bool(step.get("piece"))


def cache_bypass(step):
    if whole_plate(step):
        return "Restoring covers reads layer images beside both sets."


def draws(step):
    """The model this work cannot do without, or None."""
    if step.get("do") == "under":
        if any(step.get(k) for k in ("say", "cover_say", "behind_parts", "opening_say")):
            return "klein"
        return "klein" if not step.get("behind") and (step.get("redraw") if step.get("emptied") else step.get("behind_say")) else None
    if step.get("stop_at") == "regions":
        return None
    if step.get("do") == "whole" and (step.get("cover_preview") or step.get("emptied") and not step.get("redraw") or step.get("behind")):
        return None
    if step.get("do") == "hidden" and step.get("emptied") and not step.get("redraw"):
        return None
    return DRAWS.get(step.get("do"))


def _joint_mattes(step):
    prompt = step.get("cover_say") or step.get("say")
    if step.get("do") != "under" or step.get("joint_kind") == "divided" or not prompt or not step.get("cutout_second_look", True):
        return ()
    import cutout

    engines = cutout.select_dual_engines()
    return engines["primary"], engines["secondary"]


def _whole_edge(step):
    if step.get("do") == "whole" and not (whole_plate(step) or any(step.get(k) for k in ("cover_preview", "mask", "stop_at", "pixel_art"))):
        return {"kind": "layeredge", "engine": step.get("matte") or "vitmatte_base"}
    return None


def outputs(step):
    if step.get("cover_preview"):
        return {name: dict(type=kind, deliver=True) for name, kind in
                (("covers_sheet.png", "image"), ("work.json", "json"))}
    if stop := step.get("stop_at"):
        name, kind = {"regions": ("work/whole/regions.json", "json"), "outline": ("work/whole/outline.png", "image"),
                      "drafts": (f"work/{step['do']}/peel_state.json" if step.get("do") != "under" else "work_behind/peel_state.json", "json")}[stop]
        sheet = {"candidates.png": {"type": "image", "deliver": True, "optional": True}} if stop == "drafts" and step.get("do") != "under" else {}
        return {name: {"type": kind, "deliver": True}, **sheet, **(_under_outputs() if step.get("do") == "under" else {})}
    if step.get("do") == "hidden":
        return {"candidates.png": {"type": "image", "deliver": True, "optional": True}}
    if whole_plate(step):
        return {"front-group.png": dict(type="image", deliver=True)}
    if step.get("do") == "whole":
        return {name: {"type": "image", "deliver": True, "optional": True}
                for name in ("candidates.png", "covers_sheet.png", "seam_200.png", "learned_matte.png")}
    return _under_outputs() if step.get("do") == "under" else {}


def _under_outputs():
    return {name: {"type": kind, "deliver": True, "optional": True}
            for name, kind in (("alone.png", "image"), ("ends.png", "image"), ("behind.png", "image"),
                               ("alone_magenta_200.png", "image"), ("turn.png", "image"),
                               ("turn.webp", "image"), ("candidates", "directory"))}


def finds(step):
    """Whether the work calls SAM 3."""
    if step.get("do") == "under":
        return step.get("finder") != "cpu" and not step.get("stop_at") and (bool(step.get("behind") or step.get("behind_say") or step.get("emptied")) or
                                                (step.get("shadow") == "layer" and not step.get("mask")))
    if step.get("do") == "whole":
        if step.get("cover_preview") or step.get("outline") or whole_plate(step):
            return False
        if step.get("stop_at") in ("regions", "drafts"):
            return not (step.get("regions") or step.get("emptied")) and _region_words(step)
        return not step.get("mask") or any(step.get(k) for k in ("include", "exclude", "openings")) or (
            not step.get("emptied") and (any(step.get(k) for k in ("neighbours", "goes_too"))
                                        or any(isinstance(c, dict) and c.keys() & {"words", "phrases", "box", "boxes", "point", "points"}
                                               for c in step.get("covers") or ())))
    return (
        step.get("do") == "shadow" and step.get("finder") != "cpu" and not step.get("mask")
    )


def licence(step):
    if finds(step):
        from layer_steps import LICENCES

        out = {"shadow" if step.get("do") == "shadow" else "find": {"engine": "sam3", **LICENCES["find"]["sam3"]}}
    else:
        out = {}
    if edge := _whole_edge(step):
        from capabilities.layeredge.plan import licence as edge_licence

        out.update(edge_licence(edge))
    if draws(step) == "ming":
        import layer_splitter

        return {"split": layer_splitter.LICENCE}
    if draws(step):
        import model_profiles

        for number, (name, facts) in enumerate(removal_drafts.licences(models(step)).items()):
            out["paint" if not number else f"paint_{number + 1}"] = (
                {"engine": "klein", "license": model_profiles.metadata("klein")["license"]} if name == removal_drafts.DEFAULT else facts)
    return out


def weights(step, locks):
    from model_records import lock_rows

    group = "sam3" if finds(step) else _splitter_group() if draws(step) == "ming" else None
    files = [row for row in locks if row["group"] == group] if group else []
    files.extend(removal_drafts.weights(models(step), locks))
    if (edge := _whole_edge(step)) and edge["engine"] == "vitmatte_base":
        files.extend(row for row in lock_rows("tools/artpipe/capabilities/layeredge/matte.lock.json")
                     if row["group"] == edge["engine"])
    elif edge:
        files.extend(row for row in lock_rows("tools/artpipe/capabilities/cutout/matte.lock.json")
                     if row["group"] == "pixelmatte")
    if mattes := _joint_mattes(step):
        from capabilities.cutout.plan import weights as matte_weights
        first, second = mattes
        files.extend(matte_weights({"engine": second, "first_matte": first}, locks))
        if second != "pixelmatte":
            files.extend(matte_weights({"engine": first}, locks))
    return files


def _splitter_group():
    import layer_splitter

    return layer_splitter.COMPONENT_GROUP


def needs(step):
    if draws(step) == "ming":
        return {"group": "comfy/minglayer"}
    if draws(step):
        import layer_steps

        return {"group": layer_steps.shared_fill_spec(models(step)[0])["broker_group"]}
    if finds(step):
        return {"group": "cuda", "cacheable": False}
    if step.get("do") in CARD_FINDERS:
        return {"group": "cuda"}
    return {}


def vram_mib(step):
    if draws(step) == "klein":
        return removal_drafts.vram_mib(models(step))
    if finds(step) or step.get("do") in CARD_FINDERS:
        from segment import SAM3_VRAM_MIB

        if edge := _whole_edge(step):
            from capabilities.layeredge.plan import vram_mib as edge_vram

            return max(SAM3_VRAM_MIB, edge_vram(edge))
        return SAM3_VRAM_MIB
    if draws(step) == "ming":
        from layer_splitter import card_plan

        return card_plan(16)["vram_mib"]
    return None if draws(step) else 0


def ram_mib(step):
    if edge := _whole_edge(step):
        from capabilities.layeredge.plan import ram_mib as edge_ram
        from segment import SAM3_RAM_MIB

        return max(12288 if draws(step) else SAM3_RAM_MIB, edge_ram(edge))
    if draws(step) == "klein":
        from cutout import RAM_PIXELMATTE_GIB

        return max(12288, int(RAM_PIXELMATTE_GIB * 1024)) if "pixelmatte" in _joint_mattes(step) else 12288
    if finds(step) or step.get("do") in CARD_FINDERS:
        from segment import SAM3_RAM_MIB

        return SAM3_RAM_MIB
    if draws(step) == "ming":
        from layer_splitter import card_plan

        return card_plan(16)["ram_mib"]
    return 2048 if step.get("do") in ("give", "give_to", "back") else 4096


def modes():
    """Available layerwork modes in this installation."""
    return {do: info for do, info in layer_work.mode_status().items() if info["status"] == "available"}


def mode_ways():
    """Dynamic route ways for available modes in PLACES."""
    status = modes()
    rows = []
    # Default example mode (gaps) first, then other available modes.
    for do in sorted(status, key=lambda name: (name != "gaps", name)):
        info = status[do]
        rows.append({"set": {"do": do}, "good": info["summary"]})
        if do == "shadow":
            rows.append({"set": {"do": "shadow", "finder": "cpu"},
                         "good": "lift a plain cast shadow on CPU without SAM 3",
                         "weak": "misses most shadows on busy ground"})
    return rows


def plan_notes(step):
    do, seed = step.get("do"), step.get("seed", 17)
    if whole_plate(step):
        return [f"The accepted set must already show {step['layer']} with the named covers gone.",
                "Restores those covers over the finished set on the CPU."]
    notes = []
    if (engine := draws(step)) == "ming":
        notes.append(f"Uses Ming Layer with seeds {seed} and {seed + 12}.")
    elif engine == "klein":
        import layer_steps

        called = [layer_steps.shared_fill_spec(name)["label"] for name in models(step)]
        notes.append(f"Uses {' and '.join(called)} with seed {seed}.")
        notes.extend(removal_drafts.notes(step))
    if stop := step.get("stop_at"):
        notes.append({"regions": "Stops after SAM 3 found what is named in words around the cover.",
                      "drafts": "Stops at the drafts and leaves the set as it is. Look at them, then give emptied and pick.",
                      "outline": "Stops after SAM 3 found the thing on the chosen draft."}[stop])
    if step.get("cover_preview"):
        notes.append("Shows a CPU cover preview. No draft or masks are generated.")
    elif edge := _whole_edge(step):
        notes.append(f"Uses {'' if step.get('outline') else 'SAM 3 and '}one {edge['engine']} matte on the cover-hidden picture.")
    elif do == "whole" and step.get("mask"):
        notes.append("Reuses the supplied alpha for the whole object.")
    elif finds(step) or do in CARD_FINDERS:
        notes.append("Uses SAM 3 for masks.")
    return notes


def route():
    return {"required": ["layerset", "input", "do", "layer"], "modes": modes()}
