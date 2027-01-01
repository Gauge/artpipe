import json
from pathlib import Path
import re

import layer_answers
import layer_fill_model
import layer_people
import layer_signs
import layer_steps
import layer_stops
import layer_things
import seam_option

PICK = re.compile(r"(?:whole|tight)_[12](?:_own)?(?:_tight_join)?(?:_draft_base)?|alone_[1-4]|seen|apart|joined|ask")
COVER_PICK = re.compile(r"alone_[1-9]\d*|seen")


def _dropped_by(changes):
    """Names removed or renamed away by `changes`."""
    gone = set()
    for c in changes or ():
        if not isinstance(c, dict):
            continue
        if "drop" in c:
            d = c["drop"]
            gone.update([d] if isinstance(d, str) else [n for n in d if isinstance(n, str)] if isinstance(d, list) else ())
        elif isinstance(c.get("join"), list):
            gone.update(n for n in c["join"] if isinstance(n, str) and n != c.get("name"))
        elif isinstance(c.get("split"), str):
            into = c.get("into") or ()
            if c["split"] not in (into if isinstance(into, list) else ()):
                gone.add(c["split"])
        elif isinstance(c.get("set"), str) and isinstance(c.get("name"), str) and c["name"] != c["set"]:
            gone.add(c["set"])
    return gone


def resumed_settings(step, path):
    """Make a saved round's effective settings available to validation and resource planning."""
    if path is None or not Path(path).is_file():
        return step
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("resume needs a readable round file from steps/rounds") from exc
    from layer_saves import names_only, readable
    saved = readable(doc, Path(path).name)
    merged = layer_steps.inherit_round_settings(step, layer_answers.settings(path, saved.get("settings") or {}))
    standing = {p["name"] for p in names_only(saved)["tree"].get("parts") or ()}
    standing |= layer_people._spoken_of(step.get("changes")) | {e.get("name") for e in step.get("elements") or () if isinstance(e, dict) and e.get("name")}
    standing -= _dropped_by(step.get("changes"))
    return layer_answers.drop_missing(merged, step, standing)


def inputs(step):
    """Yield path locations inside shadow_layers so @step chaining and $slot bindings resolve."""
    shadow_layers = step.get("shadow_layers")
    if isinstance(shadow_layers, dict):
        for key in shadow_layers:
            if isinstance(shadow_layers[key], str):
                yield shadow_layers, key, "layerset"
    for owner, key in seam_option.files(step):
        yield owner, key, "input"
    for owner, key in layer_steps.change_mask_paths(step.get("changes")):
        yield owner, key, "input"
    for row in step.get("cover_takes") or ():
        if isinstance(row, dict) and isinstance(row.get("image"), str):
            yield row, "image", "input"


def _shadow_only(step):
    return bool(step.get("layerset") and step.get("shadow_layers") and not step.get("redo") and not step.get("input"))


def _lift_pair(step):
    return bool(step.get("behind") or step.get("mask") or step.get("layer"))


def _completes(step):
    """A lifted garment is completed beneath what lies over it: that takes the finder and the edit model."""
    return _lift_pair(step) and bool(step.get("over"))


def draws_covers(step):
    from layer_cover_choices import picked

    pick = picked(step)
    return not (pick == "seen" or isinstance(pick, dict) and set(pick.values()) == {"seen"})


def _pair_is_pixel_art(step):
    """True when a pair lift will skip the neural matte (explicit `pixel_art=True` or measured grid art)."""
    if step.get("pixel_art") is True:
        return True
    if step.get("pixel_art") is False:
        return False
    inp = step.get("input")
    if isinstance(inp, str) and inp and not inp.startswith("@"):
        p = Path(inp)
        if not p.is_file():
            alt = Path(__file__).resolve().parents[4] / inp
            p = alt if alt.is_file() else p
        if p.is_file():
            try:
                import numpy as np
                from PIL import Image
                import layer_fill_flat_pixel

                with Image.open(p) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                return layer_fill_flat_pixel.detect_fill_style(arr)["style_mode"] == "pixel_art"
            except Exception:
                return False
    return False


def _needs_finder(step):
    if _lift_pair(step):
        return _completes(step) and draws_covers(step)
    return not (layer_steps.in_rounds(step) and step.get("look") is False and not _adds(step) and (step.get("tree") or step.get("resume") or step.get("redo")))


def missing_model_groups(step):
    """The chosen fill's model where it is not installed, with the other ways by name; run stops on it."""
    if _shadow_only(step) or _lift_pair(step) and (not _completes(step) or not draws_covers(step) or step.get("cover_takes") and not step.get("drafts")):
        return []
    return layer_steps.not_here(step, "fill")


def weights(step, locks):
    return [] if _shadow_only(step) else layer_steps.weights(step, "fill", locks)


def licence(step):
    if _shadow_only(step):
        return {}
    if _lift_pair(step) and (not _completes(step) or not draws_covers(step)):
        return {} if _pair_is_pixel_art(step) else {"cutout": {"engine": "feynobg", "license": "Apache-2.0"}}
    facts = layer_steps.licences(step)
    if _completes(step) and not _pair_is_pixel_art(step):
        facts["cover_edge"] = {"engine": "vitmatte_base", **layer_steps.LICENCES["edge"]["vitmatte_base"]}
    return facts


def needs(step):
    if _shadow_only(step):
        return {"group": "cpu"}
    if _lift_pair(step) and (not _completes(step) or not draws_covers(step)):
        return {"group": "cpu"} if _pair_is_pixel_art(step) else {"group": "cuda"}
    if _lift_pair(step) and step.get("cover_takes") and not step.get("drafts"):
        return {"group": "cuda"}
    found = layer_steps.fill_needs(step, "fill")
    return {**found, "group": "cuda"} if found.get("group") == "cpu" and _needs_finder(step) else found


def vram_mib(step):
    if _shadow_only(step):
        return 0
    if _lift_pair(step) and not _completes(step):
        return 0 if _pair_is_pixel_art(step) else 2500
    return None


def ram_mib(step):
    if _shadow_only(step):
        return 2048
    if _lift_pair(step) and not _completes(step):
        return 2048 if _pair_is_pixel_art(step) else 4096
    return None


def _mends_joints(step):
    """Joint-only mends on resume (`layer_things.mended`), which need no finder and change no rounds."""
    import layer_things

    return bool(step.get("resume") and layer_things.mended(step.get("elements")))


def _adds(step):
    """Things named or corrected in the middle of the rounds (`layer_added`), excluding joint-only mends."""
    return bool(step.get("resume") and ((step.get("elements") and not _mends_joints(step)) or step.get("changes")))


def _split(step):
    """Checks of the fields that belong to the rounds."""
    if step.get("seam") is not None:
        seam_option.check(step["seam"])
    sl = step.get("shadow_layers")
    if sl is not None:
        if not isinstance(sl, dict) or not sl or any(
                not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
                for k, v in sl.items()):
            raise ValueError('shadow_layers must be a non-empty object mapping thing names to layershadow layerset.json paths')
    if step.get("redo") is not None:
        asks = step["redo"]
        if not step.get("layerset"):
            raise ValueError("redo needs layerset: the layerset.json whose layers are painted again")
        if not isinstance(asks, list) or not asks or not all(isinstance(a, dict) and isinstance(a.get("name"), str) for a in asks):
            raise ValueError('redo must be a list like [{"name": "rock", "say": "one flat boulder"}]')
    elif sl is not None and step.get("layerset"):
        pass
    elif not step.get("input"):
        raise ValueError("layerise needs input, or a layerset with redo or shadow_layers")
    if step.get("resume") and (more := [k for k in ("tree", "rounds", "redo") if step.get(k) is not None]):
        raise ValueError(f"resume goes on with what was found and planned, so leave out {', '.join(more)}. New things go into elements, corrections into changes")
    if step.get("resume") and step.get("give_to") and _adds(step):
        raise ValueError("give_to answers the numbers of the sheet as it was. Give it first, then resume the new checkpoint with elements or changes")
    if (moves := step.get("give_to")) is not None:
        if not step.get("resume"):
            raise ValueError("give_to needs resume of the round that wrote the numbered paint sheet")
        moves = [moves] if isinstance(moves, dict) else moves
        if not isinstance(moves, list) or not moves or not all(
                isinstance(m, dict) and type(m.get("piece")) is int and m["piece"] > 0
                and len(m) == 2 and isinstance(m.get("to", m.get("name")), str) and m.get("to", m.get("name")).strip() for m in moves):
            raise ValueError('give_to uses numbered paint and a still-standing layer or a new name, for example {"piece": 3, "to": "basket"} or {"piece": 3, "name": "ladle"}')
    if (whose := step.get("whose")) is not None:
        if not step.get("resume"):
            raise ValueError("whose answers the numbers on the sheet of a stop, so give resume with it")
        if not isinstance(whose, dict) or not whose or not all(re.fullmatch(r"S?[1-9]\d*", str(k)) and isinstance(v, str) and v.strip() for k, v in whose.items()):
            raise ValueError('whose gives each number on the sheets its owner, for example {"S1": "woman", "S2": "ground", "4": "hut"}')
        if _adds(step) and any(str(k).isdecimal() for k in whose):
            raise ValueError("whose answers the numbered pieces of the sheet as it was. Give it first, then resume the new checkpoint with elements or changes")
    if step.get("openings", "auto") not in ("auto", "ask"):
        raise ValueError("openings is auto or ask")
    if step.get("review_rounds") and (step.get("redo") or _shadow_only(step)):
        raise ValueError("review_rounds needs a new round or a saved round to resume")
    if step.get("only") and not step.get("resume"):
        if not step.get("elements") or step.get("tree") or step.get("source_prompt") or step.get("redo") or _shadow_only(step):
            raise ValueError("only needs elements and a new search. For a supplied tree, set only in layerfind.")
    if (picks := step.get("picks")) is not None and not (isinstance(picks, list) and picks and all(
            isinstance(p, dict) and isinstance(p.get("round"), int) and p["round"] > 0 and isinstance(p.get("thing"), str) and PICK.fullmatch(str(p.get("take"))) for p in picks)):
        raise ValueError(f'picks must be a list like [{{"round": 1, "thing": "rock_1", "take": "tight_2"}}], take a shown candidate ID such as whole_1 or whole_1_draft_base; alone_1 to alone_4 or seen for a held thing itself; apart or joined for a place T')
    if any("whose" in p for p in picks or ()):
        raise ValueError('Put whose beside picks in the layerise step, for example "whose": {"S1": "ground"}.')
    if any(not (p.get("sheet") is None or isinstance(p["sheet"], str) and re.fullmatch(r"[0-9a-f]{8}", p["sheet"])) for p in picks or ()):
        raise ValueError("sheet in picks is the sign printed on the sheet of that thing, 8 letters and digits, such as 1f3a90c2")
    layer_steps.require_pick_sheets(step)
    if any("shade" in p and not (isinstance(p["shade"], str) and p["shade"].strip() or isinstance(p["shade"], list) and p["shade"] and all(
            isinstance(s, dict) and s.keys() <= {"at", "of", "mark"} and isinstance(s.get("mark", ""), str) and isinstance(s.get("of"), str) and s["of"].strip()
            and (s.get("at") is None or isinstance(s["at"], list) and len(s["at"]) == 4 and all(type(v) is int and v >= 0 for v in s["at"])) for s in p["shade"]))
           for p in picks or ()):
        raise ValueError('shade in picks is the name of the thing whose the shade is, or of the ground, or for several places a list like [{"at": [40, 300, 220, 360], "of": "woman"}]')
    for name, said in (step["parts"].items() if isinstance(step.get("parts"), dict) else ()):
        if layer_people.described(said):
            layer_people.check_body(name, said)
    if (parts := step.get("parts")) is not None and not (isinstance(parts, dict) and parts and all(
            said == "whole" or layer_people.described(said) or isinstance(said, dict) and isinstance(said.get("motion"), dict) and set(said) <= {"motion", "joint", "on"} or isinstance(said, dict) and said and all(
                a in ("stay", layer_answers.ASK) or isinstance(a, dict) and a and set(a) <= layer_people.FIELDS and (a.get("joint") is None or isinstance(a["joint"], list) and len(a["joint"]) == 2
                    and all(type(v) in (int, float) for v in a["joint"])) and all(isinstance(a.get(k, ""), str) for k in ("with", "sheet", "behind"))
                and a.get("front", "part") in ("part", "rest") and all(type(a.get(k, 1)) is int and a.get(k, 1) >= 0 for k in ("take", "seed")) and ("take" not in a or "sheet" in a)
                and (a.get("whole") is None or isinstance(a["whole"], dict) and set(a["whole"]) == {"take", "sheet"} and type(a["whole"]["take"]) is int)
                for a in said.values())
            for said in parts.values())):
        raise ValueError('parts says how a person comes apart, by the names on the sheet of parts: {"woman": "whole"} or {"woman": {"arm_left": "stay", "hand_right": {"with": "lower_arm_right"}, "lower_leg_left": {"joint": [412, 630], "front": "rest"}, "arm_right": {"take": 2, "sheet": "1f3a90c2"}}}, with front as part or rest, seed for a new drawing and behind for what is beneath in words, or for a lid or wheel {"lid": {"motion": {...}, "joint": [x, y], "on": "box"}} with motion as in tree.json')
    if (again := step.get("again")) is not None and not (isinstance(again, list) and again and all(
            isinstance(p, dict) and type(p.get("round")) is int and p["round"] > 0 and isinstance(p.get("thing"), str) and p.keys() <= {"round", "thing", "say", "seed"}
            and isinstance(p.get("say") or "", str) and (p.get("seed") is None or type(p["seed"]) is int and p["seed"] >= 0) for p in again)):
        raise ValueError('again must be a list like [{"round": 2, "thing": "woman", "say": "the bare plaster wall and the bench go on"}], with say, seed or both')
    if step.get("changes") is not None:
        import layer_tree

        layer_tree.check_changes(step["changes"], allow_paths=True)


def _known_parts(step, path, had=None):
    """What `parts` says is held against the saved round and the sheets of its run: persons, parts and drawings that are not there stop the plan."""
    import layer_rounds
    import layer_saves

    saved = layer_saves.readable(json.loads(path.read_text(encoding="utf-8")), path.name)
    rows = {p["name"]: p for p in layer_saves.names_only(saved)["tree"].get("parts") or ()}
    if step.get("look", saved["settings"].get("look", True)) is False:
        raise ValueError('parts takes a person apart, which needs look: give "look": true too')
    new = layer_people._spoken_of(step.get("changes")) | {e.get("name") for e in step.get("elements") or () if isinstance(e, dict)}
    persons = [n for n in rows if layer_rounds._person(rows[n], rows)]
    file, drawn = path.parents[2] / "report.json", path.parents[1] / "people"
    sheets = (json.loads(file.read_text(encoding="utf-8")).get("people") or {}) if file.is_file() else {}
    signs = {d.parent.name.removeprefix("behind_"): [r["take"] for r in json.loads(d.read_text(encoding="utf-8"))] for d in sorted(drawn.glob("behind_*/drafts.json"))}
    pending = bool(layer_saves.remaining_rounds(saved))
    carried = (had or {}).get("parts") or {}
    for name, said in step["parts"].items():
        if name in new:
            continue
        if name not in rows:
            raise ValueError(f"parts: there is no {name!r} in {path.name}. The persons there are {', '.join(persons) or 'none'}, the things {', '.join(n for n in rows if n not in persons) or 'none'}")
        if not isinstance(said, dict) or layer_people.described(said) or name not in persons and name not in sheets:
            continue
        there = [r["part"] for r in (sheets.get(name) or {}).get("parts") or ()]
        for part, answer in said.items():
            if there and part not in there:
                raise ValueError(f"parts: {name} has no part {part!r}. On its sheet are {', '.join(there)}")
            answer = answer if isinstance(answer, dict) else {}
            if there and answer.get("with") and answer["with"] not in (*there, "trunk"):
                raise ValueError(f"parts: {part} of {name} cannot go with {answer['with']!r}. On its sheet are trunk, {', '.join(there)}")
            carried_part = carried.get(name, {}).get(part) if isinstance(carried.get(name), dict) else None
            for sub, pick in ((None, answer), ("whole", answer.get("whole") or {})):
                if pick.get("take") is None:
                    continue
                if pending and not signs and isinstance(carried_part, dict):
                    prior_pick = carried_part.get("whole") if sub == "whole" else carried_part
                    if isinstance(prior_pick, dict) and prior_pick.get("sheet") == pick.get("sheet") and prior_pick.get("take") == pick.get("take"):
                        continue
                if pick["sheet"] not in signs:
                    raise ValueError(f"parts: {part} of {name}: that run has no sheet {pick['sheet']}. Its sheets are {', '.join(signs) or 'none, nothing was drawn beneath a part'}")
                if pick["take"] not in signs[pick["sheet"]]:
                    raise ValueError(f"parts: {part} of {name}: sheet {pick['sheet']} has no drawing {pick['take']}, only {', '.join(map(str, signs[pick['sheet']]))}")


def validate_tree_changes(step, resolve):
    """Check the actual names, masks and canvas at plan time when the tree or pair files are already on disk."""
    if _lift_pair(step):
        name = str(step.get("layer") or "lifted").strip()
        src_p = resolve(step["input"]) if step.get("input") else None
        beh_p = resolve(step["behind"]) if step.get("behind") else None
        msk_p = resolve(step["mask"]) if step.get("mask") else None
        ls_p = resolve(step["layerset"]) if step.get("layerset") else None
        if msk_p is not None and step.get("over"):
            from PIL import Image
            import layer_cover_choices
            import layer_garment

            with Image.open(msk_p) as mask:
                facts = layer_garment.removal_facts(msk_p, (mask.height, mask.width))
            covers, _ = layer_garment.lies_over(step["over"], facts, name)
            pick = layer_cover_choices.picked(step)
            if isinstance(pick, dict) and covers and all(mask is not None for _, mask in covers):
                layer_cover_choices.require_places(pick, layer_cover_choices.source_places(covers, facts["outline"]))
        if step.get("cover_takes"):
            from PIL import Image

            sizes = set()
            for take in step["cover_takes"]:
                if path := resolve(take["image"]):
                    with Image.open(path) as image:
                        sizes.add(image.size)
            if len(sizes) > 1:
                raise ValueError("cover_takes needs original choice crops of the same size.")
        if src_p is not None and beh_p is not None and msk_p is not None:
            layer_steps.check_lift_pair(src_p, beh_p, msk_p, name, layerset_path=ls_p)
        elif ls_p is not None:
            import layerset

            ls_ref = Path(ls_p)
            if ls_ref.is_dir():
                ls_ref = ls_ref / "layerset.json"
            prior_ls = layerset.load(ls_ref)
            existing = set(prior_ls.names())
            if isinstance(prior_ls.tree, dict):
                existing.update(p["name"] for p in (prior_ls.tree.get("parts") or ()) if isinstance(p, dict) and p.get("name"))
            if name in existing:
                raise ValueError(f"Layer name {name!r} is already taken in the layer set; choose a different layer name.")
        return
    if step.get("resume") and (path := resolve(step["resume"])) and Path(path).is_file():
        saved, had = _saved(path)
        layer_answers.refuse_late(step, had, saved["round"], path, layer_answers.beside(path).get("drawn") or {})
        if step.get("whose"):
            layer_stops.with_owners(step, path, had)
        if step.get("parts"):
            _known_parts(step, Path(path), had=had)
        if step.get("picks"):
            from layer_saves import names_only
            known = {layer_answers.GROUND} | {p["name"] for p in names_only(saved)["tree"].get("parts") or ()}
            known |= layer_people._spoken_of(step.get("changes")) | {e.get("name") for e in step.get("elements") or () if isinstance(e, dict) and e.get("name")}
            known -= _dropped_by(step.get("changes"))
            for p in step["picks"]:
                if p.get("round", 0) > saved["round"] and (owners := layer_answers._shade_owners(p.get("shade"))):
                    if missing := sorted(owners - known):
                        raise ValueError(f"shade: {', '.join(repr(n) for n in missing)} does not stand in {Path(path).name}. Known names: {', '.join(sorted(known))}")
    if (_adds(step) or _mends_joints(step)) and (path := resolve(step["resume"])) and Path(path).is_file():
        import layer_added
        import layer_saves

        saved = layer_saves.readable(json.loads(Path(path).read_text(encoding="utf-8")), Path(path).name)
        state = layer_saves.names_only(saved)
        if _mends_joints(step):
            layer_things.hang_anew(step["elements"], state["tree"])
            return
        layer_added.refuse(state, path, step.get("elements"), step.get("changes"))
        if step.get("changes") and all(resolve(owner[key]) is not None for owner, key in layer_steps.change_mask_paths(step["changes"])):
            layer_added.tried(state, step["changes"], resolve)
        return
    if step.get("changes") and step.get("tree") and (path := resolve(step["tree"])):
        rows, tree = layer_steps.proposal(path)
        if all(resolve(owner[key]) is not None for owner, key in layer_steps.change_mask_paths(step["changes"])):
            layer_steps.apply_round_changes(tree, rows, step["changes"], resolve)


def validate(step):
    if _lift_pair(step):
        if not (step.get("input") and step.get("behind") and step.get("mask")):
            raise ValueError("Lifting a removed thing needs input (before), behind (accepted after), and mask (the candidate's -removed.png or removed.png).")
        if step.get("layer") is not None:
            if not isinstance(step["layer"], str) or not step["layer"].strip() or step["layer"].strip() == "background":
                raise ValueError("Layer name 'background' is reserved; choose another non-empty name.")
        for key in ("profile", "tree", "changes", "rounds", "redo", "source_prompt", "resume", "again", "shadow_layers", "only", "review_rounds", "whole_held", "give_to", "whose", "elements", "parts"):
            if step.get(key) not in (None, False):
                raise ValueError(f"{key} cannot be combined with behind and mask")
        over, picks = step.get("over"), step.get("picks")
        if over is not None and not (isinstance(over, list) and all(isinstance(o, int) and not isinstance(o, bool) or isinstance(o, str) and o.strip() for o in over)):
            raise ValueError('over is a list of what lies over the garment, by the numbers of the removal\'s sheet or in words, for example [2, 3, "coat lapels"]')
        if step.get("edit_model") is not None:
            if not over:
                raise ValueError("edit_model on a single lift needs over")
            layer_steps.shared_fill_spec(step["edit_model"])
        if step.get("drafts") is not None:
            import removal_drafts

            if not over:
                raise ValueError("drafts on a single lift needs over")
            removal_drafts.check(step, removals=[str(step.get("layer") or "lifted").strip()])
        if (takes := step.get("cover_takes")) is not None:
            import removal_drafts

            if not over or not isinstance(takes, list) or not takes or not all(
                isinstance(t, dict) and t.keys() <= {"image", "edit_model", "seed"}
                and isinstance(t.get("image"), str) and t["image"].strip()
                and isinstance(t.get("edit_model"), str) and t["edit_model"].strip()
                and (t.get("seed") is None or type(t["seed"]) is int and t["seed"] >= 0)
                for t in takes
            ):
                raise ValueError('cover_takes needs over and a list such as [{"image": "@RUN:l/steps/choice/coat-alone_1.png", "edit_model": "klein-4b"}]')
            for take in takes:
                removal_drafts.canonical(take["edit_model"])
        if (pieces := step.get("pieces")) is not None and not (isinstance(pieces, dict) and isinstance(pieces.get("sheet"), str) and len(pieces) > 1
                                                                and all(re.fullmatch(r"N\d+", str(k)) and v in ("take", "drop") for k, v in pieces.items() if k != "sheet")):
            raise ValueError('pieces answers the numbers of questions/pieces.png and names the sign printed on that sheet, for example {"sheet": "1f3a90c2", "N1": "drop", "N3": "take"}')
        if picks is not None and not (over and isinstance(picks, list) and picks and all(
                isinstance(p, dict) and isinstance(p.get("thing"), str) and p["thing"].strip() == str(step.get("layer") or "lifted").strip()
                and ((p.get("places") is None and COVER_PICK.fullmatch(str(p.get("take"))))
                     or ("take" not in p and isinstance(p.get("places"), dict) and p["places"]
                         and all(re.fullmatch(r"P[1-9]\d*", str(place)) and COVER_PICK.fullmatch(str(take)) for place, take in p["places"].items())))
                for p in picks)):
            raise ValueError('picks with over names the layer and takes one drawing for all places or one per place, e.g. [{"round": 1, "thing": "coat", "places": {"P1": "alone_2", "P2": "seen"}}]')
        if picks is not None and (len(picks) > 1 or picks[0].get("round", 1) != 1):
            raise ValueError("A single lift has one round, 1, and takes one picks entry for the lifted layer.")
        if picks:
            import layer_cover_choices
            import layer_held
            import removal_drafts

            saved = len(step.get("cover_takes") or ())
            drafts = len(removal_drafts.asks(step)) if step.get("drafts") else 0
            count = layer_held.DRAWINGS * drafts + saved if drafts or saved else 2 * layer_held.DRAWINGS
            layer_cover_choices.require_drawings(layer_cover_choices.picked(step), (f"alone_{i}" for i in range(1, count + 1)))
        layer_steps.check_formats(step.get("formats"))
        return
    if given := [key for key in ("over", "pieces", "drafts", "cover_takes") if step.get(key) is not None]:
        raise ValueError(f"{' and '.join(given)} belongs to a lifted removal: give it with input, behind and mask. In a run of rounds name the garment beneath a thing in that element.")
    layer_steps.carried_requests(step.get("elements"))
    layer_things.check(step.get("elements"), check_drivers=not step.get("resume"))
    layer_signs.check_over(step.get("elements"))
    if layer_steps.in_rounds(step):
        if step.get("fill") not in layer_steps.ROUND_FILLS:
            raise ValueError(f"fill {step['fill']} works only with profile coarse or rig. Without a profile the picture goes in rounds, "
                             "painted with auto, source, klein or cpu")
        _split(step)
    elif not step.get("input"):
        raise ValueError("layerise needs input")
    else:
        for key in ("tree", "changes", "rounds", "redo", "layerset", "source_prompt", "resume", "picks", "again", "shadow_layers", "only", "review_rounds", "whole_held", "give_to", "whose", "parts"):
            if step.get(key) not in (None, False):
                raise ValueError(f"{key} needs the rounds: leave profile out")
    if step.get("edit_model") and not layer_steps.in_rounds(step):
        raise ValueError("edit_model needs the rounds: leave profile out")
    if step.get("edit_model") is not None:
        layer_steps.shared_fill_spec(step["edit_model"])
    layer_steps.check_fill(step, "fill")
    layer_steps.check_formats(step.get("formats"))


def outputs(step):
    files = layer_steps.export_outputs(layer_steps.layerise_formats(step.get("formats")), step.get("verify"))
    files.update({leaf: rule for leaf, rule in layer_steps.set_extras().items() if leaf not in files})
    if layer_steps.in_rounds(step) or _lift_pair(step):
        files["questions"] = {"type": "directory", "deliver": True, "optional": True}
    if layer_steps.in_rounds(step):
        files["people"] = {"type": "directory", "deliver": True, "optional": True}
        files["openings"] = {"type": "directory", "deliver": True, "optional": True}
    return files


def engines():
    """Registered fill engines, listed beside the manifest's built-ins."""
    return layer_fill_model.engine_rows()


def field_hints():
    return {"fill": "auto | source | klein | cpu"}


def route():
    return {"required": ["input"]}


def _saved(path):
    """(a saved round, its settings with all that was said since)."""
    from layer_saves import readable

    doc = readable(json.loads(Path(path).read_text(encoding="utf-8")), Path(path).name)
    return doc, layer_answers.settings(path, doc.get("settings") or {})


def _estimate(step, resolve=None):
    """Rounds, edits and card time in words, from the tree where it already lies on disk."""
    import layer_rounds

    if resolve is None:
        from paths import code_root, runtime_home

        def resolve(name):
            return next((r / name for r in (code_root, runtime_home) if (r / name).is_file()), None)
    budget = step.get("rounds") or layer_rounds.ROUNDS
    if step.get("redo"):
        return f"Paints {len(step['redo'])} layers again: two to {layer_steps.ROUND_PASSES} edits each, of about {layer_rounds.SECONDS} s."
    if step.get("resume") and (at := resolve(step["resume"])):
        from layer_saves import remaining_rounds

        saved = json.loads(Path(at).read_text(encoding="utf-8"))
        pending = remaining_rounds(saved)
        told = f"{len(pending)} {'round' if len(pending) == 1 else 'rounds'} left after round {saved['round']}" + (f": {_round_names(pending)}." if pending else ".")
        warn = []
        bes = layer_answers.beside(at, notes=warn)
        drawn, had = bes.get("drawn") or {}, layer_answers.settings(at, saved.get("settings") or {})
        if warn:
            told += " " + " ".join(warn)
        if reseed := layer_answers.reseeded(step, had):
            told += " " + layer_answers.told_reseeded(drawn, reseed, saved["round"], cpu=layer_steps.named_engine(step, "fill") == "cpu")
        elif drawn and (others := layer_answers.changed(step, had)):
            told += " " + layer_answers.told_anew(drawn, others, saved["round"])
        if _adds(step):
            told += " What you add or correct is looked for in the emptied picture first" + (", and nothing is drawn before you have seen its sheet." if step.get("review_rounds") else " and comes into the rounds that follow.")
            return told + (" The rounds and stops are counted anew with it." if step.get("review_rounds") else "")
        return told + _stops(step, at=at)
    at = resolve(step["tree"]) if step.get("tree") else None
    fallback = (f"At most {budget} rounds, each with four edits for each of up to three large things and two for each group of small ones: {2 * layer_rounds.SECONDS} to "
                f"{layer_steps.ROUND_PASSES * budget * layer_rounds.SECONDS} s of card time. With a finished proposal or checkpoint the plan can count the rounds.")
    if step.get("review_rounds"):
        fallback += " It stops at least once in each round for your picks. How many stops there are and what each shows is said as soon as the things are found."
    if at is None:
        return fallback
    rows, tree = layer_steps.proposal(at)
    if step.get("changes"):
        if any(resolve(owner[key]) is None for owner, key in layer_steps.change_mask_paths(step["changes"])):
            return fallback
        tree, rows, _ = layer_steps.apply_round_changes(tree, rows, step["changes"], resolve)
        rows = [r for r in rows if r.get("mask") is not None]
    layer_things.hang(step.get("elements"), rows, tree)
    plan = layer_rounds.plan(rows, tree, budget)
    more = f" {len(plan['slivers'])} covers get no round of their own; what they hide is continued from what shows." if plan["slivers"] else ""
    count = len(plan["rounds"])
    schedule = f"{count} {'round' if count == 1 else 'rounds'}"
    if count:
        schedule += ": " + _round_names(plan["rounds"])
    work = "CPU fill; no drafts." if step.get("fill") == "cpu" else f"{plan['edits']} edits, about {plan['seconds']} s of card time."
    return f"{schedule}. {work}{more}{_stops(step, (plan, rows, tree))}"


def _stops(step, found=None, at=None):
    """The stops for the caller's picks that are to be expected, in words. `found`: (plan, rows, tree), or from the saved round `at`."""
    import layer_rounds
    import layer_saves

    if not step.get("review_rounds") or step.get("fill") == "cpu":
        return ""
    done, settled = 0, set()
    if at is not None:
        got = layer_saves.some_of(at, "todo", "left", "tree")
        found, done = (got["todo"], got["left"], got["tree"]), int(Path(at).stem)
        settled = {p["thing"] for p in step.get("picks") or () if p["round"] == done + 1 and layer_answers.drawing(p)}
    return " " + layer_stops.to_come(layer_rounds.stops(*found, done, settled))


def _round_names(rounds):
    return "; ".join(", ".join(r[:6]) + (f" and {len(r) - 6} more" if len(r) > 6 else "") for r in rounds)


def plan_notes(step, resolve=None):
    """The initial search and the later search at a hand both use SAM 3. Pose only helps the latter."""
    if _shadow_only(step):
        return [f"Attaches movable shadow layers beside resting shadows for {', '.join(step['shadow_layers'])} on CPU using finished layershadow results."]
    if _lift_pair(step):
        name = (step.get("layer") or "lifted").strip()
        action = "without SAM 3 or an edit model."
        if step.get("cover_takes") and not step.get("drafts"):
            action = "and compares the saved cover drafts without drawing new ones."
        elif _completes(step):
            import removal_drafts

            models = removal_drafts.models(step)
            labels = ", ".join(layer_steps.shared_fill_spec(model)["label"] for model in models)
            action = f"and completes it beneath what lies over it with {labels}."
        notes = [f"Lifts {name!r} from input and behind through layer_rounds.lift using mask, {action}"]
        if resolve is not None:
            src_p = resolve(step["input"]) if step.get("input") else None
            beh_p = resolve(step["behind"]) if step.get("behind") else None
            msk_p = resolve(step["mask"]) if step.get("mask") else None
            ls_p = resolve(step["layerset"]) if step.get("layerset") else None
            if src_p is not None and beh_p is not None and msk_p is not None:
                try:
                    _, _, _, _, pair_notes = layer_steps.check_lift_pair(src_p, beh_p, msk_p, name, layerset_path=ls_p)
                    notes.extend(pair_notes)
                except ValueError:
                    pass
        return notes
    import refpose
    import segment
    import ways

    drawn = layer_steps.fill_plan_summary(step, "fill")
    told = [layer_fill_model.SOURCE_ALIAS_NOTE] if step.get("fill") == "source" else []
    if _needs_finder(step):
        try:
            segment.find_sam3_weights()
            segment.find_sam3_code()
        except FileNotFoundError as exc:
            return [*told, ways.left_out(step, f"The SAM 3 finder of elements and held and worn things ({exc})",
                                         "layerise cannot start", "./art install --component sam3"), drawn]
    if layer_steps.in_rounds(step):
        return [*told, _estimate(step, resolve), drawn]
    if gone := refpose.lacking():
        return [*told, ways.left_out(step, f"The optional DWPose hand and arm finder ({gone[0]})",
                                     "held and worn things may stay in the scene when a figure moves", gone[1]), drawn]
    return [*told, drawn]
