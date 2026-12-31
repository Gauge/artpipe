import layer_signs
import layer_steps

PLACES = {"left", "right", "top", "bottom", "front", "middle", "centre"}


def validate(step):
    if step.get("engine") == "ming":
        import layer_ming

        if any(step.get(k) for k in ("parts", "profile", "apart", "take", "review_rest", "name_pieces",
                                     "vision", "source_prompt", "only", "tiles")):
            raise ValueError("Ming takes ordered elements or a saved proposal; use sam3 for word searches")
        within = step.get("within")
        if within and any(step.get(k) for k in ("elements", "takes_from", "subject")):
            raise ValueError("within keeps the saved source outline and parts; give only the answer")
        if not within:
            layer_ming.parts(step.get("elements"))
        if step.get("takes_from") and step.get("subject"):
            raise ValueError("takes_from already includes the source outline")
        if not within and any(step.get(k) for k in ("rename", "give_to")):
            raise ValueError("rename and give_to need within, the proposal you looked at")
        if any(not isinstance(v, str) or not v.strip() for v in (step.get("rename") or {}).values()):
            raise ValueError("rename maps old names to new names")
        if any(v not in layer_ming.TAKES for v in (step.get("pick") or {}).values()):
            raise ValueError("pick maps a part name to A or B")
        for move in step.get("give_to") or ():
            if not isinstance(move, dict) or bool(move.get("to")) == bool(move.get("name")) or move.get("moves_with"):
                raise ValueError("Ming give_to takes one target to or a new name")
            if move.get("parent") is not None and (not move.get("name") or not isinstance(move["parent"], str)):
                raise ValueError("Ming give_to parent names the carrier of a new part")
            if move.get("piece") is not None and (type(move["piece"]) is not int or move["piece"] <= 0):
                raise ValueError("Ming's numbered places use a positive integer piece")
        return
    if any(step.get(k) for k in ("takes_from", "subject", "pick", "rename")):
        raise ValueError("takes_from, subject, pick and rename need engine=ming")
    elements = step.get("elements")
    if elements is not None and (
        not isinstance(elements, list) or not elements or not all(_named(e) for e in elements)
    ):
        raise ValueError('elements must be a non-empty list of names or {"say", "name", "role"}')
    apart = step.get("apart")
    if apart is not None:
        if not isinstance(apart, dict) or not apart or not all(
                isinstance(words, list) and all(_named(w) and (isinstance(w, str) or w.get("say")) for w in words) for words in apart.values()):
            raise ValueError('apart must name things with a list of words for their parts: {"windmill": ["cap", "hub"]}; the list may be empty, a word may be {"say", "role"}')
        if "auto" in apart:
            raise ValueError("apart names the things you want to look at again; look_again in find.json of the first search proposes some, with reasons")
        if step.get("parts") or step.get("profile"):
            raise ValueError("apart takes a proposal apart; leave out parts and profile")
    take = step.get("take")
    if take is not None:
        if not isinstance(take, list) or not take or not all(isinstance(t, str) for t in take):
            raise ValueError('take must list offers of an earlier proposal by their ids: ["S1", "J2"]')
        if not step.get("within") or step.get("parts") or step.get("profile"):
            raise ValueError("take needs within, the earlier proposal whose offers it takes, and no parts or profile")
    give_to = step.get("give_to")
    if give_to is not None:
        moves = [give_to] if isinstance(give_to, dict) else give_to
        if not isinstance(moves, list) or not moves or not all(isinstance(m, dict) for m in moves):
            raise ValueError('give_to must be a move dict or non-empty list of dicts: [{"piece": "L18", "to": "keeper_collar"}]')
        for m in moves:
            if any(k in m and (not isinstance(m[k], str) or not m[k].strip()) for k in ("to", "name", "moves_with")):
                raise ValueError("to, name and moves_with must name a part or layer")
            if m.get("to"):
                if "name" in m or "moves_with" in m:
                    raise ValueError("give_to merges with to, or creates a layer with name or moves_with")
                if not any(m.get(k) is not None for k in ("piece", "point", "points", "box", "boxes", "mask")):
                    raise ValueError("give_to needs a piece, point, box or mask")
            elif not ((m.get("name") or m.get("moves_with")) and type(m.get("piece")) is int and m["piece"] > 0
                      and not set(m) - {"name", "moves_with", "piece"}):
                raise ValueError("to create a layer, give its rest piece number and name or moves_with")
        if not step.get("within") or step.get("parts") or step.get("profile"):
            raise ValueError("give_to needs within, an earlier proposal; leave out parts and profile")
    naming = step.get("name_pieces")
    review = step.get("review_rest")
    if naming is not None:
        if not isinstance(naming, list) or not naming or any(
                not isinstance(n, dict) or set(n) != {"piece", "words"} or type(n["piece"]) is not int
                or n["piece"] <= 0 or not isinstance(n["words"], list) or not n["words"]
                or any(not isinstance(w, str) or not w.strip() for w in n["words"]) for n in naming):
            raise ValueError('name_pieces takes [{"piece": 3, "words": ["head", "scarf"]}]')
        if len({n["piece"] for n in naming}) != len(naming):
            raise ValueError("name each rest piece once per call")
    if review or naming or give_to:
        if not step.get("within") or any(step.get(k) for k in ("apart", "take", "parts", "profile", "vision")):
            raise ValueError("rest review needs within and no apart, take, parts, profile or vision")
        if sum(bool(x) for x in (review, naming, give_to)) != 1:
            raise ValueError("use one of review_rest, name_pieces or give_to per proposal")
    whole = not (step.get("parts") or step.get("profile") or step.get("within"))
    for field in ("small_size", "small_count"):
        if step.get(field) is not None and not whole:
            raise ValueError(f"{field} applies only to a whole-picture search; leave it out with within, parts or profile")
    ss, sc = step.get("small_size"), step.get("small_count")
    if ss is not None and (isinstance(ss, bool) or not isinstance(ss, (int, float)) or not 0 <= ss <= .2):
        raise ValueError("small_size must be 0 to 0.2 of the picture's longer side")
    if sc is not None and (isinstance(sc, bool) or not isinstance(sc, int) or sc < 0):
        raise ValueError("small_count must be an integer 0 or more")
    layer_signs.check_over(elements)
    for e in elements or ():
        if isinstance(e, dict) and e.get("place") and not set(str(e["place"]).lower().split()) & PLACES:
            raise ValueError(f"place must hold one of {', '.join(sorted(PLACES))}; for any other spot give its box as at")
        if isinstance(e, dict) and e.get("at") is not None:
            at = e["at"]
            if (not isinstance(at, (list, tuple)) or len(at) != 4
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in at)
                    or at[2] <= at[0] or at[3] <= at[1]):
                raise ValueError("at must be [x0, y0, x1, y1] in pixels with x1 > x0 and y1 > y0")
    if step.get("within") and not step.get("parts") and not apart and not take and not give_to and not review and not naming:
        raise ValueError("within needs apart (things to take apart), take (offers to follow), give_to (pieces to reassign) or parts (part names to find inside its elements)")
    if step.get("parts") is not None:
        import part_split
        if not step.get("within"):
            raise ValueError("parts needs within: an elements.json from layerfind")
        part_split.part_specs(step["parts"])
    if step.get("only"):
        if not whole:
            raise ValueError("only searches the whole picture for your elements; leave out profile, parts and within")
        if not elements:
            raise ValueError("only needs elements: the names to look for")
        if step.get("vision") or step.get("source_prompt"):
            raise ValueError("only looks for your elements alone; leave out vision and source_prompt, or name what they say as elements")
    for field, off in (("shadows", False), ("fallback", "off")):
        if whole and step.get(field) == off:
            raise ValueError(f"{field} works only with profile; leave it out for a search of the whole picture")
    if step.get("instances") is False and whole:
        raise ValueError("instances false needs profile: without it several things of one word always become one row each")
    if step.get("fallback") not in (None, "auto", "off"):
        raise ValueError("fallback must be auto or off")


def _named(entry):
    """A name, or an object that says what to look for."""
    if isinstance(entry, dict):
        entry = entry.get("say") or entry.get("prompt") or entry.get("name")
    return isinstance(entry, str) and bool(entry.strip())


def inputs(step):
    moves = step.get("give_to") or ()
    for move in [moves] if isinstance(moves, dict) else moves:
        if isinstance(move, dict) and isinstance(move.get("mask"), str):
            yield move, "mask", "input"


def needs(step):
    if step.get("engine") == "ming":
        return {"group": "comfy/minglayer"} if _draws(step) else {}
    return {} if (step.get("take") or step.get("give_to") or step.get("review_rest")) and step.get("within") and not step.get("apart") else {"group": "cuda"}


def _draws(step):
    return step.get("engine") == "ming" and not (step.get("within") or step.get("takes_from"))


def cache_bypass(step):
    if step.get("engine") == "ming" and not _draws(step):
        return "Ming reads mask rasters beside the saved proposal."


def vram_mib(step):
    if step.get("engine") != "ming":
        from segment import SAM3_VRAM_MIB
        return SAM3_VRAM_MIB
    from layer_splitter import card_plan
    return card_plan(16)["vram_mib"] if _draws(step) else 0


def ram_mib(step):
    if step.get("engine") == "ming":
        from layer_splitter import card_plan
        return card_plan(16)["ram_mib"] if _draws(step) else 4096
    from segment import SAM3_RAM_MIB

    return SAM3_RAM_MIB


def licence(step):
    if step.get("engine") == "ming":
        from layer_splitter import LICENCE
        return {"split": LICENCE}
    return layer_steps.licences(step)


def weights(step, locks):
    from layer_splitter import COMPONENT_GROUP
    return [row for row in locks if row["group"] == COMPONENT_GROUP] if _draws(step) else []


LOAD, IMAGE, REST = (3, 20), (.25, 2), (5, 60)      # seconds: one model load, one image with up to 8 words, depth and owners on the processor


def images(step):
    """(fewest, most) pictures the segmenter is asked about, each with up to 8 words, and how often it is loaded."""
    import layer_discover

    low = high = loads = 0
    if not step.get("within"):
        words = layer_discover.asked(step.get("elements"), None, step.get("source_prompt"), step.get("only"))
        more = layer_discover.MAX_NOUNS if step.get("vision") else 0
        things = sum(w["role"] not in ("scene", "shadow", "reflection") for w in words)
        low, high = (-(-(len(words)+n)//8) + (4*-(-(things+n)//8) if step.get("tiles") else 0) for n in (0, more))
        loads = 1 + bool(step.get("tiles"))
    if apart := step.get("apart"):              # each thing alone and in four tiles; a caller's word is also asked as part of its thing
        for words in apart.values():
            low += 5*-(-(len(words)+min(len(layer_discover.PARTS), len(layer_discover.BODY)))//8)
            high += 5*-(-(2*len(words)+max(len(layer_discover.PARTS), len(layer_discover.BODY)))//8)
        loads += -(-len(apart)//layer_discover.AT_ONCE)
    return low, high, loads


def plan_notes(step):
    """How much the segmenter is asked, before it is."""
    if step.get("engine") == "ming":
        if not _draws(step):
            return ["Reads saved outlines and revises ownership on the processor."]
        import layer_ming

        added = layer_ming.with_background(layer_ming.parts(step["elements"]))[1]
        return ["Ming will propose visible figure or compound parts in two takes.",
                *([f"No entry is marked as the background, so `{added}` is drawn as the last one."] if added else [])]
    if step.get("parts") or step.get("profile"):
        return []
    low, high, _ = images(step)
    if not high:
        return ["sends no picture to the segmenter"]
    more = " for each thing named in apart that is there once" if step.get("apart") else ""
    return [f"sends {low if low == high else f'{low} to {high}'} pictures of up to 8 words to the segmenter{more}"]


def seconds(step):
    """(low, high) of the whole step on a 16 GB card without the wait for it. 60 to 240 images took 1.2 to 1.8 s each on a
    busy machine, loads included; whole pictures of about 70 images took 28 to 52 s in all on a quiet one. The parts of figures are the older, shorter search."""
    if step.get("engine") == "ming":
        return (90, 360) if _draws(step) else (1, 25)
    if step.get("parts") or step.get("profile"):
        return 11, 72
    low, high, loads = images(step)
    return tuple(round(loads*load + n*image + rest) for n, load, image, rest in zip((low, high), LOAD, IMAGE, REST))


def outputs(step):
    """A picture without doubts has no question crops to write; depth.png is written when the input file is present."""
    result = {
        "elements.json": {"type": "layerelements", "deliver": True},
        "masks": {"type": "directory", "deliver": True},
        "find.json": {"type": "json", "deliver": True},
        "preview.png": {"type": "image", "deliver": True},
        "questions": {"type": "directory", "deliver": True, "optional": True},
        "offers": {"type": "directory", "deliver": True, "optional": True},
        "depth.png": {"type": "image", "deliver": True, "optional": True},
    }
    if step.get("parts") or step.get("profile"):
        result["tree.json"] = {"type": "json", "deliver": True, "optional": True}
    if step.get("engine") == "ming":
        result.update({name: {"type": typ, "deliver": True} for name, typ in (
            ("takes.json", "json"), ("takes.npz", "file"), ("take-A.png", "image"), ("take-B.png", "image"))})
    return result


def route():
    return {"required": ["input"], "input_hint": "Use the picture to take apart for $picture. Use engine=ming for visible parts of a figure or compound thing. "
            "Use the words finder for named regions and scenes going through rounds."}
