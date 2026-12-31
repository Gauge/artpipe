import layer_steps


def vram_mib(step):
    if step.get("depth", False):
        import layer_depth

        return layer_depth.VRAM_MIB
    return 0


def needs(step):
    return {"group": "cuda"} if step.get("depth", False) else {}


def licence(step):
    return layer_steps.licences(step)


def route():
    return {"required": ['input', 'elements']}


def validate(step):
    import math
    from paths import valid_layer_name

    if "front_group" not in step:
        if not step.get("elements") or step.get("layerset") or step.get("behind") or step.get("front_review") or step.get("places") or step.get("goes_too") or step.get("figure"):
            raise ValueError("Give elements to split the input, or give front_group, behind and layerset to put a group back.")
        return
    if not step.get("behind") or not step.get("layerset"):
        raise ValueError("Front group needs behind (accepted P1) and layerset (the set split from P1).")
    if step.get("elements") or step.get("depth"):
        raise ValueError("Finish splitting and ordering P1 before putting the front group back.")
    if not step["front_group"]:
        raise ValueError("Name at least one front group member.")
    for member in step["front_group"]:
        if not isinstance(member, dict) or set(member) - {"name", "image", "parent", "pivot", "round_root", "root_under", "elbow", "forearm", "bend"}:
            raise ValueError("A front member has name, image, optional parent, pivot, round_root, root_under, elbow, forearm and bend.")
        if not valid_layer_name(member.get("name")) or not isinstance(member.get("image"), str) or not member["image"].strip():
            raise ValueError("Each front member needs a layer name and a full-canvas RGBA image.")
        if "parent" in member and not valid_layer_name(member["parent"]):
            raise ValueError("A front member's parent must name a layer.")
        pivot = member.get("pivot")
        for key in ("pivot", "elbow"):
            if key in member:
                point = member[key]
                if (not isinstance(point, list) or len(point) != 2
                        or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)):
                    raise ValueError(f"A front member's {key} needs pixel coordinates [x,y].")
        if "root_under" in member and (not valid_layer_name(member["root_under"]) or not pivot or not member.get("parent")):
            raise ValueError("root_under names the covering layer on P1 and needs a shoulder pivot and the body layer as parent.")
        if member.get("elbow") and (not pivot or pivot == member["elbow"]):
            raise ValueError("Give different shoulder and elbow coordinates for a divided arm.")
        if "forearm" in member and (not member.get("elbow") or not isinstance(member["forearm"], str)):
            raise ValueError("A forearm mask needs an elbow.")
        if (line := member.get("bend")) not in (None, False):
            if (not pivot or not isinstance(line, list) or len(line) != 2 or line[0] == line[1]
                    or any(not isinstance(at, list) or len(at) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in at)
                           for at in line)):
                raise ValueError("bend is a line [[x,y],[x,y]] down a member with a pivot: nothing turns at its start, all of it past its end. "
                                 "false turns the member stiffly.")
        if member.get("round_root") not in (None, True, False, "whole"):
            raise ValueError('round_root is true, false or "whole", for a short wide sleeve as of a raised arm.')
        if member.get("round_root") == "whole" and member.get("root_under"):
            raise ValueError('round_root "whole" lies above the body. Leave root_under out.')
        if member.get("round_root") and (pivot is None or not member.get("parent")):
            raise ValueError("A round sleeve root needs both a pivot and the body layer as parent.")
    names = [m["name"] for m in step["front_group"]]
    names.extend(f"{m['name']}_forearm" for m in step["front_group"] if m.get("elbow"))
    names.extend(f"{m['name']}_root" for m in step["front_group"] if m.get("round_root") or m.get("root_under"))
    if not all(map(valid_layer_name, names)):
        raise ValueError("Leave room for _forearm and _root in a front member's name.")
    if len(set(names)) != len(names):
        raise ValueError("Give each front group member a different name.")
    for box in step.get("goes_too") or ():
        if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box) or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3]):
            raise ValueError("goes_too takes boxes [x0, y0, x1, y1] in whole pixels of the picture.")
    from layer_steps import front_places

    answers, _ = front_places(step.get("places"))
    if step.get("front_review") and answers:
        raise ValueError("Run front_review first, then supply `places` on the assembly.")


def inputs(step):
    for member in step.get("front_group") or ():
        yield member, "image", "input"
        if member.get("forearm"):
            yield member, "forearm", "input"


def cache_bypass(step):
    if step.get("front_group"):
        return "Putting back a front group reads layer images beside the P1 set."


def plan_notes(step):
    if members := step.get("front_group"):
        names = ", ".join(m["name"] for m in members)
        return [f"The accepted picture and its set must already be split with these members absent: {names}.",
                "The saved preview shows likely missing paint outside the supplied front outlines."]
    return []


def outputs(step):
    out = layer_steps.set_extras()
    if step.get("front_group"):
        out |= {"front-group.png": {"type": "image", "deliver": True},
                "places": {"type": "directory", "deliver": True, "optional": True},
                "tree.json": {"type": "json", "deliver": True}}
        if not step.get("front_review") and any(m.get("pivot") for m in step["front_group"]):
            out["front-poses"] = {"type": "directory", "deliver": True}
    return out
