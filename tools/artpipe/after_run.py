"""Review a completed stage and order another from its recorded outputs."""

import shlex
from pathlib import Path

import flow
import health
import layer_stops
from runs import Bindings, status_command
from viewer3d_run import model_leaves, next_command


PICTURES = {"image", "illustration", "portrait", "character", "background", "icon",
            "pose", "edit", "repaint", "repair", "img2img", "inpaint", "outpaint", "upscale", "finish"}
LAYERS = {"layerise", "layerfill", "layerwork", "layerexport"}
SPRITES = {"prop", "cutout", "pixelize", "atlas", "atlaspack", "vid2sheet"}
SOUND = {"sfx", "audio", "audioloop", "audiopack", "wavcheck"}
VIDEO = {"video", "guidedvideo", "videocut", "videoexport"}
REVIEW = {
    "layerfind": "Check the outlines, missing parts and front-to-back order.",
    "cutout": "Check thin edges and whether the holes are intended, over light and dark backgrounds.",
    "atlas": "Check each cell, trim, pivots and playback when animated.",
    "atlaspack": "Check each sprite, trim, pivots and padding between sprites.",
    "pixelize": "Check the silhouette, grid and palette before packing.",
    "texture": "Check even light and surface detail.",
    "tile": "Check the repeat across every edge and corner.",
    "wavcheck": "Listen to the source and check peaks and duration in the report.",
    "videoexport": "Watch and listen end to end. Check sync, loudness and the last frame.",
}


def supported(step):
    return step["kind"] in PICTURES | LAYERS | SPRITES | SOUND | VIDEO | {"layerfind", "texture", "tile"}


def target(record, name=None):
    return name or next((step["id"] for step in reversed(record.steps)
                         if step["id"] in record.done and reviewable(record, step["id"])), None)


def reviewable(record, name, *, include_models=True):
    result = record.done[name].get("result") or {}
    return (supported(record.step(name)) or (result.get("health") or {}).get("media") in ("image", "audio")
            or (include_models and bool(model_leaves(record, name))))


def source(record, step):
    value = step.get("input")
    if value and value.startswith("@") and ":" not in value:
        return f"@{record.folder.name}:{value[1:]}"
    return value


def existing(record, name, *leaves):
    named = record.outputs(name)
    for leaf in leaves:
        path = named.get(leaf, {}).get("path", leaf)
        candidate = record.folder / name / path
        if candidate.is_file():
            return path
    return None


def review_files(record, name, round_view, *, full=False):
    kind = record.step(name)["kind"]
    if round_view and not full:
        if sheet := existing(record, name, round_view.get("sheet") or round_view.get("picture") or "steps/round-review.png"):
            return [record.store.openable(record.output_path(name, sheet))]
    if kind == "layerfind":
        leaves = ("preview.png", "tree.json")
    elif kind in LAYERS:
        leaves = ("composite.png", "steps/round-review.png", "report.json") if kind == "layerise" else ("composite.png",)
        if round_view:
            sheets = [Path(item).name for item in round_view.get("sheets", {}).values() if isinstance(item, str)]
            inventory = record.done[name].get("files", {})
            leaves = (*[item for item in inventory if Path(item).name in sheets][:3], *leaves)
    elif kind in ("atlaspack", "atlas", "vid2sheet"):
        leaves = ("preview.png", "sheet.png", "atlas.png")
    elif kind == "tile":
        leaves = ("repeat-check.png",)
    elif kind == "audiopack":
        leaves = ("master", *("master." + ext for ext in ("wav", "ogg", "opus", "flac", "mp3", "aac")))
    else:
        leaves = ()
    found = [record.store.openable(record.output_path(name, leaf))
             for leaf in (existing(record, name, item) for item in leaves) if leaf]
    if not found or kind == "wavcheck":
        found.append(record.store.openable(record.output_path(name)))
    return found


def check_text(record, name, round_view):
    step = record.step(name)
    kind = step["kind"]
    if kind in REVIEW:
        return REVIEW[kind]
    if kind in LAYERS:
        if round_view:
            return "Compare the numbered drafts. Check the revealed background, joins and shadows before choosing."
        return "Look at each layer alone and moved aside. Check the painted cover, edges and resting composite."
    if kind in SOUND:
        return "Listen to the whole take. Check the onset, peak and tail."
    if kind in VIDEO:
        return "Watch the whole clip. Check motion, framing and the last frame."
    if model_leaves(record, name):
        return "Turn the model and inspect its shape, surfaces and parts from all sides."
    return flow.LOOK_AT.get(flow.stage(step), flow.LOOK_AT["draft"])


def picture_orders(record, name, find):
    if not flow.stage(flow._origin(record.step(name), record.steps)):
        return {}
    detail = flow.full(record, name, find)
    result = {}
    for goal, row in detail["next"].items():
        if goal in {"enlarge", "second_pass"}:
            continue
        if goal == "new_draft":
            result[goal] = {"when": "The object remains.", "order": row["fields"]}
            continue
        brief = dict(row["brief"])
        brief.pop("saw", None)       # already recorded against this precise input by ./art saw
        item = {"order": brief, "when": row["changes"]}
        if isinstance(row.get("ranges"), dict):
            item["ranges"] = row["ranges"]
        if "model" in row and "another engine" in row["model"]:
            item["model"] = row["model"]
        result[goal] = item
    if "new_draft" not in result:
        result["upscale"] = {"when": "Increase resolution without a redraw.",
                             "order": {"goal": "upscale", "input": detail["input"], "scale": "?"}}
    return result


def layer_round(record, name):
    return layer_stops.pending(record.folder / name) if record.step(name)["kind"] == "layerise" else None


def round_orders(record, name, round_view):
    ref = f"@{record.folder.name}:{name}"
    saved_picture = existing(record, name, "source.png")
    source_input = f"{ref}/{saved_picture}" if saved_picture else source(record, record.step(name))
    result = {}
    for action, title in (("take", "Choose the draft for each opening."),
                          ("again", "Redraw a failed opening with new words.")):
        fields = round_view.get("answer", {}).get(action) or {}
        checkpoint = fields.get("resume") or (round_view.get("checkpoint") if action == "take" else None)
        if not checkpoint or not source_input:
            continue
        resume = "steps/rounds/" + Path(checkpoint).name
        if not existing(record, name, resume):
            continue
        order = {"goal": "layerise", "input": source_input, "resume": f"{ref}/{resume}", "review_rounds": True}
        if type(seed := record.step(name).get("seed")) is int:
            order["seed"] = seed
        if fields.get("picks"):
            order["picks"] = [{**{key: row[key] for key in ("round", "thing", "sheet") if key in row}, "take": "?"}
                              for row in fields["picks"]]
        if fields.get("again"):
            order["again"] = [{**{key: row[key] for key in ("round", "thing") if key in row}, "say": "?"}
                              for row in fields["again"]]
        for key in ("give_to", "whose"):
            if isinstance(fields.get(key), dict):
                order[key] = dict.fromkeys(fields[key], "?")
        if action == "take" and order.keys().isdisjoint(("picks", "give_to", "whose")):
            title = "Resume after checking the sheet."
        result[action] = {"when": title, "order": order}
    if round_view.get("order_questions") and (take := result.get("take")):
        base = {key: value for key, value in take["order"].items() if key not in ("picks", "give_to", "whose")}
        question = round_view["order_questions"][0]
        result["order_layers"] = {"when": question["ask"], "order": {**base, "changes": [{"front": ["?", "?"]}]}}
        if sheet := question.get("sheet"):
            if leaf := existing(record, name, sheet):
                result["order_layers"]["open"] = record.store.openable(record.output_path(name, leaf))
    return result


def orders(record, name, find, round_view, *, wav_source=None):
    step = record.step(name)
    kind, ref = step["kind"], f"@{record.folder.name}:{name}"

    def order(goal, when, **fields):
        return {"when": when, "order": {"goal": goal, **fields}}

    if kind == "layerfind":
        if tree := existing(record, name, "tree.json"):
            return {"lift": order("layerise", "Outlines are ready. Review each painted opening.",
                                  input=source(record, step), tree=f"{ref}/{tree}", review_rounds=True)}
        return {}
    if kind in {"layerise", "layerfill", "layerwork"}:
        if round_view:
            return round_orders(record, name, round_view)
        return {
            "paint_again": order("layerise", "The hidden area needs new paint.", layerset=ref,
                                 redo=[{"name": "?", "say": "?"}]),
            "export": order("layerexport", "Layers and openings pass review.", layerset=ref, verify=True),
        }
    if kind == "texture":
        return {"tile": order("tile", "The surface needs a seamless repeat.", input=ref)}
    if kind == "tile":
        return {"normal_map": order("normalmap", "The approved repeat needs a normal map.", input=ref)}
    if kind == "prop":
        return {"cutout": order("cutout", "The sprite needs transparency.", input=ref)}
    if kind in {"cutout", "pixelize", "vid2sheet"}:
        if kind == "vid2sheet":
            frames = existing(record, name, "frames.json")
            return {"pack": order("atlaspack", "Pack the approved frames.", input=f"{ref}/{frames}")} if frames else {}
        pack = {"pack": order("atlaspack", "Append other approved sprite references to frames. "
                              "Use ./art status RUN for their step IDs.", frames=[ref])}
        if kind == "cutout":
            pack["pixelize"] = order("pixelize", "Set the longest edge in pixels or [width,height]. "
                                     "Omit size to detect the grid.", input=ref, size="?")
        return pack
    if kind in {"sfx", "audio", "audioloop"}:
        return {"check": order("wavcheck", "Measure peaks and duration.", input=ref),
                "master": order("audiopack", "Make an output WAV after auditioning.", input=ref, formats=["wav"])}
    if kind == "wavcheck" and wav_source:
        return {"master": order("audiopack", "Master the audio you listened to.", input=wav_source, formats=["wav"])}
    if kind in {"video", "guidedvideo", "videocut"}:
        return {
            "add_sound": order("videoexport", "Use an approved WAV. align=pad_audio keeps video length. "
                               "Choose trim to end at the shorter stream.", input=ref, audio="?"),
            "join": order("videocut", "Add another approved clip.", clips=[ref, "?"]),
        }
    if kind in PICTURES:
        return picture_orders(record, name, find)
    return {}


def review(record, name, find, *, full=False, include_orders=True, force_orders=False):
    step = record.step(name)
    run = record.folder.name
    at = f"{run}/{name}"
    details = shlex.join(["./art", "next", at, "--full"])
    round_view = layer_round(record, name)
    result = {"ok": True, "stage": at, "kind": step["kind"],
              "open": review_files(record, name, round_view, full=full),
              "check": check_text(record, name, round_view), "details": details}
    wav_source = None
    if step["kind"] == "wavcheck" and (value := source(record, step)):
        try:
            if value.startswith("@"):
                path = Bindings(record.store.root, record.store.home).bind(value)
            else:
                path = record.store.local(value)
            if not path or not path.is_file():
                raise ValueError("Source file is missing.")
        except (OSError, ValueError) as exc:
            result["source_warning"] = f"Cannot open the checked audio: {exc}"
            result["check"] = "Check the saved peak and duration report. Restore the source before listening or mastering."
        else:
            wav_source = value
            result["open"].insert(0, record.store.openable(path))
    row = record.done[name]
    evidence = health.measured(row.get("result") or {}, step["kind"])
    if evidence:
        result["measured"] = evidence
    if checks := row.get("checks"):
        result["checks"] = {"failed": sum(not item["ok"] and not item.get("skipped") for item in checks),
                            "skipped": sum(bool(item.get("skipped")) for item in checks)}
    if warnings := row.get("result", {}).get("warnings"):
        result["warnings"] = len(warnings)
    looks = [row for row in flow.read(record.folder) if row["step"] == name]
    decision = looks[-1].get("decision") if looks else None
    unchanged = record.unchanged(name)
    if unchanged and not decision:
        last_decision = next((row["decision"] for row in reversed(looks) if row.get("decision")), None)
        if last_decision == "stop":
            decision = last_decision
    if full:
        result["outputs"] = record.outputs(name)
        result["looks"] = looks
        result["warnings"] = record.warnings({name: record}).get(name, [])
    if decision:
        result["decision"] = decision
    if unchanged:
        result.update(ok=False, result="unchanged", error="The output equals its source.")
        if decision == "stop":
            result.pop("check")
            if full:
                result.pop("details")
            else:
                result["details"] = status_command(record.manifest, wait=False) + " --full"
            return result
        result["error"] += " Choose a repair or stop."
    if not looks:
        result["review_state"] = "required"
        result["ask_viewer"] = f"If you cannot inspect it, ask a viewer: What do you see in these files? {result['check']}"
        if round_view:
            result["instruction"] = "Open the sheet and answer the choices yourself if you can see it."
    if decision == "accept" and not round_view and not unchanged:
        result["next"] = flow.accepted_command(record, [name])
    elif decision != "stop" or full:
        if not looks or unchanged:
            result["action"] = "review_picture" if step["kind"] in PICTURES else "review_output"
            result["record"] = shlex.join(["./art", "saw", at, "OBSERVATION", "--decision", "DECISION"])
            result["decision_values"] = ["continue", "stop"] if unchanged else ["accept", "continue", "stop"]
        elif not include_orders:
            result["next"] = shlex.join(["./art", "next", at])
        if full or force_orders or looks and include_orders:
            if available := orders(record, name, find, round_view, wav_source=wav_source):
                result["choices"] = available
                result["save"] = "./art plan JSON --save NAME --receipt"
                if any("?" in str(item["order"]) for item in available.values()):
                    result["fill"] = "Replace ? with your selection or an approved @RUN:STEP."
    if command := next_command(record, name):
        if result.get("next") and result["next"] != details:
            result["after_view"] = result["next"]
        result["next"] = command
    return result


def bundle_choices(record):
    """A paused layer round remains a review step until the caller picks."""
    return record.bundle_ids()


def review_stop(record, find, *, full=False):
    """Present a paused split or unchanged picture without claiming completion."""
    state = record.observed()
    if state["state"] not in ("needs_review", "unchanged"):
        return None
    name = state["review_step"]
    at = f"{record.folder.name}/{name}"
    result = review(record, name, find, full=full, force_orders=True)
    result.update(state=state["state"], manifest=record.store.openable(record.root / record.manifest),
                  bundle=bundle_choices(record))
    if state["state"] == "unchanged" and result.get("decision") == "stop":
        return result
    result["next"] = shlex.join(["./art", "next", at])
    if state["state"] == "needs_review":
        result["decision_values"] = ["continue", "stop"]
        if stands := layer_stops.of_run(record):
            return {"stands": stands, **result}
    return result


def completion(answer, root, home, find):
    """Compact foreground reply from the persisted run, after work has stopped."""
    from runs import Run

    manifest = answer.get("manifest")
    if not manifest:
        return answer
    record = Run(root, manifest, home)
    if stopped := review_stop(record, find):
        return stopped
    if not answer["ok"]:
        return answer
    name = target(record)
    if not name:
        return answer
    if not reviewable(record, name, include_models=False):
        result = {**answer, "next": next_command(record, name)}
        if previous := answer.get("next"):
            result["after_view"] = previous
        return result
    return {"state": "ok", "manifest": manifest, **review(record, name, find, include_orders=False),
            "bundle": bundle_choices(record), "status": status_command(record.manifest, wait=False),
            **({"stands": answer["stands"]} if answer.get("stands") else {})}
