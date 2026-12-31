"""What the caller has said in the rounds of a split: the drawings picked, whose a shade or a piece is, orders, names and words.

All of it holds until the caller changes it. It lies in `steps/rounds/answers.json` beside the saved rounds, also what was said of rounds
that come later than the one a run goes on from. A pick carries the sign of the sheet it was made on, so it is never taken for other
drawings: where those had to be made anew, the thing is shown again (`layer_paint.hidden`, `stale`)."""
from __future__ import annotations

import json
from pathlib import Path

FILE = "answers.json"
ASK = "ask"                                             # as `take`: forget the pick and show the sheet again; for a part of a person: as the tool cuts it
GROUND = "ground"                                       # as the owner of a shade or a piece: whatever surface lies there
CHANGES = ("elements", "changes", "give_to")            # what changes a saved round itself


def drawing(pick):
    return str(pick.get("take", "")).startswith(("whole_", "tight_"))


def about(pick):
    """(round, thing, whether it is about the thing itself: how it looks alone, not what lies behind it)."""
    import layer_held

    return pick["round"], pick["thing"], str(pick.get("take") or "").split("_")[0] in (layer_held.SEEN, layer_held.ALONE)


def _valid_entry(p):
    return isinstance(p, dict) and type(p.get("round")) is int and p["round"] > 0 and isinstance(p.get("thing"), str)


def beside(file, *, notes=None):
    """What was kept beside a saved round, {} where nothing was. Damaged files fall back safely and report why in `notes`."""
    path = Path(file).with_name(FILE)
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        if notes is not None:
            notes.append(f"{path.name} beside {Path(file).name} was damaged and could not be read, so earlier answers were not carried over.")
        return {}
    if not isinstance(doc, dict):
        if notes is not None:
            notes.append(f"{path.name} beside {Path(file).name} had an unexpected format, so earlier answers were not carried over.")
        return {}
    out, bad = {}, False
    for key in ("picks", "again"):
        if key in doc:
            raw = doc[key]
            if isinstance(raw, list):
                good = [p for p in raw if _valid_entry(p)]
                bad |= len(good) != len(raw)
                if good:
                    out[key] = good
            else:
                bad = True
    if "parts" in doc:
        raw = doc["parts"]
        if isinstance(raw, dict):
            good = {k: v for k, v in raw.items() if isinstance(k, str)}
            bad |= len(good) != len(raw)
            if good:
                out["parts"] = good
        else:
            bad = True
    if "said" in doc:
        raw = doc["said"]
        if isinstance(raw, list):
            good = [s for s in raw if isinstance(s, dict) and type(s.get("round")) is int and s["round"] >= 0]
            bad |= len(good) != len(raw)
            out["said"] = good
        else:
            bad = True
    if "drawn" in doc:
        raw = doc["drawn"]
        if isinstance(raw, dict):
            good = {}
            for k, v in raw.items():
                if isinstance(k, str) and k.isdigit() and isinstance(v, dict):
                    rows = {n: r for n, r in v.items() if isinstance(n, str) and isinstance(r, dict)}
                    bad |= len(rows) != len(v)
                    good[k] = rows
                else:
                    bad = True
            out["drawn"] = good
        else:
            bad = True
    marks, asked = doc.get("marks") or {}, doc.get("asked") or []
    if marks:                                           # the numbered places of shade, and what has been asked by now
        good = {k: v for k, v in marks.items() if isinstance(v, dict) and isinstance(v.get("mask"), str) and isinstance(v.get("at"), list) and len(v["at"]) == 4} if isinstance(marks, dict) else {}
        bad |= len(good) != len(marks)
        out["marks"] = good
    if asked:
        good = [k for k in asked if isinstance(k, str)] if isinstance(asked, list) else []
        bad |= len(good) != len(asked)
        out["asked"] = good
    if bad and notes is not None:
        notes.append(f"{path.name} beside {Path(file).name} had damaged entries that were skipped.")
    return out


def settings(file, saved, *, notes=None):
    """The settings of the saved round `file` with all that was said since, also for the rounds after it."""
    said = beside(file, notes=notes)
    return {**saved, **{k: said[k] for k in ("picks", "again", "parts") if said.get(k)}}


def reseeded(step, saved):
    """Setting names among seed, edit_model, fill that `step` changes from `saved`."""
    return [k for k in ("seed", "edit_model", "fill") if k in step and (k in saved or k == "edit_model") and step.get(k) != saved.get(k)]


def _shade_owners(shade):
    if isinstance(shade, str):
        return {shade}
    if isinstance(shade, list):
        return {s["of"] for s in shade if isinstance(s, dict) and isinstance(s.get("of"), str)}
    return set()


def _prune_shade(shade, standing):
    if isinstance(shade, str):
        return (shade, []) if shade in standing else (None, [shade])
    if isinstance(shade, list):
        kept = [s for s in shade if isinstance(s, dict) and s.get("of") in standing]
        gone = [s["of"] for s in shade if isinstance(s, dict) and s.get("of") not in standing]
        return (kept or None), gone
    return shade, []


def drop_missing(step, caller, standing, *, notes=None):
    """Drop inherited shade owners or parts answers for names no longer in `standing`; leave caller-typed entries for validation."""
    out, standing = dict(step), standing | {GROUND}
    caller_shades = {about(p): _shade_owners(p.get("shade")) for p in caller.get("picks") or () if p.get("shade")}
    if picks := out.get("picks"):
        cleaned = []
        for p in picks:
            if not p.get("shade"):
                cleaned.append(p)
                continue
            explicit = caller_shades.get(about(p), set())
            kept, gone = _prune_shade(p["shade"], standing | explicit)
            if gone and notes is not None:
                notes.append(f"Round {p['round']} ({p['thing']}): kept shade owner {', '.join(dict.fromkeys(gone))} is no longer in the picture and will be asked again.")
            cleaned.append({**p, "shade": kept} if kept else {k: v for k, v in p.items() if k != "shade"})
        out["picks"] = cleaned
    caller_parts = set(caller.get("parts") or ())
    if parts := out.get("parts"):
        kept_parts = {n: v for n, v in parts.items() if n in standing or n in caller_parts}
        gone_parts = [n for n in parts if n not in kept_parts]
        if gone_parts and notes is not None:
            notes.append(f"Kept parts answers for {', '.join(gone_parts)} were dropped because those names are no longer in the picture.")
        if kept_parts:
            out["parts"] = kept_parts
        else:
            out.pop("parts", None)
    return out


def _shade(old, new):
    """Owners by place: a new answer about one place leaves the others."""
    if not isinstance(old, list) or not isinstance(new, list):
        return new
    place = lambda s: s.get("mark") or s.get("at")  # noqa: E731
    told = [place(s) for s in new]
    return [*(s for s in old if place(s) not in told), *new]


def _part(old, new):
    if not isinstance(old, dict) or not isinstance(new, dict) or "with" in old or "with" in new:
        return new
    if "sheet" not in new and ("seed" in new or "behind" in new):      # a drawing taken before is not the one asked for now
        old = {k: v for k, v in old.items() if k not in ("take", "sheet")}
    return {**old, **new}


def _parts(old, new):
    import layer_people

    out = dict(old or {})
    for name, said in (new or {}).items():
        was = out.get(name)
        if layer_people.described(was):                     # the caller's own parts: an answer joins what finds them
            out[name] = layer_people.held_on(was, said)
            continue
        out[name] = {**was, **{k: _part(was.get(k), v) for k, v in said.items()}} if isinstance(was, dict) and isinstance(said, dict) else said
    return out


def merged(step, saved):
    """{"picks", "again", "parts"}: what was said before and what `step` says now. A withdrawn answer stays in the lists as such, as the plan
    and the run both come here; `spoken` leaves it out."""
    was = {k: {about(p): p for p in saved.get(k) or ()} for k in ("picks", "again")}
    again, picks, anew = dict(was["again"]), dict(was["picks"]), set()
    for p in step.get("again") or ():
        at, old = about(p), was["again"].get(about(p)) or {}
        words = {k: v for k, v in {**old, **p}.items() if k in ("round", "thing") or v not in (None, "")}
        again[at] = words if p.get("say") or p.get("seed") is not None else {"round": p["round"], "thing": p["thing"]}
        if (again[at].get("say"), again[at].get("seed")) != (old.get("say"), old.get("seed")):
            anew.add(at)
    # Of an answer without the sign of its sheet nobody can tell whether it still fits.
    changed_model = bool(step.get("resume") and reseeded(step, saved))
    picks = {at: p for at, p in picks.items() if at not in anew
             and (not step.get("resume") or not drawing(p) or p.get("sheet"))
             and not (changed_model and str(p.get("take", "")).startswith("alone_"))}
    for p in step.get("picks") or ():
        at, old = about(p), was["picks"].get(about(p)) or {}
        if p["take"] == ASK:
            picks[at] = {"round": p["round"], "thing": p["thing"], "take": ASK}
        else:
            picks[at] = {**p, **({"shade": _shade(old["shade"], p.get("shade", old["shade"]))} if old.get("shade") else {})}
    return {"picks": list(picks.values()), "again": list(again.values()), "parts": _parts(saved.get("parts"), step.get("parts"))}


def spoken(step):
    """`step` without what was withdrawn."""
    out = {k: v for k, v in step.items() if k not in ("picks", "again", "parts")}
    parts = {n: said if not isinstance(said, dict) else {k: v for k, v in said.items() if v != ASK} for n, said in (step.get("parts") or {}).items()}
    for key, value in (("picks", [p for p in step.get("picks") or () if p.get("take") != ASK]),
                       ("again", [p for p in step.get("again") or () if p.get("say") or p.get("seed") is not None]),
                       ("parts", {n: said for n, said in parts.items() if said})):
        if value:
            out[key] = value
    return out


def changed(step, saved):
    """{(round, thing)}: whose drawing, owner of its shade or words are others than before."""
    new, out = spoken({**step, **merged(step, saved)}), set()
    for key, fields in (("picks", ("take", "sheet", "shade")), ("again", ("say", "seed"))):
        a, b = ({about(p): p for p in of.get(key) or ()} for of in (saved, new))
        out |= {at[:2] for at in a if not at[2] and (at in b or key == "again") and any(a[at].get(f) != b.get(at, {}).get(f) for f in fields)}
        if key == "again":
            out |= {at[:2] for at in b if at not in a}
    return out


def stands_on(drawn, about_, done=0):
    """{round: [things]} drawn already after round `done` that stand on one of `about_`: in its round what was drawn where that one is
    gone, and each later round, as it begins with another picture. `drawn`: {round: {thing: {"on": [things], "edits": number}}}."""
    if not isinstance(drawn, dict):
        return {}
    out = {}
    for number in sorted(int(k) for k in drawn if isinstance(k, str) and k.isdigit()):
        of = drawn[str(number)]
        if number <= done or not isinstance(of, dict):
            continue
        if any(r < number for r, _ in about_):
            hit = set(of)
        else:
            first = {n for r, n in about_ if r == number}
            hit = set(first)
            while more := {n for n, row in of.items() if n not in hit and isinstance(row, dict) and hit & set(row.get("on") or ())}:
                hit |= more
            hit -= first
        if hit:
            out[number] = [n for n in of if n in hit]
    return out


def told_reseeded(drawn, keys, done=0, *, cpu=False):
    """What is drawn anew because seed, edit_model or fill changed, in words."""
    import layer_rounds

    names = ", ".join(keys)
    rounds = {int(k): list(v) for k, v in drawn.items() if isinstance(k, str) and k.isdigit() and int(k) > done and isinstance(v, dict) and v} if isinstance(drawn, dict) else {}
    if cpu:
        return f"Because {names} changed to cpu, no model draws the rounds after round {done} and kept drawing picks are not used."
    if not rounds:
        return f"Because {names} changed, drawings after round {done} are made anew and kept drawing picks will be asked again."
    edits = sum(int(drawn[str(r)][n].get("edits") or 0) for r, of in rounds.items() for n in of if isinstance(drawn[str(r)].get(n), dict))
    where = "; ".join(f"round {r}: {', '.join(of)}" for r, of in sorted(rounds.items()))
    return (f"Because {names} changed, these are drawn anew and their kept picks will be asked again: {where}"
            + (f" (up to {edits} drawings, about {max(1, round(edits * layer_rounds.SECONDS / 60))} min on the card)" if edits else "")
            + ".")


def told_anew(drawn, about_, done=0):
    """What else is drawn anew because of other answers about `about_`, in words."""
    import layer_rounds

    names = ", ".join(dict.fromkeys(n for _, n in sorted(about_)))
    rounds = stands_on(drawn, about_, done)
    if not rounds:
        return f"Nothing else is drawn anew because of what you changed for {names}."
    edits = sum(int(drawn[str(r)][n].get("edits") or 0) for r, of in rounds.items() for n in of)
    where = "; ".join(f"round {r}: {', '.join(of)}" for r, of in rounds.items())
    return (f"Because of what you changed for {names} this is drawn anew, as it stands on it: {where}"
            + (f" (up to {edits} drawings, about {max(1, round(edits * layer_rounds.SECONDS / 60))} min on the card)" if edits else "")
            + ". You see its sheets again; all your other answers stay.")


def refuse_late(step, saved, done, file, drawn):
    """An answer for a finished round changes nothing there: say where to go back to, and what that costs."""
    had = {k: {about(p): p for p in saved.get(k) or ()} for k in ("picks", "again")}
    late = sorted({about(p)[:2] for k in had for p in step.get(k) or () if p["round"] <= done and had[k].get(about(p)) != p
                   and (k == "picks" or p.get("say") or p.get("seed") is not None or about(p) in had[k])})
    if not late:
        return
    number, before = late[0][0], Path(file).with_name(f"{late[0][0] - 1:02d}.json")
    rest = "" if not drawn else " " + told_anew(drawn, set(late))
    raise ValueError(f"Round {number} was finished before {file}, so an answer for {', '.join(n for r, n in late if r == number)} changes nothing there. "
                     f"Leave it out, or resume {before} with the same answers to change round {number}.{rest}")


def cost(drawn, done):
    """What going back to the saved round `done` costs, in words."""
    import layer_rounds

    rounds = [n for n in sorted(map(int, drawn)) if n > done]
    edits = sum(int(of.get("edits") or 0) for n in rounds for of in drawn[str(n)].values())
    if not rounds:
        return "nothing is drawn anew"
    return (f"{'round' if len(rounds) == 1 else 'rounds'} {', '.join(map(str, rounds))} {'is' if len(rounds) == 1 else 'are'} done anew: up to {edits} drawings, "
            f"about {max(1, round(edits * layer_rounds.SECONDS / 60))} min on the card and longer in the queue; your picks stay where their drawings stay the same")


def waits_for(said, done):
    """What was said of a saved round later than `done`: it is asked for again when that round is there."""
    if not isinstance(said, list):
        return []
    return [s for s in said if isinstance(s, dict) and type(s.get("round")) is int and s["round"] > done]


def renumbered(moves, pieces, *, standing=None):
    """`give_to` answers with the numbers that the same places have now; what is there no more, or whose target no longer stands, is left out."""
    import layer_own

    out = []
    for move in moves:
        if standing is not None and move.get("to") and move["to"] not in standing:
            continue
        at = move.get("at")
        near = [(layer_own._box_iou(at, p["box"]), p["piece"]) for p in pieces if "piece" in p] if at else []
        if near and max(near)[0] >= .5:
            out.append({**{k: v for k, v in move.items() if k != "at"}, "piece": max(near)[1]})
    return out


def keep(folder, step, said, drawn, marks=None, asked=()):
    """Write down all that holds now. `step`: with everything merged, `said`: [{"round", ...}], what changed saved rounds, `drawn` as in `stands_on`,
    `marks`: {id: {"at", "mask"}}, the numbered places that answers about shade are for, `asked`: the questions put before."""
    import layer_saves

    doc = {"schema": "artpipe.answers/1", **{k: v for k, v in spoken({k: step.get(k) for k in ("picks", "again", "parts")}).items() if v}, "said": list(said), "drawn": drawn, "marks": marks or {}, "asked": list(asked)}
    return layer_saves.save_json(doc, Path(folder) / FILE, ensure_ascii=False)


def answer(step, resume, number=None, things=(), said=(), pieces=(), *, standing=None):
    """What to send back at a stop, whole: {"take", "again"?, "back"?}, each with all that was said before. `things` wait in round `number`,
    each with the drawing the tool would take, until the caller names another. `said`: what changed this saved round when it was here before."""
    held = {k: v for k, v in spoken({k: step.get(k) for k in ("picks", "again", "parts")}).items() if v}
    new = [{"round": number, "thing": t["id"], "take": t["suggested"], "sheet": t["sheet"]} for t in things if t.get("suggested")]
    fresh = {about(p) for p in new}
    picks = [*(p for p in held.pop("picks", ()) if about(p) not in fresh), *new]
    take = {"resume": resume, **({"picks": picks} if picks else {}), **held}
    # give_to cannot be combined with elements/changes in one step: offer give_to first, then elements/changes on the next stop.
    if value := renumbered([m for s in said for m in s.get("give_to") or ()], pieces, standing=standing):
        take["give_to"] = value
    else:
        for key in ("elements", "changes"):
            if value := [one for s in said for one in s.get(key) or ()]:
                take[key] = value
    out = {"take": take}
    if things:
        old = [p for p in take.get("picks") or () if about(p) not in fresh]
        out["again"] = {"resume": resume, **({"picks": old} if old else {}), **held, "again": [*(p for p in held.get("again") or () if about(p)[:2] != (number, things[0]["id"])),
                        {"round": number, "thing": things[0]["id"], "say": "what really lies there, such as: the bare plaster wall and the wooden floor go on"}]}
    last = Path(resume)
    if last.stem.isdigit() and int(last.stem):
        done = int(last.stem)
        seen_back, back_picks = set(), []
        for p in take.get("picks") or ():
            if p["round"] == done and (p["round"], p["thing"]) not in seen_back:
                seen_back.add((p["round"], p["thing"]))
                back_picks.append({"round": p["round"], "thing": p["thing"], "take": ASK})
        out["back"] = {"resume": str(last.with_name(f"{done - 1:02d}.json")), **({"picks": back_picks} if back_picks else {})}
    return out


def whole_step(step, take):
    """The next step as it can be planned, from what was sent now and `take`."""
    return {"steps": [{**{k: step[k] for k in ("id", "kind", "input", "review_rounds") if step.get(k) is not None}, **take}]}
