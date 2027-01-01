"""The rows of a character's list of clothes: the doubtful ones first, and one short command to correct a word.

`./art character FOLDER --rows` prints them, `./art character FOLDER --fix ROW "over=hat openings=neck"` corrects one row.
Corrections stay in FOLDER/_rows.json, so a step that is made later gets them as well."""
import json
from pathlib import Path

import six_steps as six

WORDS = ("openings", "binding", "lies", "over")
LISTS = ("openings", "over")


def book(root):
    """the list as the vision model made it, or None while there is none"""
    from six_run import place_of
    from paths import code_root
    path = code_root / "output/six" / place_of(root) / "_wardrobe/list.json"
    return path if path.is_file() else None


def check_list(path):
    """Keep the wardrobe checkpoint in sync with explicit --fix and --again edits."""
    from owned_paths import report_folder, unlinked
    folder = path.parent
    unlinked(folder)
    unlinked(path)
    if (folder / ".artpipe-work").exists() or (folder / ".artpipe-report.json").exists():
        return report_folder(folder, "work-wardrobe", create=False)
    # Existing character lists predate the cache. An explicit correction or
    # backup must not claim the surrounding directory for a future rerender.
    return None


def held(root):
    """(rows, notes, the files they stand in)"""
    root, rows, notes, where = Path(root), [], [], []
    step, path = root / "2-layers/step.json", book(root)
    if path:
        kept = six.read(path)
        rows = [{**{k: x[k] for k in ("id", "name") if k in x}, **kept.get("like", {}).get(x["id"], {}), "type": x.get("type", "natural")} for x in (*kept["answer"], *kept["grown"])]
        notes, where = [*kept.get("open", []), *kept.get("unsaid", [])], [path]
    if step.is_file():
        made = {x["id"]: x for x in six.read(step).get("layers", [])}
        rows = [{**x, **{k: made[x["id"]][k] for k in WORDS if k in made.get(x["id"], {})}} for x in rows] or [dict(x) for x in made.values()]
        where.append(step)
    return rows, notes, where


def mine(note, name):
    """whether a note speaks of that row"""
    return note.startswith((f"{name}:", f"{name} "))


def listed(root):
    """what --rows prints"""
    rows, notes, _ = held(root)
    if not rows:
        return {"ok": False, "say": "There is no list of clothes yet. It is made at the start of 2-layers.", "next": f"./art character {root} --wait 300"}
    fixed = six.read(Path(root) / "_rows.json") if (Path(root) / "_rows.json").is_file() else {}
    doubt, sure = [], []
    for x in rows:
        if x.get("type") in ("hair", "beard") or x.get("kind") == "hair":
            continue
        why = [n for n in notes if mine(n, x["id"])]
        if left := [k for k in x.get("unsure", ()) if k not in fixed.get(x["id"], {})]:
            why.append(f"the answers did not agree on {', '.join(left)}")
        if lacks := [k for k in WORDS if k not in x]:
            why.append(f"{', '.join(lacks)} is not known")
        line = {"row": x["id"], "name": x.get("name", ""), **{k: ",".join(x[k]) if k in LISTS else x[k] for k in WORDS if k in x}}
        (doubt if why else sure).append({**line, "doubt": why} if why else line)
    ids = {x["id"] for x in rows}
    lost = [n for n in notes if "left out" in n and not any(mine(n, i) for i in ids)]
    one = (doubt or sure or [{"row": "ID"}])[0]["row"]
    return {"ok": True, "say": f"{len(doubt)} rows are doubtful, they stand first. Look at each of them in the pictures of 1-sheet. "
                               + ("left_out names things that are perhaps missing in the list. " if lost else "") + "When a word is wrong, correct it with the line under fix; words you do not name stay.",
            "doubtful": doubt, **({"left_out": lost} if lost else {}), "rows": sure,
            "fix": f"./art character {root} --fix {one} \"over=ID,body openings=neck,hem lies=on binding=soft\"", "words": allowed(ids)}


def allowed(ids):
    from capabilities.wardrobe import behave
    return {"openings": list(behave.OPENINGS), "binding": list(behave.BINDING), "lies": list(behave.LIES), "over": [*sorted(ids), behave.BODY]}


def parsed(text, ids):
    """{word: value} of "over=hat openings=neck,hem"; an empty list is written openings="""
    out, may = {}, allowed(ids)
    for part in text.split():
        key, eq, value = part.partition("=")
        if not eq or key not in WORDS:
            raise ValueError(f"{part!r} is not understood. Write word=value with {', '.join(WORDS)}, for example over=hat,body")
        many = [v for v in value.split(",") if v]
        if bad := [v for v in many if v not in may[key]]:
            raise ValueError(f"{key} does not know {', '.join(bad)}. It takes {', '.join(may[key])}")
        if key not in LISTS and len(many) != 1:
            raise ValueError(f"{key} takes one word: {', '.join(may[key])}")
        out[key] = many if key in LISTS else many[0]
    if not out:
        raise ValueError("Nothing to correct was named. For example over=hat,body")
    return out


def fix(root, row, text):
    """Correct words of one row wherever they stand; returns one sentence."""
    root = Path(root)
    rows, _, where = held(root)
    ids = {x["id"] for x in rows}
    if row not in ids:
        raise ValueError(f"There is no row {row!r}. The rows are {', '.join(sorted(ids)) or 'not made yet'}")
    new = parsed(text, ids)
    if row in new.get("over", ()):
        raise ValueError(f"{row} cannot lie over itself")
    finish = next((check_list(file) for file in where if file.name == "list.json"), None)
    path = root / "_rows.json"
    kept = six.read(path) if path.is_file() else {}
    six.write(path, {**kept, row: {**kept.get(row, {}), **new}})
    for file in where:
        told = six.read(file)
        if "answer" not in told or told.get("like"):                 # the words are not asked for yet: writing here would stop the questions, keep() brings the correction in
            six.write(file, corrected(told, {row: new}))
            if file.name == "list.json" and finish:
                finish()
    return f"{row}: {', '.join(f'{k} is now ' + (','.join(v) or 'empty' if isinstance(v, list) else v) for k, v in new.items())}."


def corrected(told, fixes):
    """a list.json or step.json with these words in it"""
    if "answer" in told:
        like = dict(told.get("like") or {})
        for n, new in fixes.items():
            like[n] = {**like.get(n, {}), **new}
        return {**told, "like": like}
    return {**told, "layers": [{**x, **fixes.get(x["id"], {})} for x in told.get("layers", [])]}


def keep(root, own):
    """the fields of a step made just now, with what was corrected before it was finished"""
    path = Path(root) / "_rows.json"
    return corrected(own, six.read(path)) if path.is_file() and own.get("layers") else own
