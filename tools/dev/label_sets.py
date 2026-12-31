"""Owner blind labelling: pass or fail per (reference, render) pair, answers saved beside the sample.

A label set is `output/tuning/NAME/label_sample.json`:
  {"title": str, "kinds": [str], "answers": "labels_owner.json",
   "items": [{"id": str, "ref": path, "cand": path, "caption": str}]}
Paths are relative to the runtime home and must stay under output/. The sample must not carry any
other reviewer's verdicts: only the fields above are ever sent to the page.
The answers file must be named labels_owner*.json, so a sample cannot point the page at another
reviewer's labels. It is {"set": NAME, "reviewer": "owner", "answers": {id: {"verdict", "kinds", "note", "timestamp"}}}.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading

from paths import contained

GLOB = "output/tuning/*/label_sample.json"
VERDICTS = ("pass", "fail")
WRITE = threading.Lock()
NAME = re.compile(r"[\w-]{1,64}")
OWNER_ANSWERS = re.compile(r"labels_owner[\w-]{0,48}\.json")


def _media(home, rel):
    path = contained(home, rel)
    if not path.is_relative_to(home / "output"):
        raise ValueError(rel)
    return path


def load(home, name):
    if not NAME.fullmatch(name or ""):
        raise ValueError(name)
    path = contained(home, f"output/tuning/{name}/label_sample.json")
    data = json.loads(path.read_text(encoding="utf8"))
    answers = data.get("answers", "labels_owner.json")
    if not OWNER_ANSWERS.fullmatch(answers):  # only the reviewer's own file is ever read back to the page
        raise ValueError(answers)
    items = {}
    for item in data["items"]:
        items[str(item["id"])] = dict(id=str(item["id"]), ref=item["ref"], cand=item["cand"],
                                      caption=str(item.get("caption", "")))
    return dict(name=name, title=str(data.get("title", name)), kinds=[str(k) for k in data.get("kinds", [])],
                items=items, answers=path.with_name(answers))


def names(home):
    return sorted(p.parent.name for p in home.glob(GLOB) if NAME.fullmatch(p.parent.name))


def answers(label_set):
    try:
        return json.loads(label_set["answers"].read_text(encoding="utf8")).get("answers", {})
    except FileNotFoundError:
        return {}


def public(home):
    """Every set with its items (no file paths) and the saved review answers."""
    out = []
    for name in names(home):
        try:
            s = load(home, name)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        out.append(dict(name=name, title=s["title"], kinds=s["kinds"], answers=answers(s),
                        items=[dict(id=i["id"], caption=i["caption"]) for i in s["items"].values()]))
    return out


def media(home, name, item_id, side):
    if side not in ("ref", "cand"):
        raise ValueError(side)
    return _media(home, load(home, name)["items"][item_id][side])


def save(home, data):
    if not isinstance(data, dict):
        raise ValueError()
    s = load(home, data.get("set"))
    item_id, verdict = data.get("id"), data.get("verdict")
    kinds, note = data.get("kinds", []), data.get("note", "")
    if (item_id not in s["items"] or verdict not in (*VERDICTS, None) or not isinstance(kinds, list)
            or not all(k in s["kinds"] for k in kinds) or len(set(kinds)) != len(kinds)
            or not isinstance(note, str) or len(note) > 2000):
        raise ValueError()
    with WRITE:
        current = answers(s)
        if verdict is None:
            current.pop(item_id, None)
        else:
            current[item_id] = dict(verdict=verdict, kinds=kinds if verdict == "fail" else [], note=note,
                                    timestamp=datetime.now(timezone.utc).isoformat())
        doc = dict(set=s["name"], reviewer="owner", answers=current)
        temp = s["answers"].with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf8")
        temp.replace(s["answers"])
    return dict(ok=True, answered=len(current), total=len(s["items"]))
