"""Character brief: reference images, the roles taken from each, and the merged record (`./art brief`).

Stage 0 of the character workflow. The user supplies reference images with a short note of what
to take from each. Roles name what is taken (art style, outfit, skin tone ...), each with an
optional region, a priority and an ignore list. `prepare` splits sheets and checks the pixels,
`extract` measures targets per role, `merge` records conflicts and gaps, and `board` renders the
intake board the user approves before anything is generated. See docs/artpipe/REFERENCES.md.

Top-level imports stay stdlib-only so CLI parsing and offline checks need no site-packages.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
from tempfile import TemporaryDirectory

from paths import entry_name, publish_new

SCHEMA = "artpipe.character_brief/1"
ROLES = ("art_style", "render_look", "body_shape", "proportions", "skin_tone", "face", "hair", "outfit",
         "accessories", "colours", "pose", "expression", "lighting", "notes")
# Roles that read colour values: an image used by one of them is never colour-corrected.
COLOUR_ROLES = ("skin_tone", "colours", "hair", "outfit", "accessories", "art_style", "render_look", "lighting")
# Roles whose source must be one single reference image.
SINGLE_SOURCE = ("art_style", "render_look")
STATUSES = ("proposed", "approved", "corrected", "rejected")
ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
DEFAULT_GAP_PLAN = ("generate a few options at the stage that needs it; the vision reviewer picks one; "
                    "the user can override at that stage's checkpoint")
ROLE_FIELDS = {"id", "role", "ref", "view", "region", "items", "item_phrases", "item_regions", "priority", "ignore",
               "status", "note", "by"}
REF_FIELDS = {"file", "source", "sha256", "size", "licence", "note", "ignore", "views", "flags", "prepare", "added"}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def brief_path(folder) -> Path:
    p = Path(folder).expanduser().resolve()
    return p if p.suffix == ".json" else p / "brief.json"


def command(action, folder, *args):
    path = brief_path(folder)
    target = path if Path(folder).suffix == ".json" else path.parent
    return shlex.join(["./art", "brief", action, str(target), *args])


def approval_action(folder, doc):
    if conflict := next((row for row in doc["conflicts"] if row.get("status") == "open"), None):
        return {"next": None, "action": "choose_conflict_source", "topic": conflict["topic"], "valid": list(conflict["values"]),
                "choose": command("decide", folder, conflict["topic"], "--use", "SOURCE", "--reason", "TEXT"),
                "message": "Choose a source for this conflict and say why it should be used."}
    if doc["approval"].get("status") == "approved":
        return {"next": None}
    return {"next": command("approve", folder, "--reviewer", "agent"),
            "message": "Review the roles and proposed conflict defaults before approving them."}


def _output_names(doc):
    for rid, ref in doc.get("references", {}).items():
        entry_name(rid, "reference")
        for name in ref.get("views") or {}:
            entry_name(name, f"reference {rid!r} view")
    for role in doc.get("roles", []):
        entry_name(role.get("id"), "role")
        if role.get("view") is not None:
            entry_name(role["view"], "role view")


def load(folder) -> dict:
    path = brief_path(folder)
    if not path.is_file():
        error = ValueError(f"No brief at {path}. Start a brief in this folder.")
        error.fix_cmd = command("init", folder)
        raise error
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a {SCHEMA} brief")
    _output_names(doc)
    return doc


def save(folder, doc: dict) -> Path:
    path = brief_path(folder)
    problems = validate(doc)
    if problems:
        raise ValueError("Brief not saved: " + "; ".join(problems))
    _output_names(doc)
    doc["updated"] = now()
    from owned_paths import atomic_text
    atomic_text(path, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return path


def _box(value, where) -> list:
    if (not isinstance(value, list) or len(value) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                                  for v in value) or value[2] <= value[0] or value[3] <= value[1]):
        raise ValueError(f"{where}: expected a box [x0, y0, x1, y1] in reference pixels")
    return [int(round(v)) for v in value]


def parse_role(spec, ref: str, index: int) -> dict:
    """A role from a bare name (`outfit`) or a JSON object. Fills neutral defaults."""
    if isinstance(spec, str):
        spec = spec.strip()
        spec = json.loads(spec) if spec.startswith("{") else {"role": spec}
    if not isinstance(spec, dict):
        raise ValueError("A role is a name or a JSON object")
    extra = set(spec) - ROLE_FIELDS
    if extra:
        raise ValueError(f"Unknown role fields {sorted(extra)}; allowed {sorted(ROLE_FIELDS)}")
    role = spec.get("role")
    if role not in ROLES:
        raise ValueError(f"Unknown role {role!r}; roles are {', '.join(ROLES)}")
    out = {"id": spec.get("id") or f"{ref}-{role}" + (f"-{spec['view']}" if spec.get("view") else ""),
           "role": role, "ref": spec.get("ref", ref), "view": spec.get("view"),
           "region": spec.get("region", "figure"), "items": list(spec.get("items") or []),
           "priority": spec.get("priority", 1), "ignore": list(spec.get("ignore") or []),
           "status": spec.get("status", "proposed"), "note": spec.get("note", ""), "by": spec.get("by", "agent")}
    if out["region"] != "figure" and not isinstance(out["region"], str):
        out["region"] = _box(out["region"], f"role {out['id']} region")
    out.update(_item_extras(spec, out["id"]))
    return out


def _item_extras(spec: dict, rid: str) -> dict:
    """Optional per-item help for SAM 3: other phrases, and a box limiting (or standing in for) the mask."""
    out = {}
    if spec.get("item_phrases"):
        ph = spec["item_phrases"]
        if not isinstance(ph, dict) or not all(isinstance(v, list) and all(isinstance(x, str) for x in v)
                                               for v in ph.values()):
            raise ValueError(f"role {rid} item_phrases: expected {{item: [phrase, ...]}}")
        out["item_phrases"] = ph
    if spec.get("item_regions"):
        reg = spec["item_regions"]
        if not isinstance(reg, dict):
            raise ValueError(f"role {rid} item_regions: expected {{item: [x0, y0, x1, y1]}}")
        out["item_regions"] = {k: _box(b, f"role {rid} item_regions {k}") for k, b in reg.items()}
    for key in out:
        unknown = set(out[key]) - set(spec.get("items") or [])
        if unknown:
            raise ValueError(f"role {rid} {key} names items the role does not list: {sorted(unknown)}")
    return out


def validate(doc: dict) -> list[str]:
    """Problems that make a brief unusable. Empty list = valid."""
    p = []
    refs = doc.get("references", {})
    if not isinstance(refs, dict):
        return ["references must be an object keyed by reference ID"]
    for rid, ref in refs.items():
        if not ID.match(rid):
            p.append(f"reference ID {rid!r} must be lower-case letters, digits, - or _")
        extra = set(ref) - REF_FIELDS
        if extra:
            p.append(f"reference {rid}: unknown fields {sorted(extra)}")
    ids = set()
    used = {}
    for r in doc.get("roles", []):
        if r.get("role") not in ROLES:
            p.append(f"role {r.get('id')}: unknown role {r.get('role')!r}")
        if r.get("id") in ids:
            p.append(f"role ID {r.get('id')} is used twice")
        ids.add(r.get("id"))
        if r.get("ref") not in refs:
            p.append(f"role {r.get('id')}: unknown reference {r.get('ref')!r}")
            continue
        views = refs[r["ref"]].get("views") or {}
        if r.get("view") is not None and views and r["view"] not in views:
            p.append(f"role {r['id']}: reference {r['ref']} has no view {r['view']!r} (views: {', '.join(views)})")
        if r.get("status") not in STATUSES:
            p.append(f"role {r.get('id')}: status must be one of {', '.join(STATUSES)}")
        if not isinstance(r.get("priority"), int) or isinstance(r.get("priority"), bool) or r["priority"] < 1:
            p.append(f"role {r.get('id')}: priority must be an integer from 1 (highest)")
        if r.get("status") != "rejected":
            used.setdefault(r["role"], set()).add(r["ref"])
            for a in doc.get("answer_keys", []):
                if a.get("ref") == r["ref"] and (a.get("view") in (None, r.get("view")) or r.get("view") is None):
                    p.append(f"role {r['id']} uses {r['ref']}" + (f"/{a.get('view')}" if a.get("view") else "")
                             + ", which is held out as an answer key")
    for role in SINGLE_SOURCE:
        if len(used.get(role, ())) > 1:
            p.append(f"{role} must come from one reference image only; found {', '.join(sorted(used[role]))}")
    for a in doc.get("answer_keys", []):
        if a.get("ref") not in refs:
            p.append(f"answer key: unknown reference {a.get('ref')!r}")
        elif a.get("view") and refs[a["ref"]].get("views") and a["view"] not in refs[a["ref"]]["views"]:
            p.append(f"answer key: reference {a['ref']} has no view {a['view']!r}")
    return p


def init(folder, name: str | None = None, title: str | None = None) -> dict:
    path = brief_path(folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        doc = load(folder)
        if name:
            doc["name"] = name
        if title:
            doc["title"] = title
    else:
        doc = {"schema": SCHEMA, "name": name or path.parent.name, "title": title or "", "created": now(),
               "references": {}, "roles": [], "answer_keys": [], "facts": [], "targets": {}, "conflicts": [],
               "gaps": [], "gap_plan": DEFAULT_GAP_PLAN, "approval": {"status": "pending"}}
    save(folder, doc)
    return {"ok": True, "brief": str(path), "references": len(doc["references"]), "roles": len(doc["roles"])}


def add(folder, image, *, ref_id: str | None = None, note: str = "", source: str | None = None,
        licence: str | None = None, roles=(), ignore=(), answer_key=None) -> dict:
    """Copy a reference image into the brief and record its roles (all marked proposed)."""
    doc = load(folder)
    src = Path(image).expanduser().resolve()
    if not src.is_file() or src.suffix.lower() not in IMAGES:
        raise ValueError(f"Expected an image file, got {image}")
    rid = ref_id or re.sub(r"[^a-z0-9_-]+", "-", src.stem.lower()).strip("-")[:48]
    if not ID.match(rid):
        raise ValueError(f"Reference ID {rid!r} must be lower-case letters, digits, - or _")
    if rid in doc["references"]:
        raise ValueError(f"Reference {rid} exists; pick another --id")
    if not note.strip():
        raise ValueError("Every reference needs --note: a short note of what to take from it")
    folder_p = brief_path(folder).parent
    entry_name(rid, "reference")
    dest = folder_p / "references" / (rid + src.suffix.lower())
    dest.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image  # size only; Pillow ships with every Artpipe runtime

    for i, spec in enumerate(roles):
        role = parse_role(spec, rid, i)
        if any(r["id"] == role["id"] for r in doc["roles"]):
            role["id"] = f"{role['id']}-{len(doc['roles'])}"
        doc["roles"].append(role)
    if answer_key is not None:
        doc["answer_keys"].append({"ref": rid, "view": None if answer_key in ("", "all") else answer_key,
                                   "use": "grade generated views; never a generation input"})
    with TemporaryDirectory(dir=dest.parent, prefix=".reference-") as temp:
        staged = Path(temp) / dest.name
        shutil.copy2(src, staged)
        with Image.open(staged) as im:
            size = list(im.size)
        doc["references"][rid] = {"file": str(dest.relative_to(folder_p)), "source": source or str(src),
                                  "sha256": sha256(staged), "size": size, "licence": licence or "unknown",
                                  "note": note.strip(), "ignore": list(ignore), "views": {}, "flags": [],
                                  "added": now()}
        try:
            publish_new(staged, dest)
        except FileExistsError as exc:
            raise ValueError(f"Reference file {dest} already exists; pick another --id") from exc
        try:
            save(folder, doc)
        except (OSError, ValueError):
            dest.unlink(missing_ok=True)
            raise
    return {"ok": True, "reference": rid, "roles": [r["id"] for r in doc["roles"] if r["ref"] == rid]}


def edit(folder, target: str, changes: dict) -> dict:
    """Change a role (by role ID), a reference (by reference ID) or a split view (REF/VIEW).

    Corrections made here are marked `corrected` unless the change sets a status itself."""
    doc = load(folder)
    if not isinstance(changes, dict):
        raise ValueError("Changes are a JSON object")
    for r in doc["roles"]:
        if r["id"] == target:
            if "description" in changes:   # the written description of this role's target
                t = doc.get("targets", {}).get(target)
                if not t:
                    raise ValueError(f"Role {target} has no target yet; run ./art brief extract first")
                text = changes.pop("description")
                t["values"]["description"] = {"text": text, "by": changes.pop("by", "user"), "status": "corrected"}
                if not changes:
                    save(folder, doc)
                    return {"ok": True, "role": r, "description": t["values"]["description"]}
            extra = set(changes) - ROLE_FIELDS
            if extra:
                raise ValueError(f"Unknown role fields {sorted(extra)}")
            if {"items", "item_phrases", "item_regions"} & set(changes):
                # Check the role as it will be, so changing `items` alone cannot strand a box or phrase.
                extras = _item_extras({k: changes.get(k, r.get(k)) for k in ("items", "item_phrases", "item_regions")},
                                      target)
                for k in ("item_phrases", "item_regions"):
                    changes.pop(k, None)
                    r.pop(k, None)
                changes.update(extras)
            r.update(changes)
            if "region" in changes and changes["region"] != "figure" and not isinstance(changes["region"], str):
                r["region"] = _box(changes["region"], f"role {target} region")
            r.setdefault("status", "proposed")
            if "status" not in changes:
                r["status"] = "corrected"
            save(folder, doc)
            return {"ok": True, "role": r}
    ref, _, view = target.partition("/")
    if ref in doc["references"]:
        rec = doc["references"][ref]
        if view:
            if view not in rec.get("views", {}):
                raise ValueError(f"Reference {ref} has no view {view}")
            rename = changes.pop("name", None)
            rec["views"][view].update(changes)
            rec["views"][view]["status"] = changes.get("status", "corrected")
            if rename:
                rec["views"][rename] = rec["views"].pop(view)
                for r in doc["roles"]:
                    if r["ref"] == ref and r.get("view") == view:
                        r["view"] = rename
                for a in doc["answer_keys"]:
                    if a["ref"] == ref and a.get("view") == view:
                        a["view"] = rename
        else:
            extra = set(changes) - {"note", "licence", "source", "ignore", "answer_key"}
            if extra:
                raise ValueError(f"Reference fields that can change: note, licence, source, ignore, answer_key; "
                                 f"got {sorted(extra)}")
            if "answer_key" in changes:
                held = changes.pop("answer_key")
                doc["answer_keys"] = [a for a in doc["answer_keys"] if a["ref"] != ref]
                if held:
                    doc["answer_keys"].append({"ref": ref, "view": None if held in (True, "all") else held,
                                               "use": "grade generated views; never a generation input"})
            rec.update(changes)
        save(folder, doc)
        return {"ok": True, "reference": ref, "view": view or None}
    raise ValueError(f"No role or reference {target!r}")


def add_role(folder, spec) -> dict:
    doc = load(folder)
    spec = json.loads(spec) if isinstance(spec, str) else spec
    if "ref" not in spec:
        raise ValueError("A role added on its own needs ref")
    role = parse_role(spec, spec["ref"], len(doc["roles"]))
    if any(r["id"] == role["id"] for r in doc["roles"]):
        raise ValueError(f"Role ID {role['id']} exists; give an id")
    doc["roles"].append(role)
    save(folder, doc)
    return {"ok": True, "role": role}


def add_fact(folder, text: str, source: str = "user", item: str | None = None, colour: str | None = None) -> dict:
    """A plain fact. With item and colour it is also a claim that merge checks against the pixels."""
    doc = load(folder)
    fact = {"text": text, "source": source}
    if item:
        fact["item"] = item
    if colour:
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", colour):
            raise ValueError("colour is #RRGGBB")
        fact["colour"] = colour.upper()
    doc["facts"].append(fact)
    save(folder, doc)
    return {"ok": True, "facts": len(doc["facts"])}


def decide(folder, topic: str, use: str, reason: str, by: str = "user") -> dict:
    """Settle a conflict: `use` is one of its sources (a role ID, or `note` for a fact)."""
    doc = load(folder)
    c = next((c for c in doc.get("conflicts", []) if c["topic"] == topic), None)
    if not c:
        raise ValueError(f"No conflict {topic!r}; topics: {[c['topic'] for c in doc.get('conflicts', [])]}")
    if use not in c["values"]:
        raise ValueError(f"use is one of {sorted(c['values'])}")
    if not reason:
        raise ValueError("Give the reason")
    same = c.get("decision") == f"use {use}"
    c.update({"decision": f"use {use}", "use": use, "reason": reason, "by": by,
              "status": "approved" if same else "corrected"})
    save(folder, doc)
    return {"ok": True, "conflict": c, "next": command("merge", folder)}


def approve(folder, reviewer: str, ids=(), board: str | None = None, changes: str | None = None,
            notes: str | None = None) -> dict:
    """Record the reviewer's decision on the board. Without IDs the whole brief is approved.

    `notes` (defects, rights, provenance) are kept with an approval; `changes` withholds it."""
    doc = load(folder)
    if not reviewer:
        raise ValueError("Name the reviewer")
    if ids:
        known = {r["id"] for r in doc["roles"]}
        missing = sorted(set(ids) - known)
        if missing:
            raise ValueError(f"Unknown roles {missing}")
        for r in doc["roles"]:
            if r["id"] in ids:
                r["status"] = "approved"
    else:
        undecided = [c["topic"] for c in doc["conflicts"] if c.get("status") == "open"]
        if undecided and not changes:
            error = ValueError(f"Decide the open conflicts first (./art brief decide): {undecided}")
            error.answer = {"ok": False, "code": "open_brief_conflict", "error": str(error), **approval_action(folder, doc)}
            raise error
        open_items = [c for c in doc["conflicts"] if c.get("status") == "proposed"]
        doc["approval"] = {"status": "changes" if changes else "approved", "reviewer": reviewer, "at": now(),
                           "board": board, "changes": changes, "open_conflicts_at_approval": len(open_items)}
        if notes:
            doc["approval"]["notes"] = notes
        if not changes:
            for r in doc["roles"]:
                if r["status"] == "proposed":
                    r["status"] = "approved"
            for c in doc["conflicts"]:
                if c.get("status") == "proposed":
                    c["status"] = "approved"
    save(folder, doc)
    return {"ok": True, "approval": doc["approval"], "approved_roles": sum(r["status"] == "approved" for r in doc["roles"])}


def status(folder) -> dict:
    doc = load(folder)
    roles = doc["roles"]
    by_role = {}
    for r in roles:
        by_role.setdefault(r["role"], []).append(f"{r['ref']}" + (f"/{r['view']}" if r.get("view") else ""))
    flags = [{"ref": rid, **f} for rid, ref in doc["references"].items() for f in ref.get("flags", [])
             if f.get("severity") in ("warn", "block")]
    out = {"ok": True, "brief": str(brief_path(folder)), "name": doc["name"],
            "references": {rid: {"views": list(ref.get("views", {})), "note": ref["note"]} for rid, ref in doc["references"].items()},
            "roles": by_role, "unused_roles": [r for r in ROLES if r not in by_role],
            "answer_keys": doc["answer_keys"],
            "statuses": {s: sum(r["status"] == s for r in roles) for s in STATUSES},
            "prepared": all(ref.get("prepare") for ref in doc["references"].values()) and bool(doc["references"]),
            "extracted": sorted(doc.get("targets", {})),
            "flags": flags, "conflicts": [{k: c.get(k) for k in ("topic", "decision", "status")} for c in doc["conflicts"]],
            "gaps": [{k: g.get(k) for k in ("what", "plan")} for g in doc["gaps"]],
            "approval": doc["approval"], "problems": validate(doc)}
    if out["problems"]:
        out["next"] = "./art describe brief"
    elif any(row.get("status") == "open" for row in doc["conflicts"]):
        out.update(approval_action(folder, doc))
    elif not out["references"]:
        out.update(action="provide_reference", message="Supply a reference image and a note of what to use.",
                   next="./art describe brief")
    elif not out["prepared"]:
        out["next"] = command("prepare", folder)
    elif not out["extracted"]:
        out["next"] = command("extract", folder)
    elif not doc.get("merged"):
        out["next"] = command("merge", folder)
    else:
        out.update(approval_action(folder, doc))
    return out


def pair_args(args) -> list[tuple[str, str]]:
    """IMAGE [NOTE] IMAGE [NOTE] ... -> [(image, note)]. An argument naming an image file starts a pair."""
    out = []
    for a in args:
        if Path(a).suffix.lower() in IMAGES and Path(a).expanduser().is_file():
            out.append((a, ""))
        elif Path(a).suffix.lower() in IMAGES:
            raise ValueError(f"image not found: {a} (relative paths start at the current directory, {Path.cwd()})")
        elif out and not out[-1][1]:
            out[-1] = (out[-1][0], a)
        else:
            raise ValueError(f"{a!r} is neither an image file nor a note after one; give IMAGE [NOTE] pairs")
    return out


def describe() -> dict:
    return {"ok": True, "schema": SCHEMA, "guide": "docs/artpipe/REFERENCES.md", "roles": list(ROLES),
            "single_source_roles": list(SINGLE_SOURCE),
            "start": "./art brief intake DIR IMAGE \"NOTE\" [IMAGE \"NOTE\" ...] [--approve agent]  (DIR: a new folder "
                     "for the brief; image paths are relative to the current directory. One call; "
                     "prints roles, items, palette, conflicts, gaps and each choice with its default and command. "
                     "No image viewing and no checks first: it reports missing weights itself. Without --approve: "
                     "./art brief approve DIR --reviewer agent.)",
            "actions": {
                "intake": "DIR [IMAGE [NOTE] ...] [--note TEXT] [--items NAME,...] [--approve REVIEWER] [--ask] "
                          "[--describe] (no images: measure again after a change)",
                "init": "DIR [--name NAME] [--title TITLE]",
                "add": "DIR IMAGE --note TEXT [--id ID] [--role ROLE|JSON ...] [--ignore WORD ...] [--licence TEXT] [--source URL] [--answer-key VIEW|all]",
                "role": "DIR JSON (a role with ref)",
                "fact": "DIR TEXT [--item NAME --colour #RRGGBB]",
                "edit": "DIR ROLE_ID|REF|REF/VIEW JSON (a role also takes {\"description\": TEXT})",
                "prepare": "DIR [--ref ID ...] [--no-pose] [--ask] [--min-figure-px 512] [--max-cast 5] [--min-sharpness 0.14]",
                "extract": "DIR [--ref ID ...] [--masks sam3|none] [--no-pose] [--describe]",
                "merge": "DIR [--max-colour-de 10] [--max-proportion-diff 0.08]",
                "board": "DIR --out PNG|DIR",
                "status": "DIR",
                "decide": "DIR TOPIC --use SOURCE --reason TEXT [--by NAME]",
                "approve": "DIR --reviewer NAME [--notes TEXT] [--role ID ...] [--changes TEXT] (--notes keeps review notes with the approval; --changes withholds it; open conflicts must be decided)",
                "check": "DIR IMAGE ... [--view front] [--out DIR] [--mask IMAGE=MASK] [--limit NAME=VALUE] [--phrase ITEM=PHRASE] [--blocking GATE,...|all]",
                "recolour": "DIR IMAGE --out PNG [--mask MASK] [--phrase ITEM=PHRASE]"}}


def add_parser(sub) -> None:
    cmd = sub.add_parser("brief", help="character brief: reference images, roles, intake board")
    acts = cmd.add_subparsers(dest="brief_action", required=True)
    p = acts.add_parser("intake", help="one call: images and notes in, compact summary out (start here)")
    p.add_argument("dir")
    p.add_argument("pairs", nargs="*", metavar="IMAGE [NOTE]",
                   help="each image, optionally followed by a short note of what to take from it")
    p.add_argument("--note", default="", help="one note for all images (or for images given without a note)")
    p.add_argument("--name")
    p.add_argument("--items", action="append", default=[], help="outfit item names (skips the SAM 3 sweep); repeat")
    p.add_argument("--ask", action="store_true", help="also ask the vision reviewer about every view (counted)")
    p.add_argument("--describe", action="store_true", help="also write style text with the vision reviewer (counted)")
    p.add_argument("--approve", metavar="REVIEWER", help="approve the defaults in the same call (e.g. agent)")
    p = acts.add_parser("init", help="start a brief folder")
    p.add_argument("dir")
    p.add_argument("--name")
    p.add_argument("--title")
    p = acts.add_parser("add", help="add a reference image with a note and roles")
    p.add_argument("dir")
    p.add_argument("image")
    p.add_argument("--id")
    p.add_argument("--note", default="")
    p.add_argument("--source")
    p.add_argument("--licence")
    p.add_argument("--role", action="append", default=[], help="a role name or JSON object; repeat")
    p.add_argument("--ignore", action="append", default=[], help="something in this image never to take; repeat")
    p.add_argument("--answer-key", nargs="?", const="all", help="hold this image (or one VIEW) out to grade generated views")
    p = acts.add_parser("role", help="add one role as JSON with ref")
    p.add_argument("dir")
    p.add_argument("spec")
    p = acts.add_parser("fact", help="add a plain fact, optionally a colour claim checked by merge")
    p.add_argument("dir")
    p.add_argument("text")
    p.add_argument("--source", default="user")
    p.add_argument("--item")
    p.add_argument("--colour")
    p = acts.add_parser("edit", help="correct a role, a reference or a split view")
    p.add_argument("dir")
    p.add_argument("target", help="role ID, reference ID or REF/VIEW")
    p.add_argument("changes", help="JSON object")
    p = acts.add_parser("prepare", help="split sheets, remove backgrounds, flag problems")
    p.add_argument("dir")
    p.add_argument("--ref", action="append", default=[])
    p.add_argument("--no-pose", action="store_true", help="skip DWPose view checks and labels")
    p.add_argument("--min-figure-px", type=int, default=512)
    p.add_argument("--max-cast", type=float, default=5.0, help="a*b* shift of neutral pixels that counts as a cast")
    p.add_argument("--min-sharpness", type=float, default=0.14)
    p.add_argument("--ask", action="store_true",
                   help="also ask the configured vision reviewer about text over the figure and hidden feet or hands")
    p = acts.add_parser("extract", help="measure targets per role")
    p.add_argument("dir")
    p.add_argument("--ref", action="append", default=[])
    p.add_argument("--masks", choices=("sam3", "none"), default="sam3")
    p.add_argument("--no-pose", action="store_true")
    p.add_argument("--describe", action="store_true", help="ask the configured vision reviewer for short style text")
    p = acts.add_parser("merge", help="merge targets, record conflicts and gaps")
    p.add_argument("dir")
    p.add_argument("--max-colour-de", type=float, default=10.0)
    p.add_argument("--max-proportion-diff", type=float, default=0.08)
    p = acts.add_parser("board", help="render the intake board")
    p.add_argument("dir")
    p.add_argument("--out", required=True)
    p = acts.add_parser("status", help="summarize a brief")
    p.add_argument("dir")
    p = acts.add_parser("decide", help="settle a conflict: which source to use, and why")
    p.add_argument("dir")
    p.add_argument("topic", help="conflict topic, e.g. colour:hair")
    p.add_argument("--use", required=True, help="a source in the conflict's values (a role ID, or note)")
    p.add_argument("--reason", required=True)
    p.add_argument("--by", default="user")
    p = acts.add_parser("approve", help="record the reviewer's decision on the board")
    p.add_argument("dir")
    p.add_argument("--reviewer", required=True)
    p.add_argument("--role", action="append", default=[])
    p.add_argument("--board")
    p.add_argument("--notes", help="review notes (defects, rights) kept with the approval")
    p.add_argument("--changes", help="request changes instead of approving")
    p = acts.add_parser("check", help="grade generated images against the brief")
    p.add_argument("dir")
    p.add_argument("images", nargs="+")
    p.add_argument("--view", default="front", help="view label the images show (default front)")
    p.add_argument("--out", help="folder for masks and check.json (default BRIEF/checks)")
    p.add_argument("--mask", action="append", default=[], help="IMAGE=MASK figure mask; repeat")
    p.add_argument("--limit", action="append", default=[], help="NAME=VALUE overrides a limit; repeat")
    p.add_argument("--phrase", action="append", default=[], help="ITEM=PHRASE adds a SAM 3 phrase for an item; repeat")
    p.add_argument("--blocking", action="append", default=[],
                   help="advisory gates that also fail the image (colours, accents, hair, proportions, pose, hands or all)")
    p = acts.add_parser("recolour", help="local fix: move items that miss the brief's palette onto it")
    p.add_argument("dir")
    p.add_argument("image")
    p.add_argument("--out", required=True)
    p.add_argument("--mask", help="figure mask (default: alpha or flat background)")
    p.add_argument("--phrase", action="append", default=[], help="ITEM=PHRASE adds a SAM 3 phrase; repeat")


def dispatch(args) -> dict:
    act = args.brief_action
    if getattr(args, "ask", False) or getattr(args, "describe", False):
        import art_config
        from user_extensions import needs_config, role_config
        try:
            role_config("describe", art_config.load(), block="ask")
        except art_config.ConfigProblem as exc:
            return {"ok": False, "error": "Brief requires configuration", "needs_config": [needs_config(exc)]}
    if act == "intake":
        import refbrief_intake

        return refbrief_intake.intake(args.dir, pair_args(args.pairs), note_all=args.note, name=args.name,
                                      items=[i.strip() for x in args.items for i in x.split(",") if i.strip()],
                                      ask=args.ask, describe=args.describe, approve=args.approve)
    if act == "init":
        return init(args.dir, args.name, args.title)
    if act == "add":
        return add(args.dir, args.image, ref_id=args.id, note=args.note, source=args.source, licence=args.licence,
                   roles=args.role, ignore=args.ignore, answer_key=args.answer_key)
    if act == "role":
        return add_role(args.dir, args.spec)
    if act == "fact":
        return add_fact(args.dir, args.text, args.source, args.item, args.colour)
    if act == "edit":
        return edit(args.dir, args.target, json.loads(args.changes))
    if act == "status":
        return status(args.dir)
    if act == "decide":
        return decide(args.dir, args.topic, args.use, args.reason, args.by)
    if act == "approve":
        return approve(args.dir, args.reviewer, args.role, args.board, args.changes, args.notes)
    if act in ("check", "recolour"):
        import refbrief_check

        return refbrief_check.dispatch(args)
    import refbrief_steps

    if act == "prepare":
        return refbrief_steps.prepare(args.dir, refs=args.ref, pose=not args.no_pose, min_figure_px=args.min_figure_px,
                                      max_cast=args.max_cast, min_sharpness=args.min_sharpness, ask=args.ask)
    if act == "extract":
        return refbrief_steps.extract(args.dir, refs=args.ref, masks=args.masks, pose=not args.no_pose,
                                      describe=args.describe)
    if act == "merge":
        return refbrief_steps.merge(args.dir, max_colour_de=args.max_colour_de,
                                    max_proportion_diff=args.max_proportion_diff)
    if act == "board":
        import refbrief_board

        return refbrief_board.board(args.dir, args.out)
    raise ValueError(f"Unknown brief action {act}")
