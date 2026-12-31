"""Keep full capability instructions visible when their short guides change."""

from hashlib import sha256
import json
from pathlib import Path
import re

RECORD = "doc-rules.json"
RULE_BREAK = re.compile(r"\n+|(?<=[.!?])\s+(?=[A-Z`])")
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.M)
GUIDE_FIELDS = {"short_guide", "guide_doc", "results", "issues"}


def normalize(text):
    return " ".join(text.split())


def rules(text):
    """Index each sentence or Markdown row by its wording, independent of order."""
    found = {}
    for segment in RULE_BREAK.split(text):
        rule = normalize(segment)
        if rule and not rule.startswith(("#", "```", "~~~")):
            found[sha256(rule.encode()).hexdigest()[:16]] = rule
    return found


def record_data(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) - {"rules", "moves"} or not isinstance(data.get("rules"), dict):
        raise ValueError("Expected a rules object and optional moves in doc-rules.json")
    tracked, moves = data["rules"], data.get("moves", {})
    if any(not re.fullmatch(r"[0-9a-f]{16}", key) or not isinstance(label, str) or not label
           for key, label in tracked.items()):
        raise ValueError("Each tracked rule needs its identifier and an excerpt")
    if not isinstance(moves, dict) or moves.keys() - tracked.keys():
        raise ValueError("Moves must name tracked rule identifiers")
    return tracked, moves


def destination(root, at):
    """Read the reviewer's named Markdown section or describe field."""
    root = root.resolve()
    name, _, fragment = at.partition("#")
    path = (root / name).resolve()
    if not name or Path(name).is_absolute() or not path.is_relative_to(root):
        raise ValueError("the destination must be inside the checkout")
    body = path.read_text(encoding="utf-8")
    if path.name == "manifest.json" and path.parent.parent == root / "tools/artpipe/capabilities":
        fields = fragment.split(".")
        if fields[0] in GUIDE_FIELDS:
            raise ValueError("the destination must be a field in describe --full")
        value = json.loads(body)
        for field in fields:
            if not isinstance(value, dict) or field not in value:
                raise ValueError("the describe field does not exist")
            value = value[field]
        if isinstance(value, str):
            return value
        raise ValueError("name the field that contains the rule text")
    if path.suffix == ".md":
        headings = list(HEADING.finditer(body))
        for index, heading in enumerate(headings):
            slug = re.sub(r"[^\w -]", "", heading[1].lower()).replace(" ", "-")
            if slug == fragment:
                end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
                return body[heading.end():end]
        if not fragment:
            return body
        raise ValueError("the Markdown heading does not exist")
    raise ValueError("name a Markdown page or a full describe field in a capability manifest")


def compare(root, tracked, moves, current, *, require_new=True):
    problems = []
    for key, label in tracked.items():
        if key in current and key not in moves:
            continue
        if key not in moves:
            problems.append(f"Rule {key} was removed or changed: {label!r}. Confirm where it stands in {RECORD}.")
            continue
        move = moves[key]
        if (not isinstance(move, dict) or set(move) != {"at", "text"}
                or any(not isinstance(value, str) or not value.strip() for value in move.values())):
            problems.append(f"Rule {key} {label!r}: give the destination in at and quote the retained rule in text.")
            continue
        try:
            if normalize(move["text"]) not in normalize(destination(root, move["at"])):
                raise ValueError("the confirmed text is missing")
        except (OSError, ValueError) as exc:
            problems.append(f"Rule {key} {label!r}: {move['at']}: {exc.strerror if isinstance(exc, OSError) else exc}")
    if require_new:
        for key, rule in current.items():
            if key not in tracked:
                problems.append(f"New rule {key}: {rule!r}. Run tools/dev/art-dev docs KIND --record-rules.")
    return problems


def check(root, folder, text):
    try:
        tracked, moves = record_data(folder / RECORD)
    except FileNotFoundError:
        return [f"Missing {RECORD}. Run tools/dev/art-dev docs {folder.name} --record-rules."]
    return compare(root, tracked, moves, rules(text))


def record(root, folder, text):
    """Append new sentences without discarding earlier rules or confirming moves."""
    from layer_saves import save_json

    path = folder / RECORD
    exists = path.exists()
    tracked, moves = record_data(path) if exists else ({}, {})
    current = rules(text)
    if problems := compare(root, tracked, moves, current, require_new=False):
        raise ValueError("\n".join(problems))
    new = {key: rule if len(rule) <= 100 else rule[:97] + "..."
           for key, rule in current.items() if key not in tracked}
    if new or not exists:
        data = {"rules": tracked | new, **({"moves": moves} if moves else {})}
        save_json(data, path, ensure_ascii=False, indent=2, trailing_newline=True)
    return path.relative_to(root).as_posix()


def lint(root):
    problems = []
    for manifest in sorted((root / "tools/artpipe/capabilities").glob("*/manifest.json")):
        rel = manifest.relative_to(root).as_posix()
        try:
            doc = json.loads(manifest.read_text(encoding="utf-8"))["doc"]
            problems.extend(f"{rel}: {problem}" for problem in check(root, manifest.parent, doc))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"{rel}: Cannot check capability rules: {exc}")
    return problems
