"""Record verified downloads in the checkout's licence reference."""
import json
import re
import secrets
from urllib.parse import urlsplit

from installation import LOG

END = "<!-- END VERIFIED DOWNLOADS -->"
HEADER = (
    "\n\n## Verified downloads\n\n"
    "Recorded by `./art licenses --download ID ...` from verified entries in the runtime download log.\n\n"
    "| Local file and source | License | Bytes | SHA-256 |\n"
    "|---|---|---:|---|\n"
)


def _row(record):
    source = record["source"]
    path = record["path"]
    license_name = record["license"]
    if (urlsplit(source).scheme != "https" or not urlsplit(source).hostname
            or any(c.isspace() or c in "<>|" for c in source)):
        raise ValueError(f"Invalid source URL for {record['id']}")
    if any(c in path + license_name for c in "\r\n|`[]<>") or not path or not license_name:
        raise ValueError(f"Invalid path or licence for {record['id']}")
    digest, size = record["sha256"], record["bytes"]
    if not re.fullmatch(r"[a-f0-9]{64}", digest) or type(size) is not int or size <= 0:
        raise ValueError(f"Invalid verification fields for {record['id']}")
    return f"| [`{path}`](<{source}>) | {license_name} | {size:,} | `{digest}` |"


def write_document(path, text):
    path = path.resolve()
    staged = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with staged.open("x", encoding="utf-8") as stream:
            stream.write(text)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def record(home, doc_path, ids):
    wanted = dict.fromkeys(ids)
    records = {}
    try:
        log = (home / LOG).open(encoding="utf-8")
    except FileNotFoundError:
        raise ValueError("Nothing has been downloaded with Artpipe yet.") from None
    with log:
        for line in log:
            try:
                item = json.loads(line)
            except ValueError:  # A writer can leave an incomplete last line.
                continue
            if (isinstance(item, dict) and item.get("status") == "verified"
                    and item.get("id") in wanted and item.get("source")):
                records[item["id"]] = item
    missing = wanted.keys() - records.keys()
    if missing:
        raise ValueError("No verified download for: " + ", ".join(sorted(missing)))
    original = doc_path.read_text(encoding="utf-8")
    before, marker, after = original.partition(END)
    if not marker:
        before, after = original.rstrip() + HEADER, "\n"
    known = set(before.splitlines())
    added = []
    for id_ in wanted:
        row = _row(records[id_])
        if row not in known:
            before += row + "\n"
            known.add(row)
            added.append(id_)
    if added:
        write_document(doc_path, before + END + after)
    return {"ok": True, "recorded": added, "already_recorded": [id_ for id_ in wanted if id_ not in added]}
