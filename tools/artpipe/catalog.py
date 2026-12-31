"""Index immutable Artpipe results and record reviewed, hash-bound approvals."""

import hashlib
import json
from datetime import date, datetime, timezone

import model_profiles
from art_store import limit_rows, project_path
from runs import Run, sha


SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, goal TEXT NOT NULL, seed INTEGER,
    model TEXT, date TEXT NOT NULL, review TEXT NOT NULL, detail TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS assets_date ON assets(date, id);
CREATE TABLE IF NOT EXISTS asset_tags (
    tag TEXT NOT NULL, asset TEXT REFERENCES assets(id) ON DELETE CASCADE,
    PRIMARY KEY(tag, asset)
);
CREATE INDEX IF NOT EXISTS asset_tag_owner ON asset_tags(asset);
"""
FILTERS = ("kind", "goal", "seed", "model", "review", "date")
STATES = ("pending", "reviewed", "accepted")
BAD_RECORD = (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError)


def _reviews(root, errors):
    """Select the most recently edited bundle entry for each immutable result."""
    folder = project_path(root, "output/review")
    found = {}
    for path in folder.glob("*/review.json"):
        if path.parent.name.startswith("."):
            continue  # Run.bundle stages here before its atomic rename.
        try:
            raw = project_path(root, path).read_bytes()
            bundle = json.loads(raw)
            order = (path.stat().st_mtime_ns, path)
            digest = hashlib.sha256(raw).hexdigest()
            for asset in bundle["assets"]:
                key = (asset.get("manifest", bundle["manifest"]),
                       asset.get("manifest_sha256", bundle["manifest_sha256"]), asset["id"])
                if key in found and found[key][0] > order:
                    continue
                found[key] = order, {
                    "review_path": path.relative_to(root).as_posix(),
                    "review_sha256": digest,
                    "review": "reviewed" if asset.get("reviewed") is True else "pending",
                    "reviewer": asset.get("reviewer", bundle.get("reviewer")),
                    "rights": asset.get("rights", ""),
                    "manual_edits": asset.get("manual_edits", ""),
                    "defects": asset.get("defects", ""),
                    "tags": asset.get("tags", []),
                }
        except BAD_RECORD as exc:
            errors.append(f"{path.relative_to(root)}: {exc}"[:240])
    return {key: record for key, (_, record) in found.items()}


def _files(run, name):
    row = run.done[name]
    primary = run.verified(name)
    files = dict(row.get("files", {}))
    if primary.is_file():
        files[primary.relative_to(run.folder / name).as_posix()] = row["result"]["sha256"]
    inventory = []
    for leaf, digest in sorted(files.items()):
        path = run.folder / name / leaf
        if path != primary:
            path = run.verified(name, leaf)
        inventory.append({"path": path.relative_to(run.root).as_posix(),
                          "sha256": digest, "bytes": path.stat().st_size})
    return inventory


def _records(root, path, reviews):
    digest = sha(project_path(root, path))
    run = Run(root, path.relative_to(root).as_posix(), home=root)
    state, job = run.state, run.state["job"]
    try:
        day = datetime.strptime(state["id"].split("-")[0], "%Y%m%dT%H%M%SZ").date()
    except ValueError:
        day = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).date()
    for step in run.steps:
        if step["id"] not in run.done:
            continue
        name, kind = step["id"], step["kind"]
        result = run.done[name]["result"]
        model = step.get("model", step.get("engine"))
        if model_profiles.fixed_video_engine(step):
            model = step["engine"]
        elif kind in model_profiles.FAMILIES:
            # Before explicit engine pinning, omitted image engines meant Anima.
            legacy = kind in model_profiles.DRAW + model_profiles.REPAIR and not (
                {"model", "variant", "engine", "recolor"} & step.keys())
            model = "anime" if legacy else model_profiles.model_id(step)
        elif kind == "voice" and not model:
            model = "kokoro"
        # Older manifests retain the expanded step but may lack the original goal.
        brief = job.get("briefs", {}).get(name, state.get("brief", job.get("brief", step)))
        goal = brief.get("goal") if isinstance(brief, dict) else None
        review = reviews.get((run.manifest, digest, name), {})
        tags = state.get("tags", []) + job.get("tags", []) + review.get("tags", [])
        if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
            raise ValueError("Expected tags to be a list of strings")
        files = _files(run, name)
        yield {
            "id": f"{state['id']}/{name}", "kind": kind, "seed": step.get("seed", job.get("seed")),
            "goal": goal or state.get("goal", job.get("goal", kind)), "brief": brief,
            "model": model, "profile": state.get("models", {}).get(model), "date": day.isoformat(),
            "manifest": run.manifest, "manifest_sha256": digest, "files": files,
            "path": result["path"], "sha256": result.get("sha256"),
            "bytes": result.get("bytes", sum(f["bytes"] for f in files)),
            "size": result.get("size"), "warnings": result.get("warnings", []),
            "review": "pending", "reviewer": None, "rights": "", "manual_edits": "", "defects": "",
            **review, "tags": sorted(set(tags)),
        }
    if digest != sha(path):
        raise ValueError("Manifest changed during indexing, try again")


def index(root, db):
    total, errors = 0, []
    reviews = _reviews(root, errors)
    for path in sorted(project_path(root, "output/artpipe").glob("*/manifest.json")):
        try:
            records = list(_records(root, path, reviews))
            with db:
                db.execute("BEGIN IMMEDIATE")
                for record in records:
                    key = record["id"]
                    detail = json.dumps(record, ensure_ascii=False)
                    old = db.execute("SELECT review,detail FROM assets WHERE id=?", (key,)).fetchone()
                    if old and old["detail"] == detail:
                        continue
                    if old and old["review"] == "accepted":
                        if json.loads(old["detail"])["manifest_sha256"] != record["manifest_sha256"]:
                            raise ValueError(f"Accepted manifest changed for {key}")
                        continue  # Preserve reviewer, approval time and evidence.
                    db.execute("""INSERT OR REPLACE INTO assets
                        (id,kind,goal,seed,model,date,review,detail)
                        VALUES (:id,:kind,:goal,:seed,:model,:date,:review,:detail)""",
                               {**record, "detail": detail})
                    db.executemany("INSERT INTO asset_tags VALUES (?,?)",
                                   ((tag, key) for tag in record["tags"]))
            total += len(records)
        except BAD_RECORD as exc:
            errors.append(f"{path.relative_to(root)}: {exc}"[:240])
    info = {"ok": not errors, "indexed": total}
    if errors:
        info.update(failed=len(errors), errors=errors[:3])
    return info


def query(db, *, limit=10, tag=None, **filters):
    clauses, values = [], []
    for field, value in filters.items():
        if field not in FILTERS:
            raise ValueError(f"Unknown filter {field}")
        if value is not None:
            if field == "date":
                value = date.fromisoformat(value).isoformat()
            clauses.append(field + "=?")
            values.append(value)
    if tag is not None:
        clauses.append("id IN (SELECT asset FROM asset_tags WHERE tag=?)")
        values.append(tag)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    rows = db.execute("SELECT id,kind,goal,seed,model,date,review FROM assets" + where +
                      " ORDER BY date DESC,id DESC LIMIT ?", [*values, limit_rows(limit)])
    return {"ok": True, "assets": [dict(row) for row in rows]}


def show(db, key):
    row = db.execute("SELECT detail FROM assets WHERE id=?", (key,)).fetchone()
    if not row:
        raise ValueError("Unknown asset. Use catalog index and catalog query")
    return {"ok": True, "asset": json.loads(row["detail"])}


def promote(root, db, key, reviewer=None, *, signer=None):
    """Approve an unchanged bundle. A future signer can return a C2PA sidecar reference."""
    asset = show(db, key)["asset"]
    before = json.dumps(asset, ensure_ascii=False)
    if asset["review"] != "reviewed":
        raise ValueError("Only reviewed assets can be promoted")
    if reviewer is not None and asset["reviewer"] and reviewer != asset["reviewer"]:
        raise ValueError("Reviewer differs from the recorded review")
    reviewer = reviewer or asset["reviewer"]
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Identify the reviewer in review.json or with --reviewer")
    path = project_path(root, asset["review_path"])
    raw = path.read_bytes()
    if (hashlib.sha256(raw).hexdigest() != asset["review_sha256"] or
            sha(project_path(root, asset["manifest"])) != asset["manifest_sha256"]):
        raise ValueError("Review or manifest changed. Re-index before promotion")
    run = Run(root, asset["manifest"], home=root)
    name = key.split("/")[1]
    step = next(step for step in run.steps if step["id"] == name)
    entries = [entry for entry in json.loads(raw)["assets"] if entry["id"] == name]
    if (run.observed()["state"] not in ("ok", "failed", "interrupted")
            or name not in run.done or len(entries) != 1 or entries[0].get("reviewed") is not True
            or any(entries[0][k] != step[k] for k in ("kind", "seed"))):
        raise ValueError("Invalid review entry")
    expected = {leaf: sha(path) for leaf, path in run.delivery_files(step)}
    if entries[0]["files"] != expected or any(
        sha(project_path(root, path.parent / name / leaf)) != digest
        for leaf, digest in expected.items()
    ):
        raise ValueError("Review files differ from the recorded delivery")
    asset.update(review="accepted", reviewer=reviewer.strip(),
                 accepted_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    if signer is not None:
        asset["credentials"] = signer(asset)
    with db:
        changed = db.execute("""UPDATE assets SET review='accepted', detail=?
                                WHERE id=? AND review='reviewed' AND detail=?""",
                             (json.dumps(asset, ensure_ascii=False), key, before))
        if not changed.rowcount:
            raise ValueError("Catalog changed during promotion. Check the review")
    return {"ok": True, "id": key, "review": "accepted", "reviewer": asset["reviewer"]}
