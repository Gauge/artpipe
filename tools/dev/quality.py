"""Workflow evidence summaries. Only the rebuild command scans runs."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import tempfile

from paths import contained
from quality_evidence import collect, verdict
import showcase

CACHE = "data/artpipe/cache/quality.json"
LOG = "data/artpipe/feedback/owner.jsonl"
INDEPENDENT = "output/validation/indreview/ratings.jsonl"
RATINGS = {"usable": "pass", "usable with fixes": "partial", "poor": "fail", "broken": "fail"}
OUTCOMES = ("pass", "partial", "fail", "unscored")


def independent(home, kind=None):
    """Read only the review ledger. Paths refer to the take that was judged."""
    try:
        stream = contained(home, INDEPENDENT).open("rb")
    except FileNotFoundError:
        return
    with stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            keys = ("kind", "id", "reviewer", "rating", "defect")
            if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in keys):
                continue
            if (kind and row["kind"] != kind and showcase.ALIAS_OF.get(row["kind"]) != kind) or row["rating"] not in RATINGS:
                continue
            outputs = row.get("outputs")
            path = outputs[0] if isinstance(outputs, list) and outputs and isinstance(outputs[0], str) else None
            yield dict({k: row[k] for k in keys}, source="independent", report=INDEPENDENT,
                       path=path, verdict=RATINGS[row["rating"]], note=row["defect"])


def review_key(row):
    """A showcase example or a legacy run output. Workflow notes have neither."""
    return row.get("example_key") or row.get("path")


def latest(home):
    """Fold the append-only log in file order. An empty snapshot clears its key."""
    path = contained(home, LOG)
    rows = {}
    if path.exists():
        with path.open(encoding="utf8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or not row.get("kind"):
                        continue
                    # Examples may share an output or gain a new primary file.
                    # Only older run reviews use the output path as their ID.
                    if row.get("example_id") is not None and not row.get("example_key"):
                        row["example_key"] = f"showcase/{row['kind']}/{row['example_id']}"
                    row.setdefault("path", None)
                    key = review_key(row) or row["kind"]
                    if any(row.get(k) for k in ("rating", "verdict", "note", "tags")):
                        rows[key] = row
                    else:
                        rows.pop(key, None)
                except (ValueError, KeyError, TypeError):
                    continue
    return rows


def summarize(base, feedback):
    observations = list(base.get("observations", []))
    ratings = Counter()
    follow_ups = list(base.get("follow_ups", []))
    for row in feedback:
        if review_key(row):
            if row.get("rating"):
                ratings[str(row["rating"])] += 1
            observations.append(dict(source="owner", path=row["path"], report=LOG, verdict=verdict(row.get("verdict")),
                                     note=row.get("note"), rating=row.get("rating"), tags=row.get("tags")))
        elif row.get("note"):
            follow_ups.append(dict(report=LOG, note=row["note"]))
    counts = defaultdict(lambda: dict.fromkeys(OUTCOMES, 0))
    for row in observations:
        counts[row["source"]][row.get("verdict") or "unscored"] += 1

    def distinct(field):
        return sorted({r[field] for r in observations if r.get(field)})

    paths = [p for p in distinct("path") if not p.endswith("/error.log")]
    # A code digest is a fallback for older runs that did not store Git HEAD.
    dated = [(m[1], r) for r in observations if r.get("revision")
             if (m := re.match(r"output/artpipe/(\d{8}T\d{6}Z-[\da-f]+)/", r.get("path", "")))]
    run, last = max(dated, key=lambda pair: (pair[0], len(pair[1]["revision"]) < 64), default=(None, {}))
    worst = [r for result in ("fail", "partial") for r in observations if r.get("verdict") == result]
    defects = [r for r in worst if r.get("note") or r.get("tags")]
    notes = [r for r in observations if r.get("note") and not r.get("verdict")]
    metrics = Counter(k for r in observations for k, v in r.get("health", {}).get("metrics", {}).items()
                      if v is not None)
    return dict(outputs=len(paths), inputs=len(distinct("input")), cases=distinct("case"),
                styles=distinct("style"), subjects=distinct("subject"), counts=dict(counts),
                owner_ratings=dict(ratings), human_reviewed=bool(counts.keys() & {"owner", "human"}),
                last_verified=last.get("revision"), run=run, metrics=dict(metrics),
                purpose_class=base.get("purpose_class"), audit_rank=base.get("audit_rank"),
                worst=worst[:3], defects=defects, notes=notes, follow_ups=follow_ups,
                reports=base.get("reports", []))


def snapshot(home):
    bases = {}
    try:
        data = json.loads(contained(home, CACHE).read_text(encoding="utf8"))
        if data.get("version") == 1:
            bases = data["records"]
    except (OSError, ValueError, AttributeError, KeyError):
        pass
    # A fresh review is visible without scanning runs or rewriting the cache.
    for row in independent(home):
        base = bases.setdefault(row["kind"], {})
        base.setdefault("observations", []).append(row)
        base.pop("counts", None)  # recompute the summary at join time
    return bases


def records(home, kinds, *, details=False):
    # Join at read time so log appends and clears survive concurrent rebuilds.
    return join(snapshot(home), latest(home), kinds, details=details)


def join(bases, feedback, kinds, *, details=False):
    owner = defaultdict(list)
    for row in feedback.values():
        owner[row["kind"]].append(row)
        if row["kind"] in showcase.ALIAS_OF:
            owner[showcase.ALIAS_OF[row["kind"]]].append(row)
        elif (ek := row.get("example_key") or "") and ek.startswith("showcase/"):
            sec = ek.split("/")[1]
            if sec in showcase.ALIAS_OF and showcase.ALIAS_OF[sec] != row["kind"]:
                owner[showcase.ALIAS_OF[sec]].append(row)
    result = {}
    for kind in kinds:
        if kind in showcase.MERGED and kind not in bases:
            members = [m for m in (kind, *showcase.MERGED[kind][2]) if m in bases]
            merged_obs = [obs for m in members for obs in bases[m].get("observations", [])]
            merged_follow = [f for m in members for f in bases[m].get("follow_ups", [])]
            merged_reports = list(dict.fromkeys(r for m in members for r in bases[m].get("reports", [])))
            base = ({"observations": merged_obs, "follow_ups": merged_follow, "reports": merged_reports}
                    if members else {})
            indexed = bool(members)
        else:
            base = bases.get(kind, {})
            indexed = kind in bases
        info = (summarize(base, owner[kind]) if owner[kind] or "counts" not in base
                else {k: v for k, v in base.items() if k != "observations"})
        info["indexed"] = indexed
        if details:
            info.update(evidence=base.get("observations", []), owner=owner[kind])
        result[kind] = info
    return result


def brief(info):
    human = "yes" if info["human_reviewed"] else "none recorded"
    revision = info["last_verified"] or ""
    code = ("sha256 " if len(revision) == 64 else "") + revision[:10]

    def count(n, name):
        return f"{n} {name}" + ("" if n == 1 else "s")

    coverage = ", ".join([count(info["outputs"], "output"), count(info["inputs"], "known input"),
                          count(len(info["styles"]), "style")])
    lines = ([f"{coverage} · human {human} · {info['purpose_class'] or 'unclassified'}"]
             if info["indexed"] else ["Run tools/dev/art-dev quality to index evidence"])
    counts = info["counts"]
    if counts:
        results = []
        for source, row in counts.items():
            values = []
            if any(row[o] for o in OUTCOMES[:3]):
                values.append("/".join(str(row[o]) for o in OUTCOMES[:3]))
            if row["unscored"]:
                values.append(f"{row['unscored']} unscored")
            results.append(source + " " + " + ".join(values))
        lines.append("pass/partial/fail · " + " · ".join(results))
    ratings = count(sum(info["owner_ratings"].values()), "owner rating")
    if info["indexed"]:
        lines.append(f"verified {code or 'revision unknown'} · {ratings}")
    elif info["owner_ratings"]:
        lines.append(ratings)
    return lines


def command(home, kinds, kind, source=None):
    if source == "independent":
        rows = list(independent(home, kind))
        if kind and kind not in kinds and not rows:
            raise ValueError("Unknown kind. See ./art list")
        return dict(ok=True, source=source, kind=kind, ratings=rows)
    if kind:
        info = records(home, [kind], details=True)[kind]
        if kind not in kinds and not info["indexed"]:
            raise ValueError("Unknown kind. See ./art list")
        return dict(ok=True, kind=kind, quality=info)
    bases = collect(home, kinds)
    for base in bases.values():
        base.update(summarize(base, []))
    path = contained(home, CACHE)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(version=1, built=datetime.now(timezone.utc).isoformat(), records=bases)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as tmp:
        json.dump(data, tmp, ensure_ascii=False, allow_nan=False)
    Path(tmp.name).replace(path)
    sources = Counter(r["source"] for base in bases.values() for r in base["observations"])
    sources["owner"] = sum(bool(review_key(row)) for row in latest(home).values())
    sources["independent"] = sum(1 for _ in independent(home))
    return dict(ok=True, cache=CACHE, kinds=len(bases), registered=len(kinds), sources=sources)


def display(info):
    """The same text for the interactive gallery and offline export."""
    lines = brief(info)
    for title, values in (("Styles", info["styles"]), ("Subjects", info["subjects"]),
                          ("Health metrics", sorted(info["metrics"]))):
        if values:
            lines.append(title + " · " + ", ".join(values))
    if info["owner_ratings"]:
        lines.append("Owner ratings · " + ", ".join(f"{k}★ × {n}" for k, n in sorted(info["owner_ratings"].items())))
    for row in info["worst"]:
        lines.append(f"{row['verdict']} · {row['source']} · {row.get('path') or row['report']}")
    for row in info["defects"] + info["notes"]:
        text = row.get("note") or ", ".join(row.get("tags", []))
        lines.append(f"Review note · {row.get('path') or row['report']} · {text}")
    for row in info["follow_ups"]:
        lines.append(f"Follow-up · {row['report']} · {row['note']}")
    lines.extend(info["reports"])
    return lines
