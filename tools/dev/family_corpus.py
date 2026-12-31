"""Resumable rated-safe Civitai corpora by exact API base-model family."""

import argparse
from contextlib import closing
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "artpipe"))
import gap_corpus as collector
import liked_sweep as sweep
from civitai_survey import _extract_from_comfy_graph, _parse_comfy_payload, parse_image_record
import unliked_sweep as study

TARGET = {"unliked": 5000, "liked": 20000}
CIVITAI_SOURCE = "https://github.com/civitai/civitai/blob/main/packages/civitai-shared/src/basemodel.constants.ts"
IMAGES_DOC = "https://github.com/civitai/civitai-developer-docs/blob/main/site/reference/images.md"
UNLIKED_SORTS = ("Oldest", "Newest")
PAGE_SIZE = 200
TOP500_PERIODS = (*collector.PERIODS, "Week", "Day")
UNKNOWN_FAMILY = "Unknown"


def image_families(source):
    families = set(collector.FAMILIES)
    for block in re.split(r"(?m)^  \{\s*\n", source):
        if not re.search(r"(?m)^    id: BM\.", block):
            continue
        name = re.search(r"""(?m)^    name: (['"])(.*?)\1,""", block)
        if name and re.search(r"(?m)^    type: 'image'", block):
            families.add(name[2])
    return families


def connect(root):
    db = sqlite3.connect(root / "families.sqlite3", timeout=30)
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS families (name TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS candidates (
            tier TEXT, id INTEGER, family TEXT, record TEXT, file TEXT, bytes INTEGER,
            sha256 TEXT, error TEXT, PRIMARY KEY (tier, id)
        );
        CREATE INDEX IF NOT EXISTS candidate_family ON candidates(tier, family, file);
        CREATE TABLE IF NOT EXISTS streams (
            tier TEXT, family TEXT, period TEXT, cursor TEXT, status TEXT, pages INTEGER,
            PRIMARY KEY (tier, family, period)
        );
        CREATE TABLE IF NOT EXISTS parameters (name TEXT PRIMARY KEY, value TEXT);
    """)
    return db


def safe(item):
    return (type(item.get("id")) is int and item.get("type", "image") == "image"
            and item.get("nsfw") is not True and item.get("nsfwLevel") in ("None", "1", "PG", 1)
            and item.get("browsingLevel", 1) == 1 and isinstance(item.get("url"), str)
            and item["url"].startswith("https://image.civitai.com/"))


def reaction_count(stats):
    if not isinstance(stats, dict):
        return None
    values = [stats.get(key, 0) for key in (*collector.WEIGHTS, "dislikeCount")]
    return sum(values) if all(type(value) is int and value >= 0 for value in values) else None


def from_api(item, tier, cutoff, stream):
    if not safe(item):
        return None
    family = item.get("baseModel")
    if not isinstance(family, str) or not family.strip():
        if tier != "top500":
            return None
        family = UNKNOWN_FAMILY
    stats = item.get("stats")
    raw = item.get("meta")
    meta = raw if isinstance(raw, dict) else {}
    try:
        weight = collector.weight(stats)
    except (TypeError, ValueError):
        return None
    row = {"id": item["id"], "family": family, "tier": tier, "url": item["url"],
           "created": item.get("createdAt"), "nsfw_level": item["nsfwLevel"], "stats": stats,
           "weight": weight, "width": item.get("width"), "height": item.get("height"),
           "model_version_ids": item.get("modelVersionIds"), "tags": item.get("tags") or [],
           "meta": raw, "streams": [stream], "prompt": str(meta.get("prompt") or ""),
           "group": "", "media": item.get("type", "image")}
    if (tier == "unliked" and not study.eligible(row, cutoff)) or (tier == "liked" and weight < 100):
        return None
    if tier == "top500" and (reaction_count(stats) or 0) < 500:
        return None
    if not row["created"]:
        return None
    if collector._MINOR.search(row["prompt"]):
        return None
    collector.label_row(row)
    return row


def insert(db, row):
    if row["tier"] == "liked" and db.execute(
            "SELECT 1 FROM candidates WHERE tier='unliked' AND id=? AND file IS NOT NULL", (row["id"],)).fetchone():
        return
    # Preserve verified images while filling in metadata that was missing in a previous snapshot.
    if row["family"] != UNKNOWN_FAMILY:
        db.execute("INSERT OR IGNORE INTO families VALUES (?)", (row["family"],))
    db.execute("""INSERT INTO candidates(tier,id,family,record) VALUES(?,?,?,?)
                  ON CONFLICT(tier,id) DO UPDATE SET record=excluded.record
                  WHERE candidates.family=excluded.family AND length(candidates.record)<length(excluded.record)""",
               (row["tier"], row["id"], row["family"], json.dumps(row, ensure_ascii=False)))


def tag_names(row):
    return {str(tag.get("name") or tag.get("id")) for tag in row["tags"]
            if isinstance(tag, dict) and (tag.get("name") or tag.get("id"))}


def diversify(rows, limit, existing=()):
    """Round-robin observed tag/style/subject/year buckets, giving rare tags first access."""
    present = Counter(tag for row in [*rows, *existing] for tag in tag_names(row))
    covered = Counter(tag for row in existing for tag in tag_names(row))
    buckets = defaultdict(deque)
    for row in rows:
        tags = tag_names(row)
        tag = min(tags, key=lambda name: (covered[name], present[name], name)) if tags else ""
        key = (row["created"][:7], row["style"], row["subject"], row["media"], tag)
        buckets[key].append(row)
    keys = sorted(buckets, key=lambda key: (covered[key[-1]], len(buckets[key]), key))
    queue = deque(buckets[key] for key in keys)
    used = set()
    while queue and len(used) < limit:
        bucket = queue.popleft()
        row = bucket.popleft()
        if row["id"] not in used:
            used.add(row["id"])
            yield row
        if bucket:
            queue.append(bucket)


def normalized(item):
    raw = item.get("meta")
    raw = raw if isinstance(raw, dict) else {}
    parsed = parse_image_record({"id": item["id"], "meta": raw, "width": item["width"],
                                 "height": item["height"], "modelVersionIds": item["model_version_ids"],
                                 "stats": item["stats"], "baseModel": item["family"], "url": item["url"]})
    item["generation"] = {k: v for k, v in parsed.items() if k not in ("prompt", "negative")}
    graph = _parse_comfy_payload(raw.get("comfy") or raw.get("extraMetadata") or raw.get("workflow"))
    graph_settings = _extract_from_comfy_graph(graph["prompt"]) if graph else {}
    item["generation"]["denoise"] = next((raw[k] for k in ("denoise", "Denoising strength", "denoisingStrength")
                                         if k in raw), graph_settings.get("denoise"))
    item["generation"]["hires_settings"] = {k: v for k, v in raw.items()
                                           if "hires" in k.lower() or "upscal" in k.lower()}
    item["rights"] = {"terms": sweep.TERMS, "individual_licence": "unverified", "source": item["url"]}
    return item


def retain_metadata(row):
    try:
        return normalized(row)
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError) as exc:
        row["generation"] = {"parse_error": type(exc).__name__}
        row["rights"] = {"terms": sweep.TERMS, "individual_licence": "unverified", "source": row["url"]}
        return row


def stream_plan(tier):
    if tier == "top500":
        return [(f"top500:{period}", "Most Reactions", period, None) for period in TOP500_PERIODS]
    tag_names = list(study.IMAGE_TAGS.items())
    sorts = ("Most Reactions",) if tier == "liked" else UNLIKED_SORTS
    primary = [(f"feed:{sort}:{period}", sort, period, None)
               for period in collector.PERIODS for sort in sorts]
    probes = []
    for index, (name, tag) in enumerate(tag_names):
        order = sorts[index % len(sorts)]
        period = collector.PERIODS[index % len(collector.PERIODS)]
        probes.append((f"tag:{tag}:{name}:{order}:{period}", order, period, tag))
    return [*primary, *probes]


def page(api, db, family, tier, stream, cutoff):
    stream_id, order, period, tag = stream
    state = db.execute("SELECT * FROM streams WHERE tier=? AND family=? AND period=?",
                       (tier, family, stream_id)).fetchone()
    if state and state["status"] in ("exhausted", "API rejected filter", "ended above cutoff"):
        return state["status"]
    cursor = state["cursor"] if state else None
    params = {"limit": PAGE_SIZE, "withMeta": True, "withTags": True,
              "nsfw": "None", "browsingLevel": 1, "type": "image",
              "sort": order, "period": period}
    if family:
        params["baseModels"] = family
    if tag:
        params["tags"] = tag
    if cursor:
        params["cursor"] = cursor
    doc = api.get("/api/v1/images", params)
    count = state["pages"] if state else 0
    if doc is None:
        status = "API rejected filter" if not cursor and api.last_status in (400, 422) else "API unavailable"
        nxt = cursor
        if api.last_status in (401, 403):
            raise RuntimeError(f"Civitai rated-safe image API returned HTTP {api.last_status}")
    else:
        nxt = (doc.get("metadata") or {}).get("nextCursor")
        status = "exhausted" if tag or not nxt or nxt == cursor else "open"
        items = doc.get("items") or []
        if tier == "top500":
            scores = [reaction_count(item.get("stats")) for item in items]
            if scores and all(score is not None for score in scores) and max(scores) < 500:
                status = "exhausted"
            elif not family and period == "AllTime" and not nxt and (
                    not scores or any(score is None or score >= 500 for score in scores)):
                status = "ended above cutoff"
        for item in items:
            if tag and not any(isinstance(value, dict) and value.get("id") == tag for value in item.get("tags") or []):
                continue
            row = from_api(item, tier, cutoff, f"{family}:{stream_id}")
            if row:
                insert(db, row)
        count += 1
    db.execute("INSERT OR REPLACE INTO streams VALUES(?,?,?,?,?,?)", (tier, family, stream_id, nxt, status, count))
    db.commit()
    return status


MIN_FREE_BYTES = 2_000_000_000_000


def wait_for_disk(root):
    while True:
        if shutil.disk_usage(root).free < MIN_FREE_BYTES:
            raise SystemExit("The drive has less than 2 TB free")
        full = next(line for line in Path("/proc/pressure/io").read_text().splitlines()
                    if line.startswith("full "))
        average = float(dict(field.split("=") for field in full.split()[1:])["avg60"])
        if average <= 25:
            return
        time.sleep(15)


def acquire(row, root, state_root, downloader, prior_images, worker):
    images = root / row["tier"] / "images"
    iid = row["id"]
    previous = prior_images.get(iid)
    staging = state_root / f"{row['tier']}-{iid}.part"
    recovered = next((images / f"{iid}.{ext}" for ext in sweep.FORMATS.values()
                      if (images / f"{iid}.{ext}").is_file()), None)
    if recovered is None and not (previous and previous.is_file()):
        if not staging.is_file():
            incoming = staging.with_suffix(".fetch")
            reason = downloader.fetch(row["url"], incoming)
            if reason:
                incoming.unlink(missing_ok=True)
                return iid, "", None, None, reason
            incoming.replace(staging)
        path = staging
    else:
        path = recovered or previous
    result = worker.call(path, verify_only=True)
    if "extension" not in result:
        if path == staging:
            staging.unlink(missing_ok=True)
        return iid, "", None, None, result["rejected"]
    dest = images / f"{iid}.{result['extension']}"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1_048_576), b""):
            digest.update(chunk)
    return iid, dest.relative_to(root).as_posix(), path, digest.hexdigest(), None


def checkpoint(root, db):
    wait_for_disk(root)
    destination = root / "families.sqlite3"
    temp = destination.with_suffix(".backup")
    temp.unlink(missing_ok=True)
    with closing(sqlite3.connect(temp)) as saved:
        db.backup(saved)
        saved.execute("PRAGMA journal_mode=DELETE")
    temp.replace(destination)


def progress(root, db, phase, families):
    counts = {}
    for tier in TARGET:
        counts[tier] = {r["family"]: tuple(r)[1:] for r in db.execute("""
            SELECT family,count(*),count(file),coalesce(sum(bytes),0),
                   sum(CASE WHEN error IS NULL THEN 0 ELSE 1 END)
            FROM candidates WHERE tier=? GROUP BY family""", (tier,))}
    disk = shutil.disk_usage(root)
    total = sum(r[2] for batch in counts.values() for r in batch.values())
    state = {tuple(row)[:2]: (row["streams"], row["exhausted"], row["failed"],
                            max(row["tag_probes"], row["old_tag_probes"]))
             for row in db.execute("""
                SELECT tier,family,sum(period LIKE 'feed:%') streams,
                       sum(status='exhausted' AND period LIKE 'feed:%') exhausted,
                       sum(status IN ('API unavailable','API rejected filter') AND
                           (period LIKE 'feed:%' OR period LIKE 'tag:%:%:%:%')) failed,
                       sum(status='exhausted' AND period LIKE 'tag:%:%:%:%') tag_probes,
                       sum(status='exhausted' AND period LIKE 'tag:%' AND period NOT LIKE 'tag:%:%:%:%') old_tag_probes
                FROM streams GROUP BY tier,family""")}
    out = [
        "# Rated-safe Civitai corpora by base-model family", "",
        f"Updated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. Stage **{phase}**.", "",
        f"Verified image sizes total **{total / 1e9:,.2f} GB** across the two corpora. "
        f"The project volume has **{disk.free / 1e12:.2f} TB** available. Reused originals count toward corpus size.", "",
        "Targets are 5,000 unliked and 20,000 liked images per family. Names follow Civitai’s exact API "
        "base-model labels. The unliked lane requires zero likes, hearts, laughs, cries and comments and a "
        "posting age of at least seven days. The liked lane requires reaction weight of at least 100. "
        "Explicit style and subject tag probes complement the chronological and reaction-ranked streams.", "",
        f"The [Civitai base-model registry]({CIVITAI_SOURCE}) and labels observed in existing corpora seed the family list. "
        f"The [image API]({IMAGES_DOC}) supplies the generation metadata and tags. Hidden or absent fields stay unknown. "
        "Coverage is limited to what the rated-safe image API exposes.", "",
        "The global 500-reaction tier follows the unliked pass, then counts toward family liked targets.", "",
        "## Family progress", "",
        "| Family | Unliked candidates | Unliked kept | Unliked shortfall | Unliked stream status | "
        "Liked kept | Liked shortfall | Image GB | Download failures |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|"
    ]
    facts = {}
    for family in families:
        u = counts["unliked"].get(family, (0, 0, 0, 0))
        l = counts["liked"].get(family, (0, 0, 0, 0))
        streams, exhausted, failed, tags = state.get(("unliked", family), (0, 0, 0, 0))
        primary_count = len(collector.PERIODS) * len(UNLIKED_SORTS)
        status = "Target met" if u[1] >= TARGET["unliked"] else (
            "API issue" if failed else "All chronological streams exhausted" if streams == exhausted == primary_count
            else f"{exhausted}/{primary_count} chronological streams exhausted")
        status += f", {tags}/{len(study.IMAGE_TAGS)} tag probes"
        out.append(f"| {family.replace('|', '/')} | {u[0]:,} | {u[1]:,} "
                   f"| {max(0, TARGET['unliked'] - u[1]):,} | {status} "
                   f"| {l[1]:,} | {max(0, TARGET['liked'] - l[1]):,} | {(u[2] + l[2]) / 1e9:.2f} | {u[3] + l[3]:,} |")
        facts[family] = {"unliked": dict(zip(("candidates", "kept", "bytes", "errors"), u)),
                         "liked": dict(zip(("candidates", "kept", "bytes", "errors"), l)),
                         "unliked_streams": {"started": streams, "exhausted": exhausted, "tag_probes": tags,
                                             "api_issues": failed}}
    top = db.execute("""
        SELECT count(*), count(file), coalesce(sum(bytes),0),
               coalesce(sum(json_extract(record,'$.reused_original')=1),0)
        FROM candidates WHERE tier='top500'
    """).fetchone()
    if top[0]:
        out += ["", f"Top500 has {top[0]:,} qualifying public items found, {top[1]:,} verified, "
                f"{top[3]:,} reused originals and {top[2]/1e9:.2f} GB of original image bytes."]
    out += ["", "Shortfalls are still open while a family has pending streams. "
            "Exhausted windows describe the public API result, including its visibility and pagination limits.", "",
            "Per-family tag, medium, year, style and subject counts are in each lane’s coverage file."]
    if (root / "unliked" / "REPORT.md").exists():
        out += ["", "[Fast reviewer threshold study](unliked/REPORT.md)"]
    sweep.atomic_text(root / "REPORT.md", "\n".join(out) + "\n")
    sweep.atomic_text(root / "family-progress.json", json.dumps(facts, indent=2) + "\n")


def seed_prior(db, root, tier, liked_root):
    key = f"{tier}_seeded"
    if db.execute("SELECT 1 FROM parameters WHERE name=?", (key,)).fetchone():
        return
    path = root / "corpus.jsonl" if tier == "unliked" else liked_root / "corpus.jsonl"
    for row in sweep.read_rows(path) if path.exists() else []:
        if not row.get("base_model"):
            continue
        # The original corpus already enforced the lane gates. Keep exact API family names.
        row.update(family=row["base_model"], tier=tier, media="image", tags=[])
        insert(db, row)
    db.execute("INSERT INTO parameters VALUES(?,?)", (key, "true"))
    db.commit()


def replay_rating_gate(db, root, cutoff, families):
    """Recover candidates skipped by the earlier prompt screen without resetting API cursors."""
    marker = "rating_gate_replay"
    saved = db.execute("SELECT value FROM parameters WHERE name=?", (marker,)).fetchone()
    previous = saved[0] if saved else ""
    if previous == "complete":
        return
    cache = sorted(path for directory in (root / "api", root / "family-queries/api")
                   for path in directory.glob("*/*.json"))
    progress(root, db, "unliked resume and cached rating replay", families)
    print("Replaying cached rated-safe pages for the updated admission rule", flush=True)
    refreshed = time.monotonic()
    for index, path in enumerate(cache):
        name = path.relative_to(root).as_posix()
        if name <= previous:
            continue
        try:
            document = json.loads(path.read_text())
        except ValueError:
            continue
        for item in document.get("items") or []:
            metadata = item.get("meta")
            prompt = str(metadata.get("prompt") or "") if isinstance(metadata, dict) else ""
            if not collector._EXPLICIT.search(prompt):
                continue
            row = from_api(item, "unliked", cutoff, "rating-gate:cached-page")
            if row:
                insert(db, row)
        if index % 20 == 0:
            db.execute("INSERT OR REPLACE INTO parameters VALUES(?,?)", (marker, name))
            db.commit()
            if time.monotonic() - refreshed > 45:
                progress(root, db, "unliked resume and cached rating replay", families)
                refreshed = time.monotonic()
    db.execute("INSERT OR REPLACE INTO parameters VALUES(?,?)", (marker, "complete"))
    db.commit()


def export_lane(root, db, tier):
    lane = root / tier
    lane.mkdir(exist_ok=True)
    coverage = defaultdict(lambda: defaultdict(Counter))
    manifest = lane / "corpus.jsonl"
    temp = manifest.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as out:
        for result in db.execute("SELECT * FROM candidates WHERE tier=? AND file IS NOT NULL ORDER BY family,id", (tier,)):
            row = json.loads(result["record"])
            if "generation" not in row:
                retain_metadata(row)
            row["file"] = Path(result["file"]).relative_to(tier).as_posix()
            row["sha256"] = result["sha256"]
            row["bytes"] = result["bytes"]
            row["rights"] = {"terms": sweep.TERMS, "individual_licence": "unverified", "source": row["url"]}
            for key in ("style", "subject", "media"):
                coverage[row["family"]][key][row.get(key) or "unknown"] += 1
            coverage[row["family"]]["year"][row["created"][:4]] += 1
            coverage[row["family"]]["month"][row["created"][:7]] += 1
            coverage[row["family"]]["tags"].update(tag_names(row))
            coverage[row["family"]]["metadata"]["provided" if row.get("meta") else "missing"] += 1
            if "parse_error" in row["generation"]:
                coverage[row["family"]]["metadata"]["normalization error"] += 1
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(manifest)
    sweep.atomic_text(lane / "coverage.json", json.dumps(coverage, indent=2, ensure_ascii=False) + "\n")


def run(root, liked_root, state_root, tier, target, workers):
    key = collector.civitai_key()
    if not key:
        raise SystemExit("Set ARTPIPE_CIVITAI_KEY_FILE to the private Civitai key path")
    db = connect(state_root)
    stamp = root / "selection_time.txt"
    if not stamp.exists():
        sweep.atomic_text(stamp, datetime.now(timezone.utc).isoformat())
    as_of = datetime.fromisoformat(stamp.read_text())
    cutoff = as_of - timedelta(days=7)
    lane = root / tier
    (lane / "images").mkdir(parents=True, exist_ok=True)
    sweep.atomic_text(lane / "selection_time.txt", as_of.isoformat())
    seed_prior(db, root, tier, liked_root)
    db.execute("UPDATE candidates SET error=NULL WHERE tier=? AND error IN ('download retries exhausted','HTTP 301')",
               (tier,))
    # Resolve the official catalogue first, and add historical API names observed in local safe records.
    registry = (root / "civitai-basemodel.constants.ts").read_text()
    summary = root.parent / "liked_sweep" / "summary.json"
    observed = set(json.loads(summary.read_text())["by_family"]) - {"unknown"} if summary.is_file() else set()
    families = image_families(registry) | observed
    db.executemany("INSERT OR IGNORE INTO families VALUES (?)", [(name,) for name in sorted(families)])
    db.commit()
    prior_images = {}
    if tier in ("liked", "top500"):
        for row in sweep.read_rows(liked_root / "downloaded.jsonl"):
            if row.get("file"):
                prior_images[row["id"]] = liked_root / row["file"]
    if tier in ("liked", "top500"):
        other = ("top500",) if tier == "liked" else ("liked", "unliked")
        for other_tier in other:
            for iid, file in db.execute(
                    "SELECT id,file FROM candidates WHERE tier=? AND file IS NOT NULL", (other_tier,)):
                prior_images[iid] = root / file
    if tier == "liked":
        for stored, in db.execute("SELECT record FROM candidates WHERE tier='top500' AND file IS NOT NULL"):
            row = json.loads(stored)
            if row["family"] != UNKNOWN_FAMILY:
                row["tier"] = "liked"
                insert(db, row)
        db.commit()
    downloader = sweep.Downloader()
    api = collector.Api(state_root / "family-queries", key, sfw=True,
                        reuse_api=root / "family-queries/api")
    plan = stream_plan(tier)
    valid_streams = {stream[0] for stream in plan}
    refresh = time.monotonic()
    completed = set()
    db.execute("""CREATE TABLE IF NOT EXISTS pending_downloads (
                   tier TEXT, id INTEGER, PRIMARY KEY(tier,id))""")
    def batch_download(rows):
        wait_for_disk(root)
        db.executemany("INSERT OR IGNORE INTO pending_downloads VALUES (?,?)",
                       ((tier, row["id"]) for row in rows))
        db.commit()

        def partition(chunk):
            with sweep.IsolatedWorker() as worker:
                for row in chunk:
                    wait_for_disk(root)
                    yield acquire(row, root, state_root, downloader, prior_images, worker)

        by_id = {row["id"]: row for row in rows}
        parts = [rows[i::workers] for i in range(workers)]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for entries in executor.map(lambda part: list(partition(part)), parts):
                for iid, file, path, sha, error in entries:
                    record = size = None
                    if path is not None:
                        wait_for_disk(root)
                        dest = root / file
                        temp = dest.with_suffix(".part")
                        size = path.stat().st_size
                        if path.parent == state_root:
                            if shutil.disk_usage(root).free - size < MIN_FREE_BYTES:
                                raise SystemExit("Next file would leave less than 2 TB free")
                            shutil.copyfile(path, temp)
                            temp.replace(dest)
                            path.unlink()
                            db.execute("""
                                INSERT INTO parameters VALUES ('new downloads','1')
                                ON CONFLICT(name) DO UPDATE SET value=CAST(value AS INTEGER)+1
                            """)
                        elif path != dest:
                            dest.hardlink_to(path)
                            by_id[iid]["reused_original"] = True
                        temp.unlink(missing_ok=True)
                        record = json.dumps(retain_metadata(by_id[iid]), ensure_ascii=False)
                    db.execute("""UPDATE candidates SET file=?,bytes=?,sha256=?,error=?,
                                  record=coalesce(?,record) WHERE tier=? AND id=?""",
                               (file or None, size, sha, error, record, tier, iid))
                    db.execute("DELETE FROM pending_downloads WHERE tier=? AND id=?", (tier, iid))
                    db.commit()

    def names():
        found = {row[0] for row in db.execute("SELECT name FROM families")}
        if tier == "unliked":
            return sorted(found, key=lambda name: (name not in collector.FAMILIES, name.casefold()))
        counts = {row[0]: row[1] for row in db.execute(
            "SELECT family,count(*) FROM candidates GROUP BY family")}
        return sorted(found, key=lambda name: (-counts.get(name, 0), name.casefold()))

    def pending_families():
        # A query can expose an item whose reported base model differs from the requested filter.
        available = {row[0] for row in db.execute("""
            SELECT family FROM candidates WHERE tier=? GROUP BY family
            HAVING count(file)<? AND sum(file IS NULL AND error IS NULL)>0
        """, (tier, target))}
        return [family for family in names() if family not in completed or family in available]

    progress(root, db, f"{tier} collection", names())
    if tier == "unliked":
        replay_rating_gate(db, root, cutoff, names())
    pending_rows = [json.loads(row[0]) for row in db.execute("""
        SELECT c.record FROM pending_downloads p JOIN candidates c USING (tier,id)
        WHERE p.tier=? AND c.file IS NULL
    """, (tier,))]
    if pending_rows:
        batch_download(pending_rows)
    if tier == "top500":
        top500(root, db, api, cutoff, plan, batch_download, names(), prior_images)
        return False
    while pending := pending_families():
        family = pending[0]
        completed.add(family)
        kept = db.execute("SELECT count(*) FROM candidates WHERE tier=? AND family=? AND file IS NOT NULL",
                          (tier, family)).fetchone()[0]
        initial_kept = kept
        active = deque(plan)
        while kept < target:
            n = db.execute("""SELECT count(*) FROM candidates WHERE tier=? AND family=?
                              AND file IS NULL AND error IS NULL""", (tier, family)).fetchone()[0]
            # Query each window before filling an abundant family so the first period cannot dominate.
            snapshots = sum(row[0] in valid_streams for row in db.execute(
                "SELECT period FROM streams WHERE tier=? AND family=?", (tier, family)))
            if active and (snapshots < len(plan) or n < (target - kept) * 1.2):
                wait_for_disk(root)
                entry = active.popleft()
                if page(api, db, family, tier, entry, cutoff) == "open":
                    active.append(entry)
                if time.monotonic() - refresh > 45:
                    progress(root, db, f"{tier} collection", names())
                    refresh = time.monotonic()
                continue
            existing = [json.loads(row["record"]) for row in db.execute(
                "SELECT record FROM candidates WHERE tier=? AND family=? AND file IS NOT NULL", (tier, family))]
            candidates = [json.loads(row["record"]) for row in db.execute(
                """SELECT record FROM candidates WHERE tier=? AND family=?
                   AND file IS NULL AND error IS NULL ORDER BY id""", (tier, family))]
            if tier == "liked":
                candidates.sort(key=lambda row: (-row["weight"], row["id"]))
                selected = candidates[:target - kept]
            else:
                selected = list(diversify(candidates, target - kept, existing))
            if not selected:
                break
            for i in range(0, len(selected), 24):
                batch_download(selected[i:i + 24])
                if time.monotonic() - refresh > 45:
                    progress(root, db, f"{tier} downloads", names())
                    refresh = time.monotonic()
            kept = db.execute("SELECT count(*) FROM candidates WHERE tier=? AND family=? AND file IS NOT NULL",
                              (tier, family)).fetchone()[0]
        if not db.execute("SELECT 1 FROM parameters WHERE name=?", (f"saved:{tier}:{family}",)).fetchone() or kept != initial_kept:
            db.execute("INSERT OR REPLACE INTO parameters VALUES (?,?)", (f"saved:{tier}:{family}", str(kept)))
            db.commit()
            checkpoint(root, db)
        print(f"{tier} · {family}: {kept:,}/{target:,} kept", flush=True)
        progress(root, db, f"{tier} collection", names())
    wait_for_disk(root)
    export_lane(root, db, tier)
    failures = sum(row[0] in valid_streams for row in db.execute(
        "SELECT period FROM streams WHERE tier=? AND status='API unavailable'", (tier,)))
    progress(root, db, f"{tier} pass {'needs API retries' if failures else 'finished'}", names())
    return bool(failures)


def top500(root, db, api, cutoff, plan, batch_download, names, prior_images):
    refresh = time.monotonic()

    def walk(family, streams):
        active = deque(streams)
        while active:
            wait_for_disk(root)
            entry = active.popleft()
            status = page(api, db, family, "top500", entry, cutoff)
            if status == "open":
                active.append(entry)
            if status in ("API unavailable", "API rejected filter"):
                raise RuntimeError(f"Top500 inventory needs a retry for {family or 'the global feed'}")
            nonlocal refresh
            if time.monotonic() - refresh > 45:
                progress(root, db, "top500 inventory", names())
                refresh = time.monotonic()

    walk("", plan)
    global_end = db.execute("""
        SELECT status FROM streams WHERE tier='top500' AND family='' AND period='top500:AllTime'
    """).fetchone()
    if global_end[0] == "ended above cutoff":
        for family in names():
            walk(family, plan[:1])
    inventory = db.execute("SELECT count(*) FROM candidates WHERE tier='top500'").fetchone()[0]
    already_held = sum(iid in prior_images for (iid,) in db.execute(
        "SELECT id FROM candidates WHERE tier='top500'"))
    db.execute("INSERT OR REPLACE INTO parameters VALUES ('top500 originally held',?)", (str(already_held),))
    db.commit()
    print(f"Top500 inventory: {inventory:,} qualifying public images, {already_held:,} already held", flush=True)
    while True:
        rows = [json.loads(row[0]) for row in db.execute("""
            SELECT record FROM candidates WHERE tier='top500' AND file IS NULL AND error IS NULL
            ORDER BY CAST(json_extract(record, '$.weight') AS REAL) DESC,id LIMIT 24
        """)]
        if not rows:
            break
        batch_download(rows)
        if time.monotonic() - refresh > 45:
            progress(root, db, "top500 downloads", names())
            refresh = time.monotonic()
    export_lane(root, db, "top500")
    checkpoint(root, db)
    progress(root, db, "top500 pass finished", names())


def pipeline(root, liked, state_root, workers):
    with closing(connect(state_root)) as db:
        db.execute("DROP TRIGGER IF EXISTS wait_for_top500_handoff")
    for tier in ("unliked", "top500", "liked"):
        marker = root / f"{tier}-pass-complete"
        if marker.exists():
            continue
        for attempt in range(3):
            if not run(root, liked, state_root, tier, TARGET.get(tier), workers):
                break
            if attempt < 2:
                time.sleep(60)
        else:
            return True
        sweep.atomic_text(marker, datetime.now(timezone.utc).isoformat() + "\n")
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=(*TARGET, "top500", "all"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--liked-root", type=Path, required=True)
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 4), default=3)
    args = parser.parse_args()
    root, liked = args.root.resolve(), args.liked_root.resolve()
    state_root = args.state_root.resolve()
    if args.tier == "all":
        raise SystemExit(pipeline(root, liked, state_root, args.workers))
    raise SystemExit(run(root, liked, state_root, args.tier, TARGET.get(args.tier), args.workers))


if __name__ == "__main__":
    main()
