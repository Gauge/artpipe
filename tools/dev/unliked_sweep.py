"""Collect, measure and label rated-safe Civitai images for rerun calibration."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from html import escape
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "artpipe"))
import gap_corpus as collector
import liked_sweep as sweep
from fastdiag import GROUPS

AGES = (7, 30, 90, 180, 365, 730, 1095)
IMAGE_TAGS = {
    "manga": 413, "chibi": 5191, "pixel_art": 38, "monochrome": 1676, "surreal": 118113,
    "pencil": 284, "cartoon": 5186, "vintage": 97, "fantasy": 5207, "scifi": 3060,
    "cyberpunk": 499, "dragon": 5499, "mecha": 482, "animal": 111768, "food": 3915,
    "poster": 15902, "stained_glass": 6086, "logo": 2241,
}
STATS = (*collector.WEIGHTS, "commentCount")
SEED = 20261220
REVISION = "c01a86ca"
CATASTROPHIC_METRICS = tuple(GROUPS["catastrophic"]["metrics"])


def eligible(row, cutoff):
    stats = row.get("stats")
    if (type(row.get("id")) is not int or str(row.get("nsfw_level")) not in ("None", "1", "PG")
            or row.get("nsfw_level") is None or not isinstance(stats, dict)
            or any(type(stats.get(k)) is not int or stats[k] != 0 for k in STATS)):
        return False
    try:
        posted = datetime.fromisoformat(row["created"].replace("Z", "+00:00"))
        return posted <= cutoff
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def collect(root, count, per_stream, sources=(), resume_after=None):
    key = collector.civitai_key()
    if not key:
        raise SystemExit("Set ARTPIPE_CIVITAI_KEY_FILE to the Civitai key path")
    stamp = root / "selection_time.txt"
    if not stamp.exists():
        sweep.atomic_text(stamp, datetime.now(timezone.utc).isoformat())
    as_of = datetime.fromisoformat(stamp.read_text())
    cutoff = as_of - timedelta(days=7)
    pool = root / "pool.jsonl"
    rows = {r["id"]: r for r in sweep.read_rows(pool) if eligible(r, cutoff)} if pool.exists() else {}
    stats = Counter()
    api = collector.Api(root, key, sfw=True)
    periods = [(age, as_of - timedelta(days=age)) for age in AGES]
    def collect_stream(name, filters, label, starts):
        for age, start in starts:
            collector._stream(api, {"period": "AllTime", "sort": "Newest", **filters},
                              {**label, "stream": f"{name}:age{age}"},
                              per_stream, rows, stats, True, page_size=200,
                              cursor=f"feed:{int(start.timestamp() * 1000)}:0",
                              accept=lambda row: eligible(row, cutoff))
        tmp = pool.with_suffix(".tmp")
        with tmp.open("w") as stream:
            for row in rows.values():
                stream.write(json.dumps(row) + "\n")
        tmp.replace(pool)
        print(f"{name}: {len(rows):,} eligible, {api.live:,} live pages", flush=True)

    families = collector.FAMILIES
    pending = families[families.index(resume_after) + 1:] if resume_after else families
    for family in pending:
        collect_stream(f"fam:{family}", {"baseModels": family}, {"family": family, "group": ""}, periods)
    for group, tag in IMAGE_TAGS.items():
        collect_stream(f"image-tag:{group}:{tag}", {"tags": tag, "withTags": True, "type": "image"},
                       {"group": group}, periods[::2])
    select_pool(root, count, sources)
    sweep.atomic_text(root / "collection.json", json.dumps({
        "as_of": as_of.isoformat(), "cutoff": cutoff.isoformat(), "ages_days": AGES,
        "page_size": 200, "per_stream_target": per_stream, "sort": "Newest",
        "families_requested": collector.FAMILIES, "image_tags_requested": IMAGE_TAGS,
        "tag_ages_days": AGES[::2], "stats": dict(stats), "resumed_after_family": resume_after, "pool": len(rows)
    }, indent=2) + "\n")


def select_pool(root, count, sources=(), exclusions=None):
    cutoff = datetime.fromisoformat((root / "selection_time.txt").read_text()) - timedelta(days=7)
    collector.cmd_select(root, argparse.Namespace(
        exclude_ids=exclusions, pool_source=sources, niche_min=0, min_weight=0, rated_safe=True, keep=True,
        prefer_image_tags=True, fill_caps=True, n=count), tier="unliked",
        accept=lambda row: eligible(row, cutoff), protect_selected=True)


def unliked_rows(root):
    cutoff = datetime.fromisoformat((root / "selection_time.txt").read_text()) - timedelta(days=7)
    for row in sweep.read_rows(root / "corpus.jsonl"):
        if row["tier"] != "unliked" or not eligible(row, cutoff):
            raise ValueError(f"Unliked safe-lane gate failed for {row['id']}")
        yield row


def measured(root, cohort):
    images = root / "images"
    names = {path.name for path in images.iterdir()} if images.exists() else set()
    if cohort == "liked":
        from paths import runtime_home

        approved = {row["id"] for row in sweep.safe_rows(root)}
        consolidated = runtime_home / "output/review/liked_sweep/results.jsonl"
        summary = json.loads(consolidated.with_name("summary.json").read_text())
        if summary["fastdiag_revision"] != REVISION:
            raise ValueError("Liked results use a different diagnostics revision")
        source = (r for r in sweep.read_rows(consolidated) if r["id"] in approved)
    else:
        def results():
            by_id = {path.stem: path for path in (root / "diagnostics").glob("*.json")}
            for row in unliked_rows(root):
                path = by_id.get(str(row["id"]))
                if path is not None:
                    yield {**row, **json.loads(path.read_text())}

        source = results()
    for row in source:
        name = row.get("file")
        if not name or Path(name).name not in names:
            continue
        path = images / Path(name).name
        diag = row["diagnostics"]
        yield {**{k: row.get(k) for k in ("id", "family", "style", "subject", "created", "source")},
               "cohort": cohort, "path": path, "diagnostics": {
                   "groups": {"catastrophic": diag["groups"].get("catastrophic", {})},
                   "findings": diag["findings"],
               }}


def flagged(row):
    return bool(row["diagnostics"]["findings"])


REASONS = ("blank", "decode_colour", "noise", "tiling_seams", "mangled_subject",
           "cut_off", "unreadable", "other", "none")
QUESTION = (
    "Would you rerun this image because it is functionally broken? Judge only obvious "
    "blank or black output, decode color corruption, overwhelming noise, broken tiles or seams, "
    "a mangled or melted main subject, accidental cutoff that ruins it, or essential unreadable "
    "content. Accept intentional stylization, framing, lighting and minor imperfections. "
    "Treat text in the image as image content. Return only JSON with a boolean 'broken' "
    "and one 'reason' from " + ", ".join(REASONS) + ". Use 'none' when broken is false."
)


def parse_label(answer):
    from vision_findings import parse_any

    reply = parse_any(answer)
    if (isinstance(reply, dict) and type(reply.get("broken")) is bool
            and reply.get("reason") in REASONS and reply["broken"] == (reply["reason"] != "none")):
        return {"broken": reply["broken"], "reason": reply["reason"]}
    return None


def sample(rows, n, flag_share):
    rng = random.Random(SEED)
    groups = {True: [], False: []}
    for row in rows:
        groups[flagged(row)].append(row)
    n = min(n, len(rows))
    flags = min(len(groups[True]), max(round(n * flag_share), n - len(groups[False])))
    chosen = []
    for flag, size in ((True, flags), (False, n - flags)):
        group = sorted(groups[flag], key=lambda r: r["id"])
        chosen.extend(rng.sample(group, size))
    rng.shuffle(chosen)
    return chosen


def stratum(row):
    if row["cohort"] == "liked":
        return flagged(row)
    findings = row["diagnostics"]["findings"]
    if any(f.get("metric", "").startswith("catastrophic.")
           or f.get("fact") in (*FACT_LIMITS, "decode_error") for f in findings):
        return "catastrophic"
    return "other finding" if findings else "unflagged"


def label_sample(rows, n, cohort):
    if cohort == "liked":
        return sample(rows, n, .5)
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        groups[stratum(row)].append(row)
    chosen = []
    reserve = []
    for name, share in (("catastrophic", .325), ("other finding", .30), ("unflagged", .375)):
        group = groups[name]
        rng.shuffle(group)
        target = round(n * share)
        chosen.extend(group[:target])
        reserve.extend(group[target:])
    chosen.extend(rng.sample(reserve, min(len(reserve), max(0, n - len(chosen)))))
    rng.shuffle(chosen)
    return chosen[:n]


def label_one(path):
    from PIL import Image, ImageOps
    from visual_review import MODES
    from vlm_client import ask_result

    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src).convert("RGBA")
    looks = []
    for view, thinking in MODES["fast"]:
        answer = ask_result(QUESTION, [image], max_tokens=96, thinking=thinking,
                            max_side=512 if view == "512px" else None, parse=parse_label)
        looks.append({"view": view, "outcome": answer.get("outcome"), "seconds": answer.get("seconds"),
                      "label": answer.get("parsed") if answer["ok"] else None})
    failures = [look for look in looks if look["label"] is None]
    if failures:
        return {"looks": looks, "error": "incomplete fast review"}
    broken = [look["label"]["reason"] for look in looks if look["label"]["broken"]]
    return {"looks": looks, "broken": bool(broken), "reasons": sorted(set(broken))}


def label(root, rows, cohort, n, workers):
    from vlm_client import _endpoint_for

    model = _endpoint_for().get("model")
    if model != "qwen4-swift":
        raise SystemExit("The configured production vision endpoint must use qwen4-swift")
    dest = root / "labels" / cohort
    dest.mkdir(parents=True, exist_ok=True)
    chosen = label_sample(rows, n, cohort)
    sample_ids = {row["id"]: stratum(row) for row in chosen}
    sweep.atomic_text(dest / "sample.json", json.dumps(sample_ids) + "\n")
    print(f"{cohort}: {len(sample_ids):,} selected for Qwen fast review", flush=True)

    def review(row):
        path = dest / f"{row['id']}.json"
        if path.exists() and "broken" in json.loads(path.read_text()):
            return
        verdict = label_one(row["path"])
        sweep.atomic_text(path, json.dumps({"id": row["id"], "model": model, "mode": "fast", **verdict}))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, _ in enumerate(executor.map(review, chosen), 1):
            if index % 50 == 0:
                print(f"{cohort}: {index:,}/{len(chosen):,} attempted", flush=True)


CORRUPTIONS = ("black", "grey", "magenta", "noise", "decoder_grid", "tile_seams", "truncated", "half_decoded")


def corrupt(source, dest, kind, seed):
    import io
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    width, height = image.size
    if kind == "truncated":
        encoded = io.BytesIO()
        image.save(encoded, "JPEG", quality=92)
        data = encoded.getvalue()
        dest.write_bytes(data[:128])
        return
    if kind in ("black", "grey", "magenta"):
        image = Image.new("RGB", image.size, {"black": 0, "grey": (128, 128, 128), "magenta": (255, 0, 255)}[kind])
    elif kind == "noise":
        rgb = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
        image = Image.fromarray(rgb)
    elif kind == "half_decoded":
        image.paste((128, 128, 128), (0, height // 2, width, height))
    else:
        pitch, strength = (16, 105) if kind == "decoder_grid" else (128, 57)
        x, y = np.arange(width), np.arange(height)
        parity = ((y[:, None] // pitch + x // pitch) % 2).astype(np.int16)
        rgb = np.asarray(image, dtype=np.int16) + (parity * 2 - 1)[..., None] * strength
        image = Image.fromarray(rgb.clip(0, 255).astype(np.uint8))
    image.save(dest, "PNG")


def synthetic(root, liked, count=32):
    dest = root / "synthetic"
    dest.mkdir(exist_ok=True)
    previous = {json.loads(p.read_text())["source_id"] for p in dest.glob("*.json")}
    controls = [r for r in liked if r["id"] in previous] if previous else sample(
        [r for r in liked if not flagged(r)], count, 0)
    with sweep.IsolatedWorker() as worker:
        for row in controls:
            for kind in CORRUPTIONS:
                iid = f"{row['id']}-{kind}"
                image = dest / (iid + (".jpg" if kind == "truncated" else ".png"))
                record = dest / f"{iid}.json"
                if (record.exists() and image.exists()
                        and (kind != "truncated" or image.stat().st_size == 128)):
                    continue
                corrupt(row["path"], image, kind, row["id"])
                result = worker.call(image)
                if "diagnostics" not in result:
                    result["diagnostics"] = {"groups": {}, "findings": [
                        {"kind": "fact", "fact": "decode_error", "detail": result["rejected"]}]}
                result["diagnostics"]["image"] = image.name
                sweep.atomic_text(record, json.dumps({
                    "id": iid, "source_id": row["id"], "cohort": "synthetic", "corruption": kind,
                    "file": image.name, "diagnostics": result["diagnostics"]
                }) + "\n")
    return [json.loads(p.read_text()) for p in sorted(dest.glob("*.json"))]


def read_labels(root, rows, cohort):
    directory = root / "labels" / cohort
    selection = directory / "sample.json"
    if not selection.exists():
        return {}
    chosen = json.loads(selection.read_text())
    current = {row["id"]: stratum(row) for row in rows}
    verified = {}
    for path in sorted(directory.glob("[0-9]*.json")):
        result = json.loads(path.read_text())
        iid = result["id"]
        if iid in current and chosen.get(str(iid)) == current[iid] and "broken" in result:
            verified[iid] = result
    strata = Counter(current.values())
    labelled = Counter(chosen[str(iid)] for iid in verified)
    for iid, verdict in verified.items():
        group = chosen[str(iid)]
        verdict["weight"] = strata[group] / labelled[group]
    return verified


def metric_score(field):
    """Signed range departure in range widths. Positive means a production flag."""
    value, limits = field.get("value"), field.get("range")
    if not isinstance(value, (float, int)) or not limits:
        return None
    low, high = limits
    return max(low - value, value - high) / max(high - low, 1e-6)


FACT_LIMITS = {"uniform": ("lum_std", "<", 0.01),
               "black_frame": ("black_share", ">", 0.97),
               "magenta_frame": ("magenta_share", ">", 0.5)}
SYNTHETIC_COHORTS = tuple(f"synthetic {kind}" for kind in CORRUPTIONS)
COHORTS = ("liked", "unliked", "VLM broken", "synthetic", "liked VLM intact")
LABEL_COHORTS = ("VLM sample broken", "unliked VLM broken", "liked VLM broken")
RELATED_REASON = dict.fromkeys(("uniform", "black_frame", "lum_std", "flat_share", "black_share"), "blank")
RELATED_REASON.update(dict.fromkeys(("magenta_frame", "magenta_share"), "decode_colour"))
RELATED_REASON.update(dict.fromkeys(("grid_peak", "checker", "seam_peak", "seam_pitch_ratio", "seam_count"), "tiling_seams"))
RELATED_REASON["autocorr"] = "noise"


def scores(diagnostics):
    groups = diagnostics["groups"]
    cats = groups.get("catastrophic", {})
    result = {metric: metric_score(cats.get(metric, {})) for metric in CATASTROPHIC_METRICS}
    for metric in CATASTROPHIC_METRICS:
        value = cats.get(metric, {}).get("value")
        if isinstance(value, (int, float)):
            result[f"{metric} raw high"] = value
            result[f"{metric} raw low"] = -value
    findings = diagnostics["findings"]
    facts = {f["fact"] for f in findings if f["kind"] == "fact"}
    # The exact rules use unrounded measurement, so preserve their recorded baseline at equality.
    for fact, (metric, comparison, cutoff) in FACT_LIMITS.items():
        value = cats.get(metric, {}).get("value")
        score = None if value is None else (value - cutoff) * (1 if comparison == ">" else -1)
        if score is not None and (score > 0) != (fact in facts):
            score = 1e-12 if fact in facts else 0.0
        result[fact] = score
    result["decode_error"] = float("inf") if "decode_error" in facts else None
    canonical = (*CATASTROPHIC_METRICS, *FACT_LIMITS, "decode_error")
    result["catastrophic OR"] = max((result[k] for k in canonical if result[k] is not None), default=None)
    # Preserve baseline advisory behavior. Non-catastrophic checks stay fixed in an overall sweep.
    fixed = (facts - FACT_LIMITS.keys() - {"decode_error"}) or any(
        f["kind"] == "outside_range" and not f["metric"].startswith("catastrophic.") for f in findings)
    result["all findings OR"] = float("inf") if fixed else result["catastrophic OR"]
    return result


def weighted_rows(liked, unliked, synthetic_rows, labels):
    for row in [*liked, *unliked, *synthetic_rows]:
        cohort = row["cohort"]
        weights = {cohort: 1}
        verdict = labels.get(cohort, {}).get(row["id"])
        if verdict and verdict["broken"]:
            weights["VLM broken"] = verdict["weight"]
            weights["VLM sample broken"] = 1
            weights[f"{cohort} VLM broken"] = verdict["weight"]
        if verdict and not verdict["broken"] and cohort == "liked":
            weights["liked VLM intact"] = verdict["weight"]
        if cohort == "synthetic":
            weights[f"synthetic {row['corruption']}"] = 1
        yield row, weights


def threshold_curve(observations, totals):
    """Return strict score > threshold rates, retaining missing scores in denominators."""
    histogram = defaultdict(Counter)
    for score, weights in observations:
        if score is not None:
            histogram[score].update(weights)
    hits = Counter()
    for weights in histogram.values():
        hits.update(weights)

    def rates():
        return {name: max(0, min(1, hits[name] / total)) if total else None for name, total in totals.items()}

    thresholds = sorted(set(histogram).union({0}) - {float("inf")})
    yield math.nextafter(thresholds[0], -math.inf), rates()
    for threshold in thresholds:
        hits.subtract(histogram[threshold])
        yield threshold, rates()


def targets(curve):
    def first_under(cohort, level):
        return next((p for p in curve if p[1][cohort] is not None and p[1][cohort] <= level + 1e-10), None)

    def last_over(cohorts, level):
        return next((p for p in reversed(curve) if all(
            p[1][cohort] is not None and p[1][cohort] >= level - 1e-10 for cohort in cohorts)), None)

    output = [("Liked flag rate ≤0.5%", first_under("liked", 0.005)),
              ("Estimated liked intact flag rate ≤0.5%", first_under("liked VLM intact", 0.005))]
    for level in (0.90, 0.95):
        for cohorts in (("VLM broken",), ("synthetic",), ("VLM broken", "synthetic")):
            output.append((f"{' and '.join(cohorts)} caught ≥{level:.0%}", last_over(cohorts, level)))
    return output


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def review_pages(root, liked, unliked, labels):
    rng = random.Random(SEED)
    sets = (
        ("flagged-unliked", "Random flagged unliked", [r for r in unliked if flagged(r)]),
        ("missed-broken", "VLM-broken and unflagged", [
            r for r in [*unliked, *liked] if not flagged(r)
            and labels.get(r["cohort"], {}).get(r["id"], {}).get("broken")]),
        ("flagged-liked", "Flagged liked with intact VLM verdicts", [
            r for r in liked if flagged(r) and labels["liked"].get(r["id"], {}).get("broken") is False]),
        ("unflagged-unliked", "Random unflagged unliked", [r for r in unliked if not flagged(r)]),
    )
    previews = root / "previews"
    previews.mkdir(exist_ok=True)
    pages = []
    with sweep.IsolatedWorker() as worker:
        for name, title, candidates in sets:
            selected = rng.sample(sorted(candidates, key=lambda r: r["id"]), min(40, len(candidates)))
            page = [f"<!doctype html><html lang=en><meta charset=utf-8><title>{escape(title)}</title>",
                    "<meta name=viewport content='width=device-width, initial-scale=1'>",
                    "<style>body{margin:2rem;font:16px system-ui}section{display:grid;gap:1rem;"
                    "grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr))}"
                    "figure{margin:0;background:#f2f2f2;padding:.75rem;overflow-wrap:anywhere}"
                    "img{width:100%;height:240px;object-fit:contain}</style>",
                    f"<h1>{escape(title)}</h1><p>{len(selected)} of {len(candidates)} eligible</p><section>"]
            for row in selected:
                thumb = previews / f"{row['id']}.jpg"
                if not thumb.exists():
                    temp = thumb.with_suffix(".tmp")
                    result = worker.call(row["path"], preview=str(temp))
                    if not result.get("ok"):
                        raise RuntimeError(f"Preview failed for {row['id']}")
                    temp.replace(thumb)
                names = [f.get("metric") or f["fact"] for f in row["diagnostics"]["findings"]]
                verdict = labels.get(row["cohort"], {}).get(row["id"])
                reason = ", ".join(verdict["reasons"]) if verdict and verdict["broken"] else ""
                page.append(f'<figure><img loading="lazy" src="previews/{thumb.name}" alt="Civitai {row["id"]}">'
                            f'<figcaption>{row["id"]} · {row["cohort"]}<br>'
                            f'{escape(", ".join(names) or "No checks fired")}'
                            f'{escape(" · Qwen: " + reason) if reason else ""}</figcaption></figure>')
            path = root / f"{name}.html"
            sweep.atomic_text(path, "\n".join(page) + "\n</section></html>\n")
            pages.append((title, path.name, len(selected)))
    return pages


def coverage(rows):
    counts = {key: Counter(row[key] for row in rows) for key in ("family", "style", "subject")}
    counts["year"] = Counter(row["created"][:4] for row in rows)
    return {key: dict(counter.most_common()) for key, counter in counts.items()}


def label_summary(root, labels):
    output = {}
    for cohort, verdicts in labels.items():
        sample_path = root / "labels" / cohort / "sample.json"
        selected = json.loads(sample_path.read_text()) if sample_path.exists() else {}
        reasons = Counter(reason for verdict in verdicts.values() for reason in verdict["reasons"])
        disagreements = sum(len({look["label"]["broken"] for look in verdict["looks"]}) > 1
                            for verdict in verdicts.values())
        output[cohort] = {"selected": len(selected), "complete": len(verdicts), "reasons": dict(reasons),
                          "selected_by_stratum": dict(Counter(selected.values())),
                          "complete_by_stratum": dict(Counter(selected[str(iid)] for iid in verdicts)),
                          "view_disagreements": disagreements}
    return output


def provenance(root, unliked):
    import hashlib
    from installation import LOG
    from paths import runtime_home

    existing = root / "image_sources.jsonl"
    recorded = {r["id"]: r for r in sweep.read_rows(existing)} if existing.exists() else {}
    new = []
    with (runtime_home / LOG).open("a", encoding="utf-8") as log:
        for row in unliked:
            if row["id"] in recorded:
                continue
            path = row["path"]
            entry = {"id": f"civitai-image-{row['id']}", "source": row["source"],
                     "license": "Civitai terms and creator rights (individual licence unverified)",
                     "path": path.relative_to(runtime_home).as_posix(),
                     "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "status": "verified"}
            log.write(json.dumps(entry) + "\n")
            new.append({**entry, "id": row["id"], "terms": sweep.TERMS})
    with existing.open("a", encoding="utf-8") as stream:
        for item in new:
            stream.write(json.dumps(item) + "\n")


def report(root, liked_root):
    import csv

    liked = list(measured(liked_root, "liked"))
    unliked = list(measured(root, "unliked")) if (root / "corpus.jsonl").exists() else []
    synthetic_rows = [json.loads(p.read_text()) for p in sorted((root / "synthetic").glob("*.json"))]
    labels = {cohort: read_labels(root, rows, cohort)
              for cohort, rows in (("liked", liked), ("unliked", unliked))}
    label_facts = label_summary(root, labels)
    totals = Counter(dict.fromkeys((*COHORTS, *LABEL_COHORTS, *SYNTHETIC_COHORTS), 0))
    observations = defaultdict(list)
    reason_totals = Counter()
    reason_hits = defaultdict(Counter)
    for row, weights in weighted_rows(liked, unliked, synthetic_rows, labels):
        totals.update(weights)
        diagnostics = row["diagnostics"]
        row_scores = scores(diagnostics)
        verdict = labels.get(row["cohort"], {}).get(row["id"])
        if verdict and verdict["broken"]:
            for reason in verdict["reasons"]:
                reason_totals[reason] += verdict["weight"]
                reason_hits[reason].update({name: verdict["weight"] for name, score in row_scores.items()
                                            if score is not None and score > 0 and " raw " not in name})
        for name, value in row_scores.items():
            observations[name].append((value, weights))

    groups = ("catastrophic OR", "all findings OR", *CATASTROPHIC_METRICS, *FACT_LIMITS, "decode_error")
    cohort_counts = {cohort: len(verdicts) for cohort, verdicts in labels.items()}
    selected = list(unliked_rows(root)) if (root / "corpus.jsonl").exists() else []
    chosen_unliked = len(selected)
    cache_count = sum(row.get("api_cache_page") is not None for row in selected)
    report_state = ("Complete" if chosen_unliked >= 19_000 and len(unliked) >= 19_000
                    and cohort_counts["liked"] >= 475 and cohort_counts["unliked"] >= 1900 else "Interim")
    lines = [
        "# Where fast review draws the rerun line", "",
        f"**{report_state} results.** Undeclared fast diagnostics revision `{REVISION}` measured {len(liked):,} liked images and "
        f"{len(unliked):,} of {chosen_unliked:,} selected unliked images. The synthetic anchor contains "
        f"{len(synthetic_rows):,} corruptions. Images and review pages stay local.", "",
        "Unliked posts had explicit zero like, heart, laugh, cry and comment counts at collection and were at least "
        "seven days old. The per-family collection uses rated-safe chronological streams and balances observed "
        "tags, styles, subjects and years. The earlier mixed-pool take used family and image-tag streams and "
        "the liked selector’s diversity caps. The image API exposes metadata and tags where available. "
        f"Prior rated-safe API snapshots supplied {cache_count:,} selected records after the same age and reaction gates.", "",
        f"Qwen4-swift completed {cohort_counts['unliked']:,} unliked and {cohort_counts['liked']:,} liked "
        f"labels. Broken labels numbered {sum(v['broken'] for v in labels['unliked'].values()):,} unliked "
        f"and {sum(v['broken'] for v in labels['liked'].values()):,} liked. Each fast review takes an "
        "original-size and 512 px look without thinking. Either look can call a rerun. Both must return a "
        "valid verdict. The unliked sample oversamples catastrophic flags and other flagged images, and the "
        "liked sample oversamples all flags. Each stratum is reweighted to its measured pool size. "
        "The full CSV also gives unweighted VLM-sample recall and recall by original cohort.", "",
        f"The two looks disagreed on rerun for {label_facts['unliked']['view_disagreements']:,} unliked and "
        f"{label_facts['liked']['view_disagreements']:,} liked images. Per-reason counts and selected versus complete "
        "labels are in the coverage file.", "",
        "Liked flag rate treats the whole liked pool as a comparison. Estimated liked-intact flag rate uses "
        "only the reweighted Qwen controls. Missing metric values stay in the denominator and cannot fire a threshold. "
        "The overall findings sweep holds non-catastrophic checks fixed. Decode failures remain fixed in both OR rules.", "",
        "Range thresholds are signed departures in that image’s range widths. Zero reproduces the original range test. "
        "Positive thresholds tighten the trigger and negative thresholds admit values inside the original range. "
        "The exact uniform, black and magenta rows instead use signed native-unit changes from 0.01, 0.97 and 0.50. "
        "Decode error is a binary check. The raw curves test a single common cutoff across styles, with "
        "lower-tail values negated so every curve uses the same greater-than convention.", "",
        "## Current flag rates", "",
        "| Check | Liked | Unliked | VLM broken | Synthetic | Liked VLM intact |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    sections = []
    current_rates = {}
    curves = root / "thresholds.csv"
    curves_tmp = curves.with_suffix(".tmp")
    with curves_tmp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("check", "signed threshold change", *totals))
        for name in groups:
            curve = list(threshold_curve(observations[name], totals))
            baseline = dict(curve)[0]
            current_rates[name] = baseline
            lines.append(f"| {name} | " + " | ".join(percent(baseline[c]) for c in COHORTS) + " |")
            writer.writerows((name, threshold, *rates.values()) for threshold, rates in curve)
            sections += [f"### {name}", "", "| Target | Threshold change | Liked | Unliked | VLM broken | Synthetic | Liked VLM intact |",
                         "|---|---:|---:|---:|---:|---:|---:|"]
            positions = [("Current", (0, baseline)), *targets(curve),
                         ("Most permissive", curve[0]), ("Strictest", curve[-1])]
            for goal, p in positions:
                if p is None:
                    sections.append(f"| {goal} | Unavailable | — | — | — | — | — |")
                    continue
                threshold, rates = p
                sections.append(f"| {goal} | {threshold:+.6g} | " + " | ".join(percent(rates[c]) for c in COHORTS) + " |")
            compatible = [p for p in curve if p[1]["liked"] is not None and p[1]["liked"] <= .005 + 1e-10
                          and p[1]["VLM broken"] is not None and p[1]["VLM broken"] >= .90 - 1e-10
                          and p[1]["synthetic"] is not None and p[1]["synthetic"] >= .90 - 1e-10]
            sections += ["", ("At least one threshold meets the liked flag cap and both 90% recall targets." if compatible
                              else "No measured threshold meets the liked flag cap and both 90% recall targets."
                              if totals["VLM broken"] and totals["synthetic"]
                              else "The joint threshold requires completed VLM and synthetic evidence."), ""]
        for name in (f"{metric} raw {side}" for metric in CATASTROPHIC_METRICS for side in ("low", "high")):
            writer.writerows((name, threshold, *rates.values())
                             for threshold, rates in threshold_curve(observations[name], totals))
    curves_tmp.replace(curves)
    pages = review_pages(root, liked, unliked, labels)
    lines += ["", "### Synthetic catches by corruption", "",
              "| Corruption | Images | Catastrophic OR | All findings OR |",
              "|---|---:|---:|---:|"]
    for kind in CORRUPTIONS:
        cohort = f"synthetic {kind}"
        lines.append(f"| {kind} | {totals[cohort]:,} | {percent(current_rates['catastrophic OR'][cohort])} | "
                     f"{percent(current_rates['all findings OR'][cohort])} |")
    lines += ["", "### Current catches for defects named by Qwen", "",
              "The threshold targets use all broken examples. This breakdown isolates each check’s "
              "intended defect, and a single image can have two reasons from the two looks.", "",
              "| Check | Reason | Qwen-labelled cases | Weighted share caught |", "|---|---|---:|---:|"]
    for name, reason in RELATED_REASON.items():
        cases = sum(reason in verdict["reasons"] for cohort in labels.values() for verdict in cohort.values())
        rate = reason_hits[reason][name] / reason_totals[reason] if reason_totals[reason] else None
        lines.append(f"| {name} | {reason} | {cases:,} | {percent(rate)} |")
    lines += ["", "## Review pages", ""]
    lines += [f"- [{title}]({name}) ({n} images)" for title, name, n in pages]
    lines += ["", "See [complete threshold curves](thresholds.csv) for rates by synthetic corruption.",
              "Selection facts and subgroup counts are in [coverage.json](coverage.json).", "", "## Threshold movements", "", *sections]
    sweep.atomic_text(root / "coverage.json", json.dumps({
        "diagnostic_revision": REVISION, "selected_unliked": chosen_unliked,
        "coverage": {"liked": coverage(liked), "unliked": coverage(unliked), "unliked_selected": coverage(selected)},
        "labels": label_facts, "weighted_denominators": dict(totals),
    }, indent=2) + "\n")
    sweep.atomic_text(root / "REPORT.md", "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "select", "measure", "label-liked", "label-unliked",
                                            "synthetic", "report", "provenance"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--liked-root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20_000)
    parser.add_argument("--per-stream", type=int, default=400)
    parser.add_argument("--resume-after-family", choices=collector.FAMILIES)
    parser.add_argument("--pool-source", type=Path, action="append", default=[])
    parser.add_argument("--exclude-ids", type=Path)
    parser.add_argument("--vision-workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    liked = args.liked_root.resolve()
    if args.command in ("measure", "synthetic", "report") and sweep.diagnostic_revision() != REVISION:
        parser.error(f"this comparison requires fast diagnostics revision {REVISION}")
    if args.command == "collect":
        collect(root, args.count, args.per_stream, args.pool_source, args.resume_after_family)
    elif args.command == "select":
        select_pool(root, args.count, args.pool_source, args.exclude_ids)
    elif args.command == "measure":
        sweep.run(root, 7, None, retry_errors=True, rows=unliked_rows(root))
    elif args.command == "synthetic":
        synthetic(root, list(measured(liked, "liked")))
    elif args.command == "label-liked":
        label(root, list(measured(liked, "liked")), "liked", 500, args.vision_workers)
    elif args.command == "label-unliked":
        label(root, list(measured(root, "unliked")), "unliked", 2000, args.vision_workers)
    elif args.command == "report":
        report(root, liked)
    elif args.command == "provenance":
        provenance(root, list(measured(root, "unliked")))


if __name__ == "__main__":
    main()
