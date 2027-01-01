"""Run undeclared fast diagnostics on the selected rated-safe Civitai pool.

Collect with gap_corpus.py pool --sfw --min-weight 100 --period-streams and
select with --rated-safe --n 20000 --niche-min 0. Pass --root to the
collector before its subcommand. Set ARTPIPE_CIVITAI_KEY_FILE to the
private key file for new rated-safe API requests.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from html import escape
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings

MAX_BYTES = 40_000_000
MAX_PIXELS = 40_000_000
PAGE_BYTES = 16_000_000
FORMATS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
TERMS = "https://civitai.com/content/tos"


def read_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def isolated_worker():
    """Only this isolated interpreter loads candidate images."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError

    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    warnings.simplefilter("error", Image.DecompressionBombWarning)
    ranges = None
    for line in sys.stdin:
        job = json.loads(line)
        try:
            path = Path(job["path"])
            with Image.open(path, formats=list(FORMATS)) as image:
                if getattr(image, "is_animated", False) or image.width * image.height > MAX_PIXELS:
                    raise ValueError("animated or oversized image")
                extension = FORMATS[image.format]
                if job.get("preview"):
                    ImageFile.LOAD_TRUNCATED_IMAGES = True
                    try:
                        scaled = ImageOps.exif_transpose(image)
                    finally:
                        ImageFile.LOAD_TRUNCATED_IMAGES = False
                    scaled.thumbnail((480, 480))
                    scaled = scaled.convert("RGBA")
                    background = Image.new("RGB", scaled.size, "#e6e6e6")
                    background.paste(scaled, mask=scaled.getchannel("A"))
                    background.save(job["preview"], format="JPEG", quality=82, optimize=True)
            if job.get("preview"):
                reply = {"ok": True}
            elif job.get("verify_only"):
                with Image.open(path, formats=list(FORMATS)) as image:
                    image.load()
                reply = {"extension": extension}
            else:
                import cv2
                import fastdiag

                if ranges is None:
                    cv2.setNumThreads(1)
                    ranges = fastdiag.load_ranges()
                result = fastdiag.diagnose([path], ranges=ranges)["results"][0]
                if result.get("decode_error"):
                    reply = {"rejected": "decode_error", "diagnostics": result}
                else:
                    reply = {"extension": extension, "diagnostics": result}
        except (UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning,
                OSError, ValueError) as exc:
            reply = {"rejected": type(exc).__name__}
        print(json.dumps(reply), flush=True)


class IsolatedWorker:
    def __enter__(self):
        env = dict(os.environ)
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[name] = "1"
        self.process = subprocess.Popen(
            [sys.executable, "-I", str(Path(__file__).resolve()), "_worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
        )
        return self

    def call(self, path, **kwargs):
        self.process.stdin.write(json.dumps({"path": str(path), **kwargs}) + "\n")
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline())

    def __exit__(self, *exc):
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.wait()


class _ImageRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlsplit(newurl)
        if target.scheme != "https" or target.netloc not in {"image.civitai.com", "blobs-b2.civitai.com"}:
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Downloader:
    def __init__(self):
        self.opener = urllib.request.build_opener(_ImageRedirect())
        self.lock = threading.Lock()
        self.next_request = 0.0

    def fetch(self, url, path):
        if not url.startswith("https://image.civitai.com/"):
            return "unexpected image host"
        for attempt in range(4):
            with self.lock:
                time.sleep(max(0, self.next_request - time.monotonic()))
                self.next_request = time.monotonic() + 0.12
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "artpipe-research/1.0"})
                with self.opener.open(request, timeout=40) as response:
                    if not response.headers.get_content_type().startswith("image/"):
                        return "response was not an image"
                    data = response.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    return "image exceeded download size limit"
                path.write_bytes(data)
                return None
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504):
                    return f"HTTP {exc.code}"
                delay = min(60, 5 * 2 ** attempt)
                retry_after = exc.headers.get("Retry-After", "")
                if retry_after.isdecimal():
                    delay = max(delay, int(retry_after))
                if exc.code == 429:
                    with self.lock:
                        self.next_request = max(self.next_request, time.monotonic() + delay)
                time.sleep(delay)
            except (urllib.error.URLError, TimeoutError):
                time.sleep(min(30, 2 ** attempt))
        return "download retries exhausted"


def safe_rows(root):
    for row in read_rows(root / "corpus.jsonl"):
        if not (type(row["id"]) is int and row["tier"] == "liked" and row["weight"] >= 100
                and row["nsfw_level"] in ("None", "1", "PG", 1)):
            raise ValueError(f"corpus row failed the liked safe-lane gate: {row['id']}")
        yield row


def run(root, workers, reuse, retry_errors=False, *, rows=None, existing_only=False):
    from owned_paths import atomic_text, spare, unlinked
    rows = list(safe_rows(root) if rows is None else rows)
    images = root / "images"
    unlinked(images)
    images.mkdir(exist_ok=True)
    results = root / "diagnostics"
    unlinked(results)
    results.mkdir(exist_ok=True)
    old_paths = {p.stem: p for p in reuse.iterdir() if p.is_file()} if reuse else {}
    done = {path.stem: path for path in results.glob("*.json")}
    if retry_errors:
        done = {iid: path for iid, path in done.items() if json.loads(path.read_text()).get("error")
                not in ("download retries exhausted", "HTTP 301")}
    pending = [row for row in rows if str(row["id"]) not in done]
    downloader = Downloader()

    def partition(chunk):
        with IsolatedWorker() as worker:
            for row in chunk:
                iid = row["id"]
                started = time.monotonic()
                if type(iid) is not int:
                    raise ValueError("Expected a numeric image id")
                tmp = spare(images / f"{iid}.part")
                try:
                    original = old_paths.get(str(iid))
                    if original and existing_only:
                        reply = worker.call(original)
                    elif existing_only:
                        atomic_text(results / f"{iid}.json", json.dumps({"id": iid, "error": "missing local original"}))
                        continue
                    elif original:
                        # The approved source stays untouched. The isolated worker validates the copy.
                        tmp.write_bytes(original.read_bytes() if original.stat().st_size <= MAX_BYTES else b"")
                    else:
                        reason = downloader.fetch(row["url"], tmp)
                        if reason:
                            atomic_text(results / f"{iid}.json", json.dumps({"id": iid, "error": reason}))
                            continue
                    if not existing_only:
                        reply = worker.call(tmp)
                    if "extension" in reply:
                        dest = images / f"{iid}.{reply.pop('extension')}"
                        if not existing_only:
                            dest = spare(dest)
                            tmp.rename(dest)
                        reply["file"] = f"images/{dest.name}"
                        reply["diagnostics"]["image"] = reply["file"]
                    else:
                        reply["error"] = reply.pop("rejected")
                    reply.update(id=iid, source=row["url"], elapsed=round(time.monotonic() - started, 3))
                    atomic_text(results / f"{iid}.json", json.dumps(reply))
                finally:
                    tmp.unlink(missing_ok=True)

    t0 = time.monotonic()
    print(f"Measuring {len(pending):,} of {len(rows):,} selected images", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(partition, (pending[i::workers] for i in range(workers))))
    with (root / "sweep_time.jsonl").open("a") as stream:
        stream.write(json.dumps({"attempted": len(pending), "wall_seconds": round(time.monotonic() - t0, 2)}) + "\n")


def category(finding):
    if finding["kind"] == "fact":
        return f"fact: {finding['fact']}"
    return finding["metric"].split(".", 1)[0]


def pick_examples(rows, seed=20261220):
    randomizer = random.Random(seed)
    candidates = defaultdict(list)
    clean = []
    for row in rows:
        findings = row["diagnostics"]["findings"]
        if not findings:
            clean.append(row)
        strongest = {}
        for finding in findings:
            kind = category(finding)
            strongest[kind] = max(strongest.get(kind, 0), finding.get("distance", 0))
        for kind, distance in strongest.items():
            candidates[kind].append((distance, row["id"], row))
    result = {}
    for kind, entries in sorted(candidates.items()):
        randomizer.shuffle(entries)
        entries.sort(key=lambda entry: -entry[0])
        extreme = 8 if entries[0][0] else 0
        result[kind] = [entry[2] for entry in entries[:extreme]]
        result[kind] += [entry[2] for entry in randomizer.sample(entries[extreme:], min(12 - extreme, len(entries[extreme:])))]
    result["Unflagged control"] = randomizer.sample(clean, min(24, len(clean)))
    return result


def sample_page(root, out, rows):
    from owned_paths import atomic_text, component, recorded_files, spare, unlinked
    existing = {p.name for p in out.glob("flagged-*.html")} | {"flagged.html"}
    recorded_files(out, "liked-pages", existing)
    previews = out / "previews"
    unlinked(previews)
    previews.mkdir(exist_ok=True)
    pages = [[]]
    used_bytes = 0
    seen = set()
    with IsolatedWorker() as worker:
        for kind, examples in pick_examples(rows).items():
            for row in examples:
                image = previews / component(f"{row['id']}.jpg")
                if not image.exists():
                    temp = spare(image.with_suffix(".tmp"))
                    result = worker.call(root / row["file"], preview=str(temp))
                    if not result.get("ok"):
                        temp.unlink(missing_ok=True)
                        raise RuntimeError(f"preview rejected for image {row['id']}")
                    temp.replace(image)
                size = image.stat().st_size if image.name not in seen else 0
                if used_bytes + size >= PAGE_BYTES:
                    pages.append([])
                    used_bytes, seen = 0, set()
                    size = image.stat().st_size
                pages[-1].append((kind, row, image))
                used_bytes += size
                seen.add(image.name)
    names = ["flagged.html", *(f"flagged-{i}.html" for i in range(2, len(pages) + 1))]
    finish = recorded_files(out, "liked-pages", existing.union(names))
    links = " · ".join(f'<a href="{name}">Page {i}</a>' for i, name in enumerate(names, 1))
    for page, name in zip(pages, names):
        html = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
                'content="width=device-width, initial-scale=1"><title>Liked Civitai images</title>',
                '<style>body{margin:2rem auto;max-width:92rem;padding:0 1rem;font:16px system-ui;color:#202620;'
                'background:#f5f5f0}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,270px),1fr));'
                'gap:1rem}figure{margin:0;padding:1rem;background:white}img{width:100%;height:280px;object-fit:contain;'
                'background:#e6e6e6}summary{cursor:pointer}li{margin:.4rem 0;overflow-wrap:anywhere}</style>',
                '<h1>Fast diagnostics on liked Civitai images</h1>',
                '<p>Undeclared style. Groups show up to eight largest range deviations and four random samples. '
                'Exact facts without a numeric deviation are sampled at random. Findings are candidates for review.</p>',
                f'<nav>{links}</nav>']
        previous = None
        for kind, row, preview in page:
            if kind != previous:
                if previous is not None:
                    html.append("</section>")
                html.append(f"<h2>{escape(kind)}</h2><section>")
                previous = kind
            findings = row["diagnostics"]["findings"]
            html.append(f'<figure><img loading="lazy" src="previews/{preview.name}" alt="Civitai image {row["id"]}">'
                        f'<figcaption>Civitai {row["id"]} · reaction weight {row["weight"]:g}<br>'
                        f'{escape(row["family"] or "unknown")} · {escape(row["style"])}')
            if findings:
                details = []
                for finding in findings:
                    if finding["kind"] == "fact":
                        detail = f'{finding["fact"]} = {finding["detail"]}'
                    else:
                        detail = (f'{finding["metric"]} = {finding["value"]} ({finding["outside"]}), '
                                  f'range {finding["range"]}, distance {finding["distance"]} range widths')
                    details.append(f"<li>{escape(detail)}</li>")
                html.append("<ul>" + "".join(details) + "</ul>")
            else:
                html.append("<p>No findings</p>")
            metrics = []
            for group, fields in row["diagnostics"]["groups"].items():
                for metric, field in fields.items():
                    if isinstance(field, dict) and "range" in field:
                        detail = f"{group}.{metric} = {field['value']}, range {field['range']}"
                        metrics.append(f"<li>{escape(detail)}</li>")
            html.append("<details><summary>Metric values and ranges</summary><ul>" + "".join(metrics)
                        + "</ul></details></figcaption></figure>")
        if previous is not None:
            html.append("</section>")
        atomic_text(out / name, "\n".join(html) + "</html>\n")
    finish()
    return names


def report(root, out, revision):
    from owned_paths import atomic_text, recorded_files, report_folder, spare
    selected = list(safe_rows(root))
    measured = []
    failures = Counter()
    results = {int(path.stem): path for path in (root / "diagnostics").glob("*.json")}
    inputs = [root / name for name in ("corpus.jsonl", "sweep_time.jsonl", "select_summary.json", "images", "diagnostics")]
    for path in results.values():
        inputs.append(path)
        if source := json.loads(path.read_text()).get("file"):
            inputs.append(root / source)
    # Publication also changes two indexes beside the corpus. Validate both
    # sets, including late pages and previews, before opening either stream.
    indexes = recorded_files(root, "liked-indexes", ("downloaded.jsonl", "image_sources.jsonl"), inputs)
    finish = report_folder(out, "liked-sweep", [*inputs, root / "downloaded.jsonl", root / "image_sources.jsonl"])
    jsonl = out / "results.jsonl"
    tmp = spare(jsonl.with_suffix(".tmp"))
    downloaded = root / "downloaded.jsonl"
    downloaded_tmp = spare(downloaded.with_suffix(".tmp"))
    with tmp.open("x") as stream, downloaded_tmp.open("x") as manifest:
        for row in selected:
            result = results.get(row["id"])
            data = json.loads(result.read_text()) if result else {"error": "pending"}
            record = {key: row[key] for key in ("id", "family", "style", "subject", "genre", "weight", "created", "streams")}
            record.update({key: value for key, value in data.items() if key != "source"})
            stream.write(json.dumps(record) + "\n")
            if data.get("error"):
                failures[data["error"]] += 1
            else:
                measured.append(record)
                manifest.write(json.dumps({**row, "file": data["file"]}) + "\n")
    provenance = root / "image_sources.jsonl"
    provenance_tmp = spare(provenance.with_suffix(".tmp"))
    urls = {row["id"]: row["url"] for row in selected}
    with provenance_tmp.open("x") as stream:
        for path in sorted((root / "diagnostics").glob("*.json")):
            result = json.loads(path.read_text())
            if "file" in result:
                stream.write(json.dumps({"id": result["id"], "file": result["file"],
                                         "url": result.get("source") or urls.get(result["id"]),
                                         "rights": "Creator and applicable model terms, local research only",
                                         "terms": TERMS}) + "\n")
    downloaded_tmp.replace(downloaded)
    provenance_tmp.replace(provenance)
    indexes()
    tmp.replace(jsonl)
    pages = sample_page(root, out, measured)
    n = len(measured)
    kinds, categories, metrics = Counter(), Counter(), Counter()
    group_errors = Counter()
    flagged = 0
    for row in measured:
        findings = row["diagnostics"]["findings"]
        flagged += bool(findings)
        kinds.update({f["kind"] for f in findings})
        categories.update({category(f) for f in findings})
        metrics.update({f["metric"] for f in findings if "metric" in f})
        group_errors.update(group for group, fields in row["diagnostics"]["groups"].items() if "error" in fields)
    timing = sum(r["wall_seconds"] for r in read_rows(root / "sweep_time.jsonl"))
    cpu_span = sum(r["diagnostics"].get("seconds", 0) for r in measured)
    pct = lambda count, total: f"{count / total:.1%}" if total else "—"
    lines = ["# Liked Civitai image sweep", "",
             f"Fastdiag revision `{revision}`. Default per-image groups, no declared style. Embedded settings may inform checks. "
             "A finding is a review lead. Its frequency does not measure confirmed breakage.", "",
             f"Selected **{len(selected):,}** rated-safe images at reaction weight ≥100. Decoded and diagnosed **{n:,}**. "
             f"Recorded **{sum(failures.values()):,}** without a usable diagnostic result.",
             f"**{flagged:,}/{n:,} ({pct(flagged, n)})** had at least one finding. "
             f"Download-and-sweep wall time **{timing:.1f}s** across passes. "
             f"Summed per-image diagnostic time **{cpu_span:.1f}s**.", "",
             "Local review pages " + ", ".join(f"[{p}]({p})" for p in pages) + ". "
             "Per-image results and exact facts are in [results.jsonl](results.jsonl). "
             "All metric and subgroup counts are in [summary.json](summary.json).", ""]
    selection_path = root / "select_summary.json"
    if selection_path.is_file():
        selection = json.loads(selection_path.read_text())
        if selection.get("n") == len(selected):
            lines += ["The collector selected across model, period and tag streams. Style and subject labels come "
                      "from prompt and tag metadata. "
                      + ("Consistent verified image medium tags take precedence in corpus style labels. "
                         if selection.get("prefer_image_tags") else "")
                      + ("The selector also allocates candidates across the existing caps to fill available slots."
                         if selection.get("fill_caps") else ""), ""]
    summary = {"fastdiag_revision": revision, "selected": len(selected), "measured": n, "flagged": flagged,
               "failures": dict(failures), "finding_kinds": dict(kinds), "finding_groups": dict(categories),
               "metrics": dict(metrics), "group_errors": dict(group_errors), "wall_seconds": timing,
               "diagnostic_seconds": cpu_span, "pages": pages}
    for title, counts in (("Finding kinds", kinds), ("Finding groups and exact facts", categories),
                          ("Top 30 metrics", metrics)):
        lines += [f"## {title}", "", "| Finding | Images | Share |", "|---|---:|---:|"]
        lines += [f"| {label} | {count:,} | {pct(count, n)} |" for label, count in counts.most_common(30 if counts is metrics else None)]
        lines.append("")
    for dimension, title in (("family", "Model family"), ("style", "Corpus style"), ("subject", "Subject"),
                             ("created", "Year created")):
        totals, hits = Counter(), Counter()
        group_hits = defaultdict(Counter)
        metric_hits = defaultdict(Counter)
        for row in measured:
            label = row[dimension] or "unknown"
            if dimension == "created":
                label = label[:4]
            totals[label] += 1
            findings = row["diagnostics"]["findings"]
            hits[label] += bool(findings)
            group_hits[label].update({category(f) for f in findings})
            metric_hits[label].update({f["metric"] for f in findings if "metric" in f})
        summary[f"by_{dimension}"] = {
            key: {"measured": count, "flagged": hits[key], "groups": dict(group_hits[key]),
                  "metrics": dict(metric_hits[key])}
            for key, count in totals.items()
        }
        lines += [f"## {title}", "", "| Label | Images | Flagged | Share | Most frequent groups | Most frequent metrics |",
                  "|---|---:|---:|---:|---|---|"]
        for label, count in totals.most_common():
            groups = ", ".join(f"{k} ({v})" for k, v in group_hits[label].most_common(5))
            metr = ", ".join(f"{k} ({v})" for k, v in metric_hits[label].most_common(5))
            lines.append(f"| {label.replace('|', '/')} | {count:,} | {hits[label]:,} | {pct(hits[label], count)} | {groups} | {metr} |")
        lines.append("")
    if group_errors:
        lines += ["## Incomplete diagnostic groups", ""] + [f"- {k} — {v:,}" for k, v in group_errors.most_common()] + [""]
    if failures:
        lines += ["## Pending or rejected", ""] + [f"- {k} — {v:,}" for k, v in failures.most_common()]
    atomic_text(out / "summary.json", json.dumps(summary, indent=2) + "\n")
    atomic_text(out / "REPORT.md", "\n".join(lines) + "\n")
    finish()
    print(json.dumps({"n": n, "total": len(selected), "flagged": flagged, "share": pct(flagged, n),
                      "wall_seconds": timing, "top_groups": categories.most_common(5), "pages": pages}))


def diagnostic_revision():
    code = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["git", "log", "-1", "--format=%h", "--", "tools/artpipe/fastdiag.py",
         "workflows/artpipe/tuning/fastdiag_ranges.json"],
        cwd=code, capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() or "unrecorded"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reuse-images", type=Path)
    parser.add_argument("--retry-errors", action="store_true", help="retry downloads that exhausted transient retries")
    parser.add_argument("--workers", type=int, choices=range(1, 8), default=7)
    parser.add_argument("--revision", help="override recorded fastdiag revision")
    args = parser.parse_args()
    if args.command == "run":
        run(args.root, args.workers, args.reuse_images, args.retry_errors)
    elif args.out:
        report(args.root, args.out, args.revision or diagnostic_revision())
    else:
        parser.error("report requires --out")


if __name__ == "__main__":
    if sys.argv[1:] == ["_worker"]:
        isolated_worker()
    else:
        main()
