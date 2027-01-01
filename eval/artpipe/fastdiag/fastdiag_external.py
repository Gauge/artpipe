"""Evaluate default diagnostics on adjudicated flaws and independent reference sets."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
GENERATE_SPLITS = {
    "generate_held": ("h20_zimage", "h20_p3", "h20_p2"),
    "generate_tune": ("t20_p4", "t20_p3", "t20_p2", "t20_p1"),
}
STYLE_ALIASES = {
    "chibi_cute": "chibi", "comic_manga": "line_art", "dark_moody": "cinematic_dark",
    "ink_comic": "line_art",
    "iso_lowpoly": "toon_3d", "low_poly": "toon_3d", "oil_painting": "painterly",
    "pencil_sketch": "line_art", "watercolor": "painterly", "watercolour": "painterly",
}
LIKED_EXTRA_STYLES = {"cinematic_dark": "cinematic_dark", "manga_comic": "line_art",
                      "pencil_sketch": "line_art", "iso_lowpoly": "toon_3d"}


def _jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _liked_partition(row, screens):
    screen = screens.get(row["id"], {})
    rating = screen.get("wd_rating") or {}
    if (row.get("nsfw_level") not in (None, "None", "PG", 1, "1")
            or not rating or max(rating, key=rating.get) != "general"
            or (screen.get("falconsai_nsfw") or 0) >= 0.1
            or screen.get("falconsai_nsfw") is None):
        return None
    # Split whole authors so one creator's near-duplicates stay in the same partition.
    group = row.get("author") or row.get("post_id") or row["id"]
    partition = hashlib.sha256(f"fastdiag-liked-v1:{group}".encode()).digest()[0]
    return "held" if partition < 64 else "tune"


def _rows(home):
    noref = home / "output/tuning/r12/noref_eval/labels.jsonl"
    cases = [{"set": "noref", "id": r["id"], "path": r["path"], "style": r["style"],
              "clean": r["clean"], "flaws": sorted({f["kind"] for f in r["findings"]}),
              "family": r["family"]} for r in _jsonl(noref)]

    gap = home / "data/artpipe/civitai/gap_corpus"
    screen_file = gap / "screen_features.jsonl"
    screens = {r["id"]: r for r in _jsonl(screen_file)} if screen_file.is_file() else {}
    cases.extend({"set": "liked", "id": str(r["id"]), "path": str(gap / r["file"]), "style": r.get("style"),
                  "engine": r.get("family"), "partition": _liked_partition(r, screens)}
                 for r in _jsonl(gap / "corpus.jsonl")
                 if r.get("tier", "liked") == "liked" and r.get("file"))

    gen = home / "output/blocks/generate"
    seen = set()
    # Retain the latest available verdict for duplicate renders. The h20 blocks are
    # held out from the t20 tuning set, including duplicate files seen in both.
    for split, dirs in GENERATE_SPLITS.items():
        for directory in dirs:
            path = gen / directory / "results.jsonl"
            if not path.is_file():
                continue
            for r in _jsonl(path):
                if not r.get("output") or r.get("role") == "control" or r.get("expect") != "pass":
                    continue
                image = (home / r["output"]).resolve()
                if image in seen or not image.is_file():
                    continue
                seen.add(image)
                if r.get("pass") is not True:
                    continue
                cases.append({"set": split, "id": str(r.get("uid") or r["key"]), "path": str(image),
                              "style": r.get("style"), "engine": r.get("engine"),
                              "family": r.get("case"), "clean": True})
    held_families = {r["family"] for r in cases if r["set"] == "generate_held"}
    return [r for r in cases if r["set"] != "generate_tune" or r["family"] not in held_families]


def _init_worker(code_root):
    sys.path.insert(0, str(Path(code_root) / "tools/artpipe"))
    from startup_env import disable_reporting
    disable_reporting()

    import cv2

    cv2.setNumThreads(1)


@lru_cache(maxsize=1)
def _ranges():
    import fastdiag

    return fastdiag.load_ranges()


def _one(task):
    import fastdiag

    case, existing = task
    settings = {}
    if case["set"].startswith("generate_") and case.get("engine"):
        settings["engine"] = case["engine"]
    style = case["style"]
    legacy = None
    if case["set"] == "liked":
        from gap_diag import DECLARE

        legacy = DECLARE.get(style)
        style = legacy or LIKED_EXTRA_STYLES.get(style)
    else:
        style = STYLE_ALIASES.get(style, style)
    declared = style if style in fastdiag.STYLES or style == "cinematic_dark" else None
    outputs = dict(existing)
    for mode, selection in (("undeclared", None), ("declared", declared)):
        if mode in outputs or (mode == "declared" and selection is None):
            continue
        raw = fastdiag.measure(case["path"], style=selection, settings=settings)
        facts = sorted(raw.get("facts", {}))
        groups = raw.get("groups", {})
        numeric = {f"{g}.{k}": v for g, group in groups.items() for k, v in group.items()
                   if k in fastdiag.GROUPS[g]["metrics"] and isinstance(v, (int, float))}
        detected = raw.get("style", {})
        coarse = fastdiag.STYLES.get(selection) or (selection if selection in fastdiag.COARSE else None)
        if selection is None and detected.get("confidence") == "high":
            coarse = detected.get("detected")
        findings = fastdiag._attach(groups, _ranges(), selection, coarse, raw.get("settings", settings))
        outputs[mode] = {"values": numeric, "facts": facts, "findings": [f["metric"] for f in findings],
                         "coarse": coarse, "declared": selection, "decode_error": "decode_error" in raw}
    return {**case, "legacy_declared": legacy, "diag": outputs}


def summarise(rows):
    out = defaultdict(dict)
    for row in rows:
        for mode, diagnostics in row["diag"].items():
            populations = [row["set"]]
            if row["set"] == "liked" and row.get("partition"):
                populations.append("liked_" + row["partition"])
            if row["set"] == "liked" and (mode == "undeclared" or row.get("legacy_declared")):
                populations.append("liked_legacy")
            if row["set"] == "noref":
                populations.append("noref_clean" if row["clean"] else "noref_flawed")
                populations.extend("flaw:" + flaw for flaw in row["flaws"])
            for name in populations:
                entry = out[name].setdefault(mode, {"n": 0, "any": 0, "fact": 0, "range": 0,
                                                    "range_only": 0, "decode_errors": 0, "top_ranges": Counter()})
                facts, ranges = diagnostics["facts"], diagnostics["findings"]
                entry["n"] += 1
                entry["any"] += bool(facts or ranges)
                entry["fact"] += bool(facts)
                entry["range"] += bool(ranges)
                entry["range_only"] += bool(ranges and not facts)
                entry["decode_errors"] += diagnostics["decode_error"]
                entry["top_ranges"].update(ranges)
    for modes in out.values():
        for entry in modes.values():
            entry["rate"] = round(entry["any"] / entry["n"], 4)
            entry["top_ranges"] = dict(entry["top_ranges"].most_common(12))
    return dict(out)


def by_style_and_engine(rows):
    totals = defaultdict(Counter)
    for row in rows:
        name = row["set"]
        if name == "liked" and row.get("partition"):
            name += "_" + row["partition"]
        for mode, record in row["diag"].items():
            for field in ("style", "engine"):
                if row.get(field):
                    count = totals[name, field, row[field], mode]
                    count["n"] += 1
                    count["any"] += bool(record["facts"] or record["findings"])
                    count["range"] += bool(record["findings"])
    return [{"set": key[0], "field": key[1], "value": key[2], "mode": key[3], **counts}
            for key, counts in sorted(totals.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extend", type=Path, help="reuse rows.jsonl from the same code and ranges")
    parser.add_argument("--liked-partition", choices=("tune", "held"), help="limit liked images to a screened split")
    parser.add_argument("-j", "--jobs", type=int, default=8)
    sets = ["noref", "liked", *GENERATE_SPLITS]
    parser.add_argument("--sets", nargs="+", choices=sets, default=sets)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    os.environ["ARTPIPE_HOME"] = str(args.home.resolve())
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cases = [r for r in _rows(args.home) if r["set"] in args.sets]
    if args.liked_partition:
        cases = [r for r in cases if r["set"] != "liked" or r["partition"] == args.liked_partition]
    if missing := set(args.sets) - {row["set"] for row in cases}:
        parser.error(f"no cases for {', '.join(sorted(missing))}")
    existing = {(r["set"], r["path"]): r["diag"] for r in _jsonl(args.extend)} if args.extend else {}
    tasks = [(case, existing.get((case["set"], case["path"]), {})) for case in cases]
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(8, args.jobs), initializer=_init_worker, initargs=(args.code_root,)) as pool:
        rows = list(pool.map(_one, tasks, chunksize=4))
    with (args.out / "rows.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    summary = summarise(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (args.out / "breakdown.json").write_text(json.dumps(by_style_and_engine(rows), indent=1) + "\n")
    print(json.dumps({name: {mode: [rec["any"], rec["n"]] for mode, rec in modes.items()}
                      for name, modes in summary.items()}))


if __name__ == "__main__":
    main()
