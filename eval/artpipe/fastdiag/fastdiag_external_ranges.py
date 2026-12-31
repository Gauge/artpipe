"""Fit liked-image normal ranges while preserving planted corruption catches."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess

import fastdiag_bench as bench
from fastdiag_external import _jsonl, by_style_and_engine, summarise

import fastdiag


MIN_EXTERNAL = 16


def _numeric_row(metric, table, style, coarse, denoise=None):
    return fastdiag._range_row(table.get(metric, {}), style, coarse,
                               denoise if metric.startswith("input.") else None)


def _outside(value, row):
    return row is not None and not row["lo"] <= value <= row["hi"]


def _advisory(metric):
    group, field = metric.split(".", 1)
    metadata = fastdiag.GROUPS[group]
    return metadata.get("advisory_ranges") or field in metadata.get("advisory_metrics", ())


def _samples(rows):
    samples = defaultdict(list)
    for row in rows:
        for mode, record in row["diag"].items():
            keys = {"all"} if mode == "undeclared" else bench._row_keys(record["declared"]) - {"all"}
            for metric, value in record["values"].items():
                if _advisory(metric) or metric.startswith(("sheet.", "input.", "batch.")):
                    continue
                for key in keys:
                    samples[metric, key].append(value)
    return samples


def _fit_row(metric, liked, secondary):
    # The secondary source contributes at most a quarter of the weight.
    secondary_weight = min(0.25, len(secondary) / (3 * len(liked)))
    combined = [(v, (1 - secondary_weight) / len(liked)) for v in liked]
    if secondary:
        combined.extend((v, secondary_weight / len(secondary)) for v in secondary)
    combined.sort()
    endpoints = []
    cumulative = 0.0
    for value, weight in combined:
        cumulative += weight
        if not endpoints and cumulative >= 0.01:
            endpoints.append(value)
        if cumulative >= 0.99:
            endpoints.append(value)
            break
    floor = fastdiag.RESOLUTION.get(metric, 0)
    if secondary:
        # Preserve the normal secondary tail without letting sample counts set its weight.
        endpoints[0] = min(endpoints[0], bench._quant(secondary, 0.005))
        endpoints[1] = max(endpoints[1], bench._quant(secondary, 0.995))
    return {"lo": round(endpoints[0] - floor, 6), "hi": round(endpoints[1] + floor, 6),
            "n": len(liked) + len(secondary), "liked_n": len(liked)}


def _bench_references(rows):
    line_metrics = {f"style.{name}" for name in fastdiag.LINE_ART_METRICS}
    for row in rows:
        if row["label"] != "clean":
            continue
        values = row["values"]
        yield {"diag": {"undeclared": {"values": {k: v for k, v in values.items() if k not in line_metrics}},
                        "declared": {"values": values, "declared": row["style"]}}}


def _proposals(table, primary, secondary):
    liked = _samples(primary)
    renders = _samples(secondary)
    proposals = []
    for (metric, key), values in liked.items():
        if len(values) < MIN_EXTERNAL:
            continue
        original = table.get(metric, {}).get(key)
        fallback = fastdiag.STYLES.get(key, key)
        if not original or original["n"] < fastdiag.MIN_ROW:
            _, original = _numeric_row(metric, table, key, fallback)
        if not original:
            continue
        proposed = _fit_row(metric, values, renders[metric, key])
        if metric == "resolution.native_ratio":
            # Downsampled pipeline outputs remain valid even when liked uploads are larger.
            proposed["lo"] = min(proposed["lo"], original["lo"])
        rescued = sum(_outside(v, original) and not _outside(v, proposed) for v in values)
        proposals.append((rescued, metric, key, proposed))
    return sorted(proposals, key=lambda item: (-item[0], item[1], item[2]))


def _planted_cases(corruptions):
    metrics = defaultdict(list)
    remaining = Counter()
    for i, row in enumerate(corruptions):
        label, style = row["label"], row["style"]
        expected = set(bench.EXPECT.get(label, ()))
        if label == "crop" and row["subject"] not in ("character", "object"):
            continue
        if any(any(fact in row["facts"] for fact in bench.FACTS_FOR.get(group, ())) for group in expected):
            remaining[i] += 1
        coarse = fastdiag.STYLES.get(style, style)
        for metric, value in row["values"].items():
            if metric.split(".", 1)[0] in expected and not _advisory(metric):
                metrics[metric].append((i, value, style, coarse, row["denoise"]))
    return metrics, remaining


def _metric_catches(metric, table, cases):
    return {i for i, value, style, coarse, denoise in cases
            if _outside(value, _numeric_row(metric, table, style, coarse, denoise)[1])}


def _respect_catches(candidate, side, critical, cases):
    values = [value for i, value, *_ in cases if i in critical]
    if side == "hi":
        candidate[side] = (math.ceil(min(values) * 1e6) - 1) / 1e6
    else:
        candidate[side] = (math.floor(max(values) * 1e6) + 1) / 1e6


def fit(document, rows, primary, secondary):
    table = deepcopy(document["metrics"])
    cases, remaining = _planted_cases(rows)
    catches = {metric: _metric_catches(metric, table, items) for metric, items in cases.items()}
    for hits in catches.values():
        remaining.update(hits)
    originally_caught = {i for i, count in remaining.items() if count}
    accepted, rejected = set(), []
    for _, metric, key, proposal in _proposals(table, primary, secondary):
        buckets = table[metric]
        previous = buckets.get(key)
        base = previous
        if not base or base["n"] < fastdiag.MIN_ROW:
            _, base = _numeric_row(metric, table, key, fastdiag.STYLES.get(key, key))
        bounds = ("hi", "lo") if proposal["lo"] > base["hi"] else ("lo", "hi")
        for side in bounds:
            candidate = {**base, side: proposal[side], "n": proposal["n"], "liked_n": proposal["liked_n"]}
            if candidate["lo"] > candidate["hi"]:
                continue
            buckets[key] = candidate
            old_hits = catches.get(metric, set())
            new_hits = _metric_catches(metric, table, cases[metric])
            lost = old_hits - new_hits
            critical = {i for i in lost & originally_caught if remaining[i] <= 1}
            if critical:
                _respect_catches(candidate, side, critical, cases[metric])
                new_hits = _metric_catches(metric, table, cases[metric])
                lost = old_hits - new_hits
                viable = candidate["lo"] <= candidate["hi"] and not any(
                    remaining[i] <= 1 for i in lost & originally_caught)
                rejected.append({"metric": metric, "row": key, "bound": side,
                                 "clamped": viable, "lost": len(critical)})
                if not viable:
                    if previous is None:
                        buckets.pop(key)
                    else:
                        buckets[key] = previous
                    continue
            remaining.subtract(lost)
            remaining.update(new_hits - old_hits)
            catches[metric] = new_hits
            previous = base = candidate
            accepted.add((metric, key))
    assert originally_caught <= {i for i, count in remaining.items() if count}
    caught = Counter(rows[i]["label"] for i, count in remaining.items() if count)
    return table, accepted, rejected, caught


def _measure_frequencies(rows, table):
    per_metric, per_row = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        for mode, record in row["diag"].items():
            style = record["declared"]
            if mode == "undeclared":
                keys = {"all"}
            else:
                keys = bench._row_keys(style) - {"all"}
            for key in keys:
                per_row[key]["n"] += 1
                coarse = key if key in fastdiag.COARSE else fastdiag.STYLES.get(key)
                per_row[key]["outside"] += bool(bench._outside(record["values"], table, key, coarse))
                for metric, value in record["values"].items():
                    exact = table.get(metric, {}).get(key)
                    if exact:
                        per_metric[metric, key]["n"] += 1
                        per_metric[metric, key]["outside"] += _outside(value, exact)
    return per_metric, per_row


def evaluate(rows, table):
    replay = deepcopy(rows)
    for row in replay:
        for record in row["diag"].values():
            record["findings"] = list(bench._outside(record["values"], table, record["declared"], record["coarse"]))
    return summarise(replay), by_style_and_engine(replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-rows", required=True, type=Path)
    parser.add_argument("--bench-rows", required=True, type=Path)
    parser.add_argument("--ranges", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    external, benchmark = _jsonl(args.external_rows), _jsonl(args.bench_rows)
    document = fastdiag.load_ranges(args.ranges)
    primary = [row for row in external if row["set"] == "liked" and row.get("partition") == "tune"]
    held = [row for row in external if row["set"] == "liked" and row.get("partition") == "held"]
    secondary = [row for row in external if row["set"] == "generate_tune"]
    held_families = {row["family"] for row in external if row["set"] == "generate_held"}
    if not document or not primary or not held or not secondary or not held_families or not benchmark:
        parser.error("need original ranges, planted benchmarks, and both liked and generate splits")
    if {row["family"] for row in secondary} & held_families:
        parser.error("generate tuning and held-out families overlap")
    if any(record["decode_error"] for row in primary + secondary for record in row["diag"].values()):
        parser.error("tuning rows contain decode errors")

    table, accepted, rejected, caught = fit(document, benchmark, primary, secondary + list(_bench_references(benchmark)))
    before, before_by_group = evaluate(external, document["metrics"])
    after, after_by_group = evaluate(external, table)
    metric_counts, row_counts = _measure_frequencies(held, table)
    aggregate = deepcopy(document["clean_outside"])
    for metric, key in accepted:
        count = metric_counts[metric, key]
        if count["n"]:
            table[metric][key].update(clean_outside=bench._rate(count), clean_outside_n=count["n"])
    for key, count in row_counts.items():
        aggregate[key] = {"n": count["n"], "rate": bench._rate(count), "source": "liked held-out"}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=bench.ROOT, text=True).strip()
    candidate = {**document, "commit": commit, "measured_on": bench._now(), "bench_commit": document.get("commit"),
                 "metrics": table, "clean_outside": aggregate,
                 "source": "Safe liked Civitai tuning split, with generate t20 and corruption bench references.",
                 "rule": "Source-weighted p1 to p99, at least secondary p0.5 to p99.5, plus resolution. The corruption bench guards catches and supplies unsupported bounds.",
                 "bench_rule": document["rule"]}
    scores = {"before": before, "after": after, "bench_caught": caught,
              "accepted": [list(key) for key in sorted(accepted)], "rejected": rejected}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "candidate.json").write_text(json.dumps(candidate, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (args.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n", encoding="utf-8")
    breakdown = {"before": before_by_group, "after": after_by_group}
    (args.out / "breakdown.json").write_text(json.dumps(breakdown, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
