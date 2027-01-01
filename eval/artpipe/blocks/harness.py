"""Shared block bench: load the varied case sets, run one block's suite grouped by engine, cache by
input hash, score checks, and write per-group pass rates, worst cases and check validation.

A block plugs in with `eval/artpipe/blocks/<block>/suite.py` (see README.md for the interface).
Everything here is standard library plus the suite's own imports, so later blocks reuse it as is.
"""

import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VERSION = 1
SCHEMA = "artpipe.block_cases/1"
STYLES = ("photoreal", "semi_real", "painterly", "cel_anime", "flat_vector", "line_art", "pixel_art", "toon_3d")
SUBJECTS = ("character", "object", "scene")
OPS = {"<=": lambda v, lim: v <= lim, ">=": lambda v, lim: v >= lim, "==": lambda v, lim: v == lim,
       "<": lambda v, lim: v < lim, ">": lambda v, lim: v > lim}


def _prepare_runtime():
    # Both the direct CLI and forkserver workers can run outside the art-dev launcher.
    tools = str(ROOT / "tools/artpipe")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from startup_env import disable_reporting
    disable_reporting()


def validation_root():
    """Shared case sets: ARTPIPE_VALIDATION, else the runtime home's data/artpipe/validation, else (when that
    holds no set) the materialised shippable set (`ship_root()`), so a fresh install still has cases."""
    if os.environ.get("ARTPIPE_VALIDATION"):
        return Path(os.environ["ARTPIPE_VALIDATION"]).resolve()
    sys.path.insert(0, str(ROOT / "tools/artpipe"))
    import paths
    dev = paths.runtime_home / "data/artpipe/validation"
    if not any(dev.glob("*/manifest.json")) and any(ship_root().glob("*/manifest.json")):
        return ship_root()
    return dev


def ship_root():
    """Where `eval/artpipe/shipset/shipset.py materialise` writes the shippable set (one folder per set)."""
    sys.path.insert(0, str(ROOT / "tools/artpipe"))
    import paths
    return paths.runtime_home / "data/artpipe/shipset"


# ---------------------------------------------------------------- cases

def _chars(root, doc):
    """Adapter for the character set (artpipe.char_validation_manifest/1)."""
    for c in doc["cases"]:
        yield {"id": c["id"], "style": c["style"], "subject": "character", "image": c["clean_image"],
               "cutout": c.get("cutout_image"), "licence": c.get("licence"), "source": c.get("source"),
               "props": {}, "tags": ["opaque_backdrop"], "known_bad": c.get("known_bad", [])}


def load_cases(root=None, sets=None, block=None, include_local=False):
    """Every case in every `<root>/<set>/manifest.json`, normalized; paths made absolute.

    A manifest with a "blocks" list joins only those blocks' benches (its props follow that block's
    conventions). Sets or cases marked `"local_only": true` (inputs that may never leave this machine,
    such as trial or Civitai images) are skipped unless `include_local` is set. Naming the set in
    `sets` loads it regardless of either rule."""
    root = Path(root) if root else validation_root()
    out = []
    for manifest in sorted(root.glob("*/manifest.json")):
        name = manifest.parent.name
        if sets and name not in sets:
            continue
        doc = json.loads(manifest.read_text())
        named = bool(sets and name in sets)
        if isinstance(doc.get("blocks"), list) and block not in doc["blocks"] and not named:
            continue
        if doc.get("local_only") and not (include_local or named):
            continue
        if doc.get("schema", "").startswith("artpipe.char_validation_manifest"):
            rows = _chars(manifest.parent, doc)
        elif doc.get("schema") == SCHEMA:
            rows = doc["cases"]
        else:
            continue
        for c in rows:
            if c.get("local_only") and not (include_local or named):
                continue
            c = dict(c)
            c["id"] = f"{name}/{c['id']}"
            c["set"] = name
            for key in ("image", "cutout"):
                if c.get(key):
                    c[key] = str(manifest.parent / c[key])
            c["masks"] = {k: str(manifest.parent / v) for k, v in (c.get("masks") or {}).items()}
            c["files"] = {k: str(manifest.parent / v) for k, v in (c.get("files") or {}).items()}
            c.setdefault("tags", [])
            c.setdefault("props", {})
            out.append(c)
    return out


def match(case, filters):
    """filters: {"style": {"a", "b"}, "subject": {...}, "set": {...}, "tag": {...}, "id": {...}}."""
    for key, allowed in (filters or {}).items():
        if key == "tag":
            if not allowed & set(case.get("tags", [])):
                return False
        elif key == "id":
            if not any(case["id"] == a or case["id"].endswith("/" + a) for a in allowed):
                return False
        elif str(case.get(key)) not in allowed:
            return False
    return True


def parse_filters(text):
    out = {}
    for part in filter(None, (text or "").split(",")):
        key, _, value = part.partition("=")
        out.setdefault(key.strip(), set()).update(v for v in value.split("|") if v)
    return out


# ---------------------------------------------------------------- suites

RULE_KINDS = ("exact", "model")
RULE_KEYS = ("kind", "single", "within", "group_min", "catch", "false_fail", "advisory_unvalidated")  # exactly what the harness reads


def check_rule(rule, block="suite"):
    """Reject a RULE that `decide` would silently ignore: unknown keys fall back to defaults."""
    if not isinstance(rule, dict) or rule.get("kind") not in RULE_KINDS:
        raise ValueError(f"{block}: RULE kind must be one of {RULE_KINDS}, got {rule!r}")
    bad = sorted(set(rule) - set(RULE_KEYS))
    if bad:
        raise ValueError(f"{block}: RULE keys {bad} are not read by the harness; use {list(RULE_KEYS)}")
    return rule


def load_suite(block):
    _prepare_runtime()
    path = HERE / block / "suite.py"
    if not path.is_file():
        raise SystemExit(f"no bench suite at {path.relative_to(ROOT)}")
    spec = importlib.util.spec_from_file_location(f"blocksuite_{block}", path)
    module = importlib.util.module_from_spec(spec)
    # The tools go before this folder: `vectorise` is a block's folder here and the module that block tests there.
    sys.path[:0] = [str(path.parent), str(ROOT / "tools/artpipe")]
    spec.loader.exec_module(module)
    check_rule(getattr(module, "RULE", {"kind": "exact"}), block)
    return module


def _digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash(suite):
    """Suite folder sources plus extra files the suite names in CODE (the block's implementation)."""
    files = [Path(suite.__file__)] if getattr(suite, "__file__", None) else []
    files += sorted((HERE / suite.BLOCK).rglob("*.py")) + [HERE / "harness.py"]
    files += [ROOT / p for p in getattr(suite, "CODE", ())]
    h = hashlib.sha256()
    for f in files:
        name = f.relative_to(ROOT) if f.is_relative_to(ROOT) else f.name
        h.update(str(name).encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:16]


def item_key(item, cases, digests, code):
    case = cases.get(item.get("case"))
    files = sorted(v for k, v in (case or {}).items() if k in ("image", "cutout") and v)
    files += sorted((case or {}).get("masks", {}).values()) + sorted((case or {}).get("files", {}).values())
    for f in files:
        if f not in digests:
            digests[f] = _digest(f) if Path(f).is_file() else "missing"
    facts = {k: v for k, v in (case or {}).items() if k not in ("image", "cutout", "masks", "files")}  # the answer key too
    blob = json.dumps([VERSION, code, item, facts, [digests[f] for f in files]], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def score(check):
    """Fill pass and margin from value, op and limit unless the suite already decided."""
    c = dict(check)
    if "pass" not in c:
        v, lim = c.get("value"), c.get("limit")
        c["pass"] = v is not None and OPS[c.get("op", "<=")](v, lim)
    if "margin" not in c and isinstance(c.get("value"), (int, float)) and isinstance(c.get("limit"), (int, float)):
        scale = max(abs(c["limit"]), 1e-9)
        sign = 1 if c.get("op", "<=") in ("<=", "<", "==") else -1
        c["margin"] = round(sign * (c["limit"] - c["value"]) / scale, 6)
    return c


def _single_thread():
    """Worker processes split the work; keep each one's numeric libraries on one thread."""
    _prepare_runtime()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


def _run_chunk(block, engine, items, ctx):
    suite = load_suite(block)
    rows = []
    for item, checks, extra in _drive(suite, engine, items, ctx):
        rows.append((item, checks, extra))
    return rows


def _drive(suite, engine, items, ctx):
    """Yield (item, checks, extra) for each item; one failing item never stops the group."""
    if hasattr(suite, "run_group"):
        try:
            done = set()
            for item, result in suite.run_group(engine, items, ctx):
                done.add(item["uid"])
                yield item, result.get("checks", []), {k: v for k, v in result.items() if k != "checks"}
            for item in items:
                if item["uid"] not in done:
                    yield item, [], {"error": "suite returned no result"}
        except Exception:
            err = traceback.format_exc(limit=4)
            for item in items:
                yield item, [], {"error": err}
        return
    for item in items:
        t0 = time.perf_counter()
        try:
            result = suite.run(item, ctx)
            yield item, result.get("checks", []), {**{k: v for k, v in result.items() if k != "checks"},
                                                   "seconds": round(time.perf_counter() - t0, 4)}
        except Exception:
            yield item, [], {"error": traceback.format_exc(limit=4), "seconds": round(time.perf_counter() - t0, 4)}


def run(block, *, filters=None, engines=None, out=None, root=None, jobs=1, fresh=False, listing=False,
        limit=None, suite=None, include_local=False):
    """Run one block's bench. Returns the summary dict and writes results.jsonl and summary.json.
    `suite` may be passed as a module (tests); otherwise eval/artpipe/blocks/BLOCK/suite.py is loaded."""
    t_start = time.perf_counter()
    suite = suite or load_suite(block)
    all_cases = load_cases(root, block=block, include_local=include_local)
    cases = [c for c in all_cases if match(c, filters)]
    by_id = {c["id"]: c for c in all_cases}
    ctx = {"root": str(root or validation_root()), "cases": by_id}
    items = []
    for item in suite.items(cases, ctx):
        item.setdefault("engine", "cpu")
        item.setdefault("expect", "pass")
        item["uid"] = f"{item.get('case', '-')}::{item['variant']}" + (f"::s{item['seed']}" if "seed" in item else "")
        if not engines or item["engine"] in engines:
            items.append(item)
    if limit:
        items = items[:limit]
    if len({i["uid"] for i in items}) != len(items):
        raise SystemExit("suite produced duplicate item ids")
    if listing:
        groups = defaultdict(int)
        for i in items:
            groups[i["engine"]] += 1
        return {"block": block, "cases": len(cases), "items": len(items), "engines": dict(groups)}
    out = Path(out or default_out(block))
    out.mkdir(parents=True, exist_ok=True)
    code = code_hash(suite)
    cache_path = out / "cache.jsonl"
    cache = {}
    if cache_path.is_file() and not fresh:
        for line in cache_path.read_text().splitlines():
            row = json.loads(line)
            cache[row["key"]] = row
    digests = {}
    todo, rows = defaultdict(list), []
    for item in items:
        key = item_key(item, by_id, digests, code)
        item["key"] = key
        if key in cache:
            rows.append({**cache[key], "cached": True})
        else:
            todo[item["engine"]].append(item)
    engine_seconds = {}
    # Grouped by engine: a suite loads each model once (setup/run_group) and never swaps mid-group.
    for engine in sorted(todo, key=lambda e: (e != "cpu", e)):
        group = todo[engine]
        t0 = time.perf_counter()
        flag = getattr(suite, "PARALLEL", False)
        # PARALLEL may be True or a collection of engines (CPU groups in parallel, model groups serial).
        parallel = jobs > 1 and (flag is True or (not isinstance(flag, bool) and engine in flag)) and len(group) > 1
        if parallel:
            # Keep each case's items on one worker (it decodes the case once) and balance by item count.
            by_case = defaultdict(list)
            for i in group:
                by_case[i.get("case")].append(i)
            chunks = [[] for _ in range(min(jobs, len(by_case)))]
            for part in sorted(by_case.values(), key=len, reverse=True):
                min(chunks, key=len).extend(part)
            # forkserver, not fork: a suite may run numeric code (thread pools) while listing items, and
            # forked children inherit those pools' locks and can deadlock.
            import multiprocessing
            with ProcessPoolExecutor(len(chunks), mp_context=multiprocessing.get_context("forkserver"),
                                     initializer=_single_thread) as pool:
                produced = [r for part in pool.map(_run_chunk, [block] * len(chunks), [engine] * len(chunks),
                                                   chunks, [ctx] * len(chunks)) for r in part]
        else:
            produced = list(_drive(suite, engine, group, ctx))
        for item, checks, extra in produced:
            checks = [score(c) for c in checks]
            row = {"key": item["key"], "uid": item["uid"], "case": item.get("case"), "variant": item["variant"],
                   "engine": engine, "seed": item.get("seed"), "expect": item["expect"],
                   "vars": item.get("vars", {}), "targets": item.get("targets"),
                   "checks": checks, **extra}
            for key in ("retry", "role"):
                if item.get(key):
                    row[key] = item[key]
            row["pass"] = _row_pass(row, getattr(suite, "ADVISORY", ()))
            rows.append(row)
        engine_seconds[engine] = round(time.perf_counter() - t0, 3)
    with open(cache_path, "w") as f:
        for row in rows:
            if not row.get("error"):
                f.write(json.dumps({k: v for k, v in row.items() if k != "cached"}, default=str) + "\n")
    for row in rows:
        c = by_id.get(row.get("case")) or {}
        row.update(style=c.get("style"), subject=c.get("subject"), set=c.get("set"))
    summary = summarize(suite, rows, cases)
    summary.update(block=block, code=code, seconds=round(time.perf_counter() - t_start, 3),
                   engine_seconds=engine_seconds, cached=sum(1 for r in rows if r.get("cached")),
                   filters={k: sorted(v) for k, v in (filters or {}).items()}, out=str(out))
    with open(out / "results.jsonl", "w") as f:
        for row in sorted(rows, key=lambda r: r["uid"]):
            f.write(json.dumps(row, default=str) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    (out / "summary.md").write_text(markdown(summary))
    return summary


def default_out(block):
    sys.path.insert(0, str(ROOT / "tools/artpipe"))
    import paths
    return paths.runtime_home / "output/blocks" / block / "bench"


# ---------------------------------------------------------------- summary

def _row_pass(row, advisory=()):
    """A row passes when it has checks, no error, and every deciding check passes. Advisory checks (named by
    the suite, or demoted because they missed the validation bar) are reported but do not decide."""
    deciding = [c for c in row["checks"] if c["name"] not in advisory]
    return not row.get("error") and bool(row["checks"]) and all(c["pass"] for c in deciding)


def _rate(rows):
    n = len(rows)
    return {"n": n, "pass": sum(r["pass"] for r in rows), "rate": round(sum(r["pass"] for r in rows) / n, 4) if n else None}


def _groups(clean):
    groups = {}
    for key in ("style", "subject", "set", "engine", "variant"):
        bucket = defaultdict(list)
        for r in clean:
            bucket[str(r.get(key))].append(r)
        groups[key] = {k: _rate(v) for k, v in sorted(bucket.items())}
    var_rows = defaultdict(lambda: defaultdict(list))
    for r in clean:
        for k, v in (r.get("vars") or {}).items():
            var_rows[k][str(v)].append(r)
    groups["vars"] = {k: {v: _rate(rs) for v, rs in sorted(vals.items())} for k, vals in sorted(var_rows.items())}
    return groups


def _within(seeded):
    # Seeds: an input passes "within N" when any of its seeds passes.
    seeds = defaultdict(list)
    for r in seeded:
        seeds[(r.get("case"), r["variant"].split("@seed")[0], r["engine"])].append(r)
    within = {"n": len(seeds), "pass": sum(any(x["pass"] for x in v) for v in seeds.values())}
    within["rate"] = round(within["pass"] / within["n"], 4) if within["n"] else None
    within_groups = {}
    # Apply the group floor to inputs that pass within the allowed seeds (docs/dev/process/NEW-BLOCK.md).
    for key in ("style", "subject", "engine"):
        bucket = defaultdict(list)
        for v in seeds.values():
            bucket[str(v[0].get(key))].append(any(x["pass"] for x in v))
        within_groups[key] = {k: {"n": len(v), "pass": sum(v), "rate": round(sum(v) / len(v), 4)}
                              for k, v in sorted(bucket.items())}
    within["groups"] = within_groups
    return within


def summarize(suite, rows, cases):
    # Rows a suite skipped (a retry seed not needed because an earlier seed passed) count nowhere.
    rows = [r for r in rows if not r.get("skip")]
    # Seed retries (`retry` > 0) count only toward the within-seeds rate; controls (`role: control`, known-good
    # outputs such as the known answer itself) only toward check validation as clean cases.
    seeded = [r for r in rows if r["expect"] == "pass" and r.get("role") != "control"]
    clean = [r for r in seeded if not r.get("retry")]
    controls = [r for r in rows if r["expect"] == "pass" and r.get("role") == "control"]
    # A plant that cannot be applied to its item (no overlap, no counter) says nothing about the check.
    planted = [r for r in rows if r["expect"] == "fail" and not r.get("skipped")]
    groups = _groups(clean)
    within = _within(seeded)
    # Check validation: planted items must fail the named check; clean items must not fail it.
    validation = {}
    names = sorted({c["name"] for r in rows for c in r["checks"]} | {r.get("targets") for r in planted if r.get("targets")})
    for name in names:
        hit = [r for r in planted if r.get("targets") == name]
        caught = sum(1 for r in hit if any(c["name"] == name and not c["pass"] for c in r["checks"]))
        pool = [r for r in controls if any(c["name"] == name for c in r["checks"])] or clean
        clean_with = [r for r in pool if any(c["name"] == name for c in r["checks"])]
        false = sum(1 for r in clean_with if any(c["name"] == name and not c["pass"] for c in r["checks"]))
        validation[name] = {"planted": len(hit), "caught": caught,
                            "catch_rate": round(caught / len(hit), 4) if hit else None,
                            "clean": len(clean_with), "clean_fails": false,
                            "false_fail_rate": round(false / len(clean_with), 4) if clean_with else None}
    # With RULE["advisory_unvalidated"], a check that misses the catch or false-fail bar may not decide: it is
    # demoted to advisory (with the suite's own ADVISORY checks) and model rows are re-judged without it.
    rule = getattr(suite, "RULE", {"kind": "exact"})
    advisory = set(getattr(suite, "ADVISORY", ()))
    if rule.get("advisory_unvalidated"):
        for name, v in validation.items():
            # Only where this run validated the check (plants present); a model-only run uses ADVISORY.
            if v["planted"] and (v["catch_rate"] < rule.get("catch", 0.90) or (
                    v["clean"] and v["false_fail_rate"] > rule.get("false_fail", 0.10))):
                advisory.add(name)
    for v_name, v in validation.items():
        v["advisory"] = v_name in advisory
    if advisory:
        for r in rows:
            if r["expect"] == "pass":
                r["pass"] = _row_pass(r, advisory)
        groups = _groups(clean)
        within = _within(seeded)
    worst = []
    for r in clean:
        margins = [c.get("margin") for c in r["checks"] if c.get("margin") is not None]
        worst.append((0 if r["pass"] else 1, min(margins) if margins else 0, r))  # failures, then tightest margin
    worst = [r for *_, r in sorted(worst, key=lambda t: (-t[0], t[1]))][:max(5, sum(not r["pass"] for r in clean))][:25]
    measures = defaultdict(list)
    for r in clean:
        for c in r["checks"]:
            if isinstance(c.get("value"), (int, float)):
                measures[c["name"]].append(c["value"])
    stats = {k: {"n": len(v), "min": min(v), "max": max(v), "limit": next(
        (c.get("limit") for r in clean for c in r["checks"] if c["name"] == k), None)} for k, v in sorted(measures.items())}
    overall = _rate(clean)
    groups_within = {k: within["groups"][k] for k in ("style", "subject")}
    decision = decide(rule, overall, within, groups, validation, groups_within)
    decision["advisory"] = sorted(advisory)
    coverage = variable_coverage(getattr(suite, "VARIABLES", []), rows)
    return {"rule": rule, "overall": overall, "within_seeds": within, "groups": groups, "groups_within_seeds": groups_within,
            "check_validation": validation,
            "measures": stats, "coverage": coverage, "errors": [r["uid"] for r in rows if r.get("error")],
            "worst": [{k: r.get(k) for k in ("uid", "style", "subject", "pass", "error")} |
                      {"failed": [c for c in r["checks"] if not c["pass"]][:4],
                       "tightest": min(r["checks"], key=lambda c: c.get("margin", 9e9), default=None)} for r in worst],
            "planted": _planted(planted), "decision": decision,
            "counts": {"clean": len(clean), "retries": len(seeded) - len(clean), "controls": len(controls),
                       "planted": len(planted)}}


def _caught(r):
    """A planted item is caught when its targeted check fails (any failing check when it names none),
    the same count as the check validation table."""
    t = r.get("targets")
    return any(not c["pass"] for c in r["checks"] if t is None or c["name"] == t)


def _planted(planted):
    caught = [r for r in planted if _caught(r)]
    return {"n": len(planted), "caught": len(caught), "rate": round(len(caught) / len(planted), 4) if planted else None,
            "missed": [r["uid"] for r in planted if not _caught(r)][:25]}


def decide(rule, overall, within, groups, validation, groups_within=None):
    """Pass or fail with reasons. Model blocks gate the style and subject floor on `groups_within`
    (inputs within seeds) when given; single-try groups under the floor are reported as facts."""
    reasons, facts = [], []
    vals = [v for v in validation.values() if v["planted"]]
    for name, v in validation.items():
        if v.get("advisory"):
            continue  # reported in the table; it does not decide
        if v["planted"] and v["catch_rate"] < rule.get("catch", 0.90):
            reasons.append(f"check {name} caught {v['caught']}/{v['planted']} planted defects")
        if v["clean"] and v["false_fail_rate"] > (0 if rule["kind"] == "exact" else rule.get("false_fail", 0.10)):
            reasons.append(f"check {name} failed {v['clean_fails']}/{v['clean']} clean cases")
    if rule["kind"] == "exact":
        if overall["n"] and overall["pass"] != overall["n"]:
            reasons.append(f"exact block passed {overall['pass']}/{overall['n']}")
    else:
        if (overall["rate"] or 0) < rule.get("single", 0.70):
            reasons.append(f"single-seed pass {overall['rate']} below {rule.get('single', 0.70)}")
        if (within["rate"] or 0) < rule.get("within", 0.95):
            reasons.append(f"within-seeds pass {within['rate']} below {rule.get('within', 0.95)}")
        floor = rule.get("group_min", 0.75)
        for key in ("style", "subject"):
            for g, r in groups.get(key, {}).items():
                if r["rate"] is not None and r["rate"] < floor:
                    if groups_within is None:
                        reasons.append(f"{key} {g} at {r['rate']}")
                    else:
                        facts.append(f"single-try {key} {g} at {r['rate']} (floor {floor} applies within seeds)")
            for g, r in (groups_within or {}).get(key, {}).items():
                if r["rate"] is not None and r["rate"] < floor:
                    reasons.append(f"{key} {g} at {r['rate']} within seeds")
    if not overall["n"]:
        reasons.append("no clean items ran")
    return {"pass": not reasons, "reasons": reasons, "facts": facts, "checks_validated": len(vals)}


def variable_coverage(variables, rows):
    """For each declared variable: declared values, values exercised (with item counts), missing ones."""
    seen = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for k, v in (r.get("vars") or {}).items():
            seen[k][str(v)] += 1
    out = []
    for var in variables:
        got = seen.get(var["name"], {})
        declared = [str(v) for v in var.get("values", [])]
        out.append({"name": var["name"], "why": var.get("why", ""), "declared": declared,
                    "exercised": dict(sorted(got.items())),
                    "missing": [v for v in declared if v not in got]})
    return out


def markdown(s):
    lines = [f"# {s['block']} bench", "",
             f"Decision: **{'PASS' if s['decision']['pass'] else 'FAIL'}**"
             + ("" if s["decision"]["pass"] else " - " + "; ".join(s["decision"]["reasons"][:8])), "",
             *(["Facts: " + "; ".join(s["decision"]["facts"]), ""] if s["decision"].get("facts") else []),
             f"Rule: `{json.dumps(s['rule'])}`. Clean items {s['overall']['pass']}/{s['overall']['n']}; "
             f"planted defects caught {s['planted']['caught']}/{s['planted']['n']}; "
             f"{s['cached']} cached; {s['seconds']} s total ({s['engine_seconds']}).",
             f"Within seeds: {s['within_seeds']['pass']}/{s['within_seeds']['n']} ({s['within_seeds']['rate']}); "
             f"counts {json.dumps(s.get('counts', {}))}.", ""]
    lines += ["## Variable coverage", "", "| Variable | Exercised (items) | Missing | Why |", "|---|---|---|---|"]
    for v in s["coverage"]:
        ex = ", ".join(f"{k} ({n})" for k, n in v["exercised"].items())
        lines.append(f"| {v['name']} | {ex} | {', '.join(v['missing']) or '-'} | {v['why']} |")
    for key in ("style", "subject", "set", "variant"):
        lines += ["", f"## By {key}", "", "| Group | Pass | Rate |", "|---|---|---|"]
        lines += [f"| {g} | {r['pass']}/{r['n']} | {r['rate']} |" for g, r in s["groups"][key].items()]
        if key in s.get("groups_within_seeds") or {}:
            lines += ["", f"## By {key}, inputs within seeds", "", "| Group | Pass | Rate |", "|---|---|---|"]
            lines += [f"| {g} | {r['pass']}/{r['n']} | {r['rate']} |" for g, r in s["groups_within_seeds"][key].items()]
    lines += ["", "## Check validation", "", "| Check | Planted caught | Clean false fails | Decides |", "|---|---|---|---|"]
    for name, v in s["check_validation"].items():
        lines.append(f"| {name} | {v['caught']}/{v['planted']} | {v['clean_fails']}/{v['clean']} | "
                     f"{'advisory' if v.get('advisory') else 'yes'} |")
    lines += ["", "## Measures (clean items)", "", "| Measure | n | min | max | limit |", "|---|---|---|---|---|"]
    for k, m in s["measures"].items():
        lines.append(f"| {k} | {m['n']} | {m['min']:.4g} | {m['max']:.4g} | {m['limit']} |")
    lines += ["", "## Worst cases", "", "| Item | Pass | Tightest check |", "|---|---|---|"]
    for w in s["worst"]:
        t = w.get("tightest") or {}
        lines.append(f"| {w['uid']} | {w['pass']} | {t.get('name')} = {t.get('value')} (limit {t.get('limit')})"
                     + (f" error: {str(w['error']).splitlines()[-1][:120]}" if w.get("error") else "") + " |")
    return "\n".join(lines) + "\n"


def command(argv=None):
    """`tools/dev/art-dev bench` entry: returns a compact JSON-able result with ok = the suite's decision."""
    _prepare_runtime()
    import argparse
    ap = argparse.ArgumentParser(prog="art-dev bench", description="run a building block's bench on the shared case sets")
    ap.add_argument("block", nargs="?")
    ap.add_argument("--engine", action="append", help="only these engines (repeatable)")
    ap.add_argument("--cases", help="filters such as style=line_art|pixel_art,subject=object,set=synth,tag=alpha")
    ap.add_argument("--out", help="output folder (default output/blocks/BLOCK/bench under the runtime home)")
    ap.add_argument("--data", help="validation root (default data/artpipe/validation under the runtime home)")
    ap.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--fresh", action="store_true", help="ignore cached results")
    ap.add_argument("--list", action="store_true", help="count items per engine without running")
    ap.add_argument("--limit", type=int, help="run only the first N items")
    ap.add_argument("--ship", action="store_true",
                    help="run on the shippable known-answer set only (materialised from eval/artpipe/shipset)")
    ap.add_argument("--include-local", action="store_true", help="also load sets and cases marked local_only")
    a = ap.parse_args(argv)
    if not a.block:
        return {"ok": True, "blocks": sorted(p.parent.name for p in HERE.glob("*/suite.py"))}
    root = Path(a.data) if a.data else None
    if a.ship:
        if a.data:
            raise SystemExit("--ship and --data are exclusive")
        sys.path.insert(0, str(ROOT / "eval/artpipe/shipset"))
        import shipset
        root = Path(shipset.ensure_materialised()["root"])
        a.out = a.out or str(default_out(a.block).parent / "bench_ship")
    s = run(a.block, filters=parse_filters(a.cases), engines=set(a.engine or []), out=a.out,
            root=root, jobs=a.jobs, fresh=a.fresh, listing=a.list, limit=a.limit, include_local=a.include_local)
    if a.list:
        return {"ok": True, **s}
    return {"ok": s["decision"]["pass"], "block": s["block"], "clean": s["overall"],
            "planted_caught": s["planted"]["caught"], "planted": s["planted"]["n"],
            "seconds": s["seconds"], "cached": s["cached"], "errors": len(s["errors"]),
            "reasons": s["decision"]["reasons"][:5], "facts": s["decision"].get("facts", [])[:5],
            "report": str(Path(s["out"]) / "summary.md")}


if __name__ == "__main__":
    result = command()
    print(json.dumps(result))
    sys.exit(0 if result["ok"] else 1)
