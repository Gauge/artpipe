#!/usr/bin/env python3
"""Model-record migration snapshot: hash every model-dependent output so a refactor can prove it changed nothing.

    python tools/dev/model_snapshot.py capture OUT [--seed HOME]   # write OUT/index.json and OUT/<group>.json
    python tools/dev/model_snapshot.py diff A B                    # changed, added and removed probes
    python tools/dev/model_snapshot.py selftest [--seed HOME]      # repeatability and planted-change check

CPU only, offline (sockets refused), on simulated hosts. Each capture runs in a child process whose
runtime home is a fresh folder under data/artpipe/tmp. `--seed HOME` copies that home's model metadata
(fetched.json, profiles/, tasks_2d.json, tuned/; never weights) so fetched-model readers are covered.
Paths and timestamps are normalised; everything else must be identical between two captures.
Probe groups (docs/dev/design/CONFIG.md, section 4):
  models     ./art models, NAME detail, --tasks, --for KIND --offline, --priors (seeded cache only)
  install    ./art models --plan KIND and --model ID file lists; LICENSES.md generated section
  plans      ./art plan for every kind x model ID x offload method (draw kinds) or default (others)
  graphs     the ComfyUI prompt graph each planned step compiles to (comfy_graphs.build)
  doctor     ./art doctor --job per model ID on simulated hosts
  accessors  model_profiles.metadata/load/facts, Registry resolve/usage, base_info, fetched_records
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "artpipe.model_snapshot/1"
SEED_FILES = ("data/artpipe/models/fetched.json", "data/artpipe/models/tasks_2d.json")
SEED_DIRS = ("data/artpipe/models/profiles", "data/artpipe/models/records", "data/artpipe/models/tuned",
             "data/artpipe/models/comparisons")
TS = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?")
GIB = 1024 ** 3

# Simulated hosts: (name, devices, ram MiB). Devices are what probe.offline_devices would report.
def _cuda(i, vram, free=None, cc="8.9"):
    return {"id": f"cuda:{i}", "name": f"Generic CUDA {vram // 1024}G", "type": "cuda", "vendor": "NVIDIA",
            "vram_mib": vram, "free_mib": vram if free is None else free, "compute_capability": cc,
            "driver": "570.0", "shared_memory": False}


HOSTS = {
    "cpu": ([], 32768),
    "cuda8": ([_cuda(0, 8192)], 32768),
    "cuda12": ([_cuda(0, 12288)], 32768),
    "cuda16": ([_cuda(0, 16384)], 65536),
    "cuda24_low_free": ([_cuda(0, 24576, free=2048)], 65536),
    "cuda48": ([_cuda(0, 49152, cc="9.0")], 131072),
    "multi_unset": ([_cuda(0, 16384), _cuda(1, 24576)], 65536),
}


# ---------------------------------------------------------------- normalise, hash, diff

def normalise(value, subs):
    """Replace run-specific paths and timestamps; sort nothing (order is part of the output)."""
    if isinstance(value, dict):
        return {normalise(str(k), subs): normalise(v, subs) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalise(v, subs) for v in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        for old, new in subs:
            value = value.replace(old, new)
        return TS.sub("<TS>", value)
    if isinstance(value, float) and value != value:
        return "NaN"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return f"<{type(value).__name__}>"


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _paths(a, b, at="", out=None, limit=8):
    """First differing JSON paths between two values."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in list(dict.fromkeys([*a, *b])):
            if k not in a or k not in b:
                out.append(f"{at}/{k} {'added' if k not in a else 'removed'}")
            elif a[k] != b[k]:
                _paths(a[k], b[k], f"{at}/{k}", out, limit)
            if len(out) >= limit:
                break
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                _paths(x, y, f"{at}[{i}]", out, limit)
            if len(out) >= limit:
                break
    else:
        out.append(f"{at or '/'}: {json.dumps(a)[:80]} -> {json.dumps(b)[:80]}")
    return out


def diff(a, b) -> dict:
    """Compare two capture folders probe by probe."""
    ia, ib = (json.loads((Path(x) / "index.json").read_text()) for x in (a, b))
    pa, pb = ia["probes"], ib["probes"]
    changed = sorted(k for k in pa.keys() & pb.keys() if pa[k] != pb[k])
    groups = {}
    for name in changed:
        g = name.split("/", 1)[0]
        if g not in groups:
            groups[g] = tuple(json.loads((Path(x) / f"{g}.json").read_text()) for x in (a, b))
    details = {n: _paths(groups[n.split("/", 1)[0]][0].get(n), groups[n.split("/", 1)[0]][1].get(n)) for n in changed[:40]}
    out = {"ok": not changed and pa.keys() == pb.keys(), "probes": len(pb), "changed": changed,
           "added": sorted(pb.keys() - pa.keys()), "removed": sorted(pa.keys() - pb.keys()), "details": details}
    if ia.get("inputs") != ib.get("inputs"):
        out["inputs_differ"] = sorted(k for k in {**ia.get("inputs", {}), **ib.get("inputs", {})}
                                      if ia.get("inputs", {}).get(k) != ib.get("inputs", {}).get(k))
    return out


# ---------------------------------------------------------------- capture (parent)

def _tree_hash(path: Path) -> dict:
    if path.is_file():
        return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()[:16]}
    if path.is_dir():
        return {p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()[:16]
                for p in sorted(path.rglob("*")) if p.is_file() and p.suffix == ".json"}
    return {}


def capture(out, seed=None, *, plant=None, migrate_local=False) -> dict:
    """Run the probes in a child process with a fresh runtime home; returns the index."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tmp_base = ROOT / "data/artpipe/tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="model_snapshot-", dir=tmp_base) as tmp:
        home = Path(tmp) / "home"
        (home / "data/artpipe/models").mkdir(parents=True)
        inputs = {}
        if seed:
            seed = Path(seed).resolve()
            for rel in (*SEED_FILES, *SEED_DIRS):
                src = seed / rel
                if src.is_file() and src.suffix == ".json":
                    shutil.copyfile(src, home / rel)
                elif src.is_dir():
                    (home / rel).mkdir(parents=True, exist_ok=True)
                    for f in sorted(src.glob("*.json")):
                        if f.is_file() and not f.is_symlink():
                            shutil.copyfile(f, home / rel / f.name)
                inputs.update({f"{rel}:{k}": v for k, v in _tree_hash(home / rel).items()})
            cache = seed / "data/artpipe/civitai"
            if cache.is_dir():   # priors read only this cache offline; copy JSON only
                for f in sorted(cache.rglob("*.json")):
                    if f.is_file() and not f.is_symlink():
                        dest = home / "data/artpipe/civitai" / f.relative_to(cache)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(f, dest)
                inputs["data/artpipe/civitai"] = digest(_tree_hash(home / "data/artpipe/civitai"))
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("ARTPIPE_") and k not in ("COMFY_PORT", "PYTHONPATH")}
        env.update(ARTPIPE_HOME=str(home), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   ARTPIPE_SETUP_FILE=str(home / "data/artpipe/setup.json"), PYTHONDONTWRITEBYTECODE="1",
                   PYTHONHASHSEED="0")
        cmd = [sys.executable, "-s", "-P", str(Path(__file__).resolve()), "_collect", str(out), tmp]
        if plant:
            cmd += ["--plant", plant]
        if migrate_local:
            cmd.append("--migrate-local")
        proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        if proc.returncode:
            raise RuntimeError(f"snapshot child failed ({proc.returncode}): {proc.stderr[-2000:]}")
    index = json.loads((out / "index.json").read_text())
    index["inputs"] = inputs
    (out / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")
    return index


# ---------------------------------------------------------------- collect (child)

def _png(path: Path, size=64, value=128):
    import struct
    import zlib
    raw = b"".join(b"\x00" + bytes([value, value, value, 255]) * size for _ in range(size))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return path


def _block_network():
    import socket

    def refuse(*_a, **_k):
        raise ConnectionRefusedError("model snapshot runs offline")
    socket.socket.connect = refuse
    socket.socket.connect_ex = refuse
    socket.create_connection = refuse


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as exc:   # an error is an output too; it must stay the same
        return {"error": type(exc).__name__, "detail": str(exc)[:400]}


def _cli(main, argv):
    old = sys.argv
    sys.argv = ["art", *argv]
    try:
        return _call(main.main)
    finally:
        sys.argv = old


MISSING = re.compile(r"missing (\w+)|needs an? (\w+)")
UNSUPPORTED = re.compile(r"unsupported keys \[([^\]]*)\]")
KEEP = {"id", "kind", "seed", "model", "variant", "offload", "controlnet"}


def _fill(kind, fields, fixtures, validate):
    """Smallest step the validator accepts: add each field it reports missing, drop generic fields it rejects.

    Fields under test (model, variant, offload, controlnet) are never dropped, so their rejection is recorded."""
    values = {"prompt": "a plain grey test object", "input": fixtures["image"], "mask": fixtures["mask"],
              "references": [fixtures["image"]], "text": "Hello there.", "image": fixtures["image"],
              "source": fixtures["image"], "pose": fixtures["image"], "expressions": ["neutral", "smile"]}
    step = {"id": "s", "kind": kind, "seed": 17, "prompt": values["prompt"], **fields}
    for _ in range(4):
        try:
            validate({"steps": [dict(step)]}, slots={})
            break
        except Exception as exc:
            text = str(exc)
            bad = UNSUPPORTED.search(text)
            miss = MISSING.search(text)
            drop = [k.strip(" '\"") for k in bad.group(1).split(",")] if bad else []
            drop = [k for k in drop if k in step and k not in KEEP]
            name = (miss.group(1) or miss.group(2)) if miss else None
            if drop:
                for k in drop:
                    step.pop(k)
            elif name in values and name not in step:
                step[name] = values[name]
            else:
                break
    return step


def collect(out, tmp, plant=None, migrate_local=False):
    _block_network()
    sys.path[:0] = [str(ROOT / "tools/artpipe")]
    from contextlib import ExitStack
    from unittest import mock
    import host_info
    import main
    import model_fetch
    import model_profiles as profiles
    import model_registry
    import model_tasks
    import model_tuning
    import residency
    import supplied_graph
    import comfy_graphs
    import paths
    import probe
    import model_records

    if migrate_local:
        result = model_records.migrate_local(paths.runtime_home)
        if not result["ok"]:
            raise ValueError(result["errors"])

    if plant:   # selftest: one deliberate value change that the diff must find, and only where it applies
        kind, target = plant.split(":")
        if kind == "license":
            ledger = model_records.terms_ledger()
            ledger["terms"][target]["license"] = "planted-licence"
            model_records.terms_ledger = lambda: ledger
        elif kind == "profile_license":   # one variant profile's licence, as an edited profile file would
            profiles.metadata = (lambda n, t=target, f=profiles.metadata:
                                 {**f(n), "license": "planted-licence"} if n == t else f(n))
        elif kind == "sampling":
            profiles.profile_sampling = (lambda j, t=target, f=profiles.profile_sampling:
                                         {**f(j), "steps": 3} if profiles.model_id(j) == t else f(j))
        else:
            raise ValueError(f"unknown plant {plant}")

    home = paths.runtime_home
    fixtures_dir = Path(tmp) / "inputs"
    fixtures_dir.mkdir()
    fixtures = {"image": str(_png(fixtures_dir / "image.png").relative_to(ROOT)),
                "mask": str(_png(fixtures_dir / "mask.png", value=255).relative_to(ROOT))}
    snap = Path(tmp).resolve()
    subs = [(str(snap), "<SNAP>"), (str(home), "<HOME>"), (str(ROOT), "<ROOT>"),
            (snap.relative_to(ROOT).as_posix(), "<SNAP>")]
    disk = shutil._ntuple_diskusage(4000 * GIB, 1000 * GIB, 3000 * GIB)
    groups = {g: {} for g in ("models", "describe", "install", "plans", "graphs", "doctor", "accessors", "bench")}

    def put(group, name, value):
        groups[group][f"{group}/{name}"] = normalise(value, subs)

    def host(stack, devices, ram):
        inv = {"os": "linux", "arch": "x86_64", "python": "3.12.0", "cpu_threads": 16, "ram_mib": ram,
               "ram_available_mib": ram * 7 // 8, "disk_free_mib": 3000 * 1024, "devices": [dict(d) for d in devices]}
        stack.enter_context(mock.patch.object(probe, "offline_devices", return_value=[dict(d) for d in devices]))
        stack.enter_context(mock.patch.object(probe, "nvidia", return_value=[dict(d) for d in devices]))
        stack.enter_context(mock.patch.object(probe, "pcie", lambda devs: None))
        inventory = lambda *_a, **_k: json.loads(json.dumps(inv))
        stack.enter_context(mock.patch.object(host_info, "inventory", side_effect=inventory))
        stack.enter_context(mock.patch.object(profiles, "_host_inventory", side_effect=inventory))
        stack.enter_context(mock.patch.dict(profiles._HOST_SUMMARY_CACHE, clear=True))

    with ExitStack() as base:
        base.enter_context(mock.patch.object(shutil, "disk_usage", return_value=disk))
        base.enter_context(mock.patch.object(main, "api", side_effect=ConnectionRefusedError("offline")))
        host(base, HOSTS["cuda16"][0], HOSTS["cuda16"][1])

        # models
        catalog = _cli(main, ["models"])
        put("models", "catalog", catalog)
        names = sorted(set(profiles.BASE) | set(profiles._profile_names()))
        for name in names:
            put("models", f"detail/{name}", _cli(main, ["models", name]))
        put("models", "tasks", _cli(main, ["models", "--tasks"]))
        kinds = sorted(profiles.FAMILIES)
        for kind in kinds:
            put("describe", kind, _cli(main, ["describe", kind, "--full"]))
            put("models", f"for/{kind}", _cli(main, ["models", "--for", kind, "--offline"]))
        priors = sorted(profiles.load_civitai_defaults().get("by_artpipe_model", {}))
        for target in priors:
            put("models", f"priors/{target}", _cli(main, ["models", "--priors", target, "--offline"]))

        # install lists and licences
        for kind in kinds:
            put("install", f"kind/{kind}", _cli(main, ["models", "--plan", kind]))
        variants = sorted((catalog.get("variants") or {}) if isinstance(catalog, dict) else {})
        put("install", "licenses", _call(model_registry.license_doc, model_registry.Registry(), write=False))

        # plans and graphs: kind x model ID x offload
        family_of = {}
        for mid in variants:
            meta = _call(profiles.metadata, mid)
            family_of[mid] = meta.get("family") if isinstance(meta, dict) else None
        draw = set(profiles.DRAW)
        for kind in kinds:
            for mid in variants:
                fam = family_of[mid]
                if fam not in profiles.FAMILIES[kind]:
                    continue
                fields = {"model": fam} if mid == fam else {"model": fam, "variant": mid}
                if kind in ("audio", "music", "sfx") and mid == fam:
                    fields = {"model": mid}
                costs = [c[0] for c in (catalog["variants"][mid].get("costs") or [])]
                methods = [None, *costs] if kind in draw and kind == "image" else [None]
                for method in methods:
                    step = _fill(kind, fields if method is None else {**fields, "offload": method}, fixtures, main.validate)
                    label = f"{kind}/{mid}/{method or 'omitted'}"
                    result = _call(main.plan, {"steps": [step]})
                    put("plans", label, result)
                    steps = result.get("steps") if isinstance(result, dict) else None
                    if steps:
                        with profiles.validated_profiles():
                            put("graphs", label, _call(comfy_graphs.build, dict(steps[0])))
        for control in sorted(profiles.CONTROL_TYPES):
            step = _fill("pose", {"controlnet": control}, fixtures, main.validate)
            result = _call(main.plan, {"steps": [step]})
            put("plans", f"pose/controlnet-{control}", result)
            if isinstance(result, dict) and result.get("steps"):
                put("graphs", f"pose/controlnet-{control}", _call(comfy_graphs.build, dict(result["steps"][0])))

    # doctor per model ID on each simulated host
    jobs = {}
    for mid in variants:
        fam = family_of[mid]
        kind = next((k for k in ("image", "edit", "video", "audio", "mesh", "depth", "upscale", "cutout", "pose")
                     if fam in profiles.FAMILIES.get(k, ())), None)
        if kind:
            fields = {"model": fam} if mid == fam else {"model": fam, "variant": mid}
            if kind == "audio" and mid == fam:
                fields = {"model": mid}
            jobs[mid] = _fill(kind, fields, fixtures, main.validate)
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(shutil, "disk_usage", return_value=disk))
        host(stack, *HOSTS["cuda16"])
        for mid, step in jobs.items():
            put("install", f"model/{mid}", _cli(main, ["models", "--plan", step["kind"], "--model", mid]))
    for hname, (devices, ram) in HOSTS.items():
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(shutil, "disk_usage", return_value=disk))
            stack.enter_context(mock.patch.object(main, "api", side_effect=ConnectionRefusedError("offline")))
            host(stack, devices, ram)
            for mid, step in jobs.items():
                put("doctor", f"{hname}/{mid}", _cli(main, ["doctor", "--job", json.dumps({"steps": [step]})]))

    # accessors (old readers; the record loader's field test compares against these)
    locks = _call(profiles.locks)
    for name in names:
        meta = _call(profiles.metadata, name)
        put("accessors", f"metadata/{name}", meta)
        put("accessors", f"load/{name}", _call(profiles.load, name))
        if isinstance(meta, dict) and "error" not in meta and isinstance(locks, dict):
            put("accessors", f"facts/{name}", _call(profiles.facts, name, meta, locks))
        if name in profiles.BASE:
            put("accessors", f"base_info/{name}", _call(model_registry.base_info, name))
    reg = model_registry.Registry()
    for name in names:
        put("bench", f"weights/{name}", _call(lambda n=name: residency.weights(profiles.metadata(n), locks)))
    for name in ("qwen", "kokoro"):
        put("bench", f"voice/{name}", _call(residency.voice_weights, name))
    put("bench", "published_canaries", model_tuning.PUBLISHED_CANARIES)
    put("bench", "supplied_graph_pins", _call(supplied_graph._profile_rows))
    for gname in sorted(getattr(reg, "groups", {}) or {}):
        put("accessors", f"registry/resolve/{gname}", _call(reg.resolve, gname))
        put("accessors", f"registry/usage/{gname}", _call(reg.usage, gname))
    for cid in sorted(reg.by_id):
        put("accessors", f"registry/component/{cid}", reg.by_id[cid])
    put("accessors", "registry/summary", _call(reg.summary))
    put("accessors", "fetched_records", _call(model_fetch.fetched_records, home))
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(shutil, "disk_usage", return_value=disk))
        host(stack, *HOSTS["cuda16"])
        put("accessors", "tasks", _call(model_tasks.query_tasks, (), root=ROOT, home=home))

    out = Path(out)
    probes = {}
    for g, values in groups.items():
        (out / f"{g}.json").write_text(json.dumps(values, indent=1, ensure_ascii=False) + "\n")
        probes.update({k: digest(v) for k, v in values.items()})
    if not all(groups[key] for key in ("models", "describe", "plans", "graphs", "doctor")):
        raise RuntimeError("snapshot did not exercise every required reader")
    errors = sorted(k for g in groups.values() for k, v in g.items() if isinstance(v, dict) and "error" in v and len(v) == 2)
    (out / "index.json").write_text(json.dumps({"schema": SCHEMA, "probes": probes, "counts": {g: len(v) for g, v in groups.items()},
                                                "errors": errors, "hosts": sorted(HOSTS)}, indent=1, sort_keys=True) + "\n")


# ---------------------------------------------------------------- selftest

# plant: (groups that must change, probes outside the named model allowed to change: whole-catalogue outputs)
PLANTS = {
    "license:esrgan": ({"models", "install", "doctor", "accessors"}, "upscale",
                       ("models/catalog", "models/for/", "models/tasks", "install/licenses", "accessors/tasks",
                        "accessors/registry/summary", "accessors/registry/component/realesrgan-x4plus",
                        "accessors/registry/resolve/realesrgan-x4plus", "accessors/registry/resolve/upscale")),
    "profile_license:klein-q8": ({"models", "plans", "accessors"}, "klein-q8",
                                 ("models/catalog", "models/for/", "models/tasks")),
    "sampling:qwenedit": ({"graphs"}, "qwenedit", ()),
}


def selftest(seed=None) -> dict:
    """Two captures must be identical; each planted change must be found, and only where it applies."""
    import time
    tmp_base = ROOT / "data/artpipe/tmp"
    out = {"ok": True}
    with tempfile.TemporaryDirectory(prefix="model_snapshot-self-", dir=tmp_base) as tmp:
        t = time.perf_counter()
        a = capture(Path(tmp) / "a", seed)
        out.update(probes=len(a["probes"]), counts=a["counts"], errors=len(a["errors"]),
                   seconds_per_capture=round(time.perf_counter() - t, 1))
        capture(Path(tmp) / "b", seed)
        again = diff(Path(tmp) / "a", Path(tmp) / "b")
        out["repeat_changed"] = again["changed"]
        out["ok"] &= again["ok"]
        for plant, (groups, name, shared) in PLANTS.items():
            capture(Path(tmp) / plant.replace(":", "-"), seed, plant=plant)
            got = diff(Path(tmp) / "a", Path(tmp) / plant.replace(":", "-"))
            found = {n.split("/", 1)[0] for n in got["changed"]}
            stray = [n for n in got["changed"] if not any(part.startswith(name) for part in n.split("/"))
                     and not n.startswith(shared)]
            out[plant] = {"changed": len(got["changed"]), "groups": sorted(found),
                          "missing_groups": sorted(groups - found), "stray": stray[:20]}
            out["ok"] &= not (groups - found) and not stray
    return out


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("out")
    c.add_argument("--seed")
    c.add_argument("--migrate-local", action="store_true")
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    s = sub.add_parser("selftest")
    s.add_argument("--seed")
    k = sub.add_parser("_collect")
    k.add_argument("out")
    k.add_argument("tmp")
    k.add_argument("--plant")
    k.add_argument("--migrate-local", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "_collect":
        collect(args.out, args.tmp, args.plant, args.migrate_local)
        return 0
    if args.cmd == "capture":
        index = capture(args.out, args.seed, migrate_local=args.migrate_local)
        result = {"ok": True, "probes": len(index["probes"]), "counts": index["counts"], "errors": len(index["errors"])}
    elif args.cmd == "diff":
        result = diff(args.a, args.b)
    else:
        result = selftest(args.seed)
    print(json.dumps(result, separators=(",", ":")))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(cli())
