"""Golden canary fingerprints for every engine family, compared with explicit tolerances.

Fingerprints are small and hardware-specific. They live in data/artpipe/comfy/golden.json under the
runtime home, never in Git. Each family records its probe graph hash, so a changed probe graph is
reported as stale rather than silently compared.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess

GOLDEN = Path("data/artpipe/comfy/golden.json")
# Families named by the managed-change policy. Probe names match comfy_smoke probes.
FAMILIES = ("klein", "sdxl", "sdxl-control", "zimage", "animagine", "anime", "wan", "mesh", "sfx",
            "music", "acestep", "acestep-codes", "cutout", "depth", "upscale")
# Probed too where their weights are here. One without a golden of its present graph is named and does not stop the gate.
MORE = ("qwenedit", "flux1", "krea2", "chroma", "sd15", "ming-layer")
# Base models of the registry that have no probe, and why. Every other one is in FAMILIES or MORE (test_comfy_env).
WITHOUT_PROBE = {"xinsir-union": "a ControlNet, it draws only with an image model; sdxl-control renders one",
                 "openposexl2": "a ControlNet, it draws only with an image model; sdxl-control renders one"}
# Image: mean absolute difference of a 32x32 RGB thumbnail in 8-bit levels and of the mean colour.
# Audio: RMS envelope difference in dB over 64 windows and relative duration.
# Mesh: relative vertex and triangle count and bounding-box extent difference.
TOLERANCES = {
    "image": {"thumb_mad": 6.0, "mean_delta": 4.0},
    # Repeat runs on one stack differ by 0 dB. A 20% gain change shifts the envelope by 1.7-1.9 dB.
    "audio": {"envelope_db": 1.0, "duration_rel": 0.02},
    "mesh": {"count_rel": 0.10, "extent_rel": 0.05},
    "file": {"size_rel": 0.10},
}
# Drawn codes give another song on another build, with its pauses elsewhere. So only its overall loudness counts:
# 30-60 s songs differed by at most 2.4 dB, a silent take by over 40 dB.
FAMILY_TOLERANCES = {"acestep-codes": {"level_db": 6.0}}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def graph_sha(graph):
    """Ignore output prefixes and staged input names, which vary per run."""
    clean = {}
    for key, node in graph.items():
        inputs = {k: v for k, v in node["inputs"].items() if k not in ("filename_prefix", "image")
                  or node["class_type"] not in ("SaveImage", "SaveAnimatedPNG", "SaveAudio", "LoadImage",
                                                "SaveGLB", "SaveAudioMP3", "SaveAudioOpus", "SaveWEBM")}
        clean[key] = {"class_type": node["class_type"], "inputs": inputs}
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode()).hexdigest()


def _image(path):
    from PIL import Image
    with Image.open(path) as image:
        frames = getattr(image, "n_frames", 1)
        size = image.size
        rows = []
        for index in sorted({0, frames // 2, frames - 1}):
            image.seek(index)
            thumb = image.convert("RGB").resize((32, 32), Image.Resampling.BOX)
            rows.append(list(thumb.tobytes()))
    flat = rows[0]
    mean = [round(sum(flat[c::3]) / (len(flat) / 3), 2) for c in range(3)]
    return {"type": "image", "size": list(size), "frames": frames, "thumbs": rows, "mean": mean}


def _audio(path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return _file(path)
    raw = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True, timeout=120, check=True, stdin=subprocess.DEVNULL).stdout
    samples = struct.unpack(f"<{len(raw) // 2}h", raw[:len(raw) // 2 * 2])
    count = len(samples)
    bins = []
    for i in range(64):
        chunk = samples[i * count // 64:(i + 1) * count // 64] or (0,)
        power = sum(s * s for s in chunk) / len(chunk)
        bins.append(round(10 * math.log10(power / 32768 ** 2 + 1e-10), 2))
    return {"type": "audio", "seconds": round(count / 16000, 3), "envelope": bins}


def _glb(path):
    data = Path(path).read_bytes()
    if data[:4] != b"glTF":
        return _file(path)
    length = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + length])
    accessors = doc.get("accessors", [])
    vertices = triangles = 0
    low, high = [float("inf")] * 3, [float("-inf")] * 3
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos = accessors[prim["attributes"]["POSITION"]]
            vertices += pos["count"]
            for i in range(3):
                low[i], high[i] = min(low[i], pos["min"][i]), max(high[i], pos["max"][i])
            if "indices" in prim:
                triangles += accessors[prim["indices"]]["count"] // 3
    extent = [round(h - l, 5) for l, h in zip(low, high)] if vertices else [0, 0, 0]
    return {"type": "mesh", "vertices": vertices, "triangles": triangles, "extent": extent}


def _file(path):
    return {"type": "file", "bytes": Path(path).stat().st_size, "sha256": sha(path)}


def fingerprint(path):
    suffix = Path(path).suffix.lower()
    if suffix in (".png", ".webp", ".jpg", ".jpeg", ".gif"):
        return _image(path)
    if suffix in (".flac", ".wav", ".mp3", ".ogg", ".opus"):
        return _audio(path)
    if suffix == ".glb":
        return _glb(path)
    return _file(path)


def _rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-9)


def compare(golden, actual, tolerances=None):
    """Return (within, metrics). Any structural difference is outside tolerance."""
    kind = golden["type"]
    limits = {**TOLERANCES.get(kind, {}), **(tolerances or {})}
    if actual.get("type") != kind:
        return False, {"type": [kind, actual.get("type")]}
    if kind == "image":
        if golden["size"] != actual["size"] or golden["frames"] != actual["frames"]:
            return False, {"size": [golden["size"], actual["size"]], "frames": [golden["frames"], actual["frames"]]}
        mad = max(sum(abs(x - y) for x, y in zip(a, b)) / len(a)
                  for a, b in zip(golden["thumbs"], actual["thumbs"]))
        mean = max(abs(x - y) for x, y in zip(golden["mean"], actual["mean"]))
        metrics = {"thumb_mad": round(mad, 3), "mean_delta": round(mean, 3)}
    elif kind == "audio":
        env = sum(abs(x - y) for x, y in zip(golden["envelope"], actual["envelope"])) / len(golden["envelope"])
        if "level_db" in limits:
            loud = [10 * math.log10(sum(10 ** (x / 10) for x in side["envelope"]) / len(side["envelope"]))
                    for side in (golden, actual)]
            shape = {"level_db": round(abs(loud[0] - loud[1]), 3)}
        else:
            shape = {"envelope_db": round(env, 3)}
        metrics = {**shape, "duration_rel": round(_rel(golden["seconds"], actual["seconds"]), 4)}
    elif kind == "mesh":
        count = max(_rel(golden["vertices"], actual["vertices"]), _rel(golden["triangles"], actual["triangles"]))
        extent = max(_rel(a, b) for a, b in zip(golden["extent"], actual["extent"]))
        metrics = {"count_rel": round(count, 4), "extent_rel": round(extent, 4)}
    else:
        metrics = {"size_rel": round(_rel(golden["bytes"], actual["bytes"]), 4)}
    within = all(metrics[k] <= limits[k] for k in metrics)
    return within, metrics


def load(root):
    path = Path(root) / GOLDEN
    if not path.is_file():
        return {"version": 1, "families": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save(root, data):
    path = Path(root) / GOLDEN
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def _current_host(root) -> dict:
    """`host_info.identify` of this machine, or {} when it cannot be inspected at all."""
    try:
        import host_info
        import probe
        import setup_settings
        info = host_info.inventory(root)
        if info["devices"]:
            info["devices"] = [dict(device) for device in info["devices"]]
        else:
            info["devices"] = probe.offline_devices(ram_mib=info.get("ram_mib"))
        labels = {"os_name": str(info.get("os") or "linux"), "arch": str(info.get("arch") or "x86_64")}
        info["devices"] = host_info.annotate_devices(info["devices"], **labels)
        res = host_info.resolve_device(info["devices"], setup_settings.configured_gpu_device(home=root), **labels)
        return host_info.identify(info, res, probe.nvidia_problem())
    except Exception:
        return {}


def evaluate(root, results, *, host_fingerprint=None):
    """results: {family: {"graph_sha256", "fingerprint"} or {"error"}}. Return the canary verdict."""
    host = {"host_fingerprint": host_fingerprint} if host_fingerprint else _current_host(root)
    import host_info
    host_fingerprint, unknown = host.get("host_fingerprint"), host.get("host_unidentified")
    doc = load(root)
    golden = doc["families"]
    doc_host = doc.get("host_fingerprint")
    rows, changed, missing, bare, failed, stale_host = {}, [], [], [], [], []
    for family, result in results.items():
        if "error" in result:
            rows[family] = {"state": "failed", "error": result["error"]}
            failed.append(family)
            continue
        ref = golden.get(family)
        ref_host = (ref or {}).get("host_fingerprint", doc_host)
        if ref_host and host_info.recorded_without_driver(ref_host, host.get("host_facts")):
            ref_host = None
        if not ref:
            rows[family] = {"state": "no_golden"}
            (bare if family in MORE else missing).append(family)
        elif unknown and ref_host:
            rows[family] = {"state": "host_unidentified", "why": unknown}
            missing.append(family)
        elif host_fingerprint and ref_host and ref_host != host_fingerprint:
            rows[family] = {"state": "stale_host", "recorded_host": ref_host, "current_host": host_fingerprint}
            missing.append(family)
            stale_host.append(family)
        elif ref["graph_sha256"] != result["graph_sha256"]:
            rows[family] = {"state": "stale_golden"}
            (bare if family in MORE else missing).append(family)
        else:
            within, metrics = compare(ref["fingerprint"], result["fingerprint"], ref.get("tolerances") or FAMILY_TOLERANCES.get(family))
            rows[family] = {"state": "within" if within else "changed", **metrics}
            if not within:
                changed.append(family)
    absent = [f for f in FAMILIES if f not in results]
    out = {"ok": not (failed or changed or missing or absent), "families": rows, "failed": failed,
           "changed": changed, "missing_golden": missing, "not_run": absent}
    if bare:
        out["without_golden"] = bare
    if unknown:
        out["host_unidentified"] = unknown
    if stale_host:
        out["stale_host"] = stale_host
        out["recorded_host_fingerprint"] = doc_host
        out["current_host_fingerprint"] = host_fingerprint
    return out


def record(root, results, source, *, host_fingerprint=None):
    host = {"host_fingerprint": host_fingerprint} if host_fingerprint else _current_host(root)
    host_fingerprint = host.get("host_fingerprint")
    data = load(root)
    if host_fingerprint:
        data.pop("host_facts", None)
        data.update({key: host[key] for key in ("host_fingerprint", "host_facts") if host.get(key)})
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for family, result in results.items():
        if "error" not in result:
            entry = {"graph_sha256": result["graph_sha256"], "fingerprint": result["fingerprint"],
                     "recorded": stamp, "source": source}
            if host:  # None: the host could not be identified, so the entry names none
                entry["host_fingerprint"] = host_fingerprint
            data["families"][family] = entry
    save(root, data)
    return sorted(f for f, r in results.items() if "error" not in r)


def put_back(root, rows):
    """Undo an approved golden change after a rollback. None: the family had no golden."""
    data = load(root)
    for family, row in rows.items():
        if row is None:
            data["families"].pop(family, None)
        else:
            data["families"][family] = row
    save(root, data)


def _recorded_hosts(root):
    """(artifact, host id, host facts, fix) of the local files that hold for one host only."""
    for artifact, fix in ((GOLDEN, "./art comfy sandbox canary --record"),
                          (Path("data/artpipe/models/tasks_2d.json"),
                           "Remove stale data/artpipe/models/tasks_2d.json, or re-measure on this host with "
                           "tools/dev/art-dev sweep from a dev checkout")):
        try:
            doc = json.loads((Path(root) / artifact).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        recorded = doc.get("host_fingerprint")
        if not recorded and artifact == GOLDEN:
            hosts = {v.get("host_fingerprint") for v in (doc.get("families") or {}).values()
                     if isinstance(v, dict) and v.get("host_fingerprint")}
            recorded = next(iter(hosts)) if len(hosts) == 1 else None
        if recorded:
            yield str(artifact), recorded, doc.get("host_facts"), fix


def check_host_staleness(root, current_fingerprint: str | None, facts: dict | None = None) -> list[dict]:
    """Local hardware-specific files (golden.json, local task overlays) that another host recorded. `driver` is there when
    only the graphics driver changed. Ids made from incomplete facts are left out, see `uncompared`."""
    if not current_fingerprint:
        return []
    import host_info
    stale = []
    for artifact, recorded, recorded_facts, fix in _recorded_hosts(root):
        if recorded == current_fingerprint or host_info.recorded_without_driver(recorded, facts):
            continue
        row = {"artifact": artifact, "recorded_host_fingerprint": recorded,
               "current_host_fingerprint": current_fingerprint, "fix_cmd": fix}
        if change := host_info.driver_change(recorded, recorded_facts, facts):
            row["driver"] = dict(zip(("recorded", "current"), change))
        stale.append(row)
    return stale


def uncompared(root, facts: dict | None, unknown: str | None) -> list[str]:
    """One sentence for each reason why a recorded host id and this host's could not be compared."""
    import host_info
    rows = list(_recorded_hosts(root))
    if unknown:
        names = " and ".join(artifact for artifact, *_ in rows)
        return [f"This host could not be identified this time: {unknown}. {names} could not be compared with it, "
                "which says nothing about whether it still holds. Try again."] if rows else []
    return [f"{artifact} was recorded while its host could not be identified, so it cannot be compared with this one; fix: {fix}"
            for artifact, recorded, _, fix in rows if host_info.recorded_without_driver(recorded, facts)]

