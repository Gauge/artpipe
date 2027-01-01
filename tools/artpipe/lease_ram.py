"""Measure resident, non-file-backed RAM in the processes doing one lease's work, and
centralize local-helper RAM reservations by picture size and workload."""
import hashlib
import json
import math
from pathlib import Path
import sys
import threading

SMALL_PIXELS = 1_100_000   # up to ~1 MP (512x512, 832x1216, 1024x1024)
LARGE_PIXELS = 2_500_000   # up to ~2.5 MP (1536x1024, 1920x1080, 1536x1536); above is vlarge (e.g. 3840x2160)
TESTED_PIXELS = 3840 * 2160
PIXELMATTE_START_MIB = 15360
MARGIN = 0.20              # 20% headroom above largest measured peak for allocator/card/thread variance
ROUND_MIB = 256


def trim_host_ram():
    """Release idle CPU pool workers, cached intermediate arrays, freed Python objects, and glibc heap arenas."""
    import gc
    import sys

    pool = sys.modules.get("layer_pool")
    if pool is not None:
        pool.release()
    cm = sys.modules.get("call_memory")
    if cm is not None:
        cm.SHARED_POOL.clear()
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _pad(peak_mib, *, margin=MARGIN, step=ROUND_MIB):
    return math.ceil(peak_mib * (1.0 + margin) / step) * step


def queue_policy(home=None):
    """The shared machine policy, independent of a caller's setup-file override."""
    from paths import runtime_home

    path = Path(home or runtime_home) / "data/artpipe/queue-policy.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if (not isinstance(value, dict) or type(value.get("schema")) is not int
            or value["schema"] != 1 or value.get("state") not in ("paused", "ready")):
        raise ValueError(f"Invalid queue policy at {path}; fix it before admitting work")
    reserve = value.get("ram_headroom_mib")
    if type(reserve) is not int or reserve < 0:
        raise ValueError(f"Invalid ram_headroom_mib in {path}")
    return value


def headroom(total, home=None):
    """MiB kept available for the OS and work outside the queue."""
    import art_config

    setting = art_config.load(home).get("ram_headroom_mib")
    normal = min(10240, max(1024, (total or 16384) // 8)) if setting is None else setting
    reserve = max(normal, queue_policy(home).get("ram_headroom_mib", 0))
    if total and reserve >= total:
        raise ValueError(f"ram_headroom_mib ({reserve}) must be below installed RAM ({total} MiB)")
    return reserve


# Measured largest non-file-backed (RssAnon + RssShmem) peaks in MiB per helper and size bucket.
# Entries marked "(est)" come from architectural siblings where direct probes were not run.
# Reservations NEVER fall below the largest peak measured for that workload.
HELPER_PEAKS_MIB = {
    # Measured: DB n=10 [858, 882] MiB; controlled probe 512..3840x2160 Held=1038 MiB (VmHWM=1249, File=322).
    "depth-anything-v2-small": {"small": 1038, "large": 1038, "vlarge": 1038},
    # Measured: DB n=108 [1488, 2662] MiB; probe small=1533, large=1766, vlarge=3495 (VmHWM=3781, File=417).
    "cutout:feynobg": {"small": 2662, "large": 2662, "vlarge": 3495},
    # Measured: DB n=6 [1446, 2082] MiB; probe small=1424, large=1739, vlarge=3429 (VmHWM=3817, File=493).
    "cutout:birefnet_matting": {"small": 2082, "large": 2082, "vlarge": 3429},
    # Estimated from Swin/BiRefNet cutout family (feynobg 1024px & birefnet_matting 2048px).
    "cutout:birefnet": {"small": 2662, "large": 2662, "vlarge": 3495},
    "cutout:birefnet_dynamic": {"small": 2662, "large": 2662, "vlarge": 3495},
    "cutout:lucida": {"small": 2662, "large": 2662, "vlarge": 3495},
    "cutout:ben2": {"small": 2662, "large": 2662, "vlarge": 3495},
    # Measured: DB n=36 [2354, 3987] MiB; probe small=2899 (File=10973), large=3664 (File=13539),
    # vlarge=4991 (File=13478). 13.5 GiB weights stay in reclaimable read-only mmap (RssFile).
    "cutout:pixelmatte": {"small": 3200, "large": 3987, "vlarge": 4991},
    # Measured: vitmatte_base tiled 1024px probe small=1052, large=1088, vlarge=1157 (VmHWM=1501, File=442).
    "vitmatte_base": {"small": 1052, "large": 1088, "vlarge": 1157},
    # Other measured transient helpers from production broker DBs.
    "eomt_panoptic": {"small": 1368, "large": 1368, "vlarge": 2048},
    "sam3d_body": {"small": 3514, "large": 3514, "vlarge": 4096},
    "molmo2_stream": {"small": 1535, "large": 1535, "vlarge": 2048},
    "objectclear-fp16": {"small": 1962, "large": 1962, "vlarge": 2560},
}

# SAM 3 depends on BOTH picture size AND prompt/vocabulary workload.
# Chunked search (SAM3_PROMPT_CHUNK=16) with per-phrase eviction, view detaching, and streamed
# PNG/bitmask output bounds search Held RAM to O(1) across 16..90+ names:
# Measured (PeakWatcher RssAnon+RssShmem): cold load=3998 MiB (RssFile=3523 MiB);
# middle 1536x1024: 1=1833, 8=1878, 16=2114, 30=2196, 90=2246, look_for 12x8=2186, 3x30=2519 MiB;
# vlarge 3840x2160: 1=2150, 8=3729, 16=4290, 30=4261, 90=4297 MiB.
# Every entry records max(cold load 3998, search peak) for that size/tier; helper_mib adds SAM3_MARGIN.
SAM3_MARGIN = 0.50         # 50% headroom above measured peak for allocator/dense-scene/warm-worker variance
LEGACY_SAM3_HEAVY_MIB = 22528  # pre-chunking heavy peak for untagged tickets from older checkouts
LEGACY_SAM3_PEAKS_MIB = {
    "few": {"small": 6153, "large": 7168, "vlarge": 9216},
    "many": {"small": 9568, "large": 10308, "vlarge": 12288},
    "heavy": {"small": 17638, "large": 20638, "vlarge": LEGACY_SAM3_HEAVY_MIB},
}
LEGACY_UNMEASURED_SAM3 = {("few", "large"), ("few", "vlarge"), ("many", "vlarge"), ("heavy", "vlarge")}
SAM3_PEAKS_MIB = {
    "few": {"small": 3998, "large": 3998, "vlarge": 3998},
    "many": {"small": 3998, "large": 3998, "vlarge": 4290},
    "heavy": {"small": 3998, "large": 3998, "vlarge": 4297},
}


# Workers and sizes without a reading of their own. A refusal never rests on one of these.
UNMEASURED = {"cutout:birefnet", "cutout:birefnet_dynamic", "cutout:lucida", "cutout:ben2"}
UNMEASURED_SIZES = {("eomt_panoptic", "vlarge"), ("sam3d_body", "vlarge"), ("molmo2_stream", "vlarge"),
                    ("objectclear-fp16", "vlarge")}
SIZES = ("small", "large", "vlarge")
TIERS = ("few", "many", "heavy")
MEASURED, SAME_WEIGHTS, ESTIMATED = "measured for this", "measured for the same weights", "estimated"
SERVER_EMPTY_MIB = 600     # a ComfyUI just started without a card held 616 to 623 MiB. With one it holds more, so readings get higher, never lower
# Raise a model's number when its work takes a different amount than before: readings of the older code then no longer count.
WORK_VERSION = {"sam3": 2}   # 2: at most 16 names at a time
COLD_SHARE = .9            # a run whose server grew by less than this share of its weight files found some of them there already
WEIGHTS_DECIDE_MIB = 4096  # below this the pictures take as much as the weights, so equal files say too little
WORKING_MIB = 8192         # what a job with weights needs beside them, as `reservation` counts it


def image_size(path):
    """[width, height] of a readable image without decoding pixels, or None."""
    try:
        from PIL import Image
    except ImportError:         # planning runs without it: the size stays unknown
        return None
    try:
        with Image.open(path) as im:
            return [int(im.width), int(im.height)]
    except (AttributeError, OSError, TypeError, ValueError, Image.DecompressionBombError):
        return None


def image_pixels(paths):
    """Max width*height across readable image paths, or None."""
    return max((size[0] * size[1] for path in paths or () if path and (size := image_size(path))), default=None)


def size_bucket(pixels):
    if pixels is None:
        return "large"
    if pixels <= SMALL_PIXELS:
        return "small"
    if pixels <= LARGE_PIXELS:
        return "large"
    return "vlarge"


def prompt_bucket(prompts=None, *, heavy=False):
    if heavy:
        return "heavy"
    if prompts is None:
        return None
    if prompts > 16:
        return "heavy"
    if prompts > 4:
        return "many"
    return "few"


def ram_hint(paths=(), *, pixels=0, prompts=None, parts=None, heavy=False, sam3_chunked=False):
    """Compact size/workload tag stored on a lease job for reservation and history scoping."""
    hint = {}
    if pixels := max(pixels, image_pixels(paths) or 0):
        hint["size"] = size_bucket(pixels)
    if (tier := prompt_bucket(prompts, heavy=heavy)) is not None:
        hint["prompts"] = tier
    # Ordering unpacks a hard mask and builds filled and dilated bools per found part,
    # beside the packed mask. Non-chunked engines also retain full float masks.
    canvas = pixels or TESTED_PIXELS
    extra = (128 if sam3_chunked else 64) * max(0, canvas - TESTED_PIXELS)
    output_count = parts if (parts is not None and sam3_chunked) else prompts
    if output_count:
        extra += max(0, output_count - 16) * (4 if sam3_chunked else 12) * canvas
    if extra:
        hint["extra_mib"] = math.ceil(extra / (ROUND_MIB * 2**20)) * ROUND_MIB
    if sam3_chunked:
        hint["sam3_chunked"] = 1
    return hint or None


def helper_mib(job):
    """Central main-RAM reservation (MiB) for a known local helper, or None if unknown."""
    model = job.get("model")
    if not model:
        return None
    hint = job.get("ram_hint") or {}
    size = hint.get("size") or "large"
    extra = hint.get("extra_mib", 0)
    extra = extra if type(extra) is int and extra >= 0 else 0
    if model == "sam3":
        tier = hint.get("prompts") or "many"
        chunked = hint.get("sam3_chunked") == 1
        table = SAM3_PEAKS_MIB if chunked else LEGACY_SAM3_PEAKS_MIB
        peak = table.get(tier, table["many"]).get(size, table["many"]["large"])
        margin = SAM3_MARGIN if chunked else 0.15 if tier == "heavy" else MARGIN
        return _pad(peak, margin=margin) + extra
    if table := HELPER_PEAKS_MIB.get(model):
        peak = table.get(size, table["large"])
        first = HELPER_PEAKS_MIB.get(f"cutout:{hint.get('first_matte')}") if model == "cutout:pixelmatte" else None
        return _pad(peak) + extra + (_pad(first.get(size, first["large"])) if first else 0)
    return None


def reservation(job):
    """Central main-RAM reservation (MiB) for any job, including safe fallbacks when unknown."""
    resources = job.get("resources", {})
    if resources.get("ram_mib"):
        return resources["ram_mib"]
    if (known := helper_mib(job)) is not None:
        return known
    weights = (sum(job.get("weights", {}).values()) + 2**20 - 1) // 2**20
    vram = resources.get("vram_mib") or 0
    if not weights and not vram:
        total = job.get("host_ram_mib")
        if total:
            # Unknown, unweighted work starts with half of this host, from 4 to 16 GiB.
            return min(16384, max(4096, total // 2))
    return max(weights or 8192, vram) + 8192


def peer_reservation(job):
    """Old SAM 3 tickets lacked workload size and sometimes reserved only half their observed peak."""
    amount = reservation(job)
    hint = job.get("ram_hint") or {}
    if (job.get("model") == "sam3" and job.get("transient") and hint.get("sam3_chunked") != 1
            and job.get("resources", {}).get("source") in ("segment_engine_budget", "measured_step")):
        return max(amount, helper_mib(job) if hint else _pad(LEGACY_SAM3_HEAVY_MIB, margin=.15))
    return amount


def measured_mib(job):
    """The least that this kind of work was seen to take, or None without a reading. A size without one takes the next smaller size's."""
    model, hint = job.get("model"), job.get("ram_hint") or {}
    unmeasured = UNMEASURED_SIZES
    if model == "sam3":
        key = hint.get("prompts") if hint.get("prompts") in TIERS else "few"
        chunked = hint.get("sam3_chunked") == 1
        table = (SAM3_PEAKS_MIB if chunked else LEGACY_SAM3_PEAKS_MIB)[key]
        if not chunked:
            unmeasured = LEGACY_UNMEASURED_SAM3
    else:
        key, table = model, HELPER_PEAKS_MIB.get(model)
    if not table or key in UNMEASURED:
        return None
    size = hint.get("size") if hint.get("size") in SIZES else "small"
    return next((table[s] for s in SIZES[SIZES.index(size)::-1] if (key, s) not in unmeasured), None)


def helper_basis(job):
    """In words, whether the table's figure for a local helper rests on a reading for this size."""
    model, hint = job.get("model"), job.get("ram_hint") or {}
    key = (hint.get("prompts") or "many") if model == "sam3" else model
    unmeasured = LEGACY_UNMEASURED_SAM3 if model == "sam3" and hint.get("sam3_chunked") != 1 else UNMEASURED_SIZES
    known = (model == "sam3" or model in HELPER_PEAKS_MIB) and key not in UNMEASURED and (key, hint.get("size") or "large") not in unmeasured
    return MEASURED if known else ESTIMATED


def file_mib(job, amount, measured=0):
    """How much of a reservation is weights that are read from their files. The system can drop those pages again."""
    weights = (sum((job.get("weights") or {}).values()) + 2**20 - 1) // 2**20
    return amount - max(min(amount, WORKING_MIB), amount - weights, measured or 0) if weights else 0


class InsufficientRAM(RuntimeError):
    """This machine cannot give the job the main memory that it was measured to take."""


def smaller(job, total):
    """The next smaller ways of the same work that fit into `total` MiB, in words."""
    model, hint = job.get("model"), job.get("ram_hint") or {}
    ways = []
    if model == "sam3":
        tier, size = hint.get("prompts") or "few", hint.get("size") or "large"
        names = {"few": "at most 4 names", "many": "at most 16 names and no word list"}
        search = {"sam3_chunked": hint.get("sam3_chunked")}
        fits = [(t, s, need) for t in TIERS[:TIERS.index(tier) + 1] for s in SIZES[:SIZES.index(size) + 1]
                if (t, s) != (tier, size) and
                (need := helper_mib({"model": model, "ram_hint": {**search, "size": s, "prompts": t}})) <= total]
        for t, s, need in sorted(fits, key=lambda row: -row[2])[:1]:
            said = [f"a segment step with {names[t]}"] if t != tier else ["the same search"]
            if s != size:
                said.append("on a picture of at most %.1f megapixels" % ((SMALL_PIXELS if s == "small" else LARGE_PIXELS) / 1e6))
            ways.append(f"{' '.join(said)} needs {need} MiB")
    elif model in HELPER_PEAKS_MIB:
        family = model.split(":")[0] + ":"
        own = helper_mib(job)
        fits = [(need, other) for other in HELPER_PEAKS_MIB if other.startswith(family) and other != model
                and other not in UNMEASURED and (need := helper_mib({"model": other, "ram_hint": hint})) <= total and need < own]
        ways = [f"engine {other.split(':')[1]} needs {need} MiB" for need, other in sorted(fits, reverse=True)[:1]]
    return "; ".join(ways)


def impossible(job, total):
    """Why this machine can never run the job, or None. Only a reading refuses: an estimate may be too high."""
    peak = measured_mib(job)
    if not total or peak is None or peak <= total:
        return None
    other = smaller(job, total)
    return (f"{job['model']} was measured to take {peak} MiB of main RAM for such work, and this machine has {total} MiB installed, "
            f"so it cannot run here." + (f" Smaller: {other}." if other else ""))


def minimum_available(job):
    """Room for the mmap weights in the file cache. Waited for only a short time: they can be read again."""
    return PIXELMATTE_START_MIB if job.get("model") == "cutout:pixelmatte" else 0


def profile(job, *, any_server=False):
    """The same model, graph and files on the same server version. `any_server` is the key that older tickets have."""
    model = job.get("model")
    if not model:
        return None
    scope = [model, job.get("gpu_config_key"), sorted(job.get("weights", {}))]
    if hint := job.get("ram_hint"):
        scope.append(sorted(hint.items()))
    if version := WORK_VERSION.get(model):
        scope.append(["work", version])
    if not any_server and (server := (job.get("ram_work") or {}).get("server")):
        scope.append(["server", server])
    return hashlib.sha256(json.dumps(scope).encode()).hexdigest()[:24]


def host_profile(job):
    """Comparable main-RAM observations. Incomplete input sizes cannot lower a budget."""
    shape = job.get("shape") or {}
    hint = job.get("ram_hint") or {}
    work = job.get("ram_work") or {}
    shape_size = bool(shape.get("width") and shape.get("height") or shape.get("size") or shape.get("resolution"))
    sized = bool((job.get("cpu_work") and job.get("cpu_sized", True)) or hint.get("size") or (not work and shape_size) or
                 (work.get("sizes", {}).get("pixels") and all(work.get("pictures", {}).values())))
    scope = [profile(job), job.get("kind"), shape, work, job.get("cpu_work"),
             sorted((weight_files(job) or {}).items()),
             (job.get("device_capacity") or {}).get("total_vram_mib"),
             bool(job.get("transient"))]
    return hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()[:24], sized


def host_peak(dbs, key):
    """Largest recent complete attributed reading, with allocator margin."""
    peaks = []
    for db in dbs:
        peaks.extend(peak for peak, in db.execute("""SELECT json_extract(result,'$.host_ram_peak_mib') FROM jobs
            WHERE state='succeeded' AND json_extract(job,'$.host_ram_profile')=?
                AND json_extract(result,'$.host_ram_peak_mib') IS NOT NULL
            ORDER BY finished DESC,seq DESC LIMIT 12""", (key,)) if _reading(peak))
    return _pad(max(peaks)) if peaks else None


def use_host_peak(job, observed):
    if observed is None:
        return job
    resources = job["resources"]
    amount = max(observed, job.get("host_ram_floor_mib", 0), measured_mib(job) or 0) + job.get("host_ram_beside_mib", 0)
    if not job.get("host_ram_sized") and amount <= resources["ram_mib"]:
        return job
    resources = dict(resources, ram_mib=amount, ram_basis=MEASURED)
    resources.pop("ram_file_mib", None)  # all of the observed peak is charged
    return dict(job, resources=resources)


READING = """state='succeeded' AND json_extract(result,'$.lease_ram_mib') IS NOT NULL"""
WEIGHT_FILES = "coalesce(json_extract(job,'$.ram_weights'),json_extract(job,'$.weights'))"


def _reserve(peak, margin=1.1):
    return math.ceil(peak * margin / ROUND_MIB) * ROUND_MIB


def _reading(peak):
    return type(peak) in (int, float) and 0 < peak < math.inf


def peak_for(db, key):
    """Second-highest of recent, comparable, process-attributed runs with 10% headroom.

    Corroborate a high reading before using it. Legacy worker high-water marks have no scope.
    """
    if not key:
        return None
    peaks = [peak for peak, in db.execute(
        f"""SELECT json_extract(result,'$.lease_ram_mib') FROM jobs
           WHERE {READING} AND json_extract(job,'$.ram_profile')=?
           ORDER BY finished DESC,seq DESC LIMIT 12""", (key,)) if _reading(peak)]
    if len(peaks) >= 2:
        return _reserve(sorted(peaks)[-2])


SIZE_WORDS = {"resolution", "size", "length", "frames", "batch", "megapixels", "scale", "amount", "count", "repeat", "tokens", "faces"}


def server_version(stats):
    """The release and the launch settings of a server that change what it holds, or None."""
    system = (stats or {}).get("system") or {}
    if not system.get("comfyui_version"):
        return None
    argv, flags = system.get("argv") or [], []
    for flag, value in zip(argv, [*argv[1:], ""]):
        if flag.startswith("--") and flag not in ("--listen", "--port", "--cuda-device", "--user-directory", "--temp-directory",
                                                  "--disable-auto-launch"):
            flags.append(flag if value.startswith("--") else f"{flag}={value}")
    return " ".join([system["comfyui_version"], system.get("pytorch_version") or "", *sorted(flags)])


def graph_work(graph, weights, pinned, picture, stats=None):
    """What a graph's RAM depends on: every weight file it names and, as `ram_work`, its connections, how the files are loaded, its sizes and the server.

    `pinned()` finds the files. One that is not pinned leaves the set unknown. `picture(name)` is the path of a loaded picture. Without the
    size of everything that is loaded `sizes` has no `pixels`, and the estimate stays. `pictures` has each one by the
    node that loads it: which one is enlarged decides the size inside."""
    import supplied_graph

    result = {}
    named = {value.replace("\\", "/") for node in graph.values() for value in node["inputs"].values()
             if isinstance(value, str) and value.lower().endswith(supplied_graph.MODEL_EXT)}
    match = {name: [path for path in weights if ("/" + path).endswith("/" + name)] for name in named}
    if named and (not all(match.values()) or {path for paths in match.values() for path in paths} != set(weights)):
        rows, problems = pinned()
        complete = not problems and all(row.get("bytes") for row in rows)
        result["ram_weights"] = {row["path"]: row["bytes"] for row in rows} if complete else {}
    links, options, sizes, pictures, areas = [], set(), {}, {}, []
    for name, node in sorted(graph.items()):
        kind, inputs = node.get("class_type") or "", node["inputs"]
        links.append([name, kind, {key: value for key, value in inputs.items() if isinstance(value, list)}])
        for key, value in inputs.items():
            if key in ("weight_dtype", "device") and isinstance(value, str) and value != "default":
                options.add(f"{key}={value}")
            if type(value) in (int, float) and SIZE_WORDS & set(key.split("_")):
                sizes[key] = max(value, sizes.get(key, value))
        if type(inputs.get("width")) is int and type(inputs.get("height")) is int:
            area = inputs["width"] * inputs["height"]
            areas.append(area)
            if type(batch := inputs.get("batch_size")) is int and batch > 0:
                sizes["batched_pixels"] = max(area * batch, sizes.get("batched_pixels", 0))
        if kind in ("LoadImage", "LoadImageMask"):
            pictures[name] = image_size(picture(inputs["image"])) if isinstance(inputs.get("image"), str) else None
            areas.append(math.prod(pictures[name]) if pictures[name] else None)
        elif "Load" in kind and not any(isinstance(v, str) and v.lower().endswith(supplied_graph.MODEL_EXT) for v in inputs.values()):
            areas.append(None)      # a clip, a folder or a mesh: nobody knows how much comes in
    if areas and all(areas):
        sizes["pixels"] = max(areas)
    result["ram_work"] = {"links": hashlib.sha256(json.dumps(links, sort_keys=True).encode()).hexdigest()[:16], "sizes": sizes,
                          "pictures": pictures, "options": sorted(options), "server": server_version(stats)}
    return result


def weight_files(job):
    return job.get("weights") if job.get("ram_weights") is None else job["ram_weights"]


def _loading(job):
    shape = job.get("shape") or {}
    return (job.get("ram_work") or {}).get("options") or [], [shape.get(key) for key in ("variant", "weight_dtype", "offload")]


def _same_card(job, other, *, unknown):
    """Whether both ran on cards of one size: a smaller card leaves more of the weights in RAM."""
    one, two = ((row.get("device_capacity") or {}).get("total_vram_mib") or 0 for row in (job, other))
    return abs(one - two) <= .05 * one if one and two else unknown


def _kind(job):
    shape = job.get("shape") or {}
    return shape.get("kind"), shape.get("engine")


def _area(job):
    """Pixels that the shape of a ticket names, with its batch, or None."""
    shape = job.get("shape") or {}
    width, height, batch = (max(value, default=0) if isinstance(value, list) else value or 0
                            for value in (shape.get(key) for key in ("width", "height", "batch_size")))
    return width * height * max(1, batch) or None if all(type(value) is int for value in (width, height, batch)) else None


def _same_files(dbs, job, field, *, any_server=False, same_kind=False, any_card=False):
    """(job, MiB) of the newest runs with the same weight files, loaded alike by the same work on a card of this size, newest first."""
    files = weight_files(job)
    if not files:
        return []
    texts = [json.dumps(dict(order), separators=(",", ":")) for order in (files.items(), sorted(files.items()))]
    server = (job.get("ram_work") or {}).get("server")
    found = []
    for n, db in enumerate(dbs):
        for finished, peak, text in db.execute(
                f"""SELECT finished,json_extract(result,'$.{field}'),job FROM jobs
                   WHERE {READING} AND {WEIGHT_FILES} IN (json(?),json(?)) AND json_extract(result,'$.{field}') IS NOT NULL
                   AND (? OR json_extract(job,'$.shape.kind') IS ?)
                   ORDER BY finished DESC LIMIT 200""", (*texts, not same_kind, _kind(job)[0])):
            other = json.loads(text)
            if same_kind and _kind(other) != _kind(job):
                continue
            if (_reading(peak) and not other.get("transient") and _loading(other) == _loading(job)
                    and (any_card or _same_card(job, other, unknown=not n)) and other.get("ram_version") == WORK_VERSION.get(other.get("model"))
                    and (any_server or (other.get("ram_work") or {}).get("server") == server)):
                found.append((finished, other, peak))
    return [(other, peak) for _, other, peak in sorted(found, key=lambda row: -row[0])]


def higher(dbs, job, key):
    """(MiB, in words where from) that a server grew by for this work or for the same files, or None. Growth is only a reason to raise:
    a server that held a part already grows by less. One reading is enough from the same files and the same kind of step, unless that
    picture is known to be larger. Before the first one on this size of card, a run on another card counts. Else three are needed, of any
    kind and size."""
    if not dbs:
        return None
    own = max(peak_for(dbs[0], found) or 0 for found in {key, profile(job, any_server=True)})
    area = _area(job)
    alike = (_same_files(dbs, job, "lease_ram_mib", any_server=True, same_kind=True)
             or _same_files(dbs, job, "lease_ram_mib", any_server=True, same_kind=True, any_card=True))
    grown = [peak for other, peak in alike if not area or (_area(other) or 0) <= area]
    if not grown:
        alike, grown = [], [peak for _, peak in _same_files(dbs, job, "lease_ram_mib", any_server=True)[:12]]
    same = _reserve(max(grown)) if grown and (alike or len(grown) >= 3) else 0
    return ((own, MEASURED) if own >= same else (same, SAME_WEIGHTS)) if own or same else None


def _covers(done, work):
    """Whether one run of a graph was at least as large as another in everything. A picture of another shape can become larger inside: a tall
    one brought to the same width."""
    ours, theirs = work.get("pictures") or {}, done.get("pictures") or {}
    return (done.get("links") == work.get("links") and ours.keys() == theirs.keys()
            and all((done["sizes"].get(name) or 0) >= size for name, size in work["sizes"].items())
            and all(w <= theirs[name][0] and w * theirs[name][1] == h * theirs[name][0] for name, (w, h) in ours.items()))


def lower(dbs, job, key):
    """(MiB, in words where from) that may replace an estimate, or None: from this very graph or from `cold` runs of the same files, whichever is lower.

    The first rests on all that the server held at its highest point above an empty one, warm or cold. What it kept of other models makes that too high, never
    too low, as long as the weights themselves were there. The highest of two or more readings of this very graph counts, with the same
    connections and pictures of the same shape, at least as large. The connections of another graph decide how large the pictures inside become.
    `gpu_config_key` has the settings but leaves out inputs named image, also when they are connections. So `links` is compared as well."""
    work, files = job.get("ram_work") or {}, weight_files(job)
    if job.get("transient") or not files or not (work.get("sizes") or {}).get("pixels"):
        return None
    if not work.get("server") or not job.get("gpu_config_key"):
        return cold(dbs, job)
    least = sum(files.values()) / 2**20
    own = [peak for other, peak in _same_files(dbs, job, "server_ram_mib") if peak >= least and other.get("ram_profile") == key
           and (done := other.get("ram_work")) and _covers(done, work)][:12]
    found = [(_reserve(max(own)), MEASURED)] if len(own) >= 2 else []
    if files_alike := cold(dbs, job):
        found.append(files_alike)
    return min(found, default=None, key=lambda row: row[0])


def cold(dbs, job):
    """(MiB, in words where from) by the highest growth of a server that loaded the same files for the same kind of picture work, plus 15 %, or None.

    The weights decide what such work takes. So a run counts that grew by nearly all of them, and one of them must have been at least as large
    as this job. Clips and work without a known size keep their estimate."""
    work, area = job.get("ram_work") or {}, _area(job)
    sizes = work.get("sizes") or {}
    weights = sum((weight_files(job) or {}).values()) / 2**20
    if (not _kind(job)[0] or not area or weights < WEIGHTS_DECIDE_MIB
            or any(size > 1 and {"length", "frames"} & set(name.split("_")) for name, size in sizes.items())):
        return None
    found = [(peak, other) for other, peak in _same_files(dbs, job, "lease_ram_mib", any_server=True, same_kind=True)
             if peak >= COLD_SHARE * weights and (other.get("ram_work") or {}).get("server") in (None, work.get("server"))]
    if any((_area(other) or 0) >= area and ((done := (other.get("ram_work") or {}).get("sizes")) is None      # a ticket of older code
                                            or all((done.get(name) or 0) >= size for name, size in sizes.items())) for _, other in found):
        return _reserve(max(peak for peak, _ in found), 1.15), SAME_WEIGHTS


def settle(estimate, less=None, more=None, *, floor=0):
    """(MiB, in words where from) out of an estimate and what `lower` and `higher` found. `floor` was measured for the kind of step."""
    amount, basis = estimate, ESTIMATED
    if less and max(less[0], floor) < amount:
        amount, basis = max(less[0], floor), less[1]
    return more if more and more[0] > amount else (amount, basis)


def tree_mib(pid):
    """A process and its descendants. Read from the counters of the kernel: summing up the pages of a server that holds 20 GB
    takes a quarter of a second in which it cannot map memory."""
    from comfy_memory import held_mib

    try:
        import psutil
    except ImportError:
        return None
    try:
        process = psutil.Process(pid)
        children = process.children(recursive=True)
    except (psutil.Error, OSError):
        return None
    if sys.platform != "linux":
        resident = 0
        for item in (process, *children):
            try:
                resident += item.memory_info().rss
            except (psutil.Error, OSError):
                if item is process:
                    return None
        return resident // 2**20
    root = held_mib(pid)
    if root is None:
        return None
    return root + sum(held_mib(child.pid) or 0 for child in children)


class Sampler:
    def __init__(self, pid=None, *, prompt_ids=None, baseline=0):
        self.pid = pid
        self.baseline, self.peak = baseline, 0
        self.top = 0        # all that the process held at its highest point
        self.prompt_ids = prompt_ids
        self.prompt = None
        self.ambiguous = False
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def follow(self, pid, *, growth=False):
        with self.lock:
            baseline = tree_mib(pid) if growth else 0
            if baseline is not None:
                self.pid, self.baseline, self.top = pid, baseline, baseline if growth else 0

    def _sample(self):
        with self.lock:
            if self.prompt_ids is not None:
                active = self.prompt_ids()
                if not active or self.ambiguous:
                    return
                if len(active) != 1 or (self.prompt is not None and self.prompt not in active):
                    self.ambiguous = True
                    return
                self.prompt, = active
            if self.pid is not None and (mib := tree_mib(self.pid)):
                self.peak = max(self.peak, mib - self.baseline)
                self.top = max(self.top, mib)

    def _watch(self):
        interval = 1 if self.prompt_ids is not None else .25
        while not self.stopped.wait(interval):
            self._sample()

    def finish(self):
        self.stopped.set()
        self.thread.join()
        self._sample()
        return 0 if self.ambiguous else self.peak


def server_reading(sampler, home, port):
    """What the server held at its highest point above an empty one: never too low, whatever it kept from before. None without a reading."""
    import comfy_server

    if sampler.ambiguous or not sampler.pid or not sampler.top or sampler.pid != comfy_server.server_pid(home, port):
        return None
    return sampler.top - (comfy_server.empty_mib(home, port, sampler.pid) or SERVER_EMPTY_MIB)


def script_server(home):
    """(Sampler, port), or (None, None). Older non-transient lease callers post directly to their card's local server.

    Only sample growth with a known server, an empty queue at admission, and
    one prompt identity during the lease. Direct workers never use this path.
    """
    import art_config
    import comfy_server

    try:
        configured = art_config.comfy(art_config.load(home))
    except (OSError, ValueError, RuntimeError):
        return None, None
    port = configured["port"]
    if not configured["local"] or not (pid := comfy_server.server_pid(home, port)):
        return None, None

    def prompt_ids():
        try:
            queue = comfy_server.api("/queue", port=port, timeout=1)
            return {row[1] for key in ("queue_running", "queue_pending") for row in queue[key]}
        except (*comfy_server.OFFLINE, KeyError, IndexError, TypeError):
            return None

    if prompt_ids() == set() and (baseline := tree_mib(pid)) is not None:
        return Sampler(pid, prompt_ids=prompt_ids, baseline=baseline), port
    return None, None
