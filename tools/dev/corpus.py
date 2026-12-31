"""Versioned validation inputs. Selection is deterministic, offline and stdlib-only."""
from collections import Counter
from functools import cache
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import tempfile

from paths import code_root, runtime_path

MANIFESTS = code_root / "eval/artpipe/corpus"
NAME = re.compile(r"[a-z][a-z0-9-]*")
TYPES = ("image", "mesh", "audio", "animation", "prompt", "companion", "settings")
# Select inputs, not outputs. 'mesh' names the media family; use 'reconstruction'
# for the source images of the image-to-mesh step.
SELECTORS = {
    "3d": ("glb",), "glbcheck": ("glb",), "meshprep": ("static",),
    "rig": ("bind",), "retarget": ("skin",), "dirsprite": ("glb",),
    "impostor": ("glb",), "meshquality": ("glb",),
    "meshstages": ("static",), "multiview": ("raster",), "tile3d": ("raster",),
    "dircheck": ("directional",), "identity": ("directional",),
    "animqa": ("sheet",), "stability": ("sheet",),
    "flipbook": ("atlas",), "animexport": ("atlas",),
    "atlas": ("sequence",), "atlaspack": ("sequence",),
    "vid2sheet": ("video",), "interpolate": ("sequence",), "layers": ("layers",),
    "subtitles": ("cues",), "palette": ("palette",), "inpaint": ("masked",),
    "wavcheck": ("wav",), "audioqa": ("wav",), "speech": ("speech", "wav"),
    "audiopack": ("wav",), "audioloop": ("looping", "wav"),
    "wer": ("speech", "wav"), "clap": ("sound", "wav"),
    "edit": ("raster",), "repair": ("raster",), "img2img": ("raster",), "outpaint": ("raster",),
    "cutout": ("raster",), "upscale": ("raster",), "depth": ("raster",),
    "tile": ("raster",), "normalmap": ("raster",), "pixelize": ("raster",),
    "litsprite": ("raster",), "diorama": ("raster",), "parallax": ("raster",),
    "animate": ("sprite",), "uikit": ("raster",), "voxstack": ("vox",),
    "shadowproxy": ("sprite",), "reconstruction": ("raster",),
}


@cache
def root():
    return runtime_path("data/artpipe/corpus")


def _pin(info):
    return (isinstance(info, dict) and type(info.get("bytes")) is int and info["bytes"] >= 0
            and isinstance(info.get("sha256"), str) and re.fullmatch("[0-9a-f]{64}", info["sha256"]))


def _relative(name):
    return isinstance(name, str) and all(re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", part)
                                         for part in name.split("/"))


def load(directory=MANIFESTS):
    cases = {}
    for path in sorted(directory.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(doc, dict) or type(doc.get("version")) is not int or doc["version"] != 1
                or not isinstance(doc.get("cases"), list) or not doc["cases"]):
            raise ValueError(f"Invalid corpus v1 manifest: {path}")
        for case in doc["cases"]:
            name = case.get("id") if isinstance(case, dict) else None
            if not isinstance(name, str) or not NAME.fullmatch(name) or name in cases:
                raise ValueError(f"Invalid or duplicate case ID {name!r} in {path}")
            tags = case.get("tags")
            if (case.get("type") not in TYPES or type(case.get("seed")) is not int
                    or not 0 <= case["seed"] < 2**63 or not isinstance(tags, list) or not tags
                    or not all(isinstance(t, str) and NAME.fullmatch(t) for t in tags)
                    or len(set(tags)) != len(tags)
                    or not all(isinstance(case.get(k), str) and case[k].strip()
                               for k in ("source", "license", "stratum"))):
                raise ValueError(f"Invalid metadata for {name}")
            if case["type"] in ("prompt", "settings"):
                if ("path" in case
                        or not isinstance(case.get("kinds"), list) or not case["kinds"]
                        or not all(isinstance(k, str) and NAME.fullmatch(k) for k in case["kinds"])):
                    raise ValueError(f"Invalid input kinds for {name}")
                if case["type"] == "prompt":
                    if not isinstance(case.get("text"), str) or not case["text"].strip():
                        raise ValueError(f"Invalid prompt for {name}")
                elif not isinstance(case.get("options"), dict) or not case["options"]:
                    raise ValueError(f"Invalid step options for {name}")
            else:
                if "kinds" in case:
                    raise ValueError(f"Use property tags to select media: {name}")
                primary = case.get("path")
                siblings = case.get("siblings", {})
                if (not _relative(primary) or Path(primary).parent.as_posix() != f"v1/{name}"
                        or not _pin(case) or not isinstance(siblings, dict) or Path(primary).name in siblings
                        or not all(_relative(k) and _pin(v) for k, v in siblings.items())):
                    raise ValueError(f"Invalid media path or digest for {name}")
            cases[name] = case
    if not cases:
        raise ValueError(f"No corpus manifests under {directory}")
    return list(cases.values())


def select(cases, n, seed):
    """Balance subject families first, then maximize marginal property coverage."""
    if n is not None and (type(n) is not int or n <= 0):
        raise ValueError("n must be a positive integer")
    pool = sorted(cases, key=lambda c: c["id"])
    random.Random(seed).shuffle(pool)
    strata, seen = Counter(), Counter()
    chosen = []

    def score(c):
        # The shuffled order breaks ties independently of manifest order.
        return (-strata[c["stratum"]], sum(t not in seen for t in c["tags"]),
                sum(1 / (1 + seen[t]) for t in c["tags"]) / len(c["tags"]))

    while pool and (n is None or len(chosen) < n):
        item = max(pool, key=score)
        chosen.append(item)
        pool.remove(item)
        strata[item["stratum"]] += 1
        seen.update(item["tags"])
    return chosen


def sample(kind, n=None, seed=0, tags=()):
    required = set(tags) | set(SELECTORS.get(kind, ()))
    pool = [c for c in load() if required.issubset(c["tags"]) and (
        kind in SELECTORS or kind == c["type"] or kind in c.get("kinds", [])
        or (kind == "integrity" and "path" in c))]
    if kind == "meshstages":
        # The reconstruction conditioner consumes one mesh. Test clean source
        # geometry here so post-repair regressions are distinguishable.
        pool = [c for c in pool if not {"multiple", "defect"}.intersection(c["tags"])]
    if kind == "tile3d":
        # Treat the full raster as one tile, including odd and non-square sizes.
        pool = [dict(c, options=dict(tile_size=c["size"], tiles=[0])) for c in pool]
    if not pool:
        raise ValueError(f"No corpus cases for {kind} with tags {sorted(required)}")
    return select(pool, n, seed)


def digest(path):
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def media(case):
    relative = case["path"]
    path = root() / relative
    if not _relative(relative) or path.resolve() != path:
        raise ValueError(f"Unexpected link in {path}")
    return path


def verify(case, folder=None):
    path = media(case)
    folder = folder or path.parent
    expected = {path.name: case, **case.get("siblings", {})}
    # Extra frames would change a sequence even if every recorded file matched.
    for item in folder.rglob("*"):
        if item.is_symlink():
            raise ValueError(f"Unexpected link in {item}")
        if item.is_file():
            pin = expected.pop(item.relative_to(folder).as_posix(), None)
            if pin is None or digest(item) != {k: pin[k] for k in ("bytes", "sha256")}:
                raise ValueError(f"Unexpected or changed corpus input {item}")
    if expected:
        raise ValueError(f"Missing corpus input {folder / next(iter(expected))}. Run tools/dev/art-dev corpus build")
    return path


def build(download=False):
    cases = load()
    base = root()
    base.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(base).free < sum(c.get("bytes", 0) for c in cases) + 128 * 1024**2:
        raise OSError("Insufficient free space for corpus and scratch")
    created = 0
    for case in cases:
        if "path" not in case:
            continue
        path = base / case["path"]
        folder = path.parent
        if not folder.exists():
            import corpus_media
            media(case)  # reject a linked destination before writing
            folder.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=base) as tmp:
                out = Path(tmp) / "media"
                out.mkdir()
                corpus_media.generate(case, out / path.name, download)
                verify(case, out)
                try:
                    out.rename(folder)
                    created += 1
                except OSError:
                    if not folder.exists():
                        raise
        verify(case)
    return {"ok": True, "root": str(base), "created": created, "counts": Counter(c["type"] for c in cases)}


def stage(cases):
    """Make private copies for jobs whose path resolver is checkout-local."""
    temp = code_root / "data/artpipe/tmp"
    temp.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="corpus-", dir=temp))
    try:
        for case in cases:
            if "path" in case:
                path = verify(case)
                copy = dest / case["id"]
                copy.mkdir()
                for leaf in [path.name, *case.get("siblings", {})]:
                    (copy / leaf).parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(path.parent / leaf, copy / leaf)
                verify(case, copy)
                case["input"] = (copy / path.name).relative_to(code_root).as_posix()
    except Exception:
        shutil.rmtree(dest)
        raise
    return dest


def add_parser(sub):
    parser = sub.add_parser("corpus", help="build, sample and calibrate validation cases")
    commands = parser.add_subparsers(dest="action", required=True)
    make = commands.add_parser("build", help="build missing media and verify all pins")
    make.add_argument("--download", action="store_true", help="fetch missing pinned CC0 originals")
    for action in ("sample", "calibrate"):
        cmd = commands.add_parser(action)
        cmd.add_argument("kind")
        cmd.add_argument("--n", type=int, help="maximum cases (default all)")
        cmd.add_argument("--seed", type=int, default=0)
        cmd.add_argument("--tag", action="append", default=[], help="required property, repeat for AND")
        if action == "sample":
            cmd.add_argument("--stage", action="store_true", help="verify and copy into job-local scratch")


def command(args):
    if args.action == "build":
        return build(args.download)
    cases = sample(args.kind, args.n, args.seed, args.tag)
    result = {"ok": True, "kind": args.kind, "seed": args.seed, "root": str(root())}
    if args.action == "calibrate":
        import corpus_calibrate
        result.update(corpus_calibrate.run(args.kind, cases))
    else:
        if args.stage and any("path" in c for c in cases):
            result["stage"] = str(stage(cases))
        result["cases"] = cases
    return result
