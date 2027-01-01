"""Turn two meshes of the same parts into one light, textured GLB: weld, unwrap, bake and dress, on the processor.

    python finish.py SETTINGS.json --low LOW.glb --high HIGH.glb --out FOLDER [--size 2048] [--samples 4] [--mesh-only]

Both files hold the same node names; `inside/partkit.py` and `inside/quads.py` make them from one description. SETTINGS.json:
{"parts": {"case": {"kind": "paint", "color": "#5a6548"}, "screw_*": {"kind": "metal", "color": "#d8d4c4"}}}
The first name or pattern that fits a part counts. `inside/surfaces.py` lists kinds and their values. More settings: "cage" (mm between the
two meshes at most, .5), "gap" (texels between islands at size 2048), "sharp" (degrees from which an edge stays hard), "style" (a drawn look),
"pivot" {part: [x, y, z]}, "assembly" {"offset": {piece: x}, "place": [[piece, x, y, z, turn, sx, sy, sz], ...]} for an object of repeated pieces.
Set "separate_materials": true to keep a named material per source part using the same baked images.
Set "preserve_geometry": true to unwrap without simplifying fine geometry.
Set "preserve_normals": true as well to keep the shading of low.glb, such as that of a smooth wall with many small holes, instead of
weighting it by the size of the faces.
FOLDER gets model.glb, color.png, normal.png, orm.png and mesh.json with faces, islands and open edges of each part.
"""
import argparse
import fnmatch
import json
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

from workbench import closed, round_cache
from workbench.output_paths import empty_folder
from workbench.posed import Model

SETTINGS = {"name", "parts", "size", "samples", "cage", "gap", "sharp", "chart", "style", "pivot", "assembly", "bake",
            "separate_materials", "preserve_geometry", "preserve_normals"}
MAPS = ("color.png", "normal.png", "orm.png")


def finish(settings, low, high, out, *, seconds=3000, memory=7000, threads=4):
    low, high, out = Path(low), Path(high), Path(out)
    unknown = set(settings) - SETTINGS
    if unknown:
        raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
    names = [set(Model(path).parts) for path in (low, high)]
    if names[0] != names[1]:
        raise ValueError(f"the two meshes do not have the same parts: {', '.join(sorted(names[0] ^ names[1]))}")
    bare = [n for n in sorted(names[0]) if not any(fnmatch.fnmatch(n, p) for p in settings.get("parts", {}))]
    if bare:
        raise ValueError(f"no surface is given for: {', '.join(bare)}")
    empty_folder(out)
    shutil.copyfile(low, out / "low.glb")
    shutil.copyfile(high, out / "high.glb")
    options = json.dumps(settings, indent=1)  # Part patterns are first match, including their order.
    (out / "finish.json").write_text(options)
    cache, token = round_cache.content_key("bake", {"low": out / "low.glb", "high": out / "high.glb"},
                                           ("finishing.py", "surfaces.py", "job_paths.py"), options, threads)
    names = ["model.glb", "mesh.json", closed.LOG]
    if settings.get("bake", True):
        names.extend(MAPS)
    outputs = {name: out / name for name in names}
    with round_cache.locked(cache, token) as cache:
        if cache is not None and round_cache.restore(cache, token, outputs):
            done = {"seconds": 0., "peak_mib": 0}
        else:
            done = closed.run("blender", closed.INSIDE / "finishing.py", out, seconds=seconds, memory=memory, threads=threads)
            if not done["ok"]:
                raise ValueError(done["error"]["what"] or done["error"]["text"])
            if cache is not None and all(path.is_file() for path in outputs.values()):
                round_cache.publish(cache, token, outputs)
    found = re.findall(r"^\[\d+ s\] result (.+)$", (out / closed.LOG).read_text(errors="replace"), re.M)
    protection = {"protection": closed.WINDOWS_PROTECTION} if sys.platform == "win32" else {}
    return {"model": str(out / "model.glb"), **json.loads(found[-1]), "seconds": done["seconds"], "peak_mib": done["peak_mib"], **protection}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("settings", type=Path)
    for name in ("low", "high", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--size", type=int)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mesh-only", action="store_true", help="no textures: look at mesh and unwrap first")
    args = parser.parse_args(argv)
    try:
        settings = json.loads(args.settings.read_text())
        settings.update({k: v for k in ("size", "samples") if (v := getattr(args, k))}, **({"bake": False} if args.mesh_only else {}))
        result = {"ok": True, **finish(settings, args.low, args.high, args.out, threads=args.threads)}
    except (ValueError, OSError) as e:
        result = {"ok": False, "error": str(e)}
        if sys.platform == "win32":
            result["protection"] = closed.WINDOWS_PROTECTION
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
