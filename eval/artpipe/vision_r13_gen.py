"""Round 13 phase B: generative variants from each image's locked recipe.

``jobs`` writes one artpipe job with four small changes per image:
  g_seed    same prompt and size, seed + 1000
  g_prompt  same seed and size, a short neutral phrase appended to the prompt
  g_size    same seed and prompt, height 64 px shorter (width kept)
  g_i2i     SDXL img2img of the original at denoise 0.3 (Klein has no img2img)

``collect`` maps the finished run's outputs to variant rows. Whether the flaw
survived is recorded afterwards by viewing (``verdicts`` file).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

PROMPT_TAIL = " Clean, detailed finish."
SEED_STEP = 1000
SIZE_STEP = 64
I2I_DENOISE = 0.3
KINDS = ("g_seed", "g_prompt", "g_size", "g_i2i")


def _size(step: dict) -> tuple[int, int]:
    if step.get("size"):
        return int(step["size"][0]), int(step["size"][1])
    return int(step.get("width", 1024)), int(step.get("height", 1024))


def _base(step: dict) -> dict:
    keep = {k: v for k, v in step.items() if k not in ("id", "size", "width", "height", "use_tuned_profile")}
    keep["kind"] = "image"
    return keep


def gen_steps(item: dict, home_rel: str) -> list[dict]:
    """Return four job steps for one set item; ``home_rel`` is the original image path relative to home."""
    js = item["recipe"]["job_step"]
    w, h = _size(js)
    seed = int(js.get("seed", item["recipe"].get("seed", 17)))
    base = _base(js)
    base.pop("seed", None)
    out = []
    out.append({**base, "id": f"{item['id']}__g_seed", "width": w, "height": h, "seed": seed + SEED_STEP})
    out.append({**base, "id": f"{item['id']}__g_prompt", "width": w, "height": h, "seed": seed,
                "prompt": js["prompt"].rstrip() + PROMPT_TAIL})
    out.append({**base, "id": f"{item['id']}__g_size", "width": w, "height": h - SIZE_STEP, "seed": seed})
    out.append({"id": f"{item['id']}__g_i2i", "kind": "repair", "mode": "img2img", "denoise": I2I_DENOISE,
                "input": home_rel, "prompt": js["prompt"], "seed": seed})
    for s in out:
        if s["kind"] == "image" and s.get("engine") != "sdxl":
            s["use_tuned_profile"] = False
    return out


def jobs(set_path: Path, home: Path, items: list[str] | None) -> dict:
    rows = json.loads(set_path.read_text())
    steps = []
    for it in rows:
        if items and it["id"] not in items:
            continue
        rel = str(Path(it["path"]).resolve().relative_to(home.resolve()))
        steps.extend(gen_steps(it, rel))
    return {"steps": steps}


I2I_FILE = "sde_40_101.png"     # the low-denoise img2img variant: Klein SDEdit at 0.4, seed 101 (phase B2 output)


def all_dirs(manifests: str) -> dict[str, Path]:
    """ITEM -> output folder of its combined step, over one or more runs (comma-separated manifests; later runs win)"""
    out = {}
    for m in manifests.split(","):
        for d in sorted(Path(m).parent.glob("*__all")):
            if (d / "g_seed.png").exists() or (d / "sde_40_101.png").exists():
                out[d.name[: -len("__all")]] = d
    return out


def collect(set_path: Path, manifest: str) -> list[dict]:
    """variant rows from finished combined runs (steps ITEM__all with g_seed/g_prompt/g_size.png and the SDEdit outputs)"""
    rows = {r["id"]: r for r in json.loads(set_path.read_text())}
    out = []
    for item, d in sorted(all_dirs(str(manifest)).items()):
        if item not in rows:
            continue
        for kind, name in (("g_seed", "g_seed.png"), ("g_prompt", "g_prompt.png"), ("g_size", "g_size.png"), ("g_i2i", I2I_FILE)):
            if (d / name).exists():
                out.append({"item": item, "variant": kind, "kind": "generative", "path": str(d / name), "region": [0, 0, 1, 1], "mirror": False})
    return out


def _descendants(g: dict, roots: set[str]) -> set[str]:
    out = set(roots)
    changed = True
    while changed:
        changed = False
        for k, v in g.items():
            if k in out:
                continue
            if any(isinstance(x, list) and str(x[0]) in out for x in v["inputs"].values()):
                out.add(k); changed = True
    return out


def _ancestors(g: dict, leaves: set[str]) -> set[str]:
    out, stack = set(), list(leaves)
    while stack:
        k = stack.pop()
        if k in out:
            continue
        out.add(k)
        stack += [str(x[0]) for x in g[k]["inputs"].values() if isinstance(x, list)]
    return out


def positive_node(g: dict) -> str:
    for v in g.values():
        if v["class_type"] in ("CFGGuider", "KSampler", "KSamplerAdvanced"):
            src = str(v["inputs"]["positive"][0])
            while g[src]["class_type"] != "CLIPTextEncode":     # e.g. ReferenceLatent wraps the text conditioning
                src = str(g[src]["inputs"]["conditioning"][0])
            return src
    raise ValueError("no positive conditioning")


def variant_graph(g: dict, prefix: str) -> tuple[dict, dict]:
    """three branches (g_seed, g_prompt, g_size) of a saved API graph; returns (graph, save map)."""
    g = json.loads(json.dumps(g))
    saves = [k for k, v in g.items() if v["class_type"] == "SaveImage"]
    if len(saves) != 1:
        raise ValueError("expected one SaveImage")
    save0 = saves[0]
    seed_nodes = {k for k, v in g.items() if "noise_seed" in v["inputs"] or (v["class_type"].startswith("KSampler") and "seed" in v["inputs"])}
    size_nodes = {k for k, v in g.items() if "width" in v["inputs"] and "height" in v["inputs"] and not isinstance(v["inputs"]["height"], list)}
    changes = {"g_seed": seed_nodes, "g_prompt": {positive_node(g)}, "g_size": size_nodes}
    out = {k: v for k, v in g.items() if k != save0}
    save = {}
    for name, roots in changes.items():
        dup = _descendants(g, roots)
        ren = {k: f"{k}_{name}" for k in dup}
        for k in dup:
            node = json.loads(json.dumps(g[k]))
            for f, x in node["inputs"].items():
                if isinstance(x, list) and str(x[0]) in ren:
                    node["inputs"][f] = [ren[str(x[0])], x[1]]
            if k in roots and name == "g_seed":
                f = "noise_seed" if "noise_seed" in node["inputs"] else "seed"
                node["inputs"][f] = int(node["inputs"][f]) + SEED_STEP
            if k in roots and name == "g_prompt":
                node["inputs"]["text"] = node["inputs"]["text"].rstrip() + PROMPT_TAIL
            if k in roots and name == "g_size":
                node["inputs"]["height"] = int(node["inputs"]["height"]) - SIZE_STEP
            if k == save0:
                node["inputs"]["filename_prefix"] = f"{prefix}/{name}"
                save[f"{name}.png"] = ren[k]
            out[ren[k]] = node
    keep = _ancestors(out, set(save.values()))
    return {k: v for k, v in out.items() if k in keep}, save


def graph_jobs(rows: list[dict], home: Path, out: Path) -> dict:
    steps = []
    for e in rows:
        src = Path(e["path"]).with_name("pass-01.api.json")
        g, save = variant_graph(json.loads(src.read_text()), f"r13gen/{e['id']}")
        d = out / e["id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "graph.api.json").write_text(json.dumps(g, indent=1))
        rel = lambda p: str(Path(p).resolve().relative_to(home.resolve()))  # noqa: E731
        loads = sorted((k for k, v in g.items() if v["class_type"] == "LoadImage"), key=lambda k: (len(k), k))
        refs = [r if Path(r).is_absolute() else str(home / r) for r in e["recipe"]["job_step"].get("references", [])]
        if len(loads) != len(refs):
            raise ValueError(f"{e['id']}: {len(loads)} LoadImage nodes, {len(refs)} references")
        step = {"id": f"{e['id']}__gen", "kind": "comfygraph", "graph": rel(d / "graph.api.json"), "save": save}
        if refs:
            step["files"] = [rel(r) for r in refs]
            step["set"] = {f"{k}.image": {"file": i} for i, k in enumerate(loads)}
        steps.append(step)
    return {"steps": steps}


def combine(gen_step: dict, maps_step: dict, home: Path, out: Path) -> dict:
    """one comfygraph step from a generative-variant step and a phase B2 maps step: maps nodes get an "m" prefix, and
    their loaders reuse the generative graph's loaders when they load the same files."""
    gg = json.loads((home / gen_step["graph"]).read_text())
    mg = json.loads((home / maps_step["graph"]).read_text())
    sig = lambda v: (v["class_type"], json.dumps(v["inputs"], sort_keys=True))  # noqa: E731
    shared = {sig(v): k for k, v in gg.items() if v["class_type"].endswith("Loader")}
    ren = {k: shared.get(sig(v), "m" + k) if v["class_type"].endswith("Loader") else "m" + k for k, v in mg.items()}
    g = dict(gg)
    for k, v in mg.items():
        if ren[k] in gg:
            continue
        node = json.loads(json.dumps(v))
        for f, x in node["inputs"].items():
            if isinstance(x, list):
                node["inputs"][f] = [ren[str(x[0])], x[1]]
        g[ren[k]] = node
    files = list(gen_step.get("files", []))
    sets = dict(gen_step.get("set", {}))
    for key, val in maps_step.get("set", {}).items():
        node, _, field = key.partition(".")
        sets[f"{ren[node]}.{field}"] = {"file": len(files) + val["file"]}
    files += maps_step.get("files", [])
    save = dict(gen_step["save"])
    save.update({name: ren[n] for name, n in maps_step["save"].items()})
    item = gen_step["id"].rsplit("__", 1)[0]
    d = out / item
    d.mkdir(parents=True, exist_ok=True)
    (d / "combined.api.json").write_text(json.dumps(g, indent=1))
    step = {"id": f"{item}__all", "kind": "comfygraph", "graph": str((d / "combined.api.json").resolve().relative_to(home.resolve())), "save": save}
    if files:
        step["files"] = files
        step["set"] = sets
    return step


def sheet(item: dict, variants: list[dict], out: Path, height: int = 640) -> Path:
    """Original (flaw boxes in red, numbered) beside each generative variant, for viewing."""
    from PIL import Image, ImageDraw

    panels = []
    for label, path, boxes in [("orig", item["path"], [f["region"] for f in item.get("flaws", [])])] + [
            (v["variant"], v["path"], []) for v in variants]:
        im = Image.open(path).convert("RGB")
        im = im.resize((round(im.width * height / im.height), height))
        d = ImageDraw.Draw(im)
        for k, b in enumerate(boxes):
            r = [b[0] * im.width, b[1] * im.height, b[2] * im.width, b[3] * im.height]
            d.rectangle(r, outline=(255, 0, 0), width=3)
            d.text((r[0] + 3, r[1] + 2), str(k), fill=(255, 0, 0))
        d.rectangle([0, 0, 90, 16], fill=(0, 0, 0))
        d.text((3, 2), label, fill=(255, 255, 255))
        panels.append(im)
    zooms = []
    for fl in item.get("flaws", []):          # second row: each variant cropped to the (padded) flaw region of the original
        b = fl["region"]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        s = min(1.0, max(b[2] - b[0], b[3] - b[1]) * 1.6 + 0.08)
        cx, cy = min(max(cx, s / 2), 1 - s / 2), min(max(cy, s / 2), 1 - s / 2)
        for path in [item["path"]] + [v["path"] for v in variants]:
            im = Image.open(path).convert("RGB")
            box = (int((cx - s / 2) * im.width), int((cy - s / 2) * im.height), int((cx + s / 2) * im.width), int((cy + s / 2) * im.height))
            zooms.append(im.crop(box).resize((height // 2 * (box[2] - box[0]) // max(1, box[3] - box[1]), height // 2)))
    rows = 1 + (len(zooms) + len(panels) - 1) // len(panels) if zooms else 1
    width = max(sum(p.width for p in panels) + 8 * (len(panels) - 1), 1)
    canvas = Image.new("RGB", (width, height + (rows - 1) * (height // 2 + 8)), (40, 40, 40))
    x = 0
    for p in panels:
        canvas.paste(p, (x, 0))
        x += p.width + 8
    for k, z in enumerate(zooms):
        r, c = divmod(k, len(panels))
        canvas.paste(z, (c * (width // len(panels)), height + 8 + r * (height // 2 + 8)))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jobs")
    j.add_argument("--set", required=True, type=Path)
    j.add_argument("--home", required=True, type=Path)
    j.add_argument("--items", default="")
    j.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("collect")
    c.add_argument("--set", required=True, type=Path)
    c.add_argument("--manifest", required=True, help="one or more run manifests, comma separated")
    c.add_argument("--out", required=True, type=Path)
    gj = sub.add_parser("graphs")
    gj.add_argument("--set", required=True, type=Path)
    gj.add_argument("--home", required=True, type=Path)
    gj.add_argument("--out", required=True, type=Path)
    gj.add_argument("--job", required=True, type=Path)
    cb = sub.add_parser("combine")
    cb.add_argument("--gen-job", required=True, type=Path)
    cb.add_argument("--maps-job", required=True, type=Path)
    cb.add_argument("--home", required=True, type=Path)
    cb.add_argument("--out", required=True, type=Path)
    cb.add_argument("--job", required=True, type=Path)
    s = sub.add_parser("sheets")
    s.add_argument("--set", required=True, type=Path)
    s.add_argument("--variants", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "combine":
        gs = {s["id"].rsplit("__", 1)[0]: s for s in json.loads(a.gen_job.read_text())["steps"]}
        ms = {s["id"].rsplit("__", 1)[0]: s for s in json.loads(a.maps_job.read_text())["steps"]}
        job = {"steps": [combine(gs[i], ms[i], a.home, a.out) for i in gs if i in ms]}
        a.job.write_text(json.dumps(job, indent=1))
        print(json.dumps({"steps": len(job["steps"]), "job": str(a.job)}))
    elif a.cmd == "graphs":
        import vision_r13 as V
        job = graph_jobs(V.load_set(a.set), a.home, a.out)
        a.job.write_text(json.dumps(job, indent=1))
        print(json.dumps({"steps": len(job["steps"]), "job": str(a.job)}))
    elif a.cmd == "sheets":
        rows = json.loads(a.set.read_text())
        var = json.loads(a.variants.read_text())
        n = 0
        for it in rows:
            vs = sorted((v for v in var if v["item"] == it["id"]), key=lambda v: KINDS.index(v["variant"]))
            if vs:
                sheet(it, vs, a.out / f"{it['id']}.png")
                n += 1
        print(json.dumps({"sheets": n, "out": str(a.out)}))
    elif a.cmd == "jobs":
        job = jobs(a.set, a.home, [x for x in a.items.split(",") if x] or None)
        a.out.write_text(json.dumps(job, indent=1))
        print(json.dumps({"steps": len(job["steps"]), "out": str(a.out)}))
    else:
        rows = collect(a.set, a.manifest)
        a.out.write_text(json.dumps(rows, indent=1))
        print(json.dumps({"variants": len(rows), "out": str(a.out)}))


if __name__ == "__main__":
    main()
