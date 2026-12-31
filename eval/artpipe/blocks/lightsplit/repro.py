"""Dev-only: which liked Civitai images our `./art` 2D workflows can reproduce, the recipe for each, and the
reproduction run and its SigLIP similarity (the civgaps tooling: `gap_repro` prompt cleaning, `gap_embed`).

An image is reproducible when its metadata carries a prompt, a seed, a sampler that maps to a ComfyUI
sampler, and a size, and its base-model family has an installed `./art` engine of the same family
(`FAMILIES`). Distilled families (Lightning, Turbo, Hyper, LCM) are out: their few-step recipes need their own
checkpoints. Families with no same-family engine installed (Flux.1, Pony, SD 1.5, Krea, closed models) are out
and counted. LoRAs are optional: they are recorded by name, not applied. Prompts that foreground the body are
out (the `gap_repro` rule). The original seed is used; A1111/Forge noise differs from ComfyUI by design, so a
seed matches only ComfyUI-made originals.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess

# Civitai base model -> (art engine, sdxl model profile or None). Same family only.
FAMILIES = {
    "SDXL 1.0": ("sdxl", None),
    "Illustrious": ("sdxl", "illustrious-xl-v11"),
    "NoobAI": ("sdxl", "noobai-xl-v11"),
    "ZImageTurbo": ("zimage", None),
    "ZImageBase": ("zimage", None),
    "Anima": ("anime", None),
    "Flux.2 Klein 9B": ("klein", None),
    "Flux.2 Klein 4B": ("klein", None),
}
SAMPLER_ENGINES = ("sdxl", "anime", "zimage")   # engines whose step takes sampler/scheduler (klein rejects them)
MAX_PIXELS = 1.6e6                               # larger metadata sizes are scaled down at their aspect
ENGINE_LICENCE = {"sdxl": "CreativeML Open RAIL++-M", "zimage": "apache-2.0", "klein": "apache-2.0",
                  "anime": "circlestone-labs-non-commercial-license (non-commercial, non-production only)"}


def _sampler(meta):
    import civitai_survey
    import gap_repro

    samp, sched = civitai_survey.normalize_sampler_scheduler(meta.get("sampler"),
                                                             meta.get("scheduler") or meta.get("Schedule type"))
    if samp and samp not in gap_repro.VALID_SAMPLERS and "_" in samp:
        head, tail = samp.rsplit("_", 1)        # ComfyUI-style "er_sde_simple", "euler_beta"
        if head in gap_repro.VALID_SAMPLERS and tail in gap_repro.VALID_SCHEDULERS:
            samp, sched = head, tail
    if samp not in gap_repro.VALID_SAMPLERS:
        return None, None
    return samp, sched if sched in gap_repro.VALID_SCHEDULERS else "normal"


def _size(row):
    meta = row.get("meta") or {}
    m = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", str(meta.get("Size") or ""))
    w, h = (int(m[1]), int(m[2])) if m else (row.get("width"), row.get("height"))
    if not w or not h:
        return None
    s = min(1.0, math.sqrt(MAX_PIXELS / (w * h)))
    return [max(512, int(round(w * s / 16)) * 16), max(512, int(round(h * s / 16)) * 16)]


def recipe(row):
    """(recipe dict, None) when reproducible, else (None, reason)."""
    import gap_repro

    meta = row.get("meta") or {}
    fam = row.get("base_model") or ""
    if fam not in FAMILIES:
        return None, "family_distilled" if fam in gap_repro.DISTILLED else "family_not_installed"
    engine, model = FAMILIES[fam]
    prompt = row.get("prompt") or meta.get("prompt") or ""
    seed = meta.get("seed")
    if not isinstance(seed, int) or seed < 0:
        return None, "no_seed"
    samp, sched = _sampler(meta)
    if not samp:
        return None, "no_sampler"
    size = _size(row)
    if not size:
        return None, "no_size"
    if gap_repro._BODY.search(prompt):
        return None, "body_prompt"
    keep = engine in ("sdxl", "anime")
    text = gap_repro.clean_prompt(prompt, keep)
    if len(text) < 8:
        return None, "no_prompt"
    step = {"kind": "image", "id": f"r{row['id']}", "engine": engine, "prompt": text, "seed": seed % (2 ** 63),
            "size": size}
    if model:
        step["model"] = model
    neg = row.get("negative") or meta.get("negativePrompt") or ""
    if neg and engine in ("sdxl", "anime"):
        step["negative"] = gap_repro.clean_prompt(neg, True)
    if engine in SAMPLER_ENGINES:
        step["sampler"], step["scheduler"] = samp, sched
    steps, cfg = meta.get("steps"), meta.get("cfgScale")
    if engine in ("sdxl", "anime"):
        if isinstance(steps, (int, float)) and 12 <= steps <= 60:
            step["steps"] = int(steps)
        if isinstance(cfg, (int, float)) and 2.5 <= cfg <= 14:
            step["cfg"] = float(cfg)
        clip = meta.get("clipSkip") or meta.get("Clip skip")
        if engine == "sdxl" and isinstance(clip, int) and 1 <= clip <= 2:
            step["clip_skip"] = clip
    elif engine == "zimage":
        if isinstance(steps, (int, float)) and 4 <= steps <= 20:
            step["steps"] = int(steps)
        if isinstance(cfg, (int, float)) and 1 <= cfg <= 3:
            step["cfg"] = float(cfg)
    loras = [{"name": r.get("name"), "weight": r.get("weight")} for r in (meta.get("resources") or [])
             if str(r.get("type", "")).lower() in ("lora", "lycoris", "locon")]
    loras += [{"name": r.get("modelVersionName"), "version_id": r.get("modelVersionId"), "weight": r.get("weight")}
              for r in (meta.get("civitaiResources") or []) if str(r.get("type", "")).lower() == "lora"
              and not loras]
    return {"family": fam, "engine": engine, "model": model, "licence": ENGINE_LICENCE[engine],
            "original": {"sampler": meta.get("sampler"), "scheduler": meta.get("scheduler"), "steps": steps,
                         "cfg": cfg, "seed": seed, "size": meta.get("Size") or f"{row.get('width')}x{row.get('height')}"},
            "loras_not_applied": loras, "step": step}, None


def run(picks, *, launcher, code_root, name, priority=1, manifest=None):
    """Plan and run one `./art` job with every pick's step; {image id: render path or error}. With `manifest`,
    read the renders of an earlier run of the same steps instead."""
    steps = [p["recipe"]["step"] for p in picks if p.get("recipe")]
    out = {}
    if not steps:
        return out
    if manifest:
        return renders(Path(manifest), steps)
    return run_steps(steps, launcher=launcher, code_root=code_root, name=name, priority=priority)


FLAT_PROMPT = ("Redraw this exact picture as flat colours only: remove all lighting, shading, shadows, highlights, "
               "reflections and glow, keep every shape, outline, pattern and colour identity in the same place.")


def flat_steps(images):
    """Klein edit steps asking for a flat-colour version of each (id, path, (w, h)) image (the `albedo_image` A/B)."""
    return [{"kind": "image", "id": f"f{i}", "engine": "klein", "input": str(path), "prompt": FLAT_PROMPT,
             "seed": 17, "size": [max(512, round(w / 16) * 16), max(512, round(h / 16) * 16)]}
            for i, path, (w, h) in images]


def run_steps(steps, *, launcher, code_root, name, priority=1):
    """Plan and run one `./art` job; {step id without its one-letter prefix: render or error}."""
    body = json.dumps({"seed": 17, "steps": steps})
    p = subprocess.run([launcher, "plan", body, "--save", name], cwd=code_root, capture_output=True, text=True)
    if '"ok":true' not in p.stdout[:40]:
        return {s["id"][1:]: {"error": "plan: " + (p.stdout or p.stderr)[:400]} for s in steps}
    job = json.loads(p.stdout).get("saved") or f"data/artpipe/jobs/{name}.json"
    q = subprocess.run([launcher, "run", job, "--priority", str(priority)], cwd=code_root, capture_output=True,
                       text=True)
    try:
        doc = json.loads(q.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        doc = {}
    manifest = doc.get("manifest") or doc.get("run")
    if not manifest:
        return {s["id"][1:]: {"error": f"run rc={q.returncode}: {(q.stdout or q.stderr)[-400:]}"} for s in steps}
    import paths
    man = Path(manifest)
    for base in (Path(code_root), paths.runtime_home):
        if not man.is_absolute() and (base / manifest).is_file():
            man = base / manifest
            break
    return renders(man, steps)


def renders(man, steps):
    """{image id: render or error} for `steps` from one run manifest."""
    man = Path(man)
    out = {s["id"][1:]: {"error": "step not in the run", "manifest": str(man)} for s in steps}
    mdoc = json.loads(man.read_text())
    for st in mdoc.get("steps", []):
        sid = str(st.get("id", ""))
        if sid[1:] not in out:
            continue
        png = man.parent / sid / "pass-01.png"
        if st.get("state") == "ok" and png.is_file():
            out[sid[1:]] = {"render": str(png), "manifest": str(man), "seconds": st.get("seconds")}
        else:
            out[sid[1:]] = {"error": str(st.get("error") or st.get("state"))[:300], "manifest": str(man)}
    return out


def similarity(pairs):
    """SigLIP cosine similarity of each (original, render) pair (civgaps measure; median 0.806 over 200)."""
    if not pairs:
        return []
    paths_ = [str(p) for pair in pairs for p in pair]
    try:
        import torch  # noqa: F401
    except ImportError:     # embed in the ML interpreter instead
        import os
        import sys
        python = os.environ.get("ARTPIPE_ML_PYTHON") or sys.executable
        code = ("import json,sys; sys.path.insert(0, sys.argv[1]); import gap_embed; from pathlib import Path; "
                "e = gap_embed.embed_images([Path(p) for p in sys.argv[2:]], gpu=False, threads=8); "
                "print(json.dumps([float(e[2*i] @ e[2*i+1]) for i in range(len(e)//2)]))")
        here = str(Path(__file__).resolve().parents[4] / "tools/artpipe")
        p = subprocess.run([python, "-c", code, here, *paths_], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(f"siglip embed failed: {p.stderr[-400:]}")
        return json.loads(p.stdout.strip().splitlines()[-1])
    import gap_embed
    e = gap_embed.embed_images([Path(p) for p in paths_], gpu=False, threads=8)
    return [float(e[2 * i] @ e[2 * i + 1]) for i in range(len(pairs))]


_STYLE = re.compile(r"\b(paint\w*|oil|watercolou?r|ink|sketch|illustrat\w*|anime|manga|cel|comic|photo\w*|cinematic|"
                    r"render\w*|3d|digital|art|style|medium|palette|colou?rs?|tones?|lighting|light|atmosphere|mood|"
                    r"texture\w*|grain|papercraft|paper|monochrome|two-tone|theme|vaporwave|neon|baroque|realistic)\b",
                    re.I)


def style_words(prompt, limit=240):
    """The prompt's medium and style phrases (comma or sentence pieces naming a medium, palette or lighting)."""
    keep = []
    for piece in re.split(r"[,.;:\n()]", prompt):
        words = piece.split()
        for k, w in enumerate(words):        # each style word with the word before it ("oil painting")
            if _STYLE.fullmatch(w.strip("'\"-")):
                phrase = " ".join(words[max(0, k - 1):k + 1])
                if phrase.lower() not in (x.lower() for x in keep):
                    keep.append(phrase)
    keep = [x for x in keep if not any(x != y and x.lower() in y.lower() for y in keep)]
    return ", ".join(keep)[:limit]


def fill_recipe(rec, engine="shared"):
    """(layer_fill_model recipe, note) for the hidden fill of a pick: the shared fill with FLUX.2 Klein. The pick's own
    settings go along as a record; they do not steer it."""
    if not rec or engine == "cpu":
        return None, "CPU fill baseline"
    st = rec["step"]
    # The background layer gets the picture's style only: the full prompt names the subject.
    style = style_words(st["prompt"]) or "same medium, colours and lighting as the picture"
    back = f"empty background scenery, no person, no face, no new objects, {style}"
    out = {"engine": "shared", "prompt": {"background": back, "*": st["prompt"]}, "seed": st["seed"],
           "image_engine": rec["engine"], "size": st["size"]}
    if rec["engine"] == "sdxl":
        out |= {k: st[k] for k in ("model", "negative", "cfg", "steps", "sampler", "scheduler") if st.get(k) is not None}
    return out, f"shared fill with FLUX.2 Klein; the picture itself came from {rec['engine']}"
