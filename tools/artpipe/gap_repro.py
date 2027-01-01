"""Reproduction sample for the gap corpus: pick ~200 corpus images, plan `./art` image jobs from their prompts, score the renders.

    python gap_repro.py sample [--n 200]      # repro_sample.json: stratified by cluster, weighted by popularity
    python gap_repro.py plan   [--chunk 20]   # repro_jobs/jobN.json (job files for `./art plan/run`) + repro_plan.json
    python gap_repro.py score  --runs DIR     # repro_scores.json: similarity of our render to the original

The engine is our closest one for the image's base model; settings follow the image's own metadata where the engine accepts
them. Seeds are fixed (17): no attempt is made to match the original noise (A1111/Forge/ComfyUI seeds differ by design).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

import gap_embed
import paths

SEED = 17
# Families whose recipes assume a distilled or few-step checkpoint (Lightning, Turbo, Hyper, LCM): the steps, CFG and sampler of such an
# image do not carry to our full-step checkpoints, so those render with the engine's defaults.
DISTILLED = {"SDXL Lightning", "SDXL Hyper", "SDXL Turbo", "SDXL 1.0 LCM", "SD 1.5 Hyper", "SD 1.5 LCM", "SD 3.5 Large Turbo"}
SDXL_FAMILY = {"Pony", "Pony V7", "SD 1.5", "SD 1.5 Hyper", "SD 1.5 LCM", "SD 1.4", "SDXL 1.0", "SDXL Lightning", "SDXL Hyper",
               "SDXL Turbo", "SDXL 1.0 LCM", "SDXL 0.9", "Playground v2", "Kolors", "Stable Cascade", "SD 3", "SD 3.5",
               "SD 3.5 Large", "SD 3.5 Medium", "SD 2.0", "SD 2.1"}
VALID_SAMPLERS = {"euler", "euler_cfg_pp", "euler_ancestral", "euler_ancestral_cfg_pp", "heun", "heunpp2", "dpm_2", "dpm_2_ancestral",
                  "lms", "dpm_fast", "dpm_adaptive", "dpmpp_2s_ancestral", "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m", "dpmpp_2m_cfg_pp",
                  "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu", "ddpm", "lcm", "ipndm", "ipndm_v", "deis",
                  "res_multistep", "gradient_estimation", "er_sde", "seeds_2", "seeds_3", "ddim", "uni_pc", "uni_pc_bh2"}
VALID_SCHEDULERS = {"simple", "sgm_uniform", "karras", "exponential", "ddim_uniform", "beta", "normal", "linear_quadratic", "kl_optimal"}
_LORA = re.compile(r"<(?:lora|lyco|hypernet):[^>]*>", re.I)
_EMPH = re.compile(r"\(([^():]+?)(?::[0-9.]+)?\)")
_SCORE = re.compile(r"\b(score_\d(_up)?|source_(anime|pony|furry|cartoon)|rating_\w+)\b,?\s*", re.I)
_PHOTO = re.compile(r"\b(photo|photograph|raw photo|dslr|35mm|film grain|photorealistic|realistic|cinematic)\b", re.I)
# Trial renders stay clothed and non-explicit: prompts that foreground the body are not rendered.
_BODY = re.compile(r"\b(breasts?|boobs?|cleavage|panties|underwear|bra|bikini|swimsuit|swimwear|sexy|seductive|thong|"
                   r"bare (?:shoulders|legs|back)|see-through|sheer|topless|crop top|midriff|garter|stockings|thighs?|buttocks?|ass|"
                   r"navel|belly|nipple|lap|bondage|latex|leotard|bodysuit|micro|skimpy|revealing)\b", re.I)
_TAGS = re.compile(r"\b(1girl|1boy|2girls|solo|absurdres|masterpiece|best quality|looking at viewer|score_\d|newest|very aesthetic)\b", re.I)


def clean_prompt(p: str, keep_emphasis: bool) -> str:
    p = _LORA.sub(" ", p)
    p = re.sub(r"\bBREAK\b", ",", p)
    p = _SCORE.sub("", p)
    if not keep_emphasis:
        for _ in range(3):
            p = _EMPH.sub(r"\1", p)
    p = re.sub(r"\s+", " ", p).strip(" ,")
    return p[:1500]


def bucket(w: int, h: int, mp: float = 1.0, step: int = 64) -> list[int]:
    """Nearest size of about `mp` megapixels at the original's aspect, on a `step` grid (within 0.5 to 2.0 aspect extremes)."""
    ar = max(0.4, min(2.5, w / h))
    ww = math.sqrt(mp * 1024 * 1024 * ar)
    hh = ww / ar
    return [max(512, int(round(ww / step)) * step), max(512, int(round(hh / step)) * step)]


def choose_engine(row: dict) -> tuple[str, str | None]:
    bm = row.get("base_model") or ""
    prompt = row["prompt"]
    if bm == "Anima":
        return "anime", None
    if bm in ("ZImageTurbo", "ZImageBase"):
        return "zimage", None
    if bm == "NoobAI":
        return "sdxl", "noobai-xl-v11"
    if bm == "Illustrious":
        return "sdxl", "illustrious-xl-v11"
    if bm in SDXL_FAMILY:
        tagged = len(_TAGS.findall(prompt)) >= 1
        if _PHOTO.search(prompt) and not tagged:
            return "sdxl", None
        return ("sdxl", "illustrious-xl-v11") if tagged else ("sdxl", None)
    return "klein", None


def step_for(row: dict) -> dict | None:
    from civitai_survey import normalize_sampler_scheduler
    engine, model = choose_engine(row)
    meta = row["meta"]
    w, h = row.get("width") or 1024, row.get("height") or 1024
    size = bucket(w, h)
    s: dict = {"kind": "image", "id": f"r{row['id']}", "seed": SEED, "size": size}
    if engine == "klein":
        s["prompt"] = clean_prompt(row["prompt"], False)
        s["engine"] = "klein"
    elif engine == "zimage":
        s["prompt"] = clean_prompt(row["prompt"], False)
        s["engine"] = "zimage"
    elif engine == "anime":
        s["prompt"] = clean_prompt(row["prompt"], True)
        s["engine"] = "anime"
        if row["negative"]:
            s["negative"] = clean_prompt(row["negative"], True)
    else:
        s["engine"] = "sdxl"
        if model:
            s["model"] = model
        s["prompt"] = clean_prompt(row["prompt"], True)
        neg = clean_prompt(row["negative"], True) if row["negative"] else ""
        if neg:
            s["negative"] = neg
        steps = meta.get("steps")
        cfg = meta.get("cfgScale")
        # Distilled / few-step recipes (Lightning, Turbo, Hyper, LCM) only work on their own checkpoints: use engine defaults.
        few_step = (row.get("base_model") in DISTILLED
                    or (isinstance(cfg, (int, float)) and cfg < 2.5)
                    or (isinstance(steps, (int, float)) and steps < 12))
        if isinstance(steps, (int, float)) and 12 <= steps <= 60 and not few_step:
            s["steps"] = int(steps)
        if isinstance(cfg, (int, float)) and 2.5 <= cfg <= 14 and not few_step:
            s["cfg"] = float(cfg)
        samp, sched = normalize_sampler_scheduler(meta.get("sampler"), meta.get("scheduler") or meta.get("Schedule type"))
        # Only names the ComfyUI KSampler accepts; a metadata name outside the list falls back to the engine default.
        if samp in VALID_SAMPLERS and not few_step:
            s["sampler"] = samp
            s["scheduler"] = sched if sched in VALID_SCHEDULERS else "karras"
        clip = meta.get("clipSkip") or meta.get("Clip skip")
        if isinstance(clip, int) and 1 <= clip <= 2:
            s["clip_skip"] = clip
    if len(s["prompt"]) < 8 or _BODY.search(row["prompt"]):
        return None
    return s


def cmd_sample(root: Path, n: int) -> None:
    cl = json.loads((root / "clusters.json").read_text())
    rows = {json.loads(line)["id"]: json.loads(line) for line in (root / "corpus.jsonl").read_text().splitlines()}
    rng = np.random.default_rng(11)
    chosen = []
    total_w = sum(c["weight_share"] for c in cl["clusters"])
    for c in cl["clusters"]:
        quota = max(2, int(round(n * c["weight_share"] / total_w)))
        pool = [rows[i] for i in c["members"] if i in rows and step_for(rows[i])]
        if not pool:
            continue
        w = np.array([max(r["weight"], 1.0) for r in pool])
        pick = rng.choice(len(pool), size=min(quota, len(pool)), replace=False, p=w / w.sum())
        chosen += [(pool[i]["id"], c["cluster"]) for i in pick]
    # Trim or top up to n by weight share.
    rng.shuffle(chosen)
    chosen = chosen[:n]
    (root / "repro_sample.json").write_text(json.dumps([{"id": i, "cluster": c} for i, c in chosen]))
    print(len(chosen), "sampled")


def cmd_plan(root: Path, chunk: int) -> None:
    sample = json.loads((root / "repro_sample.json").read_text())
    rows = {json.loads(line)["id"]: json.loads(line) for line in (root / "corpus.jsonl").read_text().splitlines()}
    by_engine = defaultdict(list)
    plan = {}
    for s in sample:
        step = step_for(rows[s["id"]])
        if step is None:
            continue
        key = step.get("model") or step["engine"]
        by_engine[key].append(step)
        plan[s["id"]] = {"engine": key, "step": step, "cluster": s["cluster"]}
    out = root / "repro_jobs"
    out.mkdir(exist_ok=True)
    jobs = []
    # One engine per job keeps the model loaded across the job's steps.
    for key, steps in sorted(by_engine.items()):
        for i in range(0, len(steps), chunk):
            name = f"gap_{key.replace('-', '_')}_{i // chunk}"
            (out / f"{name}.json").write_text(json.dumps({"steps": steps[i:i + chunk]}))
            jobs.append({"name": name, "engine": key, "n": len(steps[i:i + chunk])})
    (root / "repro_plan.json").write_text(json.dumps({"plan": plan, "jobs": jobs}, indent=1))
    print({k: len(v) for k, v in by_engine.items()}, len(jobs), "jobs")


def cmd_run(root: Path, launcher: str, priority: int, reverse: bool = False) -> None:
    """Plan and run each job file through the launcher (`./art plan --save`, then `./art run`); one line per job in repro_runs.jsonl."""
    import subprocess
    code = Path(__file__).resolve().parents[2]
    done = {json.loads(line)["name"] for line in (root / "repro_runs.jsonl").read_text().splitlines()} \
        if (root / "repro_runs.jsonl").is_file() else set()
    jobs = json.loads((root / "repro_plan.json").read_text())["jobs"]
    for job in (jobs[::-1] if reverse else jobs):
        name = job["name"]
        if name in done:
            continue
        spec = json.loads((root / "repro_jobs" / f"{name}.json").read_text())
        have = _renders(paths.runtime_home / "output/artpipe", {s_["id"][1:]: 1 for s_ in spec["steps"]})
        spec["steps"] = [s_ for s_ in spec["steps"] if int(s_["id"][1:]) not in have]
        if not spec["steps"]:
            continue
        name = f"{name}_{len(have)}" if have else name
        body = json.dumps(spec)
        p = subprocess.run([launcher, "plan", body, "--save", name], cwd=code, capture_output=True, text=True)
        if '"ok":true' not in p.stdout[:20]:
            rec = {"name": name, "phase": "plan", "ok": False, "out": (p.stdout or p.stderr)[:600]}
        else:
            q = subprocess.run([launcher, "run", f"data/artpipe/jobs/{name}.json", "--priority", str(priority)], cwd=code,
                               capture_output=True, text=True)
            try:
                doc = json.loads(q.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                doc = {}
            rec = {"name": name, "phase": "run", "ok": bool(doc.get("ok")), "returncode": q.returncode,
                   "manifest": doc.get("manifest") or doc.get("run"), "out": q.stdout[-900:], "err": q.stderr[-400:]}
        with (root / "repro_runs.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(name, rec["ok"], flush=True)


def _renders(out_root: Path, plan: dict) -> dict[int, dict]:
    """Latest finished render per planned corpus id, from the run manifests under output/artpipe."""
    found: dict[int, dict] = {}
    redo = {}
    for cand in (out_root.parents[1] / "data/artpipe/civitai/gap_corpus/repro_redo.json",):
        if cand.is_file():
            redo = json.loads(cand.read_text())
    stale = {str(i) for i in redo.get("ids", [])}
    cutoff = redo.get("cutoff", 0)
    for man in sorted(out_root.glob("*/manifest.json")):
        try:
            doc = json.loads(man.read_text())
        except ValueError:
            continue
        for st in doc.get("steps", []):
            sid = str(st.get("id", ""))
            if sid[:1] == "r" and sid[1:].isdigit() and sid[1:] in plan and st.get("state") == "ok":
                if sid[1:] in stale and man.stat().st_mtime < cutoff:
                    continue
                png = man.parent / sid / "pass-01.png"
                if png.is_file():
                    found[int(sid[1:])] = {"render": str(png), "seconds": st.get("seconds")}
    return found


def cmd_score(root: Path, out_root: Path) -> None:
    import gap_cluster
    plan = json.loads((root / "repro_plan.json").read_text())["plan"]
    found = _renders(out_root, plan)
    rows_all = {json.loads(line)["id"]: json.loads(line) for line in (root / "corpus.jsonl").read_text().splitlines()}
    ids = json.loads((root / "embeddings/ids.json").read_text())
    e = np.load(root / "embeddings/siglip.npy").astype(np.float32)
    pos = {i: k for k, i in enumerate(ids)}
    assign = json.loads((root / "assign.json").read_text())
    lab = np.array(assign["label"])
    todo = sorted(found)
    re_ = gap_embed.embed_images([Path(found[i]["render"]) for i in todo], gpu=True, threads=4)
    ts = gap_embed.embed_texts(gap_cluster.STYLE_PHRASES, gpu=True)
    tj = gap_embed.embed_texts(gap_cluster.SUBJECT_PHRASES, gpu=True)
    prompts = gap_embed.embed_texts([plan[str(i)]["step"]["prompt"][:300] for i in todo], gpu=True)
    rng = np.random.default_rng(3)
    out = []
    for k, i in enumerate(todo):
        v = e[pos[i]]
        c = int(lab[pos[i]])
        peers = np.where(lab == c)[0]
        peers = peers[peers != pos[i]]
        clu = float((e[peers] @ v).mean()) if len(peers) else float("nan")
        rnd = float((e[rng.choice(len(e), 300, replace=False)] @ v).mean())
        sim = float(re_[k] @ v)
        close = (sim - rnd) / (clu - rnd) if clu - rnd > 1e-3 else float("nan")
        row = rows_all[i]
        out.append({
            "id": i, "cluster": c, "engine": plan[str(i)]["engine"], "family": row["family"], "style": row["style"],
            "subject": row["subject"], "weight": row["weight"], "uses_lora": bool(re.search(r"<lora:", row["prompt"], re.I)) or
            len(row["meta"].get("resources") or row["meta"].get("civitaiResources") or []) > 1,
            "sim": sim, "cluster_peer_sim": clu, "random_sim": rnd, "closeness": close,
            "shortfall": float(min(1.0, max(0.0, 1 - close))) if close == close else None,
            "prompt_sim_orig": float(prompts[k] @ v), "prompt_sim_ours": float(prompts[k] @ re_[k]),
            "style_agree": bool(np.argmax(ts @ v) == np.argmax(ts @ re_[k])),
            "subject_agree": bool(np.argmax(tj @ v) == np.argmax(tj @ re_[k])),
            "render": found[i]["render"], "seconds": found[i]["seconds"], "sim_vs_cluster": close if close == close else 0.0,
        })
    (root / "repro_scores.json").write_text(json.dumps({"n": len(out), "planned": len(plan), "rows": out}, indent=1))
    print(len(out), "scored of", len(plan), "median sim", float(np.median([r["sim"] for r in out])) if out else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "plan", "run", "score"])
    ap.add_argument("--root", default=gap_embed.DEFAULT_ROOT)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--runs")
    ap.add_argument("--launcher", default=str(paths.code_root / "art"))
    ap.add_argument("--priority", type=int, default=0)
    ap.add_argument("--reverse", action="store_true", help="run: take the jobs from the end, beside a forward driver")
    a = ap.parse_args()
    root = Path(a.root)
    {"sample": lambda: cmd_sample(root, a.n), "plan": lambda: cmd_plan(root, a.chunk),
     "run": lambda: cmd_run(root, a.launcher, a.priority, a.reverse),
     "score": lambda: cmd_score(root, Path(a.runs) if a.runs else paths.runtime_home / "output/artpipe")}[a.cmd]()


if __name__ == "__main__":
    main()
