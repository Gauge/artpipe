"""Empirical benchmarks for Civitai data value across testing and caller-AI steering.

Runs four variable-justified experiments with zero mid-run ComfyUI model swaps:
  1. Reaction-weighted weak-label correlation on matched SFW within-family Civitai image pairs
     (`data/artpipe/civitai/reaction_corpus/`, scored by CPU metrics, HPSv2.1, Qwen3-VL-4B,
     and 12 + 1 control calls to the configured remote reviewer).
  2. Community prompt format vs Artpipe default prompt format across 8 styles x 3 subjects
     from the shared varied sets (`chars`, `objects`, `scenes`) on both `illustrious-xl-v11`
     (community=tags+negatives) and `klein` (community=natural-language sentences).
  3. Data-mined recommended LoRA weight vs Artpipe fixed `0.75` default across three regimes:
     - Slider LoRA (`klein-anatomy-fixer-4b`: mined `2.60` vs `0.75`)
     - Close-up-biased detail LoRA (`eyes-illustrious-xl`: mined `0.50` vs `0.75`)
     - General detail LoRA (`detail-tweaker-xl`: mined `1.00` vs `0.75`)
  4. Trigger words (`trainedWords` + `ss_tag_frequency` concept tags) ON vs OFF on
     header-only hidden trigger (`klein-anime-koni`: `anime_style`) and corroborated trigger
     (`eyes-illustrious-xl`: `perfect eyes`).

All GPU jobs execute through `$ARTPIPE_DEV_ROOT/nvme-art run --priority 1` in two grouped jobs
(one `klein` job, one `illustrious-xl-v11` job). Workers never view images; numeric scorers decide.
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for rel in ("tools/artpipe", "eval/artpipe/quality2d", "eval/artpipe/blocks"):
    if str(ROOT / rel) not in sys.path:
        sys.path.insert(0, str(ROOT / rel))
for pkg_cand in (
    *([Path(os.environ["ARTPIPE_DEV_ROOT"]) / "runtime/packages/quality2d"] if os.environ.get("ARTPIPE_DEV_ROOT") else []),
    *([Path(os.environ["ARTPIPE_CANONICAL"]) / "packages/quality2d"] if os.environ.get("ARTPIPE_CANONICAL") else []),
):
    if pkg_cand.is_dir() and str(pkg_cand) not in sys.path:
        sys.path.insert(0, str(pkg_cand))

from broker_runner import gpu as broker_gpu_lease  # noqa: E402
import civitai_corpus  # noqa: E402
import metrics as qmetrics  # noqa: E402
import models as qmodels  # noqa: E402
import paths  # noqa: E402
import reviewlog  # noqa: E402
import vlm_client  # noqa: E402

STYLE_PHRASES: dict[str, tuple[str, str]] = {
    "photoreal": ("realistic photograph, natural light, sharp focus", "photorealistic, raw photo, natural lighting, sharp focus"),
    "semi_real": ("semi-realistic digital painting, soft rendering", "semi-realistic, digital painting, painterly shading, detailed lighting"),
    "painterly": ("expressive painterly illustration, visible brushwork", "painterly, traditional media, visible brushstrokes, oil painting style"),
    "cel_anime": ("clean 2D cel-shaded anime illustration, crisp ink lines", "anime coloring, cel shading, crisp lineart, anime screenshot"),
    "flat_vector": ("clean flat vector game art, bold shapes, solid colours", "flat color, vector art, minimalist shading, clean outlines"),
    "line_art": ("clean black ink line art illustration on light paper", "lineart, monochrome, ink drawing, clean black lines, white background"),
    "pixel_art": ("16-bit pixel art game asset, crisp pixel grid", "pixel art, 16-bit sprite, crisp pixels, retro game art"),
    "chibi": ("cute 2D chibi game character illustration, big head small body", "chibi, 2d game art, cute proportions, clean cel shading"),
    "toon_3d": ("stylised 3D toon game render, smooth studio lighting", "3d render, stylized 3d toon, smooth shading, studio lighting"),
}

COMMUNITY_BOORU_NEGATIVE = (
    "lowres, worst quality, low quality, normal quality, bad anatomy, bad hands, "
    "extra digits, blurry, text, watermark, signature, jpeg artifacts, cropped"
)


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None

    def ranks(vals: list[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float64)
        order = np.argsort(arr)
        r = np.empty_like(arr)
        i = 0
        n = len(arr)
        while i < n:
            j = i
            while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg_r
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    sx, sy = float(rx.std()), float(ry.std())
    if sx < 1e-9 or sy < 1e-9:
        return 0.0
    return round(float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / (sx * sy)), 4)


def _launcher() -> Path:
    dev_root = os.environ.get("ARTPIPE_DEV_ROOT")
    cand = Path(dev_root) / "nvme-art" if dev_root else None
    return cand if cand and cand.is_file() else (ROOT / "art")


def _canonical_home() -> Path:
    canon = os.environ.get("ARTPIPE_CANONICAL")
    cand = Path(canon).resolve() if canon else None
    return cand if cand and (cand / "art.py").is_file() else paths.runtime_home


def load_varied_24_cases(val_root: Path) -> list[dict[str, Any]]:
    """Select 24 cases spanning 8 styles x 3 subjects (`character`, `object`, `scene`) from shared validation sets."""
    chars_doc = json.loads((val_root / "chars/manifest.json").read_text(encoding="utf-8"))
    objs_doc = json.loads((val_root / "objects/manifest.json").read_text(encoding="utf-8"))
    scenes_doc = json.loads((val_root / "scenes/manifest.json").read_text(encoding="utf-8"))

    target_styles = ("photoreal", "semi_real", "painterly", "cel_anime", "flat_vector", "line_art", "pixel_art", "toon_3d")
    picked: list[dict[str, Any]] = []

    # Map chars by style (preferring non-trial characters so prompts are completely generic!)
    chars_by_style: dict[str, dict[str, Any]] = {}
    for c in chars_doc["cases"]:
        st = c["style"]
        if st not in chars_by_style or chars_by_style[st].get("is_trial_character") and not c.get("is_trial_character"):
            chars_by_style[st] = c
    # `chars` uses `chibi` as its 8th style instead of `pixel_art`; check `pixelchars` too
    pixelchars_manifest = val_root / "pixelchars/manifest.json"
    pixelchar_case = None
    if pixelchars_manifest.is_file():
        pc_doc = json.loads(pixelchars_manifest.read_text(encoding="utf-8"))
        if pc_doc.get("cases"):
            pixelchar_case = pc_doc["cases"][0]

    objs_by_style = {}
    for c in objs_doc["cases"]:
        objs_by_style.setdefault(c["style"], c)

    scenes_by_style = {}
    for c in scenes_doc["cases"]:
        scenes_by_style.setdefault(c["style"], c)

    for st in target_styles:
        prose_style, booru_style = STYLE_PHRASES[st]

        # 1. Character row
        if st == "pixel_art" and pixelchar_case is not None:
            ref_img = str(val_root / "pixelchars" / pixelchar_case["image"])
            cid = f"pixelchars/{pixelchar_case['id']}"
            traits_desc = "an adventurer character wearing a tunic and boots"
            booru_subj = "1boy, solo, full body, standing, adventurer, tunic, boots, simple background"
        else:
            ch = chars_by_style.get(st) or chars_by_style["chibi"]
            eff_st = ch["style"]
            prose_style_c, booru_style_c = STYLE_PHRASES[eff_st]
            ref_img = str(val_root / "chars" / ch["clean_image"])
            cid = f"chars/{ch['id']}"
            tr = ch.get("traits") or {}
            outfit = str(tr.get("outfit") or "adventurer outfit").replace("_", " ")
            hair = str(tr.get("hair_style") or "neat hair").replace("_", " ")
            traits_desc = f"a full-body character with {hair} wearing {outfit}"
            booru_subj = f"1girl, solo, full body, standing, {hair}, {outfit}, simple background"
            prose_style, booru_style = prose_style_c, booru_style_c

        picked.append({
            "case_id": cid,
            "style": st if (st != "pixel_art" or pixelchar_case is not None) else "chibi",
            "subject": "character",
            "ref_image": ref_img,
            "subject_desc": traits_desc,
            "prose_prompt": f"{traits_desc}, full body standing in view, plain neutral background, {prose_style}",
            "booru_prompt": f"masterpiece, best quality, very aesthetic, {booru_subj}, {booru_style}",
            "size": [832, 1216],
        })

        # 2. Object row
        prose_style, booru_style = STYLE_PHRASES[st]
        ob = objs_by_style[st]
        ob_src_prompt = (ob.get("source") or {}).get("prompt") or f"a brass hanging lantern, single object, isolated on plain light grey background, {prose_style}"
        ob_noun = "brass hanging lantern with glass panels" if "lantern" in ob["id"] else "potted fern with thin fronds"
        picked.append({
            "case_id": f"objects/{ob['id']}",
            "style": st,
            "subject": "object",
            "ref_image": str(val_root / "objects" / ob["image"]),
            "subject_desc": f"a single {ob_noun}",
            "prose_prompt": ob_src_prompt,
            "booru_prompt": f"masterpiece, best quality, very aesthetic, no humans, still life, solo focus, {ob_noun}, centered, simple grey background, {booru_style}",
            "size": [1024, 1024],
        })

        # 3. Scene row
        sc = scenes_by_style[st]
        sc_src_prompt = (sc.get("source") or {}).get("prompt") or f"a riverside village street with houses and a bridge, wide establishing view, {prose_style}"
        sc_noun = "riverside village street with houses and stone bridge" if "street" in sc["id"] else "forest clearing with tall trees and stone path"
        picked.append({
            "case_id": f"scenes/{sc['id']}",
            "style": st,
            "subject": "scene",
            "ref_image": str(val_root / "scenes" / sc["image"]),
            "subject_desc": f"a {sc_noun}",
            "prose_prompt": sc_src_prompt,
            "booru_prompt": f"masterpiece, best quality, very aesthetic, no humans, scenery, wide shot, {sc_noun}, {booru_style}",
            "size": [1280, 720],
        })

    return picked


def run_artpipe_job(job_doc: dict[str, Any], job_file: Path) -> dict[str, Any]:
    """Run one grouped multi-step Artpipe job via `nvme-art run - --priority 1`."""
    job_file.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(job_doc, indent=2, ensure_ascii=False) + "\n"
    job_file.write_text(payload, encoding="utf-8")
    t0 = time.monotonic()
    proc = subprocess.run(
        [str(_launcher()), "run", "-", "--priority", "1"],
        cwd=str(ROOT),
        input=payload,
        capture_output=True,
        text=True,
        timeout=2400,
    )
    elapsed = round(time.monotonic() - t0, 2)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"nvme-art run failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-600:]}")
    res = json.loads(lines[-1])
    if not res.get("ok"):
        raise RuntimeError(f"Artpipe job failed: {json.dumps(res)[:600]}")
    res["wall_seconds"] = elapsed
    return res


def _detect_host_class() -> dict | None:
    """The host GPU's device class (host_info.device_class), the shape every `measured_on` uses."""
    try:
        import host_info
        import probe
        devs = probe.nvidia()
        return host_info.device_class({**devs[0], "type": devs[0].get("type") or "cuda"}) if devs else None
    except Exception:
        return None


def _detect_host_gpu() -> str | None:
    try:
        import probe
        devs = probe.nvidia()
        if devs and isinstance(devs[0].get("name"), str) and devs[0]["name"].strip():
            return devs[0]["name"].strip()
    except Exception:
        pass
    return None


def _free_idle_comfy_and_cuda() -> None:
    """Release our own PyTorch cache and ask idle ComfyUI to unload cached weights while we hold the GPU lease."""
    try:
        import comfy_server
        q = comfy_server.api("/queue", timeout=5)
        if isinstance(q, dict) and not q.get("queue_running") and not q.get("queue_pending"):
            comfy_server.api("/free", {"unload_models": True, "free_memory": True}, timeout=10)
            time.sleep(0.5)
    except Exception:
        pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


@contextlib.contextmanager
def _gpu_scorer_lease(home: Path, vram_mib: int = 12000):
    os.environ.setdefault("ARTPIPE_HOME", str(home))
    with broker_gpu_lease(
        {"model": "quality2d-scorers", "transient": True, "resources": {"vram_mib": vram_mib, "estimated": True}},
        1,
        None,
    ) as lease_ctx:
        _free_idle_comfy_and_cuda()
        try:
            yield lease_ctx
        finally:
            _free_idle_comfy_and_cuda()


def run_reaction_weak_label_eval(home: Path, out_dir: Path, *, max_reviewer_calls: int = 14) -> dict[str, Any]:
    """Experiment 1: Compare reaction-weighted human preference on matched SFW pairs against Artpipe measures and the configured reviewer."""
    civitai_root = home / "data/artpipe/civitai"
    corpus_res = civitai_corpus.build_matched_reaction_corpus(cache_dir=civitai_root, pairs_target=12)
    mf_path = Path(corpus_res["manifest"])
    if not mf_path.is_absolute():
        mf_path = home / mf_path
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    set_dir = mf_path.parent
    host_gpu = _detect_host_gpu()

    hps_by_id: dict[str, float] = {}
    tech_by_id: dict[str, dict[str, float]] = {}
    qwen3_by_id: dict[str, dict[str, float]] = {}

    with _gpu_scorer_lease(home, 12000):
        def _pass_pref() -> None:
            pref = qmodels.Preference(device="cuda")
            try:
                for c in cases:
                    img_path = set_dir / c["image"]
                    with Image.open(img_path) as im:
                        im.load()
                        rgb = qmetrics.resize_long(im, edge=1024)
                        tech_by_id[c["id"]] = qmetrics.technical(rgb)
                        prompt = str((c.get("source") or {}).get("prompt") or "")[:300]
                        hps_by_id[c["id"]] = pref.score(im, prompt or "high quality illustration")
            finally:
                pref.close()

        _pass_pref()
        _free_idle_comfy_and_cuda()

        def _pass_judge() -> None:
            judge = qmodels.Judge(device="cuda")
            try:
                for c in cases:
                    img_path = set_dir / c["image"]
                    prompt_snip = str((c.get("source") or {}).get("prompt") or "clean illustration")[:240]
                    with Image.open(img_path) as im:
                        im.load()
                        ans = judge.ask(im, [
                            f"Does this image match the description: {prompt_snip}?",
                            "Is this image high quality and free of visible anatomy, geometry, or rendering artifacts?",
                        ])
                    qwen3_by_id[c["id"]] = {
                        "prompt_p_yes": ans[0],
                        "quality_p_yes": ans[1],
                        "mean_p_yes": round(0.5 * (ans[0] + ans[1]), 4),
                    }
            finally:
                judge.close()

        _pass_judge()

    # Optional remote reviewer on 1 known-bad control + 6 matched pairs across distinct families (13 calls <= 20 budget)
    reviewer_by_id: dict[str, dict[str, Any]] = {}
    control_result: dict[str, Any] | None = None
    live_reviewer_calls = 0

    if vlm_client.configured():
        # 1. Known-bad control from chars/manifest.json
        chars_doc = json.loads((val_root / "chars/manifest.json").read_text(encoding="utf-8"))
        bad_rel = None
        for ch in chars_doc["cases"]:
            for kb in ch.get("known_bad") or []:
                if kb.get("image"):
                    bad_rel = val_root / "chars" / kb["image"]
                    if bad_rel.is_file():
                        break
            if bad_rel and bad_rel.is_file():
                break
        if bad_rel and bad_rel.is_file():
            ctrl_prompt = (
                "Inspect this character image carefully for visual, proportion, colour, or anatomy defects. "
                "Keep reasoning brief. "
                'Reply with JSON only: {"accept": false_or_true, "score": 0_to_10, "defects": ["..."]}'
            )
            live_reviewer_calls += 1
            try:
                ctrl_ans = vlm_client.ask_json(ctrl_prompt, images=[bad_rel], cache=False, meta={"control": True, "study": "civitai_eval"})
                verdict, sc = reviewlog.verdict_of(ctrl_ans or {})
                control_result = {"caught": verdict == "reject" or (sc is not None and sc < 7.0), "verdict": verdict, "score": sc}
            except Exception as exc:
                control_result = {"caught": None, "error": str(exc)[:180]}

        # Group pairs and pick 1 pair per family up to 6 pairs (12 images)
        pairs_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in cases:
            pairs_map[c["source"]["pair_id"]].append(c)
        seen_fams: set[str] = set()
        review_pairs: list[list[dict[str, Any]]] = []
        for pid in sorted(pairs_map):
            grp = pairs_map[pid]
            fam = grp[0]["source"]["family"]
            if len(grp) == 2 and fam not in seen_fams and len(review_pairs) < 6:
                seen_fams.add(fam)
                review_pairs.append(grp)

        rev_q = (
            "Evaluate this generated 2D image for visual quality, coherence, anatomy/structure accuracy, "
            "and absence of rendering defects. Keep reasoning brief. Score strictly from 0.0 to 10.0 (>=7.5 accepts). "
            'Reply with JSON only: {"accept": true_or_false, "score": 0.0_to_10.0, "defects": ["..."]}'
        )
        for grp in review_pairs:
            for c in grp:
                if live_reviewer_calls >= max_reviewer_calls:
                    break
                img_path = set_dir / c["image"]
                try:
                    ans = vlm_client.ask_json(rev_q, images=[img_path], cache=True, meta={"study": "civitai_reaction_eval", "case": c["id"]})
                    was_cached = bool(getattr(ans, "cached", False))
                    if not was_cached:
                        live_reviewer_calls += 1
                    verdict, sc = reviewlog.verdict_of(ans or {})
                    reviewer_by_id[c["id"]] = {
                        "accept": verdict == "accept",
                        "score": sc if sc is not None else 0.0,
                        "defects": (ans or {}).get("defects", []) if isinstance(ans, dict) else [],
                        "cached": was_cached,
                    }
                except Exception as exc:
                    live_reviewer_calls += 1
                    print(f"[civitai_eval] reviewer warning on {c['id']}: {exc}", file=sys.stderr, flush=True)

    # Assemble pair comparisons and correlations
    rows = []
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for c in cases:
        cid = c["id"]
        src = c["source"]
        row = {
            "id": cid,
            "family": src["family"],
            "pair_id": src["pair_id"],
            "tier": src["reaction_tier"],
            "style": c["style"],
            "subject": c["subject"],
            "reactions": int(src["reactions"]),
            "log_reactions": round(math.log1p(int(src["reactions"])), 4),
            "sharpness": tech_by_id[cid]["sharpness"],
            "contrast": tech_by_id[cid]["contrast"],
            "hps": hps_by_id[cid],
            "qwen3_p_yes": qwen3_by_id[cid]["mean_p_yes"],
            "qwen3_quality_p_yes": qwen3_by_id[cid]["quality_p_yes"],
            "reviewer": reviewer_by_id.get(cid),
        }
        rows.append(row)
        by_pair[src["pair_id"]][src["reaction_tier"]] = row

    pair_results = []
    agreements = {"sharpness": 0, "hps": 0, "qwen3_p_yes": 0, "reviewer_score": 0}
    reviewer_pairs_n = 0
    disagreements = []

    for pid in sorted(by_pair):
        pair = by_pair[pid]
        if "high" not in pair or "low" not in pair:
            continue
        hi, lo = pair["high"], pair["low"]
        sh_win = hi["sharpness"] > lo["sharpness"]
        hps_win = hi["hps"] > lo["hps"]
        q3_win = hi["qwen3_p_yes"] >= lo["qwen3_p_yes"]
        agreements["sharpness"] += int(sh_win)
        agreements["hps"] += int(hps_win)
        agreements["qwen3_p_yes"] += int(q3_win)
        rev_win = None
        if hi["reviewer"] and lo["reviewer"]:
            reviewer_pairs_n += 1
            rev_win = (hi["reviewer"]["score"] > lo["reviewer"]["score"]) or (
                hi["reviewer"]["score"] == lo["reviewer"]["score"] and hi["reviewer"]["accept"] >= lo["reviewer"]["accept"]
            )
            agreements["reviewer_score"] += int(bool(rev_win))
            if not rev_win:
                disagreements.append({
                    "pair_id": pid,
                    "family": hi["family"],
                    "high_reactions": hi["reactions"],
                    "low_reactions": lo["reactions"],
                    "high_reviewer_score": hi["reviewer"]["score"],
                    "low_reviewer_score": lo["reviewer"]["score"],
                    "high_defects": hi["reviewer"]["defects"][:3],
                })
        pair_results.append({
            "pair_id": pid,
            "family": hi["family"],
            "high_id": hi["id"],
            "low_id": lo["id"],
            "high_reactions": hi["reactions"],
            "low_reactions": lo["reactions"],
            "sharpness_agrees": sh_win,
            "hps_agrees": hps_win,
            "qwen3_agrees": q3_win,
            "reviewer_agrees": rev_win,
        })

    n_pairs = max(1, len(pair_results))
    log_rx = [r["log_reactions"] for r in rows]
    rev_rows = [r for r in rows if r["reviewer"] is not None]

    return {
        "measured_on_device": host_gpu,
        "corpus": corpus_res,
        "images_n": len(rows),
        "pairs_n": len(pair_results),
        "live_reviewer_calls": live_reviewer_calls,
        "control": control_result,
        "within_pair_agreement": {
            "sharpness": round(agreements["sharpness"] / n_pairs, 4),
            "hps_v21": round(agreements["hps"] / n_pairs, 4),
            "qwen3_vl_4b": round(agreements["qwen3_p_yes"] / n_pairs, 4),
            "remote_reviewer": round(agreements["reviewer_score"] / reviewer_pairs_n, 4) if reviewer_pairs_n else None,
            "reviewer_pairs_n": reviewer_pairs_n,
        },
        "global_spearman_vs_log_reactions": {
            "sharpness": _spearman(log_rx, [r["sharpness"] for r in rows]),
            "hps_v21": _spearman(log_rx, [r["hps"] for r in rows]),
            "qwen3_vl_4b": _spearman(log_rx, [r["qwen3_p_yes"] for r in rows]),
            "remote_reviewer": _spearman(
                [r["log_reactions"] for r in rev_rows],
                [float(r["reviewer"]["score"]) for r in rev_rows],
            ) if len(rev_rows) >= 3 else None,
        },
        "reviewer_disagreements": disagreements,
        "pairs": pair_results,
    }


def build_and_run_varied_ablations(home: Path, out_dir: Path) -> dict[str, Any]:
    """Experiments 2, 3 & 4 on the shared varied sets (`chars`, `objects`, `scenes`) in two grouped GPU loads."""
    val_root = home / "data/artpipe/validation"
    cases_24 = load_varied_24_cases(val_root)
    cases_by_id = {c["case_id"]: c for c in cases_24}

    state_path = out_dir / "render_manifests.json"
    saved_state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}

    # ---------------- JOB 1: KLEIN (64 steps, 1 warm model load) ----------------
    klein_steps: list[dict[str, Any]] = []
    klein_meta: dict[str, dict[str, Any]] = {}

    # 2A: Prompt format on Klein across 16 cases (8 styles x character & object)
    klein_prompt_cases = [c for c in cases_24 if c["subject"] in ("character", "object")]
    for idx, c in enumerate(klein_prompt_cases):
        for arm, pr_text in (("community_sentences", c["prose_prompt"]), ("mismatched_tags", c["booru_prompt"])):
            sid = f"k_pfmt_{idx:02d}_{arm}"
            klein_steps.append({
                "id": sid,
                "kind": "image",
                "engine": "klein",
                "prompt": pr_text,
                "size": c["size"],
                "seed": 4101,
            })
            klein_meta[sid] = {"exp": "prompt_format_klein", "arm": arm, "case_id": c["case_id"], "style": c["style"], "subject": c["subject"]}

    # 3A: LoRA weight on Klein slider LoRA `klein-anatomy-fixer-4b` (mined 2.6 vs default 0.75) across 8 character styles
    char_cases_8 = [c for c in cases_24 if c["subject"] == "character"]
    for idx, c in enumerate(char_cases_8):
        for arm, lw in (("mined_2p60", 2.6), ("default_0p75", 0.75)):
            sid = f"k_lw_{idx:02d}_{arm}"
            klein_steps.append({
                "id": sid,
                "kind": "image",
                "engine": "klein",
                "prompt": c["prose_prompt"] + ", clear hands with five fingers, accurate proportions",
                "lora": "klein-anatomy-fixer-4b",
                "lora_weight": lw,
                "steps": 12,
                "size": c["size"],
                "seed": 4101,
            })
            klein_meta[sid] = {"exp": "lora_weight_klein_slider", "arm": arm, "weight": lw, "case_id": c["case_id"], "style": c["style"], "subject": c["subject"]}

    # 4A: Header-only trigger word (`anime_style`) ON vs OFF on `klein-anime-koni` across 8 mixed cases (4 chars, 2 objects, 2 scenes)
    mixed_8 = [*char_cases_8[:4], *[c for c in cases_24 if c["subject"] == "object"][:2], *[c for c in cases_24 if c["subject"] == "scene"][:2]]
    for idx, c in enumerate(mixed_8):
        base_subject_only = f"{c['subject_desc']}, centered in view, clean lighting"
        for arm, trig_prefix in (("trigger_on", "anime_style, "), ("trigger_off", "")):
            sid = f"k_trig_{idx:02d}_{arm}"
            klein_steps.append({
                "id": sid,
                "kind": "image",
                "engine": "klein",
                "prompt": trig_prefix + base_subject_only,
                "lora": "klein-anime-koni",
                "lora_weight": 0.8,
                "size": c["size"],
                "seed": 4101,
            })
            klein_meta[sid] = {"exp": "trigger_klein_koni", "arm": arm, "case_id": c["case_id"], "style": c["style"], "subject": c["subject"]}

    # ---------------- JOB 2: ILLUSTRIOUS-XL-V11 (96 steps, 1 warm model load) ----------------
    xl_steps: list[dict[str, Any]] = []
    xl_meta: dict[str, dict[str, Any]] = {}

    # 2B: Prompt format on Illustrious across ALL 24 cases (8 styles x 3 subjects)
    for idx, c in enumerate(cases_24):
        for arm, pr_text, neg_text in (
            ("community_tags", c["booru_prompt"], COMMUNITY_BOORU_NEGATIVE),
            ("artpipe_prose", c["prose_prompt"], ""),
        ):
            sid = f"xl_pfmt_{idx:02d}_{arm}"
            xl_steps.append({
                "id": sid,
                "kind": "image",
                "engine": "sdxl",
                "model": "illustrious-xl-v11",
                "prompt": pr_text,
                "negative": neg_text,
                "steps": 28,
                "cfg": 5.5,
                "sampler": "euler_ancestral",
                "scheduler": "normal",
                "size": c["size"],
                "seed": 4101,
            })
            xl_meta[sid] = {"exp": "prompt_format_illustrious", "arm": arm, "case_id": c["case_id"], "style": c["style"], "subject": c["subject"]}

    # 3B: LoRA weight < 0.75 (`eyes-illustrious-xl`: mined 0.50 vs default 0.75) + 4B: Trigger (`perfect eyes` ON vs OFF)
    # Notice `mined_0p50` WITH trigger `perfect eyes` is shared with 4B `trigger_on`, saving 8 redundant renders!
    for idx, c in enumerate(char_cases_8):
        for arm, lw, trig in (
            ("mined_0p50_trig_on", 0.50, "perfect eyes, "),
            ("default_0p75_trig_on", 0.75, "perfect eyes, "),
            ("mined_0p50_trig_off", 0.50, ""),
        ):
            sid = f"xl_eyes_{idx:02d}_{arm}"
            xl_steps.append({
                "id": sid,
                "kind": "image",
                "engine": "sdxl",
                "model": "illustrious-xl-v11",
                "prompt": trig + c["booru_prompt"],
                "negative": COMMUNITY_BOORU_NEGATIVE,
                "lora": "eyes-illustrious-xl",
                "lora_weight": lw,
                "steps": 28,
                "cfg": 5.5,
                "sampler": "euler_ancestral",
                "scheduler": "normal",
                "size": c["size"],
                "seed": 4101,
            })
            xl_meta[sid] = {"exp": "eyes_illustrious", "arm": arm, "weight": lw, "case_id": c["case_id"], "style": c["style"], "subject": c["subject"]}

    # 3C: LoRA weight > 0.75 (`detail-tweaker-xl`: mined 1.00 vs default 0.75) across 8 mixed style/subject cases
    for idx, c in enumerate(mixed_8):
        for arm, lw in (("mined_1p00", 1.00), ("default_0p75", 0.75)):
            sid = f"xl_dt_{idx:02d}_{arm}"
            xl_steps.append({
                "id": sid,
                "kind": "image",
                "engine": "sdxl",
                "model": "illustrious-xl-v11",
                "prompt": c["booru_prompt"],
                "negative": COMMUNITY_BOORU_NEGATIVE,
                "lora": "detail-tweaker-xl",
                "lora_weight": lw,
                "steps": 28,
                "cfg": 5.5,
                "sampler": "dpmpp_2m",
                "scheduler": "karras",
                "size": c["size"],
                "seed": 4101,
            })
            xl_meta[sid] = {"exp": "lora_weight_detail_tweaker", "arm": arm, "weight": lw, "case_id": c["case_id"], "style": c["style"], "subject": c["subject"]}

    jobs_dir = out_dir / "jobs"
    if not (saved_state.get("klein") and all((home / p).is_file() for p in saved_state["klein"]["results"].values())):
        print(f"[civitai_eval] Running Klein grouped job ({len(klein_steps)} renders)...", file=sys.stderr, flush=True)
        saved_state["klein"] = run_artpipe_job({"steps": klein_steps}, jobs_dir / "job_klein.json")
        state_path.write_text(json.dumps(saved_state, indent=2) + "\n", encoding="utf-8")

    if not (saved_state.get("illustrious") and all((home / p).is_file() for p in saved_state["illustrious"]["results"].values())):
        print(f"[civitai_eval] Running Illustrious grouped job ({len(xl_steps)} renders)...", file=sys.stderr, flush=True)
        saved_state["illustrious"] = run_artpipe_job({"steps": xl_steps}, jobs_dir / "job_illustrious.json")
        state_path.write_text(json.dumps(saved_state, indent=2) + "\n", encoding="utf-8")

    all_results: dict[str, tuple[Path, dict[str, Any]]] = {}
    for sid, rel_p in saved_state["klein"]["results"].items():
        if sid in klein_meta:
            all_results[sid] = (home / rel_p, klein_meta[sid])
    for sid, rel_p in saved_state["illustrious"]["results"].items():
        if sid in xl_meta:
            all_results[sid] = (home / rel_p, xl_meta[sid])

    # Score all renders in one GPU lease holding HPSv2.1 then Qwen3-VL-4B sequentially (zero VRAM overlap!)
    print(f"[civitai_eval] Scoring {len(all_results)} renders with HPSv2.1, ViT-H-14 style cosine, Qwen3-VL-4B, and CPU checks...", file=sys.stderr, flush=True)
    scored: dict[str, dict[str, Any]] = {}
    host_gpu = _detect_host_gpu()

    def _manifest_device(rel_man: str) -> str | None:
        mp = home / rel_man
        if mp.is_file():
            try:
                mdoc = json.loads(mp.read_text(encoding="utf-8"))
                for st in mdoc.get("steps") or []:
                    for gr in st.get("graphs") or []:
                        if gr.get("device"):
                            return str(gr["device"])
            except Exception:
                pass
        return host_gpu

    with _gpu_scorer_lease(home, 12000):
        def _score_hps_and_style() -> None:
            pref = qmodels.Preference(device="cuda")
            try:
                ref_embeds: dict[str, Any] = {}
                with pref.torch.inference_mode():
                    for cid, c in cases_by_id.items():
                        with Image.open(c["ref_image"]) as rim:
                            rim.load()
                            px = pref.preprocess(rim.convert("RGB")).unsqueeze(0).to(pref.device, pref.dtype)
                            emb = pref.model.encode_image(px)
                            ref_embeds[cid] = (emb / emb.norm(dim=-1, keepdim=True)).cpu()

                    anime_ref_cid = next(c["case_id"] for c in cases_24 if c["style"] == "cel_anime" and c["subject"] == "character")
                    anime_emb = ref_embeds[anime_ref_cid]

                    for sid, (img_path, info) in all_results.items():
                        c = cases_by_id[info["case_id"]]
                        with Image.open(img_path) as im:
                            im.load()
                            rgb = qmetrics.resize_long(im, edge=1024)
                            tech = qmetrics.technical(rgb)
                            target_desc = (
                                f"clean 2D anime illustration of {c['subject_desc']}"
                                if info["exp"] == "trigger_klein_koni"
                                else c["prose_prompt"]
                            )
                            hps_val = pref.score(im, target_desc)
                            px = pref.preprocess(im.convert("RGB")).unsqueeze(0).to(pref.device, pref.dtype)
                            emb = (pref.model.encode_image(px)).cpu()
                            emb = emb / emb.norm(dim=-1, keepdim=True)
                            ref_target = anime_emb if info["exp"] == "trigger_klein_koni" else ref_embeds[c["case_id"]]
                            style_cos = round(float((emb * ref_target).sum()), 4)
                        scored[sid] = {
                            **info,
                            "path": str(img_path.relative_to(home)),
                            "hps": hps_val,
                            "ref_style_cosine": style_cos,
                            "sharpness": tech["sharpness"],
                            "highlight_clip": tech["highlight_clip"],
                            "shadow_clip": tech["shadow_clip"],
                            "tech_ok": tech["sharpness"] >= 20.0 and tech["highlight_clip"] <= 0.15 and tech["shadow_clip"] <= 0.25,
                        }
            finally:
                pref.close()

        _score_hps_and_style()
        _free_idle_comfy_and_cuda()
        print("[civitai_eval] HPSv2.1 pass complete; running Qwen3-VL-4B judge pass...", file=sys.stderr, flush=True)

        def _score_qwen_judge() -> None:
            judge = qmodels.Judge(device="cuda")
            try:
                for sid, (img_path, info) in all_results.items():
                    c = cases_by_id[info["case_id"]]
                    style_label = "2D anime style" if info["exp"] == "trigger_klein_koni" else c["style"].replace("_", " ")
                    questions = [
                        f"Does the image clearly depict {c['subject_desc']}?",
                        f"Does the visual art style look like {style_label}?",
                        "Is the image coherent and free of severe anatomy, distorted limbs/hands, or rendering artifacts?",
                    ]
                    if info["exp"] == "eyes_illustrious":
                        questions.append("Is at least the character's upper torso or full body visible rather than an extreme face-only close-up?")
                        questions.append("Are the character's eyes crisp, symmetrical, and cleanly detailed?")
                    with Image.open(img_path) as im:
                        im.load()
                        ans = judge.ask(im, questions)
                    row = scored[sid]
                    row["subject_p_yes"] = ans[0]
                    row["style_p_yes"] = ans[1]
                    row["clean_p_yes"] = ans[2]
                    row["mean_p_yes"] = round((ans[0] + ans[1] + ans[2]) / 3.0, 4)
                    row["pass_all"] = bool(row["tech_ok"] and ans[0] >= 0.5 and ans[1] >= 0.5 and ans[2] >= 0.5)
                    if info["exp"] == "eyes_illustrious":
                        row["fullbody_framing_p_yes"] = ans[3]
                        row["eyes_detail_p_yes"] = ans[4]
                        row["pass_all"] = bool(row["pass_all"] and ans[3] >= 0.5 and ans[4] >= 0.5)
            finally:
                judge.close()

        _score_qwen_judge()

    def summarize_arm(exp_name: str, arm_name: str) -> dict[str, Any]:
        arm_rows = [r for r in scored.values() if r["exp"] == exp_name and r["arm"] == arm_name]
        n = len(arm_rows)
        if not n:
            return {"n": 0}
        out = {
            "n": n,
            "pass_rate": round(sum(1 for r in arm_rows if r["pass_all"]) / n, 4),
            "mean_p_yes": round(sum(r["mean_p_yes"] for r in arm_rows) / n, 4),
            "style_p_yes": round(sum(r["style_p_yes"] for r in arm_rows) / n, 4),
            "clean_p_yes": round(sum(r["clean_p_yes"] for r in arm_rows) / n, 4),
            "hps_mean": round(sum(r["hps"] for r in arm_rows) / n, 4),
            "ref_style_cosine": round(sum(r["ref_style_cosine"] for r in arm_rows) / n, 4),
            "sharpness_mean": round(sum(r["sharpness"] for r in arm_rows) / n, 2),
        }
        if "fullbody_framing_p_yes" in arm_rows[0]:
            out["fullbody_framing_p_yes"] = round(sum(r["fullbody_framing_p_yes"] for r in arm_rows) / n, 4)
            out["eyes_detail_p_yes"] = round(sum(r["eyes_detail_p_yes"] for r in arm_rows) / n, 4)
        return out

    def paired_wins(exp_name: str, arm_a: str, arm_b: str, metric: str = "hps") -> dict[str, Any]:
        by_case: dict[str, dict[str, Any]] = defaultdict(dict)
        for r in scored.values():
            if r["exp"] == exp_name and r["arm"] in (arm_a, arm_b):
                by_case[r["case_id"]][r["arm"]] = r
        a_wins = b_wins = ties = 0
        diffs = []
        for cid, pair in by_case.items():
            if arm_a in pair and arm_b in pair:
                va, vb = float(pair[arm_a][metric]), float(pair[arm_b][metric])
                diffs.append(va - vb)
                if va > vb + 1e-6:
                    a_wins += 1
                elif vb > va + 1e-6:
                    b_wins += 1
                else:
                    ties += 1
        return {
            "pairs": len(diffs),
            "metric": metric,
            f"{arm_a}_wins": a_wins,
            f"{arm_b}_wins": b_wins,
            "ties": ties,
            "mean_delta": round(sum(diffs) / len(diffs), 4) if diffs else 0.0,
        }

    # Also compute pixel MAD between paired arms so we prove when a weight or trigger materially changes pixels
    def paired_pixel_mad(exp_name: str, arm_a: str, arm_b: str) -> float:
        by_case: dict[str, dict[str, Path]] = defaultdict(dict)
        for sid, (img_p, info) in all_results.items():
            if info["exp"] == exp_name and info["arm"] in (arm_a, arm_b):
                by_case[info["case_id"]][info["arm"]] = img_p
        mads = []
        for pair in by_case.values():
            if arm_a in pair and arm_b in pair:
                with Image.open(pair[arm_a]) as ia, Image.open(pair[arm_b]) as ib:
                    aa = np.asarray(ia.convert("RGB"), dtype=np.float32)
                    ab = np.asarray(ib.convert("RGB"), dtype=np.float32)
                    if aa.shape == ab.shape:
                        mads.append(float(np.mean(np.abs(aa - ab))))
        return round(sum(mads) / max(1, len(mads)), 2)

    # Per-style breakdown on Illustrious 24-case prompt format ablation
    per_style_illustrious = {}
    for st in sorted({r["style"] for r in scored.values() if r["exp"] == "prompt_format_illustrious"}):
        for arm in ("community_tags", "artpipe_prose"):
            sub_rows = [r for r in scored.values() if r["exp"] == "prompt_format_illustrious" and r["style"] == st and r["arm"] == arm]
            per_style_illustrious.setdefault(st, {})[arm] = {
                "n": len(sub_rows),
                "pass_rate": round(sum(1 for r in sub_rows if r["pass_all"]) / len(sub_rows), 4),
                "hps_mean": round(sum(r["hps"] for r in sub_rows) / len(sub_rows), 4),
                "mean_p_yes": round(sum(r["mean_p_yes"] for r in sub_rows) / len(sub_rows), 4),
            }

    klein_dev = _manifest_device(saved_state["klein"]["manifest"])
    xl_dev = _manifest_device(saved_state["illustrious"]["manifest"])
    return {
        "measured_on_device": xl_dev or klein_dev or host_gpu,
        "gpu_jobs": {
            "klein": {
                "steps": len(klein_steps),
                "wall_seconds": saved_state["klein"].get("wall_seconds"),
                "measured_on_device": klein_dev,
                "manifest": saved_state["klein"]["manifest"],
            },
            "illustrious": {
                "steps": len(xl_steps),
                "wall_seconds": saved_state["illustrious"].get("wall_seconds"),
                "measured_on_device": xl_dev,
                "manifest": saved_state["illustrious"]["manifest"],
            },
        },
        "total_renders": len(all_results),
        "prompt_format_illustrious_24": {
            "community_tags": summarize_arm("prompt_format_illustrious", "community_tags"),
            "artpipe_prose": summarize_arm("prompt_format_illustrious", "artpipe_prose"),
            "paired_hps": paired_wins("prompt_format_illustrious", "community_tags", "artpipe_prose", "hps"),
            "paired_p_yes": paired_wins("prompt_format_illustrious", "community_tags", "artpipe_prose", "mean_p_yes"),
            "pixel_mad_levels": paired_pixel_mad("prompt_format_illustrious", "community_tags", "artpipe_prose"),
            "by_style": per_style_illustrious,
        },
        "prompt_format_klein_16": {
            "community_sentences": summarize_arm("prompt_format_klein", "community_sentences"),
            "mismatched_tags": summarize_arm("prompt_format_klein", "mismatched_tags"),
            "paired_hps": paired_wins("prompt_format_klein", "community_sentences", "mismatched_tags", "hps"),
            "paired_p_yes": paired_wins("prompt_format_klein", "community_sentences", "mismatched_tags", "mean_p_yes"),
            "pixel_mad_levels": paired_pixel_mad("prompt_format_klein", "community_sentences", "mismatched_tags"),
        },
        "lora_weights": {
            "klein_anatomy_slider_2p60_vs_0p75": {
                "mined_2p60": summarize_arm("lora_weight_klein_slider", "mined_2p60"),
                "default_0p75": summarize_arm("lora_weight_klein_slider", "default_0p75"),
                "paired_hps": paired_wins("lora_weight_klein_slider", "mined_2p60", "default_0p75", "hps"),
                "paired_clean_p_yes": paired_wins("lora_weight_klein_slider", "mined_2p60", "default_0p75", "clean_p_yes"),
                "pixel_mad_levels": paired_pixel_mad("lora_weight_klein_slider", "mined_2p60", "default_0p75"),
            },
            "eyes_illustrious_0p50_vs_0p75": {
                "mined_0p50": summarize_arm("eyes_illustrious", "mined_0p50_trig_on"),
                "default_0p75": summarize_arm("eyes_illustrious", "default_0p75_trig_on"),
                "paired_framing": paired_wins("eyes_illustrious", "mined_0p50_trig_on", "default_0p75_trig_on", "fullbody_framing_p_yes"),
                "paired_hps": paired_wins("eyes_illustrious", "mined_0p50_trig_on", "default_0p75_trig_on", "hps"),
                "pixel_mad_levels": paired_pixel_mad("eyes_illustrious", "mined_0p50_trig_on", "default_0p75_trig_on"),
            },
            "detail_tweaker_1p00_vs_0p75": {
                "mined_1p00": summarize_arm("lora_weight_detail_tweaker", "mined_1p00"),
                "default_0p75": summarize_arm("lora_weight_detail_tweaker", "default_0p75"),
                "paired_hps": paired_wins("lora_weight_detail_tweaker", "mined_1p00", "default_0p75", "hps"),
                "paired_sharpness": paired_wins("lora_weight_detail_tweaker", "mined_1p00", "default_0p75", "sharpness"),
                "pixel_mad_levels": paired_pixel_mad("lora_weight_detail_tweaker", "mined_1p00", "default_0p75"),
            },
        },
        "trigger_words": {
            "klein_koni_header_trigger_anime_style": {
                "trigger_on": summarize_arm("trigger_klein_koni", "trigger_on"),
                "trigger_off": summarize_arm("trigger_klein_koni", "trigger_off"),
                "paired_style_p_yes": paired_wins("trigger_klein_koni", "trigger_on", "trigger_off", "style_p_yes"),
                "paired_anime_cosine": paired_wins("trigger_klein_koni", "trigger_on", "trigger_off", "ref_style_cosine"),
                "pixel_mad_levels": paired_pixel_mad("trigger_klein_koni", "trigger_on", "trigger_off"),
            },
            "eyes_illustrious_corroborated_trigger_perfect_eyes": {
                "trigger_on": summarize_arm("eyes_illustrious", "mined_0p50_trig_on"),
                "trigger_off": summarize_arm("eyes_illustrious", "mined_0p50_trig_off"),
                "paired_eyes_detail": paired_wins("eyes_illustrious", "mined_0p50_trig_on", "mined_0p50_trig_off", "eyes_detail_p_yes"),
                "paired_hps": paired_wins("eyes_illustrious", "mined_0p50_trig_on", "mined_0p50_trig_off", "hps"),
                "pixel_mad_levels": paired_pixel_mad("eyes_illustrious", "mined_0p50_trig_on", "mined_0p50_trig_off"),
            },
        },
    }


def main() -> int:
    home = _canonical_home()
    out_dir = ROOT / "output/civitai"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    abl_path = out_dir / "ablations.json"
    if abl_path.is_file():
        print("[civitai_eval] Step 1/2: Reusing completed ablations.json...", file=sys.stderr, flush=True)
        ablations = json.loads(abl_path.read_text(encoding="utf-8"))
    else:
        print("[civitai_eval] Step 1/2: Running grouped varied-set GPU ablations...", file=sys.stderr, flush=True)
        ablations = build_and_run_varied_ablations(home, out_dir)
        abl_path.write_text(json.dumps(ablations, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("[civitai_eval] Step 2/2: Running reaction weak-label evaluation on matched SFW corpus...", file=sys.stderr, flush=True)
    reaction_eval = run_reaction_weak_label_eval(home, out_dir, max_reviewer_calls=14)
    (out_dir / "reaction_eval.json").write_text(json.dumps(reaction_eval, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "schema": "artpipe.civitai_measurements/1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "measured_on_device": ablations.get("measured_on_device") or _detect_host_gpu(),
        "measured_on": _detect_host_class(),
        "scoring_wall_seconds": round(time.monotonic() - t_start, 2),
        "total_render_wall_seconds": round(
            float((ablations["gpu_jobs"]["klein"].get("wall_seconds") or 0.0))
            + float((ablations["gpu_jobs"]["illustrious"].get("wall_seconds") or 0.0)),
            2,
        ),
        "reaction_weak_label": reaction_eval,
        "varied_set_ablations": ablations,
    }
    (out_dir / "measurements.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Mirror to canonical output/civitai as well so both paths hold the evidence
    canon_out = home / "output/civitai"
    canon_out.mkdir(parents=True, exist_ok=True)
    (canon_out / "measurements.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "measurements": str(out_dir / "measurements.json"), "seconds": summary["scoring_wall_seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
