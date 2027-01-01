"""Build local-only SFW evaluation corpora from public Civitai images (`data/artpipe/civitai/`).

Safety, bench-hygiene, and rights rules:
- Stored exclusively under `/data/artpipe/civitai/` (untracked in Git and never shipped), never under
  `/data/artpipe/validation/` so third-party local-only images never silently enter shared block benches.
- Strictly SFW (`nsfw=None`, `civitai_cache.is_sfw_image` verified before download and before manifest write).
- Uploader rights and exact provenance (`image_id`, `post_id`, `username`, `page_url`, `model_version_ids`,
  `reactions`, `sha256`, `allow_as_reference`) are recorded on every case.
- `allow_as_reference` defaults to `False`; images keep the uploader's copyright and may be used as
  conditioning references only when explicit permissive terms are verified.
- Top-level imports stay stdlib-only.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
from owned_paths import destination, new_text, unlinked
import io
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request

import civitai_cache
import civitai_survey
import paths

CORPUS_SET_NAME = "reaction_corpus"
STYLE_EXEMPLARS_SCHEMA = "artpipe.civitai_style_exemplars/1"
USER_AGENT = "artpipe-civitai-corpus/1.0"


def _rel_path(target: Path) -> str:
    resolved = target.resolve()
    for anc in (Path(paths.runtime_home).resolve(), Path(paths.code_root).resolve()):
        if resolved.is_relative_to(anc):
            return resolved.relative_to(anc).as_posix()
    return target.name

STYLE_EXEMPLAR_SOURCES: tuple[dict[str, Any], ...] = (
    {
        "style": "photoreal",
        "model_queries": [
            {"types": "Checkpoint", "query": "photorealistic", "sort": "Highest Rated", "limit": 10},
            {"types": "LORA", "query": "product photography still life", "sort": "Highest Rated", "limit": 10},
            {"types": "LORA", "query": "landscape photography architecture", "sort": "Highest Rated", "limit": 10},
        ],
        "image_queries": [
            {"baseModels": "SDXL 1.0", "limit": 100},
            {"baseModels": "Flux.2 Klein 4B", "limit": 100},
        ],
        "style_tags": ["photorealistic", "photography"],
    },
    {
        "style": "semi_real",
        "model_queries": [
            {"types": "LORA", "query": "digital painting fantasy illustration", "sort": "Highest Rated", "limit": 12},
            {"types": "LORA", "query": "fantasy prop item concept art", "sort": "Highest Rated", "limit": 12},
            {"types": "LORA", "query": "concept art environment landscape", "sort": "Highest Rated", "limit": 12},
        ],
        "image_queries": [{"baseModels": "SDXL 1.0", "limit": 100}],
        "style_tags": ["semi-realistic", "digital painting"],
    },
    {
        "style": "painterly",
        "model_queries": [
            {"types": "LORA", "query": "watercolor style", "sort": "Highest Rated", "limit": 12},
            {"types": "LORA", "query": "oil painting brushwork", "sort": "Highest Rated", "limit": 12},
            {"types": "LORA", "query": "watercolor landscape still life", "sort": "Highest Rated", "limit": 12},
        ],
        "seed_versions": [(121538, 132247), (264290, 874078), (264290, 1558543)],
        "image_queries": [],
        "style_tags": ["painterly", "traditional media"],
    },
    {
        "style": "cel_anime",
        "model_queries": [
            {"types": "Checkpoint", "query": "animagine illustrious", "sort": "Highest Rated", "limit": 8},
            {"types": "LORA", "query": "anime background scenery", "sort": "Highest Rated", "limit": 12},
            {"types": "LORA", "query": "anime item prop food weapon", "sort": "Highest Rated", "limit": 12},
        ],
        "seed_versions": [(1188071, 1408658), (260267, 403131)],
        "image_queries": [{"baseModels": "Illustrious", "limit": 100}, {"baseModels": "Animagine", "limit": 80}],
        "style_tags": ["anime", "cel shading"],
    },
    {
        "style": "flat_vector",
        "model_queries": [
            {"types": "LORA", "query": "flat color vector", "sort": "Highest Rated", "limit": 12},
            {"types": "LORA", "query": "minimalist vector illustration", "sort": "Highest Rated", "limit": 12},
            {"types": "LORA", "query": "flat vector icon logo landscape", "sort": "Highest Rated", "limit": 12},
        ],
        "seed_versions": [(1132089, 2608616)],
        "image_queries": [],
        "style_tags": ["flat color", "vector"],
    },
    {
        "style": "line_art",
        "model_queries": [
            {"types": "LORA", "query": "lineart ink monochrome", "sort": "Highest Rated", "limit": 12},
            {"types": "LORA", "query": "coloring page line art", "sort": "Highest Rated", "limit": 12},
            {"types": "LORA", "query": "ink sketch architecture object", "sort": "Highest Rated", "limit": 12},
        ],
        "seed_versions": [(264290, 882225), (127018, 2675344)],
        "image_queries": [],
        "style_tags": ["lineart", "ink", "monochrome"],
    },
    {
        "style": "pixel_art",
        "model_queries": [
            {"types": "LORA", "query": "pixel art", "sort": "Highest Rated", "limit": 14},
            {"types": "LORA", "query": "pixel art sprite item icon", "sort": "Highest Rated", "limit": 12},
            {"types": "LORA", "query": "pixel art background landscape", "sort": "Highest Rated", "limit": 12},
        ],
        "seed_versions": [(120096, 135931), (43820, 1352325), (159333, 443092), (478196, 531827)],
        "image_queries": [],
        "style_tags": ["pixel art", "pixelart"],
    },
    {
        "style": "toon_3d",
        "model_queries": [
            {"types": "LORA", "query": "3d cartoon pixar toy", "sort": "Highest Rated", "limit": 12},
            {"types": "LORA", "query": "3d clay render stylized", "sort": "Highest Rated", "limit": 12},
            {"types": "LORA", "query": "3d isometric room icon object", "sort": "Highest Rated", "limit": 12},
        ],
        "image_queries": [],
        "style_tags": ["3d", "toon 3d", "stylized 3d"],
    },
)

STRICT_PROMPT_STYLE_RES: dict[str, re.Pattern[str]] = {
    "pixel_art": re.compile(r"\b(?:pixel\s*art|pixelart|16[- ]bit|8[- ]bit|pixel\s+sprite|pixelated|dot\s+art)\b", re.I),
    "line_art": re.compile(r"(?<!no\s)(?<!without\s)\b(?:line\s*art|lineart|monochrome|pen\s+and\s+ink|ink\s+drawing|ink\s+sketch|coloring\s+(?:page|book)|black\s+and\s+white\s+(?:ink|sketch|line)|greyscale,\s*monochrome)\b", re.I),
    "flat_vector": re.compile(r"\b(?:flat\s+vector|vector\s+art|vector\s+illustration|flat\s+colou?rs?|minimalist\s+vector|svg|flat\s+design|corporate\s+memphis|lineless\s+flat)\b", re.I),
    "toon_3d": re.compile(r"\b(?:3d\s+(?:render|cartoon|model|style|icon|illustration|character|isometric)|pixar|clay\s+render|claymation|stylized\s+3d|toon\s+3d|vinyl\s+toy|blind\s+box|figurine|blender|cinema\s*4d)\b", re.I),
    "painterly": re.compile(r"\b(?:watercolou?r|oil\s+painting|impasto|gouache|acrylic\s+painting|brush\s*strokes?|painterly|traditional\s+media|canvas\s+texture|oil\s+on\s+canvas)\b", re.I),
    "photoreal": re.compile(r"\b(?:photorealistic|photoreal|raw\s+photo|dslr|35mm|50mm|85mm|photograph|photography|film\s+grain|kodak|fujifilm|hyperrealistic\s+photo|realistic\s+photo)\b", re.I),
    "cel_anime": re.compile(r"\b(?:anime(?:\s+style|\s+coloring|\s+screencap|\s+screenshot)?|cel\s+shad(?:ed|ing)|2d\s+anime|manga\s+color)\b", re.I),
    "semi_real": re.compile(r"\b(?:semi[- ]?realistic|semi[- ]?real|digital\s+painting|concept\s+art|fantasy\s+illustration|matte\s+painting|stylized\s+digital\s+illustration)\b", re.I),
}

STRICT_TAG_STYLE_RES: dict[str, re.Pattern[str]] = {
    "pixel_art": re.compile(r"\b(?:pixel\s*art|pixelart|8-bit|16-bit)\b", re.I),
    "line_art": re.compile(r"\b(?:line\s*art|lineart|monochrome|coloring\s+book|pen\s+and\s+ink)\b", re.I),
    "flat_vector": re.compile(r"\b(?:vector|flat\s+colou?r|flat\s+design)\b", re.I),
    "toon_3d": re.compile(r"\b(?:3d|pixar|clay|figurine|blind\s+box|toy)\b", re.I),
    "painterly": re.compile(r"\b(?:watercolou?r|oil\s+painting|impasto|gouache|traditional\s+media|painterly|acrylic)\b", re.I),
    "photoreal": re.compile(r"\b(?:photorealistic|photography|realistic\s+photo|photo)\b", re.I),
    "cel_anime": re.compile(r"\b(?:anime|manga|cel\s+shading)\b", re.I),
    "semi_real": re.compile(r"\b(?:semi[- ]?realistic|digital\s+painting|concept\s+art)\b", re.I),
}

_STRICT_HUMAN_RE = re.compile(
    r"\b(?:1girl|1boy|2girls|2boys|multiple\s+girls|multiple\s+boys|woman|women|man|men|girl|boy|"
    r"person|people|lady|gentleman|knight|warrior|wizard|witch|mage|elf|princess|prince|samurai|"
    r"cyberpunk\s+girl|portrait\s+of\s+a|face\s+focus|upper\s+body|full\s+body|cowboy\s+shot|chibi\s+girl)\b",
    re.I,
)
_STRICT_OBJECT_RE = re.compile(
    r"\b(?:still\s+life|single\s+object|product\s+shot|game\s+item|game\s+icon|prop|potion|bottle|"
    r"flask|lantern|lamp|sword|dagger|axe|shield|bow|weapon|helmet|crown|ring|amulet|gem|crystal|"
    r"chest|book|scroll|mug|cup|teapot|coffee|cake|food|fruit|apple|burger|sushi|flower|bouquet|"
    r"vase|plant|bonsai|chair|table|clock|watch|camera|car|truck|vehicle|spaceship|boat|shoe|sneaker|"
    r"bag|backpack|key|coin|trophy|guitar|violin|piano|toy\s+car|plushie| skull)\b",
    re.I,
)
_STRICT_SCENE_RE = re.compile(
    r"\b(?:scenery|landscape|cityscape|seascape|skyline|panoramic|wide\s+shot|establishing\s+shot|"
    r"environment|forest|woods|jungle|mountain|mountains|valley|canyon|river|lake|waterfall|ocean|"
    r"beach|desert|meadow|field|garden|park|street|alley|road|village|town|city|castle|palace|"
    r"temple|shrine|church|cathedral|ruins|bridge|harbor|interior|room|bedroom|living\s+room|"
    r"kitchen|library|cafe|tavern|shop|classroom|corridor|hallway|dungeon|cave|cabin|cottage|house|architecture)\b",
    re.I,
)
_ISOLATED_BG_RE = re.compile(r"\b(?:simple\s+background|white\s+background|grey\s+background|black\s+background|isolated\s+on)\b", re.I)


def strict_one_style_and_subject(
    prompt: str | None,
    model_tags: Sequence[str],
    *,
    target_style: str,
    base_model: str | None = None,
) -> tuple[bool, str | None, list[str]]:
    """Return `(agrees_on_target_style_only, strict_subject, clean_style_tags)`."""
    pr = (prompt or "").strip()
    if len(pr) < 10:
        return False, None, []
    low = pr.lower()

    matched_prompt_styles = {s for s, rx in STRICT_PROMPT_STYLE_RES.items() if rx.search(low)}
    # Allow Danbooru anime checkpoints (Illustrious/NoobAI/Animagine) to qualify for cel_anime when zero other styles match
    if (
        target_style == "cel_anime"
        and not matched_prompt_styles
        and any(b in str(base_model or "").lower() for b in ("illustrious", "noob", "animagine", "pony"))
        and any(tok in low for tok in ("1girl", "1boy", "scenery", "no humans", "solo"))
    ):
        matched_prompt_styles.add("cel_anime")

    if matched_prompt_styles != {target_style}:
        return False, None, []

    clean_mtags = [str(t).strip() for t in (model_tags or ()) if str(t).strip()]
    matched_tag_styles = {
        s
        for s, rx in STRICT_TAG_STYLE_RES.items()
        for t in clean_mtags
        if rx.search(t)
    }
    # Reject if model tags assert any of the OTHER 7 styles (e.g. a painterly watercolor LoRA tagged 'anime'!)
    if matched_tag_styles - {target_style}:
        return False, None, []

    has_human = bool(_STRICT_HUMAN_RE.search(low)) and "no humans" not in low
    has_obj = bool(_STRICT_OBJECT_RE.search(low))
    has_scene = bool(_STRICT_SCENE_RE.search(low))
    isolated_bg = bool(_ISOLATED_BG_RE.search(low))

    subj: str | None = None
    if has_human and not ("no humans" in low):
        subj = "character"
    elif not has_human:
        if has_obj and (isolated_bg or not has_scene):
            subj = "object"
        elif has_scene and not isolated_bg:
            subj = "scene"
        elif has_obj:
            subj = "object"
        elif "no humans" in low and not isolated_bg:
            subj = "scene"

    if subj is None:
        return False, None, []

    spec_tags = next((s["style_tags"] for s in STYLE_EXEMPLAR_SOURCES if s["style"] == target_style), [target_style])
    kept_tags = list(dict.fromkeys([
        *spec_tags,
        *[
            t for t in clean_mtags[:6]
            if not any(rx.search(t) for s, rx in STRICT_TAG_STYLE_RES.items() if s != target_style)
        ][:2],
    ]))
    return True, subj, kept_tags

# Style queries mapped to Artpipe's 8 standard validation styles and 3 subjects.
DEFAULT_STRATA: tuple[dict[str, Any], ...] = (
    {"style": "photoreal", "subject": "character", "baseModels": "SDXL 1.0", "keyword": "portrait photo"},
    {"style": "photoreal", "subject": "scene", "baseModels": "Flux.2 Klein 4B", "keyword": "landscape"},
    {"style": "semi_real", "subject": "character", "baseModels": "SDXL 1.0", "keyword": "digital painting"},
    {"style": "painterly", "subject": "scene", "baseModels": "SDXL 1.0", "keyword": "oil painting"},
    {"style": "cel_anime", "subject": "character", "baseModels": "Illustrious", "keyword": "1girl"},
    {"style": "cel_anime", "subject": "scene", "baseModels": "NoobAI", "keyword": "scenery"},
    {"style": "flat_vector", "subject": "object", "baseModels": "SDXL 1.0", "keyword": "vector"},
    {"style": "line_art", "subject": "character", "baseModels": "Illustrious", "keyword": "lineart"},
    {"style": "pixel_art", "subject": "object", "baseModels": "SDXL 1.0", "keyword": "pixel"},
    {"style": "toon_3d", "subject": "object", "baseModels": "ZImageTurbo", "keyword": "3d"},
)


def infer_style_and_subject(prompt: str | None, fallback_style: str = "semi_real", fallback_subject: str = "character") -> tuple[str, str]:
    """Infer `(style, subject)` conservatively from prompt keywords when available."""
    low = (prompt or "").lower()
    style = fallback_style
    if any(w in low for w in ("pixel art", "pixelart", "16-bit", "8-bit", "sprite")):
        style = "pixel_art"
    elif any(w in low for w in ("lineart", "line art", "monochrome, sketch", "ink drawing", "coloring page")):
        style = "line_art"
    elif any(w in low for w in ("flat color", "vector", "minimalist icon", "flat illustration")):
        style = "flat_vector"
    elif any(w in low for w in ("3d render", "pixar", "blender", "chibi 3d", "clay render", "isometric 3d")):
        style = "toon_3d"
    elif any(w in low for w in ("watercolor", "oil painting", "impasto", "gouache", "brush stroke", "painterly")):
        style = "painterly"
    elif any(w in low for w in ("photorealistic", "raw photo", "35mm", "dslr", "photograph")):
        style = "photoreal"
    elif any(w in low for w in ("1girl", "1boy", "anime", "cel shading", "manga")):
        style = "cel_anime"

    has_human = bool(re.search(r"\b(?:1girl|1boy|2girls|woman|women|man|men|girl|boy|character|portrait|knight|warrior)\b", low))
    has_obj = bool(re.search(r"\b(?:still life|single object|weapon|potion|lantern|icon|prop|food|bottle|sword|lamp)\b", low))
    has_scene = bool(re.search(r"\b(?:scenery|landscape|architecture|street|interior|forest|mountains|clearing|village)\b", low))

    subject = fallback_subject
    if has_obj and not has_human:
        subject = "object"
    elif (has_scene or "no humans" in low) and not has_human:
        subject = "scene"
    elif has_human:
        subject = "character"
    return style, subject


def _download_verified_png(url: str, dest_png: Path, *, max_bytes: int = 15 * 1024 * 1024, timeout: float = 30.0) -> dict[str, Any]:
    """Download a public image URL, decode with Pillow, and re-encode clean RGB/RGBA PNG."""
    from PIL import Image

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "image/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"Image exceeds per-file byte limit ({max_bytes} bytes)")
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        mode = "RGBA" if ("A" in im.getbands()) else "RGB"
        converted = im.convert(mode)
        w, h = converted.size
        if min(w, h) < 128 or max(w, h) > 4096:
            raise ValueError(f"Image dimensions {w}x{h} outside validation range 128..4096")
        dest_png.parent.mkdir(parents=True, exist_ok=True)
        with dest_png.open("xb") as stream:
            converted.save(stream, format="PNG")
    sha256 = hashlib.sha256(dest_png.read_bytes()).hexdigest()
    return {"size": [w, h], "mode": mode, "bytes": dest_png.stat().st_size, "sha256": sha256}


def build_matched_reaction_corpus(
    *,
    corpus_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    pairs_target: int = 12,
    max_total_bytes: int = 150 * 1024 * 1024,
    min_interval_s: float = 0.25,
) -> dict[str, Any]:
    """Build a local SFW `artpipe.block_cases/1` set with matched high- vs low-reaction pairs per model version.

    Stored under `data/artpipe/civitai/reaction_corpus/` (outside `data/artpipe/validation/`) so local-only
    third-party images never silently enter shared cross-machine block benches.
    """
    cdir = Path(cache_dir).resolve() if cache_dir is not None else civitai_cache.default_cache_dir()
    set_dir = Path(corpus_dir).resolve() if corpus_dir is not None else (cdir / CORPUS_SET_NAME)
    set_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = set_dir / "manifest.json"

    # Gather SFW single-pass images with complete metadata across cached image responses first
    by_family: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    target_families = ("sdxl_base", "illustrious", "noobai", "animagine", "klein_4b", "zimage_turbo", "qwen_image")

    for fam in civitai_survey.FAMILIES:
        if fam["id"] not in target_families:
            continue
        fam_copy = {**fam, "target": 100}
        raw_items = civitai_survey.fetch_family_images(fam_copy, cache_dir=cdir, min_interval_s=min_interval_s)
        rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for it in raw_items:
            if not civitai_cache.is_sfw_image(it):
                continue
            parsed = civitai_survey.parse_image_record(it, is_edit_family=bool(fam.get("is_edit_family")))
            if parsed.get("single_pass") and parsed.get("prompt") and parsed.get("url"):
                rows.append((it, parsed))
        if len(rows) >= 4:
            rows.sort(key=lambda pair: -int(pair[1]["reactions"]))
            by_family[fam["id"]] = rows

    # Construct matched (high_reaction, low_reaction) pairs within each family
    selected_pairs: list[tuple[str, tuple[dict[str, Any], dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]]] = []
    per_fam = max(1, (pairs_target + max(1, len(by_family)) - 1) // max(1, len(by_family)))
    for fam_id, rows in by_family.items():
        n = len(rows)
        for p_idx in range(min(per_fam, n // 4)):
            hi = rows[p_idx]
            lo = rows[max(p_idx + 2, n - 1 - p_idx)]
            if hi[1]["reactions"] <= lo[1]["reactions"]:
                continue
            selected_pairs.append((fam_id, hi, lo))
            if len(selected_pairs) >= pairs_target:
                break
        if len(selected_pairs) >= pairs_target:
            break

    cases: list[dict[str, Any]] = []
    downloaded_bytes = 0
    reused_count = 0
    downloaded_count = 0

    for pair_idx, (fam_id, hi_pair, lo_pair) in enumerate(selected_pairs, 1):
        pair_id = f"pair_{pair_idx:02d}_{fam_id}"
        pair_downloaded: list[dict[str, Any]] = []
        ok_both = True
        for tier, (raw_im, parsed_im) in (("high", hi_pair), ("low", lo_pair)):
            iid = int(raw_im["id"])
            case_id = f"{fam_id}_{tier}_{iid}"
            rel_img = f"cases/{case_id}/image.png"
            abs_img = destination(set_dir, rel_img)
            try:
                if abs_img.is_file() and abs_img.stat().st_size > 256:
                    from PIL import Image
                    with Image.open(abs_img) as existing_im:
                        w, h = existing_im.size
                        mode = existing_im.mode
                    info = {
                        "size": [w, h],
                        "mode": mode,
                        "bytes": abs_img.stat().st_size,
                        "sha256": hashlib.sha256(abs_img.read_bytes()).hexdigest(),
                    }
                    reused_count += 1
                else:
                    if downloaded_bytes >= max_total_bytes:
                        ok_both = False
                        break
                    time.sleep(min_interval_s)
                    info = _download_verified_png(str(raw_im["url"]), abs_img)
                    downloaded_bytes += info["bytes"]
                    downloaded_count += 1
            except (OSError, urllib.error.URLError, ValueError):
                ok_both = False
                break

            style, subject = infer_style_and_subject(
                parsed_im.get("prompt"),
                fallback_style="cel_anime" if fam_id in ("illustrious", "noobai", "animagine") else "semi_real",
                fallback_subject="character",
            )
            pair_downloaded.append({
                "id": case_id,
                "style": style,
                "subject": subject,
                "image": rel_img,
                "props": {
                    "size": info["size"],
                    "mode": info["mode"],
                    "alpha": "soft" if info["mode"] == "RGBA" else "none",
                    "bit_depth": 8,
                    "palette": False,
                },
                "tags": ["civitai_collected", f"tier_{tier}", f"family_{fam_id}", pair_id],
                "source": {
                    "kind": "collected",
                    "provider": "civitai",
                    "family": fam_id,
                    "pair_id": pair_id,
                    "reaction_tier": tier,
                    "image_id": iid,
                    "post_id": raw_im.get("postId"),
                    "username": raw_im.get("username"),
                    "url": raw_im.get("url"),
                    "page_url": f"https://civitai.com/images/{iid}",
                    "created_at": raw_im.get("createdAt"),
                    "base_model": raw_im.get("baseModel"),
                    "model_version_ids": raw_im.get("modelVersionIds") or [],
                    "reactions": parsed_im["reactions"],
                    "stats": raw_im.get("stats") or {},
                    "prompt": parsed_im.get("prompt"),
                    "negative": parsed_im.get("negative"),
                    "steps": parsed_im.get("steps"),
                    "cfg": parsed_im.get("cfg"),
                    "sampler": parsed_im.get("sampler"),
                    "scheduler": parsed_im.get("scheduler"),
                    "seed": parsed_im.get("seed"),
                    "bytes": info["bytes"],
                    "sha256": info["sha256"],
                    "allow_as_reference": False,
                },
                "licence": (
                    "Uploader copyright retained (public Civitai gallery image, SFW nsfw=None; "
                    "stored locally under untracked data/artpipe/civitai/ for quality-metric evaluation only; "
                    "never commit, ship, or use as a generation reference)."
                ),
            })
        if ok_both and len(pair_downloaded) == 2:
            cases.extend(pair_downloaded)

    manifest = {
        "schema": "artpipe.block_cases/1",
        "set": CORPUS_SET_NAME,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "builder": "tools/artpipe/civitai_corpus.py",
        "local_only": True,
        "allow_as_reference": False,
        "pairs": len(cases) // 2,
        "cases": cases,
    }
    tmp = manifest_path.with_suffix(".json.tmp")
    unlinked(manifest_path)
    if manifest_path.exists() and json.loads(manifest_path.read_text()).get("schema") != manifest["schema"]:
        raise ValueError(f"Unrecognized corpus manifest {manifest_path}")
    new_text(tmp, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(manifest_path)

    return {
        "ok": True,
        "manifest": _rel_path(manifest_path),
        "cases": len(cases),
        "pairs": len(cases) // 2,
        "downloaded": downloaded_count,
        "reused": reused_count,
        "downloaded_bytes": downloaded_bytes,
    }


def build_style_exemplars(
    *,
    cache_dir: str | Path | None = None,
    subject_quotas: dict[str, int] | None = None,
    max_total_bytes: int = 380 * 1024 * 1024,
    min_interval_s: float = 0.18,
) -> dict[str, Any]:
    """Populate untracked SFW style-tagged exemplar sets under `data/artpipe/civitai/style_exemplars/`.

    Enforces strict one-of-eight style agreement (prompt + model tags agree on exactly one style, dropping
    any cross-style conflicts) and subject quotas (`{"character": 6, "object": 5, "scene": 5}` per style).
    """
    cdir = Path(cache_dir).resolve() if cache_dir is not None else civitai_cache.default_cache_dir()
    out_root = destination(cdir, "style_exemplars")
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.json"
    quotas = dict(subject_quotas or {"character": 6, "object": 5, "scene": 5})

    # Pre-scan all already-cached /api/v1/images entries once so existing SFW surveys feed object/scene quotas for free!
    cached_images_pool: list[dict[str, Any]] = []
    seen_pool_ids: set[int] = set()
    for ent in civitai_cache.iter_entries(resource="images", cache_dir=cdir):
        resp = ent.get("response")
        if not isinstance(resp, dict):
            continue
        for im in (resp.get("items") or []):
            if not isinstance(im, dict) or not civitai_cache.is_sfw_image(im) or im.get("type", "image") != "image":
                continue
            iid = im.get("id")
            if isinstance(iid, int) and iid not in seen_pool_ids and im.get("url"):
                seen_pool_ids.add(iid)
                cached_images_pool.append(im)

    exemplars: list[dict[str, Any]] = []
    counts_by_style: dict[str, int] = {}
    counts_by_style_subject: dict[str, dict[str, int]] = {}
    total_by_subject: dict[str, int] = {"character": 0, "object": 0, "scene": 0}
    downloaded_bytes = 0
    downloaded_count = 0
    reused_count = 0
    global_seen_ids: set[int] = set()

    for spec in STYLE_EXEMPLAR_SOURCES:
        style = spec["style"]
        version_sources: list[tuple[int | None, int, list[str], list[str]]] = []
        seen_vids: set[int] = set()

        for mid_s, vid_s in spec.get("seed_versions", ()):
            if vid_s not in seen_vids:
                seen_vids.add(vid_s)
                m_doc = None
                try:
                    m_doc = civitai_cache.fetch_json(f"/api/v1/models/{mid_s}", cache_dir=cdir, min_interval_s=min_interval_s, sfw_only=True)
                except (OSError, urllib.error.URLError, ValueError):
                    m_doc = None
                comm = (m_doc.get("allowCommercialUse") or []) if isinstance(m_doc, dict) else []
                mtags = (m_doc.get("tags") or []) if isinstance(m_doc, dict) else []
                version_sources.append((mid_s, vid_s, list(mtags), comm if isinstance(comm, list) else [str(comm)]))

        for mq in spec.get("model_queries", ()):
            try:
                mdoc = civitai_cache.fetch_json("/api/v1/models", {**mq, "nsfw": "false"}, cache_dir=cdir, min_interval_s=min_interval_s, sfw_only=True)
            except (OSError, urllib.error.URLError, ValueError):
                continue
            for m in (mdoc.get("items") or []) if isinstance(mdoc, dict) else []:
                if not isinstance(m, dict) or m.get("nsfw") is True:
                    continue
                mtags = [str(t) for t in (m.get("tags") or [])]
                # Skip models whose own Civitai tags assert a conflicting style!
                tag_styles = {s for s, rx in STRICT_TAG_STYLE_RES.items() for t in mtags if rx.search(t)}
                if tag_styles - {style}:
                    continue
                comm = m.get("allowCommercialUse") or []
                for v in (m.get("modelVersions") or [])[:1]:
                    vid = v.get("id")
                    if isinstance(vid, int) and vid not in seen_vids:
                        seen_vids.add(vid)
                        version_sources.append((m.get("id"), vid, mtags, comm if isinstance(comm, list) else [str(comm)]))

        by_subj_candidates: dict[str, list[tuple[int, dict[str, Any], dict[str, Any], int | None, int | None, list[str], list[str]]]] = {
            "character": [],
            "object": [],
            "scene": [],
        }
        seen_style_iids: set[int] = set()

        def _try_accept_candidate(im: dict[str, Any], mid: int | None, vid: int | None, mtags: list[str], comm: list[str]) -> None:
            if not civitai_cache.is_sfw_image(im) or im.get("type", "image") != "image":
                return
            iid = im.get("id")
            if not isinstance(iid, int) or iid in global_seen_ids or iid in seen_style_iids or not im.get("url"):
                return
            parsed = civitai_survey.parse_image_record(im)
            ok_style, subj, clean_tags = strict_one_style_and_subject(
                parsed.get("prompt"), mtags, target_style=style, base_model=im.get("baseModel")
            )
            if not ok_style or subj not in by_subj_candidates:
                return
            seen_style_iids.add(iid)
            by_subj_candidates[subj].append((int(parsed.get("reactions") or 0), im, parsed, mid, vid, clean_tags, comm))

        # 1. Check pre-cached SFW survey images first (zero network!)
        for im in cached_images_pool:
            mv_list = im.get("modelVersionIds") or []
            p_vid = int(mv_list[0]) if mv_list and isinstance(mv_list[0], int) else None
            _try_accept_candidate(im, None, p_vid, [], [])

        # 2. Fetch version images across style-matched models (up to 22 versions if object/scene still need candidates)
        for mid, vid, mtags, comm in version_sources[:24]:
            if all(len(by_subj_candidates[sb]) >= quotas[sb] * 2 for sb in quotas):
                break
            try:
                idoc = civitai_cache.fetch_json(
                    "/api/v1/images",
                    {
                        "modelVersionId": vid,
                        "nsfw": "None",
                        "withMeta": True,
                        "sort": "Most Reactions",
                        "period": "AllTime",
                        "limit": 60,
                    },
                    cache_dir=cdir,
                    min_interval_s=min_interval_s,
                    sfw_only=True,
                )
            except (OSError, urllib.error.URLError, ValueError):
                continue
            for im in (idoc.get("items") or []) if isinstance(idoc, dict) else []:
                _try_accept_candidate(im, mid, vid, mtags, comm)

        # 3. Supplemental image_queries
        for iq in spec.get("image_queries", ()):
            if all(len(by_subj_candidates[sb]) >= quotas[sb] * 2 for sb in quotas):
                break
            try:
                idoc = civitai_cache.fetch_json(
                    "/api/v1/images",
                    {**iq, "nsfw": "None", "withMeta": True, "sort": "Most Reactions", "period": "AllTime"},
                    cache_dir=cdir,
                    min_interval_s=min_interval_s,
                    sfw_only=True,
                )
            except (OSError, urllib.error.URLError, ValueError):
                continue
            for im in (idoc.get("items") or []) if isinstance(idoc, dict) else []:
                mv_list = im.get("modelVersionIds") or []
                p_vid = int(mv_list[0]) if mv_list and isinstance(mv_list[0], int) else None
                _try_accept_candidate(im, None, p_vid, [], [])

        style_subj_counts = {"character": 0, "object": 0, "scene": 0}
        used_posts: set[Any] = set()
        for subj in ("character", "object", "scene"):
            cands = by_subj_candidates[subj]
            cands.sort(key=lambda row: (-row[0], -int(row[1].get("id") or 0)))
            target_n = quotas.get(subj, 0)
            for pass_allow_same_post in (False, True):
                if style_subj_counts[subj] >= target_n:
                    break
                for rx, im, parsed, mid, vid, clean_tags, comm in cands:
                    if style_subj_counts[subj] >= target_n:
                        break
                    iid = int(im["id"])
                    if iid in global_seen_ids:
                        continue
                    post_key = im.get("postId") or im.get("username") or iid
                    if not pass_allow_same_post and post_key in used_posts:
                        continue
                    rel_img = f"images/{style}/{iid}.png"
                    abs_img = destination(out_root, rel_img)
                    try:
                        if abs_img.is_file() and abs_img.stat().st_size > 256:
                            from PIL import Image
                            with Image.open(abs_img) as existing_im:
                                w, h = existing_im.size
                                mode = existing_im.mode
                            info = {
                                "size": [w, h],
                                "mode": mode,
                                "bytes": abs_img.stat().st_size,
                                "sha256": hashlib.sha256(abs_img.read_bytes()).hexdigest(),
                            }
                            reused_count += 1
                        else:
                            if downloaded_bytes >= max_total_bytes:
                                break
                            time.sleep(min_interval_s)
                            info = _download_verified_png(str(im["url"]), abs_img)
                            downloaded_bytes += info["bytes"]
                            downloaded_count += 1
                    except (OSError, urllib.error.URLError, ValueError):
                        continue

                    global_seen_ids.add(iid)
                    used_posts.add(post_key)
                    style_subj_counts[subj] += 1
                    total_by_subject[subj] += 1
                    mv_ids = [int(x) for x in (im.get("modelVersionIds") or []) if isinstance(x, int)]
                    if vid and vid not in mv_ids:
                        mv_ids = [vid, *mv_ids]

                    exemplars.append({
                        "id": f"{style}_{iid}",
                        "style": style,
                        "style_tags": clean_tags,
                        "subject": subj,
                        "image": rel_img,
                        "local_path": rel_img,
                        "width": info["size"][0],
                        "height": info["size"][1],
                        "mode": info["mode"],
                        "bytes": info["bytes"],
                        "sha256": info["sha256"],
                        "source_url": str(im["url"]),
                        "page_url": f"https://civitai.com/images/{iid}",
                        "image_id": iid,
                        "post_id": im.get("postId"),
                        "username": im.get("username"),
                        "created_at": im.get("createdAt"),
                        "base_model": im.get("baseModel"),
                        "model_id": mid,
                        "model_version_id": vid,
                        "model_version_ids": mv_ids,
                        "reactions": rx,
                        "stats": im.get("stats") or {},
                        "prompt": str(parsed.get("prompt") or "")[:400],
                        "rights": {
                            "copyright": "Retained by Civitai uploader (Civitai Terms of Service)",
                            "nsfw": "None",
                            "usage_scope": "local_eval_only",
                            "local_eval_only": True,
                            "never_commit": True,
                            "allow_redistribution": False,
                            "allow_as_generation_reference": False,
                            "commercial_images": False,
                            "model_allow_commercial_use": comm,
                        },
                    })
        counts_by_style[style] = sum(style_subj_counts.values())
        counts_by_style_subject[style] = style_subj_counts

    # A selection change only changes the manifest. Keep every download and
    # never infer ownership from the filename or from membership in images/.
    doc = {
        "schema": STYLE_EXEMPLARS_SCHEMA,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root": _rel_path(out_root),
        "local_only": True,
        "never_commit": True,
        "strict_single_style_agreement": True,
        "target_subject_quotas": quotas,
        "styles": [s["style"] for s in STYLE_EXEMPLAR_SOURCES],
        "counts_by_style": counts_by_style,
        "counts_by_style_and_subject": counts_by_style_subject,
        "total_by_subject": total_by_subject,
        "total_exemplars": len(exemplars),
        "exemplars": exemplars,
    }
    tmp = manifest_path.with_suffix(".json.tmp")
    unlinked(manifest_path)
    if manifest_path.exists() and json.loads(manifest_path.read_text()).get("schema") != doc["schema"]:
        raise ValueError(f"Unrecognized corpus manifest {manifest_path}")
    new_text(tmp, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(manifest_path)

    return {
        "ok": True,
        "manifest": _rel_path(manifest_path),
        "counts_by_style": counts_by_style,
        "counts_by_style_and_subject": counts_by_style_subject,
        "total_by_subject": total_by_subject,
        "total_exemplars": len(exemplars),
        "downloaded": downloaded_count,
        "reused": reused_count,
        "dropped_stale_files": 0,
        "downloaded_bytes": downloaded_bytes,
    }


if __name__ == "__main__":
    import sys as _sys

    if _sys.argv[1:2] == ["exemplars"]:
        print(json.dumps(build_style_exemplars(), indent=2))
    else:
        print(json.dumps(build_matched_reaction_corpus(), indent=2))
