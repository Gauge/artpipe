"""Stratified Civitai image corpus for generative-gap research (local research use only, never committed).

Stages (each resumable; every API response is cached on disk):
  pool      Fetch candidate images from the public Civitai API: per base-model family (several periods) and
            per tag group (checkpoints and LoRAs carrying a style or subject tag, or direct image tag IDs).
            Content filtering is opt-in as for every Civitai query (`--sfw`, `civitai_sfw`,
            ARTPIPE_CIVITAI_SFW): with it, queries ask `nsfw=None`, items are re-checked and explicit prompts
            dropped. Minor-suggesting and text-only prompts are always dropped.
  select    Label style, subject and genre from the prompt, then pick a stratified set: round-robin over
            streams by within-stream reaction rank, with caps per style, subject and family.
  download  Fetch the selected original images (polite, few connections).

Reaction weight = like + heart + 0.5 laugh + 0.5 cry (same as `civitai_survey.REACTION_WEIGHTS`).
Layout under `<data>/artpipe/civitai/gap_corpus/`: api/ (cached responses), pool.jsonl, corpus.jsonl, images/.
A Civitai API key is optional and read by file path only (`civitai_key_file` setting or ARTPIPE_CIVITAI_KEY_FILE);
it is sent only as an `Authorization` header and is never printed, logged, cached or put in a URL.
With `--sfw` the key, when set, is also sent on the rated-safe API queries; image downloads never carry it.
No prompt, image or account detail goes anywhere but these folders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

BASE = "https://civitai.com"
UA = "artpipe-research/1.0"
WEIGHTS = {"likeCount": 1.0, "heartCount": 1.0, "laughCount": 0.5, "cryCount": 0.5}
MIN_INTERVAL = 1.2

# Base-model families to stream (value of the API `baseModels` filter). Generate-with and approximate-with.
FAMILIES = [
    "SD 1.5", "SD 1.5 Hyper", "SDXL 1.0", "SDXL Lightning", "SDXL Hyper", "SDXL Turbo", "Pony", "Pony V7",
    "Illustrious", "NoobAI", "Anima", "Flux.1 D", "Flux.1 S", "Flux.1 Krea", "Flux.1 Kontext", "Flux.2 D",
    "Flux.2 Klein 4B", "Flux.2 Klein 9B", "Qwen", "ZImageTurbo", "ZImageBase", "Chroma", "HiDream", "SD 3",
    "SD 3.5 Large", "SD 3.5 Medium", "Stable Cascade", "Kolors", "Playground v2", "Krea 2", "Krea 2 Turbo",
    "Ernie", "Boogu", "AuraFlow", "Lumina", "PixArt E", "Seedream", "Imagen4", "OpenAI",
]
PERIODS = ["AllTime", "Year", "Month"]

# Tag groups: (group label, model tag). Streams come from the most downloaded checkpoints and LoRAs with the tag.
TAG_GROUPS = [
    ("pixel_art", "pixel art"), ("pixel_art", "pixelart"), ("sprite", "sprite"), ("tileset", "tileset"),
    ("watercolor", "watercolor"), ("oil_painting", "oil painting"), ("ink", "ink"), ("line_art", "line art"),
    ("sketch", "sketch"), ("pencil", "pencil"), ("charcoal", "charcoal"), ("gouache", "gouache"),
    ("comic", "comic"), ("manga", "manga"), ("chibi", "chibi"), ("vector", "vector"), ("flat", "flat design"),
    ("lowpoly", "low poly"), ("isometric", "isometric"), ("3d", "3d render"), ("clay", "clay"),
    ("stained_glass", "stained glass"), ("vaporwave", "vaporwave"), ("synthwave", "synthwave"),
    ("surreal", "surreal"), ("abstract", "abstract"), ("photoreal", "photorealistic"), ("cinematic", "cinematic"),
    ("landscape", "landscape"), ("architecture", "architecture"), ("vehicle", "vehicle"), ("car", "car"),
    ("animal", "animal"), ("creature", "creature"), ("dragon", "dragon"), ("food", "food"),
    ("product", "product design"), ("interior", "interior design"), ("fantasy", "fantasy"), ("scifi", "sci-fi"),
    ("cyberpunk", "cyberpunk"), ("horror", "horror"), ("cartoon", "cartoon"), ("concept_art", "concept art"),
    ("game_asset", "game asset"), ("icon", "icon"), ("logo", "logo"), ("typography", "typography"),
    ("poster", "poster"), ("mecha", "mecha"), ("robot", "robot"), ("flower", "flower"), ("fashion", "fashion"),
    ("space", "space"), ("steampunk", "steampunk"), ("storybook", "storybook"), ("tarot", "tarot"),
    ("anthro", "anthro"), ("sticker", "sticker"), ("papercraft", "papercraft"), ("ukiyoe", "ukiyo-e"),
    ("art_nouveau", "art nouveau"), ("impressionism", "impressionism"), ("pop_art", "pop art"),
    ("graffiti", "graffiti"), ("tattoo", "tattoo"), ("miniature", "miniature"), ("diorama", "diorama"),
    ("embroidery", "embroidery"), ("neon", "neon"), ("monster", "monster"), ("character_design", "character design"),
    ("texture", "texture"), ("pattern", "pattern"), ("wallpaper", "wallpaper"), ("minimalist", "minimalist"),
    ("vintage", "vintage"), ("retro", "retro"), ("ghibli", "ghibli"), ("pixar", "pixar"), ("lego", "lego"),
    ("toy", "toy"), ("figurine", "figurine"), ("portrait", "portrait"), ("macro", "macro"), ("underwater", "underwater"),
    ("city", "city"), ("map", "map"), ("ui", "ui"), ("anime", "anime"), ("realistic_anime", "semi-realistic"),
    ("fairy_tale", "fairy tale"), ("medieval", "medieval"), ("western", "western"), ("sports", "sports"),
    ("technology", "technology"), ("jewelry", "jewelry"), ("furniture", "furniture"), ("plant", "plant"),
]

# Prompt screens. Minor-suggesting prompts never enter the corpus; explicit ones stay out when the SFW filter is on.
_EXPLICIT = re.compile(
    r"\b(nude|nudes|naked|nsfw|nipples?|topless|bottomless|pussy|penis|cock|dick|cum|cumshot|sex|sexual|erotic|porn|"
    r"hentai|fellatio|blowjob|handjob|masturbat\w*|areolae?|genitals?|vagina|anus|orgasm|lingerie|underboob|"
    r"sideboob|nudity|exposed breasts|bare breasts|spread legs|bdsm|fetish|ahegao|ecchi|bukkake|futanari)\b", re.I)
_MINOR = re.compile(
    r"\b(child|children|childs|kid|kids|loli|lolita|lolicon|shota|toddler|baby|babies|infant|teen|teens|teenager|"
    r"teenage|preteen|underage|minor|schoolgirl|school ?girl|schoolboy|school ?boy|young girl|young boy|"
    r"little girl|little boy|girl child|boy child|petite|juvenile|youthful|child-like|childlike|elementary|"
    r"middle school|high school|student|\bage ?[0-9]\b|1[0-7] ?(?:yo|y\.o\.|years? old)|[0-9] ?(?:yo|y\.o\.|years? old))\b",
    re.I)

# Lexicons: first group is the style (medium or look), then subject, then genre. Score = distinct term hits.
STYLE_LEX: dict[str, list[str]] = {
    "photoreal": ["photo", "photograph", "photorealistic", "realistic", "dslr", "35mm", "85mm", "bokeh", "raw photo",
                  "film grain", "hyperrealistic", "8k uhd", "f/1.8", "analog", "shot on", "canon", "nikon", "sony a7"],
    "cinematic_dark": ["cinematic", "dramatic lighting", "moody", "volumetric", "chiaroscuro", "noir", "low key",
                       "dark fantasy", "gothic", "atmospheric", "foggy", "rim light", "god rays"],
    "cel_anime": ["anime", "1girl", "1boy", "2girls", "solo", "masterpiece", "best quality", "score_9", "absurdres",
                  "very aesthetic", "newest", "booru", "looking at viewer", "looking_at_viewer", "illustration"],
    "manga_comic": ["manga", "comic", "monochrome", "halftone", "speech bubble", "greyscale", "panel", "screentone",
                    "comic book", "graphic novel"],
    "chibi_cute": ["chibi", "kawaii", "super deformed", "mascot", "cute", "adorable", "sticker", "pastel"],
    "pixel_art": ["pixel art", "pixelart", "16-bit", "8-bit", "16 bit", "8 bit", "sprite", "pixel"],
    "watercolor": ["watercolor", "watercolour", "gouache", "wet on wet", "wash", "ink and watercolor"],
    "oil_painting": ["oil painting", "impasto", "acrylic", "brushstrokes", "brush strokes", "canvas", "oil on canvas"],
    "ink_wash": ["ink wash", "sumi-e", "sumi e", "chinese painting", "ink painting", "calligraphy", "ukiyo-e", "ukiyoe",
                 "woodblock"],
    "pencil_sketch": ["pencil", "sketch", "graphite", "charcoal", "pen and ink", "crosshatch", "hatching", "doodle",
                      "drawing"],
    "line_art": ["line art", "lineart", "outline", "coloring book", "line drawing", "contour", "minimalist line"],
    "flat_vector": ["vector", "flat design", "flat illustration", "icon", "logo", "svg", "infographic", "minimal",
                    "flat color", "flat colors", "geometric"],
    "toon_3d": ["3d render", "pixar", "disney", "octane", "blender", "unreal engine", "cgi", "claymation", "3d",
                "figurine", "toy", "plush", "3d model", "cycles render", "ray tracing"],
    "iso_lowpoly": ["isometric", "low poly", "lowpoly", "voxel", "diorama"],
    "stained_glass": ["stained glass", "mosaic", "tile mosaic"],
    "craft_material": ["clay", "papercraft", "paper cut", "origami", "felt", "knitted", "crochet", "embroidery",
                       "miniature", "cardboard", "wood carving", "sculpture", "ceramic", "porcelain", "lego"],
    "retro_vaporwave": ["vaporwave", "synthwave", "retro", "80s", "90s", "vintage", "lofi", "lo-fi", "retrowave",
                        "neon", "cyberpunk", "y2k", "70s", "art deco", "poster"],
    "surreal_abstract": ["surreal", "abstract", "psychedelic", "fractal", "double exposure", "glitch", "ethereal",
                         "dreamy", "kaleidoscope", "generative art", "fluid art", "cosmic"],
    "concept_painterly": ["digital painting", "concept art", "artstation", "matte painting", "painterly", "fantasy art",
                          "trending on artstation", "highly detailed", "intricate", "illustration", "art nouveau",
                          "impressionism", "impressionist", "baroque", "renaissance"],
    "typography_poster": ["text", "typography", "lettering", "title", "headline", "book cover", "magazine", "caption",
                          "banner", "typographic"],
    "pop_graphic": ["pop art", "graffiti", "tattoo", "street art", "stencil", "linocut", "screen print", "risograph",
                    "sticker design"],
}
SUBJECT_LEX: dict[str, list[str]] = {
    "person": ["woman", "man", "girl", "boy", "1girl", "1boy", "lady", "gentleman", "portrait", "face", "model",
               "female", "male", "people", "person", "couple", "bride", "groom", "dancer", "singer", "character"],
    "humanoid_role": ["elf", "orc", "demon", "angel", "vampire", "cyborg", "android", "knight", "warrior", "wizard",
                      "mage", "witch", "samurai", "ninja", "pirate", "princess", "queen", "king", "priestess",
                      "assassin", "paladin", "druid", "goblin", "dwarf", "mermaid", "fairy", "succubus", "oni"],
    "animal": ["cat", "dog", "fox", "wolf", "bird", "owl", "horse", "rabbit", "bear", "deer", "tiger", "lion",
               "fish", "butterfly", "kitten", "puppy", "animal", "dolphin", "whale", "fox girl", "squirrel", "panda"],
    "creature": ["dragon", "monster", "alien", "kaiju", "ghost", "creature", "beast", "demon lord", "golem", "slime",
                 "phoenix", "griffin", "unicorn", "skeleton", "zombie", "tentacle", "eldritch"],
    "vehicle_mecha": ["car", "truck", "motorcycle", "spaceship", "starship", "airplane", "ship", "train", "bike",
                      "mecha", "robot", "gundam", "tank", "helicopter", "vehicle", "boat", "submarine", "mech"],
    "building_interior": ["building", "castle", "house", "temple", "tower", "city", "street", "village", "interior",
                          "room", "kitchen", "library", "bedroom", "cafe", "architecture", "skyscraper", "bridge",
                          "cathedral", "ruins", "cabin", "shop"],
    "landscape_nature": ["landscape", "mountain", "forest", "ocean", "sea", "river", "lake", "sunset", "sunrise",
                         "waterfall", "desert", "beach", "valley", "meadow", "snow", "sky", "clouds", "island",
                         "nebula", "galaxy", "planet", "space", "aurora"],
    "plant_flower": ["flower", "flowers", "rose", "tree", "garden", "leaf", "leaves", "blossom", "cherry blossom",
                     "mushroom", "plant", "bouquet", "cactus", "moss"],
    "food_drink": ["food", "burger", "cake", "pizza", "coffee", "tea", "sushi", "fruit", "dessert", "cookie", "ramen",
                   "drink", "cocktail", "bread", "chocolate", "ice cream", "donut", "bowl of"],
    "object_prop": ["sword", "weapon", "potion", "jewelry", "ring", "necklace", "furniture", "chair", "lamp", "book",
                    "key", "bottle", "crown", "shield", "armor", "helmet", "bag", "shoe", "watch", "product",
                    "perfume", "camera", "phone", "gem", "crystal", "chest", "icon", "item", "tool"],
    "pattern_symbol": ["pattern", "texture", "seamless", "wallpaper", "logo", "emblem", "badge", "symbol", "mandala",
                       "sticker", "icon set", "tileset", "tile", "ui", "user interface", "map", "diagram", "card"],
    "text_graphic": ["text", "typography", "lettering", "title", "headline", "book cover", "poster", "banner"],
}
GENRE_LEX: dict[str, list[str]] = {
    "fantasy": ["fantasy", "magic", "magical", "medieval", "dragon", "elf", "wizard", "fairy tale", "mythical"],
    "scifi_cyber": ["sci-fi", "scifi", "science fiction", "cyberpunk", "futuristic", "space", "robot", "neon city",
                    "dystopian", "mecha", "spaceship"],
    "horror_dark": ["horror", "creepy", "eerie", "macabre", "haunted", "nightmare", "sinister", "skull", "gothic"],
    "slice_of_life": ["cozy", "cafe", "school", "casual", "street", "daily life", "summer", "festival", "kimono"],
    "historical_folk": ["ancient", "victorian", "baroque", "samurai", "viking", "egyptian", "roman", "tribal",
                        "traditional", "steampunk", "western"],
}

_LORA_RE = re.compile(r"<(?:lora|lyco):[^>]*>", re.I)


def weight(stats: dict[str, Any] | None) -> float:
    if not isinstance(stats, dict):
        return 0.0
    return sum(w * float(stats.get(k) or 0) for k, w in WEIGHTS.items())


def civitai_key(home: str | Path | None = None) -> str:
    """The Civitai API key named by ARTPIPE_CIVITAI_KEY_FILE or the `civitai_key_file` setting, or "" when none is set.

    Only the path is configured; the key is read from the file (plain text, first non-empty line) and returned to the
    caller, which sends it as a header. Nothing here prints or stores it."""
    path = os.environ.get("ARTPIPE_CIVITAI_KEY_FILE") or ""
    if not path:
        try:
            import art_config
            path = str(art_config.load(home).get("civitai_key_file") or "")
        except Exception:
            path = ""
    if not path:
        return ""
    try:
        for line in Path(path).expanduser().read_text().splitlines():
            line = line.strip()
            if line:
                return line
    except OSError:
        pass
    return ""


class Api:
    """Minimal rate-limited cached JSON fetcher. A key, when given, goes only in the Authorization header; it is not
    part of the cache key, the URL, the stored response or any message."""

    def __init__(self, root: Path, key: str = "", *, sfw: bool = False, reuse_api: Path | None = None) -> None:
        self._key = key
        self.dir = root / "api"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._last = 0.0
        self._lock = threading.Lock()
        self.live = 0
        self.last_status = None
        self.reuse_api = reuse_api if sfw else None  # another store's cache, read only for rated-safe queries

    def get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any] | None:
        self.last_status = None
        pairs: list[tuple[str, str]] = []
        for k, v in sorted(params.items()):
            for x in (v if isinstance(v, (list, tuple)) else [v]):
                pairs.append((k, str(x).lower() if isinstance(x, bool) else str(x)))
        query = urllib.parse.urlencode(pairs)
        key = hashlib.sha256(f"{endpoint}?{query}".encode()).hexdigest()
        path = self.dir / key[:2] / f"{key}.json"
        cached_paths = [path]
        if self.reuse_api:
            cached_paths.append(self.reuse_api / key[:2] / path.name)
        for cached in cached_paths:
            if cached.is_file():
                try:
                    return json.loads(cached.read_text())
                except ValueError:
                    pass
        url = f"{BASE}{endpoint}?{query}"
        for attempt in range(8):
            with self._lock:
                wait = self._last + MIN_INTERVAL - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                if self._key:  # unredirected: urllib does not copy it onto a redirect to another URL
                    req.add_unredirected_header("Authorization", "Bearer " + self._key)
                with urllib.request.urlopen(req, timeout=45) as resp:
                    doc = json.load(resp)
                self.live += 1
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(doc))
                tmp.replace(path)
                return doc
            except urllib.error.HTTPError as exc:
                self.last_status = exc.code
                if exc.code in (429, 500, 502, 503, 504):
                    retry_after = exc.headers.get("Retry-After", "")
                    delay = int(retry_after) if retry_after.isdecimal() else 0
                    time.sleep(max(delay, min(15 * 2 ** attempt, 240)))
                    continue
                print(f"HTTP {exc.code} {endpoint} {query[:80]}", file=sys.stderr)
                return None
            except (urllib.error.URLError, TimeoutError, ValueError):
                time.sleep(min(5 * 2 ** attempt, 60))
        return None


def _clean(item: dict[str, Any], sfw: bool) -> dict[str, Any] | None:
    """Keep images with a text prompt; return None to drop. Screens minor-suggesting text, and with `sfw` the rating
    and explicit text."""
    if not isinstance(item, dict) or item.get("type", "image") != "image":
        return None
    if sfw and (item.get("nsfw") is True or str(item.get("nsfwLevel") or "None") not in ("None", "1", "PG")):
        return None
    bl = item.get("browsingLevel")
    if sfw and isinstance(bl, int) and bl > 1:
        return None
    meta = item.get("meta")
    if not isinstance(meta, dict):
        return None
    prompt = str(meta.get("prompt") or "").strip()
    if len(prompt) < 12:
        return None
    url = str(item.get("url") or "")
    if not url.startswith("https://image.civitai.com/") or re.search(r"\.(mp4|webm|gif)(\?|$)", url, re.I):
        return None
    neg = str(meta.get("negativePrompt") or "")
    if _MINOR.search(prompt) or sfw and (_EXPLICIT.search(prompt) or _EXPLICIT.search(str(meta.get("Model") or ""))):
        return None
    if item.get("width") and item.get("height") and min(item["width"], item["height"]) < 384:
        return None
    meta = dict(meta)
    comfy = meta.get("comfy")
    if isinstance(comfy, str) and len(comfy) > 40000:
        meta["comfy"] = None
        meta["comfy_dropped"] = True
    return {
        "id": item["id"], "url": url, "width": item.get("width"), "height": item.get("height"),
        "base_model": item.get("baseModel"), "model_version_ids": item.get("modelVersionIds"),
        "created": item.get("createdAt"), "post_id": item.get("postId"), "author": item.get("username"),
        "stats": item.get("stats"), "weight": round(weight(item.get("stats")), 1), "nsfw_level": item.get("nsfwLevel"),
        "prompt": prompt, "negative": neg, "meta": meta,
    }


def _stream(api: Api, params: dict[str, Any], label: dict[str, Any], limit: int, out: dict[int, dict[str, Any]],
            stats: Counter, sfw: bool, min_weight: float = 0, page_size: int = 100,
            cursor: str | None = None, accept: Callable[[dict[str, Any]], bool] | None = None) -> None:
    got = 0
    for _ in range((limit + page_size - 1) // page_size + 1):
        p = {"limit": page_size, "sort": "Most Reactions", "withMeta": True, **({"nsfw": "None"} if sfw else {}), **params}
        if cursor:
            p["cursor"] = cursor
        doc = api.get("/api/v1/images", p)
        if not doc:
            break
        items = doc.get("items") or []
        stats["raw"] += len(items)
        for it in items:
            row = _clean(it, sfw)
            tagged = "tags" not in params or (
                row is not None and any(tag.get("id") == params["tags"] for tag in it.get("tags") or [])
            )
            if row is None or not tagged or row["weight"] < min_weight or (accept and not accept(row)):
                stats["dropped"] += 1
                continue
            got += 1
            if row["id"] in out:
                if label["stream"] not in out[row["id"]]["streams"]:
                    out[row["id"]]["streams"].append(label["stream"])
                continue
            row.update(label)
            row.setdefault("family", row["base_model"] or "")
            row["streams"] = [label["stream"]]
            out[row["id"]] = row
        cursor = (doc.get("metadata") or {}).get("nextCursor")
        if not cursor or got >= limit:
            break


def cmd_pool(root: Path, args: argparse.Namespace) -> None:
    key = civitai_key() if args.sfw else ""
    api = Api(root, key, sfw=bool(args.sfw), reuse_api=args.reuse_api)
    pool_path = root / "pool.jsonl"
    out: dict[int, dict[str, Any]] = {}
    if pool_path.is_file():
        for line in pool_path.read_text().splitlines():
            r = json.loads(line)
            out[r["id"]] = r
    stats: Counter = Counter()
    t0 = time.time()

    def flush() -> None:
        tmp = pool_path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in out.values()))
        tmp.replace(pool_path)

    families = FAMILIES if not args.only or "family" in args.only else []
    for fam in families:
        for per in PERIODS:
            stream = f"fam:{fam}" + (f":{per}" if args.period_streams else "")
            _stream(api, {"baseModels": fam, "period": per},
                    {"stream": stream, "family": fam, "group": ""},
                    args.per_family, out, stats, args.sfw, min_weight=args.min_weight)
        print(f"family {fam}: pool={len(out)} live={api.live} {time.time()-t0:.0f}s", flush=True)
        flush()
    if args.image_tag and (not args.only or "image-tags" in args.only):
        for group, tag_id in args.image_tag:
            for period in PERIODS:
                stream = f"image-tag:{group}:{tag_id}:{period}"
                _stream(api, {"tags": tag_id, "withTags": True, "type": "image", "period": period},
                        {"stream": stream, "group": group}, args.per_image_tag, out, stats, args.sfw,
                        min_weight=args.min_weight, page_size=200)
            print(f"image tag {group} ({tag_id}): pool={len(out)} live={api.live} {time.time()-t0:.0f}s", flush=True)
            flush()

    seen_versions: set[int] = set()
    for group, tag in TAG_GROUPS:
        if args.only and "tags" not in args.only:
            break
        doc = api.get("/api/v1/models", {"tag": tag, "types": ["Checkpoint", "LORA"], "sort": "Most Downloaded",
                                          "period": "AllTime", "limit": max(8, args.models_per_tag), **({"nsfw": "false"} if args.sfw else {})})
        n = 0
        for model in (doc or {}).get("items") or []:
            if args.sfw and model.get("nsfw") or not model.get("modelVersions") or n >= args.models_per_tag:
                continue
            ver = model["modelVersions"][0]
            vid = ver.get("id")
            if not vid or vid in seen_versions:
                continue
            seen_versions.add(vid)
            n += 1
            _stream(api, {"modelVersionId": vid, "period": "AllTime"},
                    {"stream": f"tag:{group}", "family": ver.get("baseModel") or "", "group": group,
                     "tag_model": model.get("name"), "tag_model_type": model.get("type")},
                    args.per_version, out, stats, args.sfw, min_weight=args.min_weight)
        print(f"tag {tag}: pool={len(out)} live={api.live} {time.time()-t0:.0f}s", flush=True)
        flush()
    flush()
    print(json.dumps({"pool": len(out), "sfw": args.sfw, "lane": args.lane, **stats}))


@lru_cache(maxsize=None)
def _term_pattern(term: str) -> tuple[str, re.Pattern]:
    first_word = re.search(r"[a-z0-9]+", term)
    pattern = re.compile(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])")
    return first_word[0] if first_word else "", pattern


def _hits(text: str, lex: dict[str, list[str]], words: set[str]) -> Counter:
    out: Counter = Counter()
    for name, terms in lex.items():
        for term in terms:
            first, pattern = _term_pattern(term)
            if (not first or first in words) and pattern.search(text):
                out[name] += 1
    return out


# Tag group -> default style / subject when the prompt gives no clear label.
GROUP_STYLE = {
    "pixel_art": "pixel_art", "sprite": "pixel_art", "tileset": "pixel_art", "watercolor": "watercolor",
    "oil_painting": "oil_painting", "ink": "ink_wash", "line_art": "line_art", "sketch": "pencil_sketch",
    "pencil": "pencil_sketch", "charcoal": "pencil_sketch", "gouache": "watercolor", "comic": "manga_comic",
    "manga": "manga_comic", "chibi": "chibi_cute", "vector": "flat_vector", "flat": "flat_vector",
    "lowpoly": "iso_lowpoly", "isometric": "iso_lowpoly", "3d": "toon_3d", "clay": "craft_material",
    "stained_glass": "stained_glass", "vaporwave": "retro_vaporwave", "synthwave": "retro_vaporwave",
    "surreal": "surreal_abstract", "abstract": "surreal_abstract", "photoreal": "photoreal",
    "cinematic": "cinematic_dark", "cyberpunk": "retro_vaporwave", "cartoon": "toon_3d", "concept_art": "concept_painterly",
    "icon": "flat_vector", "logo": "flat_vector", "typography": "typography_poster", "poster": "typography_poster",
    "sticker": "chibi_cute", "papercraft": "craft_material", "ukiyoe": "ink_wash", "art_nouveau": "concept_painterly",
    "impressionism": "oil_painting", "pop_art": "pop_graphic", "graffiti": "pop_graphic", "tattoo": "pop_graphic",
    "miniature": "craft_material", "diorama": "iso_lowpoly", "embroidery": "craft_material", "neon": "retro_vaporwave",
    "texture": "surreal_abstract", "pattern": "flat_vector", "wallpaper": "concept_painterly", "minimalist": "flat_vector",
    "vintage": "retro_vaporwave", "retro": "retro_vaporwave", "ghibli": "cel_anime", "pixar": "toon_3d", "lego": "craft_material",
    "toy": "toon_3d", "figurine": "toon_3d", "anime": "cel_anime", "realistic_anime": "cel_anime", "storybook": "concept_painterly",
    "tarot": "concept_painterly", "map": "flat_vector", "ui": "flat_vector",
}
GROUP_SUBJECT = {
    "landscape": "landscape_nature", "architecture": "building_interior", "vehicle": "vehicle_mecha", "car": "vehicle_mecha",
    "animal": "animal", "creature": "creature", "dragon": "creature", "food": "food_drink", "product": "object_prop",
    "interior": "building_interior", "mecha": "vehicle_mecha", "robot": "vehicle_mecha", "flower": "plant_flower",
    "plant": "plant_flower", "fashion": "person", "space": "landscape_nature", "monster": "creature",
    "character_design": "person", "portrait": "person", "city": "building_interior", "underwater": "landscape_nature",
    "jewelry": "object_prop", "furniture": "object_prop", "pattern": "pattern_symbol", "texture": "pattern_symbol",
    "icon": "pattern_symbol", "logo": "pattern_symbol", "typography": "text_graphic", "poster": "text_graphic",
    "anthro": "animal", "map": "pattern_symbol", "ui": "pattern_symbol", "sticker": "pattern_symbol",
    "tileset": "pattern_symbol", "sprite": "person", "toy": "object_prop", "figurine": "object_prop",
    "macro": "plant_flower", "medieval": "building_interior", "technology": "object_prop",
}


# Direct image tags for recognizable media and techniques. Model-tag fallback uses GROUP_STYLE as before.
DIRECT_MEDIUM_TAGS = frozenset({
    "pixel_art", "sprite", "tileset", "watercolor", "oil_painting", "ink", "line_art", "sketch", "pencil",
    "charcoal", "gouache", "comic", "manga", "chibi", "vector", "lowpoly", "isometric", "3d", "clay",
    "stained_glass", "vaporwave", "synthwave", "surreal", "abstract", "ukiyoe", "art_nouveau",
    "impressionism", "pop_art", "miniature", "diorama", "embroidery", "papercraft",
})


def label_row(row: dict[str, Any], prefer_image_tags: bool = False) -> None:
    text = _LORA_RE.sub(" ", row["prompt"]).lower().replace("_", " ")
    words = set(re.findall(r"[a-z0-9]+", text))
    s = _hits(text, STYLE_LEX, words)
    sub = _hits(text, SUBJECT_LEX, words)
    g = _hits(text, GENRE_LEX, words)
    grp = row.get("group") or ""
    style = s.most_common(1)[0][0] if s else ""
    if grp in GROUP_STYLE and (not style or GROUP_STYLE[grp] in s or grp in ("pixel_art", "sprite", "tileset")):
        style = GROUP_STYLE[grp]
    if prefer_image_tags or not style:
        direct_groups = {stream.split(":", 2)[1] for stream in row.get("streams", ()) if stream.startswith("image-tag:")}
        eligible = DIRECT_MEDIUM_TAGS if prefer_image_tags else GROUP_STYLE.keys()
        direct_styles = {GROUP_STYLE[group] for group in direct_groups & eligible}
        if len(direct_styles) == 1:
            style = direct_styles.pop()
    row["style"] = style or "unlabelled"
    subject = ""
    if grp in GROUP_SUBJECT:
        subject = GROUP_SUBJECT[grp]
    elif sub:
        subject = max(sub.items(), key=lambda kv: (kv[1], -list(SUBJECT_LEX).index(kv[0])))[0]
        # specific subjects beat generic person when both hit
        if subject == "person" and len(sub) > 1:
            subject = [k for k, _ in sub.most_common() if k != "person"][0]
    row["subject"] = subject or "unlabelled"
    row["genre"] = g.most_common(1)[0][0] if g else "none"


def _fill_caps(rows, taken, previous_ids, caps, target, *, protected_ids=frozenset()):
    """Allocate remaining capacity across the same caps, preferring previously selected images."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    buckets = defaultdict(list)
    limits = {("total", ""): target}
    for row in rows:
        keys = [("total", "")]
        for dimension, cap in caps.items():
            label = row[dimension]
            if dimension == "style" and label == "unlabelled":
                cap = int(target * 0.06)
            elif label in ("none", "unlabelled"):
                continue
            key = (dimension, label)
            limits[key] = cap
            keys.append(key)
        priority = int(row["id"] in taken) + int(row["id"] in previous_ids)
        buckets[tuple(keys), priority, row["id"] in protected_ids].append(row)

    index = {key: i for i, key in enumerate(limits)}
    row_indices, col_indices, bounds, costs = [], [], [], []
    for column, ((keys, priority, protected), bucket) in enumerate(buckets.items()):
        for key in keys:
            row_indices.append(index[key])
            col_indices.append(column)
        bounds.append((len(bucket) if protected else 0, len(bucket)))
        costs.append(-1 - priority / (4 * target))
    matrix = coo_matrix((np.ones(len(row_indices)), (row_indices, col_indices)),
                        shape=(len(limits), len(buckets))).tocsr()
    # No thread count: once another solve has started its threads, HiGHS refuses a different number.
    allocation = linprog(costs, A_ub=matrix, b_ub=list(limits.values()), bounds=bounds,
                         method="highs", options={"time_limit": 30})
    if not allocation.success:
        return taken
    # Round down to keep the continuous allocation within each integer cap.
    counts = np.floor(np.maximum(allocation.x, 0) + 1e-8).astype(int)
    if counts.sum() <= len(taken) or np.any(matrix @ counts > list(limits.values())):
        return taken
    selected = {}
    for bucket, count in zip(buckets.values(), counts):
        for row in sorted(bucket, key=lambda r: -r["weight"])[:count]:
            selected[row["id"]] = row
    return selected


def cmd_select(root: Path, args: argparse.Namespace, *, tier: str = "liked",
               accept: Callable[[dict[str, Any]], bool] | None = None, protect_selected: bool = False) -> None:
    excluded = set()
    if args.exclude_ids:
        excluded = {int(line) for line in args.exclude_ids.read_text().splitlines()}
    candidates = {}
    for path in [root / "pool.jsonl", *args.pool_source]:
        with path.open() as source:
            for line in source:
                row = json.loads(line)
                if row["id"] in excluded or row["weight"] < (30 if args.niche_min else args.min_weight):
                    continue
                if args.rated_safe and str(row.get("nsfw_level")) not in ("1", "PG") and row.get("nsfw_level") != "None":
                    continue
                if accept and not accept(row):
                    continue
                previous = candidates.setdefault(row["id"], row)
                if previous is not row:
                    previous["streams"] = list(dict.fromkeys([*previous["streams"], *row["streams"]]))
                    if not previous.get("group") and row.get("group"):
                        previous["group"] = row["group"]
    previous = {}
    if args.keep and (root / "corpus.jsonl").exists():
        with (root / "corpus.jsonl").open() as source:
            for line in source:
                row = json.loads(line)
                if row["id"] in candidates:
                    previous[row["id"]] = row
    if protect_selected:
        # An in-progress sweep owns these selected images and their diversity labels.
        for iid, row in previous.items():
            candidates[iid].update({key: row[key] for key in ("family", "style", "subject", "genre")})
    all_rows = list(candidates.values())
    for row in all_rows:
        if not protect_selected or row["id"] not in previous:
            label_row(row, prefer_image_tags=args.prefer_image_tags)
    rows = [r for r in all_rows if r["weight"] >= args.min_weight]
    n_target = args.n
    # Streams ranked by weight within each stream. Weight is compared only within a stream: a Krea 2 image
    # and a 2023 Pony image never compete on raw counts.
    streams: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        for s in r["streams"]:
            streams[s].append(r)
    for s in streams.values():
        s.sort(key=lambda r: -r["weight"])
    caps = {"style": int(n_target * 0.09), "subject": int(n_target * 0.17), "family": int(n_target * 0.07),
            "genre": int(n_target * 0.30)}
    taken: dict[int, dict[str, Any]] = {}
    counts = {k: Counter() for k in caps}

    def accept(row: dict[str, Any]) -> bool:
        if row["id"] in taken or len(taken) >= n_target:
            return False
        keys = {key: row[key] for key in caps}
        if any(counts[key][label] >= caps[key] and label not in ("none", "unlabelled")
               for key, label in keys.items()):
            return False
        if row["style"] == "unlabelled" and counts["style"]["unlabelled"] >= int(n_target * 0.06):
            return False
        taken[row["id"]] = row
        for key, label in keys.items():
            counts[key][label] += 1
        return True

    previous_ids = previous.keys()
    for iid in previous_ids:
        if candidates[iid]["weight"] >= args.min_weight:
            accept(candidates[iid])
    protected_ids = set(taken) if protect_selected else frozenset()
    cursor = {s: 0 for s in streams}
    rnd = random.Random(7)
    order = list(streams)
    rnd.shuffle(order)
    stuck = 0
    while len(taken) < n_target and stuck < 3:
        progress = False
        for s in order:
            if len(taken) >= n_target:
                break
            lst = streams[s]
            i = cursor[s]
            while i < len(lst):
                r = lst[i]
                i += 1
                if accept(r):
                    progress = True
                    break
            cursor[s] = i
        stuck = 0 if progress else stuck + 1
    if args.fill_caps and 0 < len(taken) < n_target:
        taken = _fill_caps(rows, taken, previous_ids, caps, n_target, protected_ids=protected_ids)
        counts = {key: Counter(r[key] for r in taken.values()) for key in caps}
    for r in taken.values():
        r["tier"] = tier
    # Niche-style supplement: styles that rarely reach the floor get up to `--niche-min` images from the next band down
    # (weight 30 to the floor), tagged so a reader can leave them out. They never count toward the headline corpus.
    n_main = len(taken)
    if args.niche_min:
        by_style = Counter(r["style"] for r in taken.values())
        for style in ("pixel_art", "line_art", "stained_glass", "pop_graphic", "ink_wash", "iso_lowpoly", "craft_material", "watercolor",
                      "pencil_sketch", "manga_comic", "flat_vector"):
            need = args.niche_min - by_style[style]
            if need <= 0:
                continue
            cand = [r for r in all_rows if r["style"] == style and 30 <= r["weight"] < args.min_weight and r["id"] not in taken]
            cand.sort(key=lambda r: -r["weight"])
            for r in cand[:need]:
                r["tier"] = "niche_supplement"
                taken[r["id"]] = r
    rows_out = sorted(taken.values(), key=lambda r: -r["weight"])
    dest = root / "corpus.jsonl"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w") as fh:
        for r in rows_out:
            fh.write(json.dumps(r) + "\n")
    tmp.replace(dest)
    summary = {
        "n": len(rows_out), f"n_{tier}": n_main, "n_niche_supplement": len(rows_out) - n_main, "pool": len(rows),
        "min_weight": args.min_weight,
        "by_style_all": Counter(r["style"] for r in rows_out).most_common(),
        "by_style": counts["style"].most_common(), "by_subject": counts["subject"].most_common(),
        "by_family": counts["family"].most_common(), "by_genre": counts["genre"].most_common(),
        "streams": len({s for r in rows_out for s in r["streams"]}),
        "prefer_image_tags": args.prefer_image_tags, "fill_caps": args.fill_caps,
    }
    (root / "select_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _download_one(root: Path, row: dict[str, Any]) -> tuple[int, str]:
    ext = ".jpeg"
    m = re.search(r"\.([A-Za-z0-9]{3,4})(?:\?|$)", row["url"])
    if m:
        ext = "." + m.group(1).lower()
    dest = root / "images" / f"{row['id']}{ext}"
    if dest.is_file() and dest.stat().st_size > 1000:
        return row["id"], dest.name
    for attempt in range(5):
        try:
            req = urllib.request.Request(row["url"], headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
                ctype = resp.headers.get("Content-Type", "")
            if not ctype.startswith("image/") or len(data) < 1000:
                return row["id"], ""
            if "webp" in ctype and ext != ".webp":
                dest = dest.with_suffix(".webp")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return row["id"], dest.name
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return row["id"], ""
            time.sleep(min(10 * 2 ** attempt, 120))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(min(5 * 2 ** attempt, 60))
    return row["id"], ""


def cmd_download(root: Path, args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in (root / "corpus.jsonl").read_text().splitlines()]
    files: dict[int, str] = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for i, (iid, name) in enumerate(ex.map(lambda r: _download_one(root, r), rows), 1):
            files[iid] = name
            if i % 100 == 0:
                print(f"{i}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
            time.sleep(0.05)
    ok = [r for r in rows if files.get(r["id"])]
    for r in ok:
        r["file"] = f"images/{files[r['id']]}"
    with (root / "corpus.jsonl").open("w") as fh:
        for r in ok:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps({"downloaded": len(ok), "failed": len(rows) - len(ok)}))


def _image_tag(value: str) -> tuple[str, int]:
    group, separator, iid = value.partition("=")
    if not separator or not group or not iid.isdecimal() or int(iid) <= 0:
        raise argparse.ArgumentTypeError("use GROUP=positive numeric image tag ID")
    return group, int(iid)


def main(argv: list[str] | None = None) -> None:
    import paths
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None, help="store folder (default: data/artpipe/civitai/gap_corpus under the runtime home)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool")
    p.add_argument("--reuse-api", type=Path, help="reuse safe-query responses from an existing API cache")
    p.add_argument("--min-weight", type=float, default=0)
    p.add_argument("--period-streams", action="store_true", help="keep family periods as distinct selection streams")
    p.add_argument("--per-family", type=int, default=300)
    p.add_argument("--per-version", type=int, default=100)
    p.add_argument("--models-per-tag", type=int, default=3)
    p.add_argument("--image-tag", type=_image_tag, action="append", default=[],
                   help="append a direct image-tag stream using GROUP=ID")
    p.add_argument("--per-image-tag", type=int, default=1000)
    p.add_argument("--only", nargs="*", choices=("family", "tags", "image-tags"), default=[])
    p.add_argument("--sfw", action="store_const", const=True, default=None,
                   help="limit to SFW-rated images (default: the civitai_sfw setting, off unless opted in)")
    s = sub.add_parser("select")
    s.add_argument("--pool-source", type=Path, action="append", default=[], help="additional candidate pool JSONL")
    s.add_argument("--rated-safe", action="store_true", help="require a safe rating in candidate rows")
    s.add_argument("--prefer-image-tags", action="store_true",
                   help="use a consistent verified image medium tag when available")
    s.add_argument("--fill-caps", action="store_true",
                   help="fit additional eligible images by allocating across the existing caps")
    s.add_argument("--keep", action="store_true", help="retain selected candidates that still fit the caps")
    s.add_argument("--exclude-ids", type=Path, help="newline-delimited unavailable image IDs")
    s.add_argument("--n", type=int, default=1800)
    s.add_argument("--niche-min", type=int, default=40, help="supplement under-floor styles up to this many images (0 = none)")
    s.add_argument("--min-weight", type=float, default=100.0, help="reaction-weight floor: a highly liked image has at least this")
    d = sub.add_parser("download")
    d.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args(argv)
    root = Path(args.root or paths.runtime_home / "data/artpipe/civitai/gap_corpus")
    root.mkdir(parents=True, exist_ok=True)
    if args.cmd == "pool":
        import civitai_cache
        args.sfw = civitai_cache.sfw_enabled(args.sfw)
    {"pool": cmd_pool, "select": cmd_select, "download": cmd_download}[args.cmd](root, args)


if __name__ == "__main__":
    main()
