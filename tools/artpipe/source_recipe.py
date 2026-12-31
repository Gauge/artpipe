"""A picture's own generation settings as a recipe, and the ComfyUI graphs that use it.

`from_image(source)` reads the settings a picture carries (A1111 text in a PNG or in EXIF, a ComfyUI graph in a PNG,
a `.json` file, or a Civitai image record or its `meta`) and returns a recipe: checkpoint, LoRAs, VAE, sampler,
scheduler, cfg, steps, clip skip, seed, size, prompt, negative, and the prompt split into style, scene and subject.
Weights are matched to installed files by Civitai version ID or hash, never by a similar name; a LoRA whose exact file is
not available may use another version of the same name, and is still listed as missing. `facts` names what
was used, what was missing and what stood in for it.

`graph(recipe, ...)` builds the text-to-image graph, or the inpainting graph when it gets an image and a mask.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

SCHEMA = "artpipe.source_recipe/1"
FAMILIES = ("sdxl", "flux")
PAINTED = ("klein", "zimage", "anime", "qwenedit")     # drawn through the repaint block, by profile, not by `graph`
# Civitai baseModel -> (graph family, checkpoint kin). Kin share enough training for one checkpoint to stand in.
BASES = {"pony": ("sdxl", "pony"), "illustrious": ("sdxl", "illustrious"), "noobai": ("sdxl", "illustrious"),
         "sdxl 1.0": ("sdxl", "sdxl"), "sdxl": ("sdxl", "sdxl"), "sdxl hyper": ("sdxl", "sdxl"),
         "sdxl lightning": ("sdxl", "sdxl"), "sdxl turbo": ("sdxl", "sdxl"), "sdxl 0.9": ("sdxl", "sdxl"),
         "flux.1 d": ("flux", "flux"), "flux1": ("flux", "flux"), "flux.1 krea": ("flux", "flux"),
         "flux.2 klein 4b": ("klein", "klein"), "flux.2 klein 4b-base": ("klein", "klein"),
         "zimageturbo": ("zimage", "zimage"), "zimage turbo": ("zimage", "zimage"), "anima": ("anime", "anime"),
         "qwen": ("qwenedit", "qwenedit")}
EDITS = ("klein", "qwenedit")      # of these, the ones that follow an instruction on a whole picture
FLUX_FILES = {"t5": "t5xxl_fp8_e4m3fn_scaled.safetensors", "clip_l": "clip-l-flux/clip_l.safetensors",
              "vae": "ae.safetensors"}
FLUX_DEFAULT = ("euler", "simple")
TAG = re.compile(r"<(?:lora|lyco|hypernet):[^>]*>", re.I)
BREAK = re.compile(r"\bBREAK\b")
PARAM = re.compile(r'\s*([\w][\w \-/]*?):\s*("(?:\\.|[^\\"])*"|[^,]*)(?:,|$)')
KEYS = {"steps": "steps", "sampler": "sampler", "cfg scale": "cfgScale", "seed": "seed", "clip skip": "clipSkip"}


# -- reading ------------------------------------------------------------------------------------------
def parse_parameters(text):
    """A1111 / Forge / Civitai "parameters" text as a Civitai-style meta object."""
    lines = text.strip("\0\r\n ").replace("\r\n", "\n").split("\n")
    at = next((i for i in range(len(lines) - 1, -1, -1) if re.match(r"\s*Steps: \d+", lines[i])), None)
    if at is None:
        return None
    body, tail = "\n".join(lines[:at]), " ".join(lines[at:])
    prompt, found, negative = body.partition("Negative prompt:")
    meta = {"prompt": prompt.strip(), "negativePrompt": negative.strip() if found else ""}
    decoder, pos = json.JSONDecoder(), 0
    while pos < len(tail):
        head = re.compile(r"\s*([\w][\w \-/]*?):\s*(?=[\[{])").match(tail, pos)
        if head:
            try:
                value, end = decoder.raw_decode(tail, head.end())
            except ValueError:
                head = None
            else:
                name = {"Civitai resources": "civitaiResources", "Hashes": "hashes"}.get(head[1], head[1])
                meta[name] = value
                pos = end + 1
                continue
        found = PARAM.match(tail, pos)
        if not found:
            break
        key, value = found[1].strip(), found[2].strip().strip('"')
        meta[KEYS.get(key.lower(), key)] = value
        pos = max(found.end(), pos + 1)
    hashes = dict(meta["hashes"]) if isinstance(meta.get("hashes"), dict) else {}
    for part in str(meta.get("Lora hashes") or "").split(","):
        name, _, digest = part.rpartition(":")
        if name.strip() and digest.strip():
            hashes.setdefault("lora:" + name.strip(), digest.strip())
    if hashes:
        meta["hashes"] = hashes
    for key in ("steps", "seed", "clipSkip"):
        if str(meta.get(key, "")).lstrip("-").isdigit():
            meta[key] = int(meta[key])
    return meta


def _exif_text(im):
    raw = im.getexif().get_ifd(0x8769).get(0x9286)
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, bytes):
        return None
    code, body = raw[:8], raw[8:]
    if code.startswith(b"UNICODE"):
        little = body[1::2].count(0) > body[0::2].count(0)
        return body.decode("utf-16-le" if little else "utf-16-be", "replace")
    return body.decode("utf-8", "replace")


def read(source):
    """{"meta", "width", "height", ...} (a Civitai image record) from a picture, a JSON file or an object; or None."""
    if not isinstance(source, dict):
        path = Path(source)
        if path.suffix.lower() == ".json":
            source = json.loads(path.read_text(encoding="utf-8-sig"))
        else:
            from PIL import Image
            with Image.open(path) as im:
                info, size, text = dict(im.info), im.size, im.info.get("parameters") or _exif_text(im)
            meta = parse_parameters(text) if isinstance(text, str) else None
            if meta is None and isinstance(info.get("prompt"), str):
                try:
                    meta = {"comfy": {"prompt": json.loads(info["prompt"])}}
                except ValueError:
                    meta = None
            return meta and {"meta": meta, "width": size[0], "height": size[1]}
    if not isinstance(source, dict):
        raise ValueError("picture settings must be one JSON object")
    return source if isinstance(source.get("meta"), dict) else {"meta": source}


# -- installed weights --------------------------------------------------------------------------------
def installed():
    """Installed weights a recipe can name: [{"file", "folder", "sha256", "version", "base", "words", "title"}]."""
    import model_records
    import paths

    rows = []
    for rec in model_records.fetched_records(paths.runtime_home).values():
        path = rec.get("path", "")
        if rec.get("slot_file") and (paths.runtime_home / path).is_file():
            parts = Path(path).parts
            rows.append({"file": rec["slot_file"], "folder": parts[parts.index("models") + 1],
                         "sha256": rec["sha256"].lower(),
                         "version": str(rec.get("version")).split()[0] if rec.get("source") == "civitai" else None,
                         "base": str(rec.get("upstream_base_model") or rec.get("base_model") or "").lower(),
                         "words": rec.get("trigger_words") or [], "title": rec.get("title"),
                         "autov3": str(rec.get("autov3") or "").lower() or None, "license": rec.get("license")})
    return rows


STOCK = "sd_xl_base_1.0.safetensors"
SHIPPED_BUILD, UNNAMED = "only the shipped build has a graph here", "no checkpoint is listed"


def shipped(name=None, family=None):
    """The installed image model profile that uses the weight file `name`, or the base profile of `family`:
    {"file", "folder", "family", "profile"}; None when there is none."""
    import model_records
    import paths

    want, rows = str(name or "").replace("\\", "/").rsplit("/", 1)[-1].lower(), []
    for pid, rec in model_records.shipped().items():
        files = rec.get("files") or {}
        for slot, folder in (("checkpoint", "checkpoints"), ("denoiser", "diffusion_models")):
            file = (files.get(slot) or {}).get("file")
            if not file or rec.get("family") not in ("sdxl", *PAINTED):
                continue
            if want and file.rsplit("/", 1)[-1].lower() != want or not want and pid != family:
                continue
            if paths.loader_path(paths.runtime_home, f"comfyui/models/{folder}/{file}").is_file():
                rows.append({"file": file, "folder": folder, "family": rec["family"], "profile": pid})
    return min(rows, key=lambda r: (r["profile"] != r["family"], r["profile"]), default=None)


def stock(recipe):
    """The same words on stock SDXL: the next engine for a plate whose own model did not pass the fill check."""
    return {**recipe, "family": "sdxl", "kin": "sdxl", "checkpoint": STOCK, "folder": "checkpoints",
            "loras": [], "vae": None, "steps": 30, "cfg": 6.0, "sampler": "euler_ancestral", "scheduler": "normal",
            "clip_skip": None, "hires": None, "profile": None, "stand_in": True}


def plain():
    """The default recipe: the shipped edit model, told to take the subject away. It is the same on every machine; where
    the model is missing, `layer_steps.not_here` stops the run before any work."""
    import model_records

    file = model_records.shipped()["klein"]["files"]["denoiser"]["file"]
    return {"schema": SCHEMA, "engine": "source", "family": "klein", "kin": "klein", "checkpoint": file,
            "folder": "diffusion_models", "profile": "klein", "loras": [], "prompt": "", "negative": "", "seed": None,
            "size": None, "parts": {"style": [], "scene": [], "subject": [], "framing": [], "genre": []}, "stand_in": True}


def is_stock(recipe):
    return (recipe or {}).get("engine") == "source" and (bool(recipe.get("stand_in")) or recipe.get("checkpoint") == STOCK)


def drawn_by(recipe):
    """The name a report gives the model of a stand-in recipe."""
    return "klein" if (recipe or {}).get("family") == "klein" else "sdxl"


def fetched_pins():
    """Pin rows (`supplied_graph.pinned`) of downloaded weights: the SHA-256 checked at download, for files that
    still have the recorded size."""
    import model_records
    import paths

    rows = []
    for name, rec in model_records.fetched_records(paths.runtime_home).items():
        path = paths.runtime_home / str(rec.get("path", ""))
        if rec.get("sha256") and rec.get("bytes") and path.is_file() and path.stat().st_size == rec["bytes"]:
            rows.append({"path": rec["path"], "sha256": rec["sha256"].lower(), "bytes": rec["bytes"], "group": name})
    return rows


def _stem(name):
    return re.sub(r"[ _-]?v?\d+(?:\.\d+)*$", "", Path(name).name.removesuffix(".safetensors").lower())


def lookup(rows, version=None, digest=None):
    digest = str(digest or "").lower()
    for row in rows:
        if version is not None and row.get("version") == str(version):
            return row
        if len(digest) >= 8 and (row["sha256"].startswith(digest) or (row.get("autov3") or "").startswith(digest[:12])):
            return row
    return None


def describe_version(version=None, digest=None, online=True):
    """{"id", "name", "base", "type", "words"} from Civitai's cache or its public API; {} when it does not list it."""
    import civitai_cache

    if version is None and not digest:
        return {}
    ep = f"/api/v1/model-versions/{version}" if version is not None else f"/api/v1/model-versions/by-hash/{digest}"
    try:
        doc = civitai_cache.fetch_json(ep) if online else civitai_cache.get_cached(ep)
    except (OSError, ValueError, LookupError):
        return {}
    if not isinstance(doc, dict) or not doc.get("baseModel"):
        return {}
    model = doc.get("model") or {}
    return {"id": doc.get("id"), "name": " ".join(str(x) for x in (model.get("name"), doc.get("name")) if x), "base": doc["baseModel"].lower(),
            "type": str(model.get("type") or "").lower(), "words": doc.get("trainedWords") or []}


# -- prompt parts -------------------------------------------------------------------------------------
STYLE = re.compile(
    r"\b(score_\w+|masterpiece|quality|absurdres|highres|aesthetic|detailed|intricate|style|styled|drawing|drawn|linework"
    r"|line ?art|lines|ink\w*|sketch\w*|paint(?:ing|erly|ed)|watercolou?r|oil|gouache|pastel|sepia|henna|monochrome|art|artwork"
    r"|illustration|anime|manga|cartoon|comic|cel|shad(?:ed|ing)|flat|vector|pixel|render\w*|3d|photo\w*|realistic|realism"
    r"|cinematic|film|bokeh|depth of field|light|lights|lighting|lit|contrasts?|colou?rs?|palette|magnificent|storybook"
    r"|cyberpunk|sci-fi|steampunk|fantasy|gothic|noir|minimalist|vintage|retro|octane|unreal|8k|4k|hdr|sharp|texture|grain)\b", re.I)
SCENE = re.compile(
    r"\b(background|backdrop|sky|clouds?|sunset|sunrise|dawn|dusk|night|day|moon|sun|stars?|lake|river|sea|ocean|water|beach"
    r"|forest|woods|trees?|jungle|swamp|field|meadow|grass|garden|flowers?|mountains?|hills?|desert|snow|rain|fog|mist|smoke"
    r"|fire|flames?|city|street|village|ruins?|castle|temple|cave|room|kitchen|studio|window|wall|floor|table|indoors?"
    r"|outdoors?|landscape|scenery|space|reflections?|redlection|calm|autumn|winter|spring|summer)\b", re.I)
FRAMING = re.compile(r"\b(?:extreme |medium )?(?:close[- ]?up|closeup|portrait|full[- ]body|upper body|cowboy shot|from (?:above|below"
                     r"|behind|side)|looking at viewer|wide shot|headshot)\b(?: (?:portrait|shot|view))?", re.I)
GENRE = re.compile(r"\b(cyberpunk|sci-?fi|steampunk|dieselpunk|post[- ]apocalyptic|fantasy|gothic|medieval|futuristic|horror"
                   r"|neon|vaporwave|space opera|western|wuxia)\b", re.I)
FIGURE = re.compile(
    r"\b(\d?\+?(?:girl|boy|other)s?|solo|wom[ae]n|m[ae]n|girls?|boys?|person|people|lady|warrior|shaman|witch|wizard|knight"
    r"|gladiator|barbarian|elf|tiefling|demon|angel|robots?|mecha|golem|automaton|android|cyborg|monster|dragon|creature"
    r"|animal|cat|kitten|dog|puppy|bird|horse|fox|wolf|bear|rabbit|character)\b", re.I)


def clauses(prompt):
    """The prompt's parts in order: comma tags, or sentences for prose. LoRA tags and BREAK are dropped."""
    text = BREAK.sub(",", TAG.sub(" ", prompt or ""))
    out = []
    for piece in re.split(r"(?<=[a-z\"”][.!?])\s+|\n", text):
        sentence = len(piece.split()) >= 9 and re.search(r"\b(is|are|has|have|features?|which|with)\b", piece) and piece.rstrip()[-1:] in ".\""
        if sentence:
            first, comma, rest = piece.partition(",")
            out += ([first, rest] if comma and len(first.split()) <= 3 else [piece])
        else:
            depth, start = 0, 0
            for i, c in enumerate(piece):
                depth += (c in "([") - (c in ")]")
                if c == "," and depth <= 0:
                    out.append(piece[start:i])
                    start = i + 1
            out.append(piece[start:])
    return [c.strip(" .\t\n") for c in out if c.strip(" .,\t\n")]


def split_prompt(prompt, words=()):
    """{"style", "scene", "subject", "framing", "genre"} lists. Genre words name things (neon signs, castles), so a scene fill
    leaves them out. `words` (LoRA trigger words) always count as style."""
    known = [w.strip(" ,").lower() for w in words if w and w.strip(" ,")]
    out = {"style": [], "scene": [], "subject": [], "framing": [], "genre": []}
    for clause in clauses(prompt):
        low = clause.lower()
        if any(w in low or low == w for w in known) and not FIGURE.search(clause):
            out["style"].append(clause)
            continue
        found = FRAMING.search(clause)
        if found:
            out["framing"].append(found[0])
        parts = re.split(r"\b(?:of|depicting|showing)\b(?: an?\b| the\b)?", clause, maxsplit=1)
        if found and len(parts) == 2:
            head = FRAMING.sub(" ", parts[0]).strip()
            if STYLE.search(head):
                out["style"].append(re.sub(r"\s+", " ", head))
            clause = parts[1].strip()
        elif found:
            clause = FRAMING.sub(" ", clause).strip()
            if not clause:
                continue
        if re.match(r"(?:the |an? )?(?:\w+ ){0,2}background (?:is|has|shows|features)\b", clause, re.I):
            out["scene"].append(re.split(r",? (?:which|making|so that)\b", clause)[0])
        elif FIGURE.search(clause):
            out["subject"].append(clause)
        elif len(clause.split()) >= 9:
            out["subject"].append(clause)
        elif GENRE.search(clause):
            out["genre"].append(clause)
        elif SCENE.search(clause):
            out["scene"].append(clause)
        elif STYLE.search(clause):
            out["style"].append(clause)
        else:
            out["subject"].append(clause)
    return out


SURFACES = {"table", "ground", "floor", "shelf", "desk", "counter", "grass", "sand", "snow", "path", "road", "field", "bench", "stage"}
EMPTY = ("The same place, empty, with nobody in it. Walls, floor and everything behind continue naturally, "
         "same light, same style.")
CLASSES = {"object", "subject", "thing", "item", "prop", "element", "structure", "scenery"}
SAFE = "nude, naked, topless, nipples, explicit, nsfw"
SIDES = {"left", "right", "front", "back", "top", "far", "near", "l", "r", "body", "upper", "lower"}


def layer_word(name):
    return " ".join(w for w in re.split(r"[_\W\d]+", name.lower()) if w and w not in SIDES)


def _class_words():
    """Words that name a class of things, not the one in view: "furniture" for a table's layer draws a chair."""
    import layer_discover

    return CLASSES | {layer_word(n) for n in layer_discover.SCENE}


def removal(names, rest=False):
    """(instruction, 'remove') for an edit model that sees the picture with everything in it. `rest`: its own drawing, where
    part of the subject still stands (a big shoe close to the viewer)."""
    names = [{"figure": "person", "": "object"}.get(n, n) for n in names]
    what = " and the ".join(dict.fromkeys(names)) or "person"
    # names no thing that may not be there: told to continue "the walls", Klein built a room over an open view
    gone = (f"what is left of the {what} completely: its shoes, feet, legs and clothes" if rest
            else f"the {what} completely, with everything it wears and holds")
    return (f"Remove {gone}. Behind it is only more of the place that is "
            "already visible around it, same light, same style, same density of lines and texture. Add nothing new. Keep "
            "everything else unchanged.", "remove")


def words(recipe, layer=None, scene=(), cut=()):
    """(positive, negative) for a fill. For the scene (`layer` None): the style and scene words plus the names of the
    scene layers in view (not a bare class word: the model sees the thing itself), with the subject in the negative; objects the hole cuts (`cut`) are asked for whole, on the
    surface in view. For an object layer: the style words and the clauses that
    name it, with faces and whole figures in the negative."""
    parts, flux = recipe["parts"], recipe["family"] == "flux"
    prose = recipe["family"] in ("klein", "zimage", "qwenedit")        # full sentences, no negative
    if layer is None:
        names = [n for n in dict.fromkeys(layer_word(x) for x in scene) if n and n not in {"backdrop", "background", "text"} | _class_words()]
        base = next((n for n in names if set(n.split()) & SURFACES), None)
        whole = [n for n in dict.fromkeys(layer_word(x) for x in cut) if n in names and not set(n.split()) & SURFACES]
        if base and whole:
            names = [n for n in names if n not in whole] + [f"whole {n} standing on the {base}" for n in whole]
        if prose:
            seen = ", ".join([*parts["style"], *parts["scene"], *names])
            return (f"{seen}. " if seen else "") + EMPTY, ""
        tail = "empty background scenery" if flux else "no humans, simple background, empty"
        positive = [*parts["style"], *parts["scene"], *names, tail]
        negative = [recipe["negative"], *parts["subject"], "person, character, figure, face, animal", SAFE]
    else:
        name = layer_word(layer.name) or "object"
        known = set(name.split())
        named = [c for c in parts["subject"] if known & set(re.findall(r"[a-z]+", c.lower()))]
        if layer.role == "figure" or "body" in layer.name.split("_"):       # the subject itself: its own words describe it
            positive = [*parts["style"], *parts.get("genre", []), *parts["subject"], name]
            return ", ".join(x for x in positive if x), ", ".join(x for x in (recipe["negative"], SAFE) if x)
        positive = [*parts["style"], *parts.get("genre", []), *named, f"{name} texture, close-up of the {name}, seamless"]
        negative = [recipe["negative"], "face, head, eyes, person, full body", SAFE]
    return ", ".join(x for x in positive if x), ", ".join(x for x in negative if x)


# -- recipe -------------------------------------------------------------------------------------------
def from_image(source, *, rows=None, online=True):
    """The recipe for a picture's own settings, or None when it carries none.

    A recipe whose checkpoint family has no graph here, or no installed checkpoint of its kin, comes back with
    `engine` None and the reason in `facts`, so the caller can fall back and still say why."""
    import civitai_survey as survey

    item = read(source)
    if not item:
        return None
    info = survey.parse_image_record(item)
    if not info.get("prompt"):
        return None
    rows = installed() if rows is None else rows
    used, missing, notes = [], [], []

    def find(kind, version=None, digest=None, name=None, weight=None):
        row = lookup(rows, version, digest)
        listed = {} if row else describe_version(version, digest, online)
        if listed.get("id") and version is None:           # a LoRA's short hash skips the file header; Civitai knows it
            row = lookup(rows, listed["id"])
        fact = {"kind": kind, "name": (row or {}).get("title") or listed.get("name") or name, "version": version,
                "hash": digest, "weight": weight}
        fact = {k: v for k, v in fact.items() if v is not None}
        if row:
            used.append({**fact, "file": row["file"], "sha256": row["sha256"]})
        return row, listed, fact

    ids = [r for r in info["all_resources"] if r["type"] in ("checkpoint", "model")]
    first = ids[0] if ids else {}
    version, digest = first.get("modelVersionId"), first.get("hash") or info.get("model_hash")
    row, listed, fact = find("checkpoint", version, digest, info.get("model_name"))
    base = (row or listed).get("base") or str(item.get("baseModel") or item["meta"].get("baseModel") or "").lower()

    loras, words = [], []
    entries = {}
    for lora in info["loras"]:                         # one LoRA can be listed by tag, by hash and by version ID
        key = lora.get("modelVersionId") or lora["name"]
        entries.setdefault(key, dict(lora))
    named = [e for e in entries.values() if e.get("modelVersionId")]
    if named and len(named) >= sum(not e.get("modelVersionId") for e in entries.values()):
        entries = {e["modelVersionId"]: e for e in named}
    for lora in entries.values():
        weight = 1.0 if lora.get("weight") is None else lora["weight"]
        lrow, llisted, lfact = find("lora", lora.get("modelVersionId"), lora.get("hash"), lora["name"], weight)
        words += (lrow or llisted).get("words") or []
        base = base or (lrow or llisted).get("base") or ""
        if lrow:
            loras.append({"file": lrow["file"], "weight": weight})
        else:
            other = next((r for r in rows if r["folder"] == "loras" and _stem(r["file"]) == _stem(lora["name"])), None)
            missing.append({**lfact, "why": "not installed" if llisted else "not listed on Civitai",
                            **({"stand_in": other["file"]} if other else {})})
            if other:                                  # another build under the same name; its words count as style
                loras.append({"file": other["file"], "weight": weight})
                words += other["words"]
    family, kin = BASES.get(base, (None, None))
    own = None if row else shipped(info.get("model_name")) if info.get("model_name") else None
    if own:                                            # one of our own pictures: its weights came with an Artpipe profile
        family = kin = own["family"]
        row = own
        used.append({"kind": "checkpoint", "name": own["profile"], "file": own["file"]})
    elif family in PAINTED and shipped(family=family):  # another build of it: the shipped one stands in
        own = shipped(family=family)
        used[:] = [u for u in used if u["kind"] != "checkpoint"]
        missing.append({**fact, "why": SHIPPED_BUILD, "stand_in": own["file"]})
        row = own
    if not row:
        why = UNNAMED if not (version or digest or info.get("model_name")) else (
            "not installed" if listed else "not listed on Civitai")
        folders = ("checkpoints", "diffusion_models") if family == "flux" else ("checkpoints",)
        stand_in = next((r for r in rows if r["folder"] in folders and BASES.get(r["base"], (0, 0))[1] == kin), None)
        missing.append({**fact, "why": why, **({"stand_in": stand_in["file"]} if stand_in else {})})
        row = stand_in
    recipe = {"schema": SCHEMA, "engine": "source" if family and row else None, "family": family, "kin": kin,
              "checkpoint": row and row["file"], "folder": row and row["folder"], "loras": loras, "vae": None, "prompt": info["prompt"].strip(),
              "negative": (info.get("negative") or "").strip(), "seed": info.get("seed"), "steps": info.get("steps"),
              "cfg": info.get("cfg"), "sampler": info.get("sampler"), "scheduler": info.get("scheduler"),
              "clip_skip": info.get("clip_skip"), "size": [info["width"], info["height"]] if info.get("width") else None}
    if own:
        recipe["profile"] = own["profile"]
    if family in PAINTED:
        for lora in recipe["loras"]:
            missing.append({"kind": "lora", "name": lora["file"], "why": f"not used with {family}"})
        recipe["loras"] = []
    if recipe["negative"] == recipe["prompt"]:         # a zeroed negative reads back as the prompt
        recipe["negative"] = ""
    if not family:
        notes.append(f"no graph for base model {base or 'unknown'}")
    if family == "flux" and not info.get("sampler"):
        recipe["sampler"], recipe["scheduler"] = FLUX_DEFAULT
        notes.append("sampler not listed; euler, simple used")
    elif not info.get("sampler"):
        recipe["sampler"], recipe["scheduler"] = "euler_ancestral", "normal"
        notes.append("sampler not listed; euler_ancestral, normal used")
    if info.get("distilled_cfg") and family == "flux":
        recipe["cfg"] = info["distilled_cfg"]
    hashes = item["meta"].get("hashes") if isinstance(item["meta"].get("hashes"), dict) else {}
    if family == "sdxl" and (info.get("vae") or hashes.get("vae")):
        vrow, _, vfact = find("vae", None, hashes.get("vae"), info.get("vae"))
        if vrow:
            recipe["vae"] = vrow["file"]
        else:
            missing.append({**vfact, "why": "not installed", "stand_in": "the checkpoint's own VAE"})
    for res in info["all_resources"]:
        if res["type"] in ("embed", "textualinversion", "embedding"):
            _, elisted, efact = find("embedding", res.get("modelVersionId"), res.get("hash"), res.get("name"))
            if elisted.get("name"):
                efact["name"] = elisted["name"]
            missing.append({**efact, "why": "embeddings are not loaded"})
    meta = item["meta"]
    if info.get("has_hires"):
        def number(key):
            try:
                return float(meta.get(key))
            except (TypeError, ValueError):
                return None
        recipe["hires"] = {"scale": number("Hires upscale") or 2.0, "steps": int(number("Hires steps") or 0) or None,
                           "denoise": number("Denoising strength") or 0.5, "upscaler": meta.get("Hires upscaler")}
    recipe["parts"] = split_prompt(recipe["prompt"], words)
    recipe["facts"] = {"used": used, "missing": missing, "notes": notes}
    return recipe


# -- graphs -------------------------------------------------------------------------------------------
class _Graph(dict):
    def __call__(self, kind, **inputs):
        key = str(len(self) + 1)
        self[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]


def _encode(g, clip, text):
    """Each BREAK starts a new 77-token chunk, as in A1111; the first chunk gives the pooled vector."""
    chunks = [c.strip(" ,\n") for c in BREAK.split(TAG.sub(" ", text or ""))]
    out = None
    for chunk in [c for c in chunks if c] or [""]:
        cond = g("CLIPTextEncode", clip=clip, text=chunk)
        out = cond if out is None else g("ConditioningConcat", conditioning_to=out, conditioning_from=cond)
    return out


def weights(recipe):
    """Loader files the recipe's graph names."""
    names = [recipe["checkpoint"], *(x["file"] for x in recipe.get("loras") or [])]
    if recipe.get("folder") == "diffusion_models":
        names += FLUX_FILES.values()
    elif recipe.get("vae"):
        names.append(recipe["vae"])
    return names


def graph(recipe, *, positive=None, negative=None, seed=None, size=None, image=None, mask=None, denoise=1.0, how="latent",
          strength=1.0, end=1.0, hires=False, dtype="default", inpaint_unet=None, base_unet=None, controlnet=None,
          soft=True, prefix="source"):
    """ComfyUI API graph. Without `image` it draws the picture again from noise. With `image` (and `mask`) (files in
    ComfyUI's input folder, white redraws; without `mask` the image's transparent pixels are redrawn) it inpaints the whole frame. `how`: `latent` masks the noise only;
    `merge` (sdxl) adds the difference between an inpainting UNet and its base to the checkpoint; `control` adds
    an inpainting ControlNet (`controlnet`: ProMax for sdxl, Alimama for flux)."""
    g = _Graph()
    if image is not None:
        g("LoadImage", image=image)                    # always node 1, so a runner can bind the file
    flux = recipe["family"] == "flux"
    if recipe.get("folder") == "diffusion_models":      # a bare Flux denoiser
        model = g("UNETLoader", unet_name=recipe["checkpoint"], weight_dtype=dtype)
        clip = g("DualCLIPLoader", clip_name1=FLUX_FILES["clip_l"], clip_name2=FLUX_FILES["t5"], type="flux", device="default")
        vae = g("VAELoader", vae_name=FLUX_FILES["vae"])
    else:
        model = g("CheckpointLoaderSimple", ckpt_name=recipe["checkpoint"])
        clip, vae = [model[0], 1], [model[0], 2]
        if recipe.get("vae"):
            vae = g("VAELoader", vae_name=recipe["vae"])
        if image and how == "merge":
            delta = g("ModelMergeSubtract", model1=g("UNETLoader", unet_name=inpaint_unet, weight_dtype="default"),
                      model2=[g("CheckpointLoaderSimple", ckpt_name=base_unet)[0], 0], multiplier=1.0)
            model = g("ModelMergeAdd", model1=delta, model2=model)
    for lora in recipe.get("loras") or []:
        node = g("LoraLoader", model=model, clip=clip, lora_name=lora["file"], strength_model=float(lora["weight"]),
                 strength_clip=float(lora["weight"]))
        model, clip = node, [node[0], 1]
    if not flux:                                       # SDXL never reads the last layer, so skip 1 and 2 are the same
        clip = g("CLIPSetLastLayer", clip=clip, stop_at_clip_layer=-max(2, int(recipe.get("clip_skip") or 2)))
    pos = _encode(g, clip, recipe["prompt"] if positive is None else positive)
    neg = _encode(g, clip, "" if flux else recipe["negative"] if negative is None else negative)
    cfg = float(recipe.get("cfg") or (3.5 if flux else 7.0))
    if flux:
        pos, cfg = g("FluxGuidance", conditioning=pos, guidance=cfg), 1.0
    w, h = size or recipe["size"]
    if image is None:
        latent = g("EmptySD3LatentImage" if flux else "EmptyLatentImage", width=int(w), height=int(h), batch_size=1)
    else:
        pixels = ["1", 0]
        hole = g("LoadImageMask", image=mask, channel="red") if mask else ["1", 1]
        if how == "control":
            net = g("ControlNetLoader", control_net_name=controlnet)
            if flux:
                pos = g("ControlNetInpaintingAliMamaApply", positive=pos, negative=neg, control_net=net, vae=vae, image=pixels,
                        mask=hole, strength=strength, start_percent=0.0, end_percent=end)
            else:
                net = g("SetUnionControlNetType", control_net=net, type="repaint")
                black = g("EmptyImage", width=int(w), height=int(h), batch_size=1, color=0)
                seen = g("ImageCompositeMasked", destination=pixels, source=black, x=0, y=0, resize_source=False, mask=hole)
                pos = g("ControlNetApplyAdvanced", positive=pos, negative=neg, control_net=net, image=seen, vae=vae,
                        strength=strength, start_percent=0.0, end_percent=end)
            neg = [pos[0], 1]
        if how == "merge":
            pos = g("InpaintModelConditioning", positive=pos, negative=neg, vae=vae, pixels=pixels, mask=hole, noise_mask=True)
            neg, latent = [pos[0], 1], [pos[0], 2]
        else:
            latent = g("SetLatentNoiseMask", samples=g("VAEEncode", pixels=pixels, vae=vae), mask=hole)
        if soft:
            model = g("DifferentialDiffusion", model=model)

    def sample(latent, steps, amount):
        return g("KSampler", model=model, positive=pos, negative=neg, latent_image=latent,
                 seed=int(recipe.get("seed") or 0) if seed is None else int(seed), steps=int(steps), cfg=cfg,
                 sampler_name=recipe["sampler"], scheduler=recipe["scheduler"], denoise=float(amount))

    steps = recipe.get("steps") or 25
    out = sample(latent, steps, denoise)
    if hires and recipe.get("hires"):
        up = recipe["hires"]
        big = g("LatentUpscaleBy", samples=out, upscale_method="bilinear", scale_by=up["scale"])
        out = sample(big, up["steps"] or steps, up["denoise"])
    g("SaveImage", images=g("VAEDecode", samples=out, vae=vae), filename_prefix=prefix)
    return dict(g)
