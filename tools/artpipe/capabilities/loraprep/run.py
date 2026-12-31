"""Prepare paired ImageFolder splits, with an audit trail even for rejected duplicates."""
import hashlib
import json
import math
import random
import re

import numpy as np
from PIL import Image, ImageOps

from depth_map import eight_bit
from paths import runtime_home
from step_cache import sha


def captioner(step):
    from .caption import load
    return load(runtime_home / "models/smolvlm", step["prompt"], step["max_tokens"])


def plain(text):
    """Drop the captioner's stock opening. In every caption of a set it would be learned as part of the subject."""
    lead = r"(?:in|on) (?:this|the) (?:image|picture|photo),? ?(?:i|we|you|one) can (?:also )?see(?: that)? |" \
           r"(?:this|the) (?:image|picture|photo) (?:shows|depicts|features|contains) "
    short = re.sub(rf"^\s*(?:{lead})", "", text, flags=re.IGNORECASE).strip()
    if short == text.strip() or not re.search(r"\w", short):
        return text.strip()
    return short[:1].upper() + short[1:]


def warnings(step, dest):
    rows = json.loads((dest / "rights.json").read_text())
    dropped = [f"{r['index']} (like {r['duplicate_of']})" for r in rows if "duplicate_of" in r]
    notes = [f"Left out as duplicates, counted from zero: {', '.join(dropped)}."] if dropped else []
    if "captions" not in step:
        notes.append("A small local model wrote the captions and can name things that are not there. "
                     "Read the .txt files, or give your own captions.")
    return notes


def prepare(path, step):
    with Image.open(path) as raw:
        image = eight_bit(ImageOps.exif_transpose(raw)).convert("RGBA")
    if not image.getchannel("A").getbbox():
        raise ValueError(f"Fully transparent source {path.name}")
    canvas = Image.new("RGB", image.size, tuple(step["matte"]))
    canvas.paste(image, mask=image.getchannel("A"))
    w, h = image.size
    bw, bh = min(step.get("buckets", [image.size]),
                 key=lambda b: (abs(math.log(w*b[1]/(h*b[0]))), abs(w*h-b[0]*b[1])))
    scale = min(w/bw, h/bh)
    cw, ch = min(w, max(1, round(bw*scale))), min(h, max(1, round(bh*scale)))
    x, y = (round(d*t) for d, t in zip((w-cw, h-ch), step["anchor"]))
    box = [x, y, x+cw, y+ch]
    cropped = canvas.crop(box).resize((bw, bh), Image.Resampling.LANCZOS)
    return cropped, {"size": [w, h], "crop": box, "bucket": [bw, bh]}


def run(step, dest, resolve, render):
    samples = dest / "samples"
    samples.mkdir()
    records, exact, thumbs, kept = [], {}, {}, {}
    for i, (source, rights) in enumerate(zip(step["images"], step["rights"], strict=True)):
        path = resolve(source)
        digest = sha(path)
        if digest != rights.get("sha256", digest):
            raise ValueError(f"Source {i} differs from approved SHA-256")
        crop, geometry = prepare(path, step)
        key = hashlib.sha256(crop.tobytes()).hexdigest()
        row = dict(index=i, source=source, sha256=digest, rights=rights, **geometry)
        records.append(row)
        fingerprint = (crop.size, key)
        if fingerprint in exact:
            row["duplicate_of"] = exact[fingerprint]
            continue
        if "duplicate_mae" in step:
            thumb = np.asarray(crop.resize((32, 32)), dtype=np.float32)
            match = min(((float(np.abs(thumb-t).mean()), j) for j, t in thumbs.items()), default=None)
            if match and match[0] <= step["duplicate_mae"]:
                row.update(duplicate_of=match[1], mae=match[0])
                continue
            thumbs[i] = thumb
        exact[fingerprint] = i
        kept[i] = samples / f"{i:06d}.png"
        crop.save(kept[i])
    if len(kept) <= step["holdout"]:
        raise ValueError("holdout must leave at least one unique training image")
    holdout = set(random.Random(step["seed"]).sample(list(kept), step["holdout"]))
    caption = captioner(step) if "captions" not in step else None
    splits = {}
    for i, path in kept.items():
        split = "validation" if i in holdout else "train"
        folder = samples / split
        folder.mkdir(exist_ok=True)
        image = path.rename(folder / path.name)
        if caption is None:
            text = step["captions"][i].strip()
        else:
            with Image.open(image) as im:
                text = plain(caption(im))
        if not text:
            raise ValueError(f"Empty caption for source {i}")
        image.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
        records[i].update(split=split, image=image.relative_to(dest).as_posix())
        splits.setdefault(split, []).append(dict(file_name=path.name, text=text))
    config = dict(base=step["base"], seed=step["seed"],
                  caption_model="supplied" if "captions" in step else "smolvlm",
                  buckets=sorted({tuple(records[i]["bucket"]) for i in kept}),
                  rights="rights.json", splits={})
    for split, rows in splits.items():
        index = samples / split / "metadata.jsonl"
        index.write_text("".join(json.dumps(x) + "\n" for x in rows))
        config["splits"][split] = dict(index=index.relative_to(dest).as_posix(), count=len(rows))
    (dest / "rights.json").write_text(json.dumps(records, indent=2))
    target = dest / "dataset.json"
    target.write_text(json.dumps(config, indent=2))
    return target
