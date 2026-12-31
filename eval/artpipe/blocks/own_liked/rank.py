"""Rank generation settings from a local rated-safe liked metadata index."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/artpipe"))
from civitai_survey import REACTION_WEIGHTS, parse_image_record

MINOR = re.compile(
    r"\b(?:underage|minor|loli|lolicon|shota|shotacon|children|child(?:like)?|"
    r"kid(?:s)?|toddler|baby|infant|teen(?:ager)?|school\s*(?:girl|boy|child)|"
    r"boy(?:s)?|girl(?:s)?|adolescent|preteen|"
    r"(?:[0-9]|1[0-7])\s*(?:y/?o|years?\s+old))\b",
    re.IGNORECASE,
)
FIELDS = ("sampler", "scheduler", "cfg", "steps", "clip_skip", "size", "hires",
          "prompt_style", "distilled_cfg", "shift")


def digest_key(digest):
    if isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{8,64}", digest):
        return digest.lower()[:10]
    return None


def name_key(value):
    if not value:
        return None
    return re.split(r"[/\\]", value.casefold())[-1].removesuffix(".safetensors").strip()


def positive_evidence(row):
    meta = row.get("meta") or {}
    parts = [row.get("prompt"), meta.get("prompt"), row.get("tags"), row.get("title")]
    return re.sub(r"[_-]", " ", " ".join(str(v) for v in parts if v))


def index_rows(path):
    counts = Counter()
    records = []
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            counts["index_rows"] += 1
            if row.get("tier") != "liked" or row.get("nsfw_level") != "None":
                continue
            counts["rated_safe_liked"] += 1
            evidence = positive_evidence(row)
            if not evidence or MINOR.search(evidence):
                counts["excluded_age_cues_or_missing_prompt"] += 1
                continue
            creator = str(row.get("author") or "").strip().casefold()
            if not creator:
                counts["excluded_missing_creator"] += 1
                continue
            parsed = parse_image_record({**row, "modelVersionIds": row.get("model_version_ids", [])})
            if not parsed["has_meta"] or MINOR.search(re.sub(r"[_-]", " ", parsed.get("prompt") or "")):
                continue
            versions = parsed["checkpoint_version_ids"]
            if len(versions) > 1:
                counts["ambiguous_checkpoints"] += 1
                continue
            name, digest = parsed["model_name"], digest_key(parsed["model_hash"])
            version = versions[0] if versions else None
            if not (version or digest or name):
                counts["unknown_checkpoints"] += 1
                continue
            family = row.get("family") or row.get("base_model") or "Unknown"
            stats = row.get("stats") or {}
            score = sum(weight * int(stats.get(key) or 0) for key, weight in REACTION_WEIGHTS.items())
            settings = {key: parsed.get(key) for key in FIELDS}
            settings["size"] = (parsed["width"], parsed["height"]) if parsed["width"] and parsed["height"] else None
            settings["hires"] = parsed["has_hires"]
            if settings["hires"]:
                meta = row["meta"]
                settings["hires"] = tuple(
                    (key, str(meta[key])) for key in (
                        "Hires upscale", "Hires upscaler", "Hires steps", "Hires sampler",
                        "Hires scheduler", "Hires resize", "Denoising strength"
                    ) if key in meta
                ) or True
            records.append((family, version, digest, name, creator, score, settings, parsed["loras"]))
    counts["ranked_rows"] = len(records)
    return counts, records


def identity(version, digest, name, aliases, namespace):
    norm = name_key(name)
    urn = re.fullmatch(r"urn:air:[^:]+:(?:checkpoint|lora):civitai:[0-9]+@([0-9]+)", norm or "")
    if urn and not version:
        version = int(urn.group(1))
    for kind, value in (("hash", digest), ("name", norm)):
        matched = aliases.get((namespace, kind, value), set())
        if value and not version and len(matched) == 1:
            version = next(iter(matched))
    if version:
        return f"version:{version}"
    if digest:
        return f"hash:{digest}"
    return f"name:{norm}"


class Votes:
    def __init__(self):
        self.images = 0
        self.creators = {}

    def add(self, creator, score):
        self.images += 1
        self.creators[creator] = max(score, self.creators.get(creator, 0))

    def summary(self):
        return {"creators": len(self.creators), "images": self.images, "reaction_score": sum(self.creators.values())}


def ordered(distribution, label):
    return sorted(
        ({label: key, **value.summary()} for key, value in distribution.items()),
        key=lambda item: (-item["reaction_score"], -item["creators"], -item["images"], str(item[label])),
    )


def rank(records, version_dir=None):
    model_aliases, lora_aliases = defaultdict(set), defaultdict(set)
    if version_dir:
        for path in version_dir.glob("*.json"):
            document = json.loads(path.read_text())
            model_type = (document.get("model") or {}).get("type", "").casefold()
            aliases = model_aliases if model_type == "checkpoint" else lora_aliases
            family = document.get("baseModel")
            version = document.get("id")
            if not family or not isinstance(version, int) or model_type not in {"checkpoint", "lora"}:
                continue
            for weight in document.get("files", []):
                name = weight.get("name")
                if not name or not name.endswith(".safetensors"):
                    continue
                digest = digest_key((weight.get("hashes") or {}).get("SHA256"))
                if digest:
                    aliases[family, "hash", digest].add(version)
                aliases[family, "name", name_key(name)].add(version)
    for family, version, digest, name, _, _, _, loras in records:
        if version:
            for kind, value in (("hash", digest), ("name", name_key(name))):
                if value:
                    model_aliases[family, kind, value].add(version)
        for adapter in loras:
            if adapter["modelVersionId"]:
                for kind, value in (("hash", digest_key(adapter["hash"])), ("name", name_key(adapter["name"]))):
                    if value:
                        lora_aliases[family, kind, value].add(adapter["modelVersionId"])
    groups = defaultdict(list)
    for family, ver, digest, name, creator, score, settings, loras in records:
        key = identity(ver, digest, name, model_aliases, family)
        groups[family, key].append((name, creator, score, settings, loras))
    families = defaultdict(list)
    for (family, key), rows in groups.items():
        votes = Votes()
        values = {field: defaultdict(Votes) for field in FIELDS}
        combos, adapters = defaultdict(Votes), defaultdict(Votes)
        weights, adapter_names = defaultdict(lambda: defaultdict(Votes)), defaultdict(Counter)
        names = Counter()
        for name, creator, score, settings, loras in rows:
            votes.add(creator, score)
            if name:
                names[name] += 1
            for field, value in settings.items():
                if value is not None:
                    values[field][value].add(creator, score)
            if all(settings[field] is not None for field in ("sampler", "scheduler", "cfg", "steps", "size")):
                combos[tuple((field, settings[field]) for field in FIELDS)].add(creator, score)
            listed = {}
            for adapter in loras:
                version, digest = adapter["modelVersionId"], digest_key(adapter["hash"])
                name, weight = adapter["name"], adapter["weight"]
                adapter_id = identity(version, digest, name, lora_aliases, family)
                if not (version or digest or name):
                    continue
                if adapter_id not in listed or listed[adapter_id] is None:
                    listed[adapter_id] = weight
                if name and not name.startswith("mvid:"):
                    adapter_names[adapter_id][name] += 1
            for adapter_id, weight in listed.items():
                adapters[adapter_id].add(creator, score)
                if weight is not None:
                    weights[adapter_id][weight].add(creator, score)
        ranked_adapters = ordered(adapters, "id")
        for adapter in ranked_adapters:
            adapter_id = adapter["id"]
            adapter["names"] = [name for name, _ in adapter_names[adapter_id].most_common(3)]
            adapter["weights"] = ordered(weights[adapter_id], "value")
        ranked_combos = ordered(combos, "settings")[:20]
        for combo in ranked_combos:
            combo["settings"] = dict(combo["settings"])
        families[family].append({
            "checkpoint": key, "names": [name for name, _ in names.most_common(4)], **votes.summary(),
            "settings": {field: ordered(counts, "value")[:20] for field, counts in values.items()},
            "combinations": ranked_combos, "loras": ranked_adapters,
        })
    for rows in families.values():
        rows.sort(key=lambda x: (-x["reaction_score"], -x["creators"], -x["images"], x["checkpoint"]))
    return families


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path, help="Liked pool corpus JSONL")
    parser.add_argument("collector", type=Path, help="Collector SQLite database, opened read-only")
    parser.add_argument("output", type=Path)
    parser.add_argument("--versions", type=Path, help="Local model-version metadata for confirmed hash aliases")
    args = parser.parse_args()
    with sqlite3.connect(args.collector.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only = ON")
        db_liked = db.execute("SELECT COUNT(*) FROM candidates WHERE tier = 'liked'").fetchone()[0]
    db.close()
    counts, records = index_rows(args.index)
    families = rank(records, args.versions)
    partial = args.output.with_suffix(".json.part")
    partial.write_text(json.dumps({"counts": counts, "collector_liked_rows": db_liked, "families": families}, indent=2) + "\n")
    partial.replace(args.output)


if __name__ == "__main__":
    main()
