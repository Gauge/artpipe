"""Verify reviewed fixtures and copy accepted cases to the validation index."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tempfile

from PIL import Image, ImageChops

from loader import _image, load_case

WEIGHT_INPUTS = {
    "ckpt_name": "checkpoints",
    "unet_name": "diffusion_models",
    "clip_name": "text_encoders",
    "clip_name1": "text_encoders",
    "clip_name2": "text_encoders",
    "vae_name": "vae",
    "lora_name": "loras",
}
STAGES = ("one_pass", "background", "subject_raw", "foreground_raw")
CUTOUT_STAGES = ("one_pass", "background", "subject_asset", "foreground_asset")
CUTOUT_LAYERS = ("contact_shadow", "subject", "foreground")


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def weight_paths(folder):
    weights = set()
    stages = CUTOUT_STAGES if (folder / "renders.json").is_file() else STAGES
    for stage in stages:
        graph_file = folder / f"{stage}.json"
        if not graph_file.is_file():
            graph_file = folder / f"{stage}_model.json"
        graph = json.loads(graph_file.read_text())["graph"]
        for node in graph.values():
            for field, kind in WEIGHT_INPUTS.items():
                if field in node["inputs"]:
                    weights.add(f"{kind}/{node['inputs'][field]}")
    return sorted(weights)


def outside_changes(folder, before, after, mask):
    src = _image(folder / before, "RGB")
    edited = _image(folder / after, "RGB")
    outside = _image(folder / mask, "L").point(lambda value: 0 if value else 255)
    delta = ImageChops.difference(edited, src)
    channels = [ImageChops.multiply(channel, outside) for channel in delta.split()]
    combined = ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]), channels[2])
    return sum(combined.histogram()[1:])


def write(path, value):
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(value, indent=2) + "\n")
    partial.replace(path)


def verify_cutout(folder):
    """Validate all exact underplates and rebuild the flattened example."""
    plate = _image(folder / "background.png", "RGBA")
    for name in CUTOUT_LAYERS:
        underplate = _image(folder / f"under_{name}.png", "RGB")
        patch = _image(folder / f"{name}_layer.png", "RGBA")
        mask = _image(folder / f"{name}_mask.png", "L")
        if (ImageChops.difference(plate.convert("RGB"), underplate).getbbox()
                or ImageChops.difference(mask, patch.getchannel("A")).getbbox()):
            raise ValueError(f"Invalid saved underplate or mask for {name}")
        plate = Image.alpha_composite(plate, patch)
    if ImageChops.difference(plate.convert("RGB"), _image(folder / "composite.png", "RGB")).getbbox():
        raise ValueError(f"Saved rendering differs from its layer stack: {folder}")
    return [0] * len(CUTOUT_LAYERS)


def publish(entries, weights, dest):
    index_file = dest / "index.json"
    index = json.loads(index_file.read_text()) if index_file.exists() else {"schema": "artpipe.own_liked/1", "setups": []}
    setups = {row["id"]: row for row in index["setups"]}
    for entry in entries:
        if entry["review"] != "accepted":
            continue
        source = Path(entry["path"])
        recipe = json.loads((source / "recipe.json").read_text())
        if recipe["schema"] == "artpipe.own_liked/2":
            checks = verify_cutout(source)
            case_id = source.parent.name
            index["schema"] = recipe["schema"]
        else:
            checks = [outside_changes(source, "background.png", "subject.png", "subject_mask.png"),
                      outside_changes(source, "subject.png", "foreground.png", "foreground_mask.png")]
            case_id = source.name
        if any(checks):
            raise ValueError(f"Pixels changed outside masks in {source.name}: {checks}")
        model_records = [weights[name] for name in weight_paths(source)]
        matte_key = f"matte/{recipe.get('matte_engine')}"
        if recipe["schema"] == "artpipe.own_liked/2" and recipe["matte_engine"] not in ("flat", "alpha"):
            model_records.append(weights[matte_key])
        setup_id = entry["setup"]
        if not setup_id or Path(setup_id).name != setup_id or setup_id in {".", ".."}:
            raise ValueError("Setup ID must be a directory name")
        split = recipe["split"]
        setup = setups.setdefault(setup_id, {"id": setup_id, "split": split, "cases": []})
        if setup["split"] != split:
            raise ValueError(f"Inconsistent split for {setup_id}")
        relative = f"{setup_id}/{case_id}"
        folder = dest / relative
        additions = {"review": "accepted", "reviewer": entry["reviewer"], "review_notes": entry["note"],
                     "provenance": entry["provenance"], "outside_changed": checks, "models": model_records}
        recipe.update(additions)
        recipe["commercial_image_restrictions"] = [
            model["file"] for model in model_records if model.get("commercial_images") is False
        ]
        recipe["assets_sha256"] = {str(path.relative_to(source)): sha256(path)
                                  for path in sorted(source.rglob("*.png"))}
        if folder.exists():
            accepted = json.loads((folder / "recipe.json").read_text())
            accepted.setdefault("commercial_image_restrictions", recipe["commercial_image_restrictions"])
            if accepted != recipe:
                raise FileExistsError(f"Preserving previously accepted fixture {relative}")
        else:
            folder.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".fixture-", dir=folder.parent) as staging:
                partial = Path(staging) / case_id
                shutil.copytree(source, partial)
                write(partial / "recipe.json", recipe)
                load_case(partial)
                partial.replace(folder)
        if relative not in setup["cases"]:
            setup["cases"].append(relative)
    index["setups"] = list(setups.values())
    dest.mkdir(parents=True, exist_ok=True)
    write(index_file, index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviews", type=Path, help="Explicit per-case human or agent review records")
    parser.add_argument("weights", type=Path, help="Verified model metadata indexed by loader slot and filename")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    publish(json.loads(args.reviews.read_text()), json.loads(args.weights.read_text()), args.destination)
