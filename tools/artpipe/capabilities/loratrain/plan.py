"""The base engine picks the ComfyUI profile. Weights come from that profile's lock rows."""
from importlib.util import find_spec
import json
from pathlib import Path

import model_profiles
from paths import Store, code_root, contained, runtime_home

CONDITIONS = {"dataset": "Every training image must share one size. Use loraprep buckets"}


def field_hints():
    import model_records
    import registry

    choices = registry.PLUGINS["loratrain"]["options"]["model"]["enum"]
    return {"model": " | ".join(name for name in choices if model_records.has_profile(name))}


def chosen(step):
    return step.get("model", "klein-base-4b")


def base_job(step):
    """The profile job whose denoiser, encoder and VAE the trainer loads."""
    return {"kind": "edit", "engine": step["engine"], "id": step.get("id", "train"), "model": chosen(step)}


def validate(step):
    if "trigger" in step and step["trigger"] != step["trigger"].strip():
        raise ValueError("trigger must not start or end with spaces")


def dataset_member(folder, name, field):
    if not isinstance(name, str) or not name.strip() or Path(name).is_absolute():
        raise ValueError(f"{field} must be a relative path inside the dataset folder")
    try:
        return contained(folder.resolve(), name)
    except ValueError as error:
        raise ValueError(f"{field} must stay inside the dataset folder: {name}") from error


def train_index(dataset):
    config = json.loads(dataset.read_text(encoding="utf-8-sig"))
    splits = config.get("splits") if isinstance(config, dict) else None
    split = splits.get("train") if isinstance(splits, dict) else None
    if not isinstance(split, dict) or not split:
        raise ValueError("dataset has no train split")
    return config, dataset_member(dataset.parent, split.get("index"), "train index")


def samples(dataset, *, inspect_sizes=True):
    """Read the training images and captions in index order."""
    config, index = train_index(dataset)
    pairs = []
    with index.open(encoding="utf-8-sig") as rows:
        for line, text in enumerate(rows, 1):
            if not text.strip():
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(f"train index line {line}: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"train index line {line} must be an object")
            caption = row.get("text")
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f"training image on train index line {line} needs a caption")
            path = dataset_member(index.parent, row.get("file_name"), f"train index line {line} file_name")
            if not path.is_file():
                raise ValueError(f"train index line {line} file_name does not exist: {row['file_name']}")
            pairs.append((path, caption.strip()))
    if not pairs:
        raise ValueError("train index has no images")
    if inspect_sizes:
        from PIL import Image

        sizes = []
        for path, _ in pairs:
            with Image.open(path) as image:
                sizes.append(image.size)
        if len(set(sizes)) != 1:
            usual = max(sorted(set(sizes)), key=sizes.count)
            raise ValueError(f"training images differ in size {sorted(set(sizes))}. Crop them to one size in the "
                             f'loraprep step, for example "buckets": [{list(usual)}]')
    return config, pairs


def check_inputs(step, inputs):
    if path := inputs.path(step["dataset"]):
        samples(path, inspect_sizes=find_spec("PIL") is not None)


def single_image_note(step, count):
    if count == 1:
        return [f"{step['id']}: dataset has only one training image. The LoRA may overfit. "
                "Use more images that represent the views or variation you need."]
    return []


def dataset_notes(step):
    source = step.get("dataset", "")
    if not source or source.startswith(("@", "$")):
        return []
    store = Store(code_root, runtime_home)
    try:
        _, index = train_index(store.local(source))
        with store.local(index).open(encoding="utf-8-sig") as rows:
            count = sum(bool(line.strip()) for line in rows)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return []  # Training validates the dataset once the input can be read.
    return single_image_note(step, count)


def needs(step):
    return {"group": "comfy/" + step["engine"]}


def weights(step, locks):
    name = model_profiles.model_id(base_job(step))
    return model_profiles.weight_rows({name: model_profiles.load(name)}, locks)


# One training on a 16 GB card: Klein, 18 pictures, 300 steps, 0.5 megapixels, rank 8, batch 1, no offloading.
# 367 s in all, 1.13 s a step, and 11.7 GiB of card memory on top of what the desktop held.
MEASURED_MIB = 12000
MEASURED_MEGAPIXELS = 0.5


def measured(step):
    return (chosen(step) in ("klein", "klein-base-4b") and not step.get("offloading")
            and step.get("batch_size", 1) == 1 and step.get("rank", 8) <= 8
            and step.get("megapixels", MEASURED_MEGAPIXELS) <= MEASURED_MEGAPIXELS)


def vram_mib(step):
    if not measured(step):
        return None
    # Undistilled FP8, same workload for 1,000 steps on a 16 GB card. 13,941 MiB peak minus 1,805 MiB idle.
    return 12136 if chosen(step) == "klein-base-4b" else MEASURED_MIB


def seconds(step):
    """(low, high) of the whole step, loads included. Settings without a measurement get a wide range."""
    area = step.get("megapixels", MEASURED_MEGAPIXELS) / MEASURED_MEGAPIXELS
    work = step.get("steps", 1000) * step.get("batch_size", 1) * area
    if measured(step):
        return 20 + 0.9 * work, 45 + (1.7 if chosen(step) == "klein-base-4b" else 1.5) * step.get("steps", 1000)
    return 20 + 0.9 * work, 45 + 6 * work


def plan_notes(step):
    notes = dataset_notes(step)
    if measured(step):
        return notes
    name = step.get("id", step["kind"])
    notes.append(f"{name}: time and memory with these settings are not measured, the time is a rough guess. "
                 "Measured on fast and undistilled Klein 4B FP8: up to 0.5 megapixels, rank 8, batch_size 1, without offloading")
    if chosen(step) == "klein" and step.get("megapixels", MEASURED_MEGAPIXELS) >= 1 and not step.get("offloading"):
        notes.append(f"{name}: 1 megapixel without offloading ran out of memory on a 16 GB card. "
                     "Use megapixels 0.5, or offloading")
    return notes


def uses_profile(step):
    # The training graph loads its own weights via base_job. Drawing preflight needs a prompt
    # and drawing profiles would offer incompatible variants and memory estimates.
    return False


def drawing_note(step, adapters, steps, resolve):
    """Compare a new training step or a previously stamped adapter with the drawing profile."""
    target = model_profiles.model_id(step)
    bases = ("klein-base-4b", "klein-base-4b-bf16")
    if target not in ("klein", *bases):
        return
    training = {"@" + s["id"]: chosen(s) for s in steps if s["kind"] == "loratrain"}
    for adapter in adapters:
        if not adapter["weight"]:
            continue
        source = adapter["file"]
        base = training.get(source.partition("/")[0])
        if not base and (source.startswith("@") or Path(source).is_absolute()):
            try:
                from safetensors import SafetensorError, safe_open
            except ImportError:
                continue
            try:
                with safe_open(resolve(source), framework="np") as f:
                    base = json.loads((f.metadata() or {}).get("artpipe", "{}")).get("base")
            except (OSError, ValueError, TypeError, AttributeError, SafetensorError):
                continue
        if target == "klein" and base in bases:
            return f"{step['id']}: a base-trained LoRA had little effect on fast Klein in the subject test. Draw with model=klein-base-4b."
        if target in bases and base == "klein":
            return (f"{step['id']}: a fast Klein LoRA on the base model replaced the scene with texture at weight 1.0 "
                    "in the subject test. Compare with model=klein and a lower weight.")
