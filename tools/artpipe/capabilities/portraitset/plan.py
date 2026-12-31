import re

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
RESERVED_NAMES = frozenset({"base", "sheet", "blink", "closed", "set"})


def parse_expressions(entries, default_seed: int = 42) -> list[dict]:
    if not isinstance(entries, list) or not entries:
        raise ValueError("expressions needs a nonempty list of prompts or {name, prompt} objects")
    parsed: list[dict] = []
    seen_files: set[str] = set()
    for idx, entry in enumerate(entries):
        if isinstance(entry, str):
            if not entry.strip():
                raise ValueError("expressions needs nonempty prompt strings")
            label = f"expression-{idx:02d}"
            leaf = f"{label}.png"
            prompt = entry
            seed = default_seed
        elif isinstance(entry, dict):
            extra = set(entry) - {"name", "prompt", "seed"}
            if extra:
                raise ValueError(f"unsupported expression fields {sorted(extra)}")
            name = entry.get("name")
            prompt = entry.get("prompt")
            if not isinstance(name, str) or not NAME_RE.fullmatch(name) or name in RESERVED_NAMES:
                raise ValueError(f"invalid or reserved expression name {name!r}")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"expression {name!r} needs a nonempty prompt")
            seed = entry.get("seed", default_seed)
            if type(seed) is not int or not 0 <= seed < 2**63:
                raise ValueError("expression seed must be a nonnegative 63-bit integer")
            label = name
            leaf = f"{name}.png"
        else:
            raise ValueError("each expression must be a prompt string or {name, prompt, seed?} object")
        if leaf in seen_files:
            raise ValueError(f"duplicate expression output {leaf}")
        seen_files.add(leaf)
        parsed.append({"name": label, "file": leaf, "prompt": prompt, "seed": seed})
    return parsed


def preflight(step):
    from pathlib import Path
    import visual
    first_prompt = parse_expressions(step["expressions"], step.get("seed", 42))[0]["prompt"]
    job = {k: v for k, v in step.items() if k not in ("expressions", "blink", "face", "eyes", "face_box", "eyes_box",
                                                      "sheet", "consistency", "min_similarity", "max_outside_mae", "base")}
    job.update(kind="edit", engine="klein", prompt=first_prompt)
    return visual.visual(job, None, Path, lambda graph: graph)


def validate(step):
    parse_expressions(step["expressions"], step.get("seed", 42))
    for key in ("face", "eyes"):
        name = key + "_box"
        if key in step and name in step:
            raise ValueError(f"Give either {key} or {name}, not both")
        if key == "eyes" and "blink" not in step and {key, name} & set(step):
            raise ValueError(f"{key} and {name} belong to a blink")
        if name in step:
            box = step[name]
            if len(box) != 4 or any(type(n) is not int or n < 0 for n in box) or min(box[2:]) < 1:
                raise ValueError(f"{name} needs [x,y,width,height] in pixels")
    if step.get("min_similarity") is not None and not step.get("consistency"):
        raise ValueError("min_similarity requires consistency=true")


def needs(step):
    pkgs = ["PIL"]
    if step.get("sheet") or step.get("consistency"):
        pkgs.extend(["numpy", "cv2"])
    if finds_face(step):
        pkgs.extend(["numpy", "cv2", "torch", "onnxruntime", "safetensors"])
    if "blink" in step and "eyes" in step:
        pkgs.extend(["numpy", "scipy"])
    if step.get("consistency"):
        pkgs.extend(["torch", "safetensors"])
    return {"packages": list(dict.fromkeys(pkgs))}


def finds_face(step):
    """True when the face, or the eyes of a blink, are left to the block to find."""
    return not {"face", "face_box"} & set(step) or "blink" in step and not {"eyes", "eyes_box"} & set(step)


def weights(step, locks):
    # The hook adds to the weights of the model.
    return [row for row in locks if row["group"] == "face-points"] if finds_face(step) else []


def outputs(step):
    files = [row["file"] for row in parse_expressions(step["expressions"], step.get("seed", 42))]
    if "blink" in step:
        files.extend(["blink.png", "closed.png"])
    if step.get("sheet"):
        files.append("sheet.png")
    return {leaf: {"type": "image", "deliver": True} for leaf in files}
