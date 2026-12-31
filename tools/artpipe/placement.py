"""Explicit ComfyUI loader controls and read-only server requirements."""

import math
from pathlib import Path

from repair_families import PICTURES

# These are requirements on the existing process, never launch arguments.
SERVER = {
    "lowvram": ["--disable-dynamic-vram", "--lowvram"],
    "novram": ["--novram"],
    "cpu": ["--cpu"],
    "cpu_vae": ["--cpu-vae"],
    "dynamic": ["--enable-dynamic-vram"],
}
EXCLUSIVE = (
    {"--gpu-only", "--highvram", "--lowvram", "--novram", "--cpu"},
    {"--cache-classic", "--cache-lru", "--cache-none", "--cache-ram", "--high-ram"},
    {"--disable-dynamic-vram", "--enable-dynamic-vram"},
    {"--async-offload", "--disable-async-offload"},
    {"--fast-disk", "--disable-fast-disk"},
)
SWITCHES = set.union(*EXCLUSIVE) | {
    "--cpu-vae", "--disable-smart-memory", "--disable-pinned-memory", "--reserve-vram",
    "--vram-headroom", "--disable-nvml-pressure", "--force-non-blocking",
}
NUMERIC = {"--async-offload", "--cache-lru", "--reserve-vram", "--vram-headroom", "--cache-ram"}
GGUF = {"klein": {"denoiser", "encoder"}, "anime": {"denoiser", "encoder"}}
CASTS = ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2")
LOADERS = {
    "denoiser": ("UNETLoader", "unet_name"), "encoder": ("CLIPLoader", "clip_name"),
    "checkpoint": ("CheckpointLoaderSimple", "ckpt_name"), "vision": ("CLIPVisionLoader", "clip_name"),
    "vae": ("VAELoader", "vae_name"), "texture_vae": ("VAELoader", "vae_name"),
    "depth": ("LoadDA3Model", "model_name"), "matte": ("LoadBackgroundRemovalModel", "bg_removal_name"),
    "upscaler": ("UpscaleModelLoader", "model_name"),
    # A step-distillation LoRA that the family always applies on top of its denoiser.
    "distill": ("LoraLoaderModelOnly", "lora_name"),
}
GGUF_NODES = {"denoiser": "UnetLoaderGGUF", "encoder": "CLIPLoaderGGUF"}


def own_files(files, j):
    """The files of a profile with the weight file that a step names itself in `checkpoint`."""
    if not isinstance(j.get("checkpoint"), str):
        return files
    return {**files, "checkpoint" if "checkpoint" in files else "denoiser": j["checkpoint"]}


def loaders(profile, j):
    """The graph and doctor use the very same node names and scalar inputs."""
    specs = {}
    for slot, filename in own_files(profile["files"], j).items():
        if slot == "texture_vae" and j.get("material") == "clay":
            continue
        node, field = LOADERS[slot]
        inputs = {field: str(Path(filename))}
        if slot == "distill":
            inputs["strength_model"] = 1.0
        elif filename.endswith(".gguf"):
            node = GGUF_NODES[slot]
        elif slot in ("denoiser", "depth"):
            inputs["weight_dtype"] = j.get("weight_dtype", "default")
        if slot == "encoder":
            inputs["type"] = {"anime":"stable_diffusion", "klein":"flux2", "zimage":"lumina2", "qwenedit":"qwen_image",
                              "music":"stable_audio", "sfx":"stable_audio",
                              **{name: row["encoder"] for name, row in PICTURES.items() if "encoder" in row}}[profile["family"]]
            if options(j)["method"] == "encoder_cpu":
                inputs["device"] = "cpu"
        specs[slot] = (node, inputs)
    return specs


def input_errors(loaders, nodes):
    errors = set()
    for node, inputs in loaders:
        if node not in nodes:  # Already listed by missing_nodes.
            continue
        schema = (nodes[node] or {}).get("input", {})
        fields = {**schema.get("required", {}), **schema.get("optional", {})}
        for key, value in inputs.items():
            spec = fields.get(key)
            if not spec:
                errors.add(f"{node} has no input {key}")
                continue
            choices = spec[0] if isinstance(spec[0], list) else None
            if spec[0] == "COMBO" and len(spec) > 1:
                choices = spec[1].get("options")
            if choices is not None and value not in choices:
                errors.add(f"{node}.{key} does not offer {value}")
    return sorted(errors)


def _flags(tokens, *, server=False):
    """Normalize argv and --name=value forms. Ignore unrelated server arguments."""
    if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
        raise ValueError("Expected a list of ComfyUI memory flags")
    result = {}
    i = 0
    while i < len(tokens):
        name, sep, value = tokens[i].partition("=")
        i += 1
        if name not in SWITCHES:
            if server:
                continue
            raise ValueError(f"Unknown memory flag {name}")
        args = [value] if sep else []
        if name in NUMERIC:
            limit = 2 if name == "--cache-ram" else 1
            while i < len(tokens) and not tokens[i].startswith("--") and len(args) < limit:
                args.append(tokens[i])
                i += 1
            if not args and name == "--async-offload":
                args.append("2")
            if not args and name != "--cache-ram":
                raise ValueError(f"Missing value for {name}")
            convert = int if name in ("--async-offload", "--cache-lru") else float
            args = [convert(v) for v in args]
            if any(not math.isfinite(n) or n < 0 for n in args):
                raise ValueError(f"Invalid value for {name}")
        elif args:
            raise ValueError(f"{name} takes no value")
        if name in result and args != result[name] and not server:
            raise ValueError(f"Conflicting values for {name}")
        result[name] = args
    if not server:
        for group in EXCLUSIVE:
            if len(group & result.keys()) > 1:
                raise ValueError(f"Incompatible ComfyUI requirements {sorted(group & result.keys())}")
        if "--lowvram" in result and "--disable-dynamic-vram" not in result:
            raise ValueError("--lowvram requires --disable-dynamic-vram")
        if "--enable-dynamic-vram" in result and EXCLUSIVE[0] & result.keys():
            raise ValueError("Incompatible dynamic VRAM and server memory mode")
    return result


def _placed(steps):
    """(name, offload as asked, flags) of each step that needs something of the shared server"""
    for index, j in enumerate(steps or (), 1):
        if j.get("kind") == "multiview":
            continue  # The isolated worker manages its own memory.
        args = options(j)
        yield (j.get("id") or f"step {index}", f"offload={j.get('offload', 'default')!r}",
               [*SERVER.get(args["method"], []), *args.get("flags", [])])


def requirements(steps):
    seen = []
    for name, asked, flags in _placed(steps):
        _flags(flags)
        for other, theirs, before in seen:
            try:
                _flags([*before, *flags])
            except ValueError as exc:
                raise ValueError(f"Asset {name} sets {asked}, which conflicts with {other} ({theirs}): {exc}. "
                                 "Set matching offload on both or run them in separate jobs.") from None
        seen.append((name, asked, flags))
    return _flags([flag for *_, flags in seen for flag in flags])


def flag_mismatch_reason(steps, stats):
    """The doctor's sentence that names the assets whose offload the running server does not meet."""
    wrong = [f"{name} ({asked})" for name, asked, flags in _placed(steps) if server_errors(_flags(flags), stats)]
    return (f"The running ComfyUI does not have the memory flags that {', '.join(wrong)} asks for (see flag_errors): "
            "change offload there, or restart ComfyUI with those flags when no other job uses it")


def observed(stats):
    """Only record known memory switches, never the complete launch command."""
    argv = (stats or {}).get("system", {}).get("argv")
    return _flags(argv, server=True) if isinstance(argv, list) else None


def server_errors(required, stats):
    if not required:
        return []
    actual = observed(stats)
    if actual is None:
        return ["Cannot verify ComfyUI memory flags without system.argv"]
    errors = []
    for name, values in required.items():
        if actual.get(name) != values:
            errors.append("ComfyUI requires " + " ".join([name, *map(str, values)]))
    for group in EXCLUSIVE:
        if group & required.keys() and group & (actual.keys() - required.keys()):
            errors.append(f"Conflicting ComfyUI flags {sorted(group & actual.keys())}")
    if "--enable-dynamic-vram" in actual and EXCLUSIVE[0] & required.keys():
        errors.append("ComfyUI dynamic VRAM conflicts with requested memory mode")
    if "--enable-dynamic-vram" in required and EXCLUSIVE[0] & actual.keys():
        errors.append("ComfyUI memory mode conflicts with requested dynamic VRAM")
    return errors


def options(j):
    value = j.get("offload", "default")
    if isinstance(value, str):
        value = {"method": value}
    if (not isinstance(value, dict) or set(value) - {"method", "flags"}
            or not isinstance(value.get("method"), str)):
        raise ValueError("offload expects a method or an object with method and optional flags")
    if "flags" in value and (not isinstance(value["flags"], list) or not value["flags"]):
        raise ValueError("offload.flags expects a nonempty list")
    return value


def controls(profile):
    files = profile["files"]
    methods = ["default", *SERVER, "server"]
    if "vae" not in files and "checkpoint" not in files:
        methods.remove("cpu_vae")
    if "encoder" in files and not files["encoder"].endswith(".gguf"):
        methods.append("encoder_cpu")
    casts = ()
    if "denoiser" in files and not files["denoiser"].endswith(".gguf"):
        casts = CASTS
    elif "depth" in files:
        casts = ("default", "fp16", "bf16", "fp32")
    return methods, casts


def validate(j, profile):
    methods, casts = controls(profile)
    args = options(j)
    if args["method"] not in methods or (args["method"] == "server" and "flags" not in args):
        raise ValueError(f"Choose offload from {methods}. The server method requires flags")
    if "weight_dtype" in j and j["weight_dtype"] not in casts:
        raise ValueError(f"Unsupported weight_dtype for this loader, choices {list(casts)}")
    requirements([j])


def validate_costs(profile):
    costs = profile.get("costs", [])
    if not isinstance(costs, list):
        raise ValueError("costs must be a list")
    seen = []
    metrics = {"vram_mib", "ram_mib", "disk_mib", "slowdown", "seconds"}
    for row in costs:
        if (not isinstance(row, dict) or set(row) - metrics - {
                "method", "flags", "weight_dtype", "source", "estimated", "hardware", "workload"}
                or not {"method", "vram_mib", "ram_mib"} <= row.keys()
                or type(row.get("estimated")) is not bool
                or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("hardware", "source"))):
            raise ValueError("Invalid cost row or missing cost provenance")
        scope = row.get("workload")
        if not isinstance(scope, dict) or any(not isinstance(v, (str, int, float)) or
                isinstance(v, float) and not math.isfinite(v) for v in scope.values()):
            raise ValueError("Expected workload fields")
        for key in metrics & row.keys():
            n = row[key]
            if n is not None and (type(n) not in (int, float) or not math.isfinite(n)
                                  or n < 0 or (key == "slowdown" and not n)):
                raise ValueError(f"Invalid cost {key}")
        j = {"offload": {k: row[k] for k in ("method", "flags") if k in row}}
        if "weight_dtype" in row:
            j["weight_dtype"] = row["weight_dtype"]
        validate(j, profile)
        key = (row["method"], requirements([j]), j.get("weight_dtype", "default"), scope)
        if key in seen:
            raise ValueError("Duplicate cost row")
        seen.append(key)
