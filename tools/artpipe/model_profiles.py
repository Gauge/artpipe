"""Data-only model profiles. A family selects code, a profile selects its files."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
import os
import re
import stat
from pathlib import Path

from host_info import budget, host_gap, inventory as _host_inventory, resolve_device
from paths import code_root as ROOT, contained, runtime_home, loader_path, shared_models
import registry
import model_records
import placement
import repair_families

# Device class the shipped VRAM figures were measured on (host_info.device_class shape; no product names).
REFERENCE_MEASURED_ON = {"vendor": "nvidia", "type": "cuda", "vram_gib": 16, "arch": "sm_120", "shared_memory": False}
_HOST_SUMMARY_CACHE: dict[tuple[str, str, str | None], dict] = {}


def _read_comfy_commit(base: Path) -> str | None:
    for root_p in (base, ROOT):
        lp = root_p / "comfyui.lock.json"
        if lp.is_file():
            try:
                doc = json.loads(lp.read_text(encoding="utf-8"))
                c = (doc.get("comfyui") or {}).get("commit") or doc.get("commit")
                if isinstance(c, str) and c:
                    return c
            except (OSError, ValueError):
                pass
    return None


def configured_host_summary(home: Path | None = None, *, stats: dict | None = None) -> dict:
    """Read-only configured device and host_fingerprint without making hardware decisions."""
    from setup_settings import configured_gpu_device

    base = Path(home or runtime_home).resolve()
    setup_env = os.environ.get("ARTPIPE_SETUP_FILE", "")
    cfg_dev_pref = configured_gpu_device(base)
    ckey = (str(base), setup_env, cfg_dev_pref)
    if stats is None and ckey in _HOST_SUMMARY_CACHE:
        return _HOST_SUMMARY_CACHE[ckey]

    h_doc = _host_inventory(base, stats)
    probe_timeout, why = False, None
    if not h_doc.get("devices") and stats is None:
        try:
            from diagnostics import Budget
            import probe

            h_doc["devices"], why = Budget().call(lambda: (probe.nvidia(), probe.nvidia_problem()))
            if not h_doc["devices"] and not why and any(card["vendor"] == "NVIDIA" for card in probe.pci_gpus()):
                why = "nvidia-smi is missing or did not list the card"
        except TimeoutError:
            probe_timeout, why = True, "the hardware check ran out of time before nvidia-smi answered"
            h_doc["devices"] = []
        except Exception:
            h_doc["devices"] = []

    cfg_placement = "default"
    setup_p = Path(setup_env).expanduser().resolve() if setup_env else (base / "data/artpipe/setup.json")
    if setup_p.is_file():
        try:
            sdoc = json.loads(setup_p.read_text(encoding="utf-8"))
            ans = sdoc.get("answers") if isinstance(sdoc.get("answers"), dict) else sdoc
            if isinstance(ans, dict):
                raw_pl = ans.get("placement")
                if isinstance(raw_pl, dict):
                    raw_pl = raw_pl.get("value")
                if isinstance(raw_pl, str) and raw_pl.strip():
                    cfg_placement = raw_pl.strip()
                raw_dv = ans.get("device")
                if isinstance(raw_dv, dict):
                    raw_dv = raw_dv.get("value")
                if cfg_dev_pref is None and not os.environ.get("ARTPIPE_GPU_DEVICE") and isinstance(raw_dv, str) and raw_dv.strip():
                    cfg_dev_pref = raw_dv.strip()
        except (OSError, ValueError):
            pass

    devs = [d for d in (h_doc.get("devices") or []) if isinstance(d, dict)]
    resolution = resolve_device(devs, cfg_dev_pref, os_name=h_doc.get("os"), arch=h_doc.get("arch")) if cfg_dev_pref else {}
    chosen_raw = resolution["device"] if resolution else next(iter(devs), None)

    if chosen_raw is not None:
        dev_rec = {
            "name": str(chosen_raw.get("name") or "unknown"),
            "type": str(chosen_raw.get("type") or "unknown"),
            "vram_mib": chosen_raw.get("vram_mib"),
            "shared_memory": bool(chosen_raw.get("shared_memory", False)),
        }
        compute_cap = chosen_raw.get("compute_capability")
        driver = chosen_raw.get("driver")
    elif resolution.get("ok") is False:
        dev_rec = {"name": cfg_dev_pref, "type": "unknown", "vram_mib": None, "shared_memory": False}
        compute_cap = driver = None
    else:
        dev_rec = {
            "name": f"cpu ({h_doc.get('os', 'unknown')}/{h_doc.get('arch', 'unknown')})",
            "type": "cpu",
            "vram_mib": None,
            "shared_memory": True,
        }
        compute_cap = None
        driver = None

    comfy_commit = _read_comfy_commit(base)
    fp_fields = {
        "device_name": dev_rec["name"],
        "device_type": dev_rec["type"],
        "vram_mib": dev_rec["vram_mib"],
        "shared_memory": dev_rec["shared_memory"],
        "compute_capability": compute_cap,
        "driver": driver,
        "os": h_doc.get("os"),
        "arch": h_doc.get("arch"),
        "comfyui_commit": comfy_commit,
    }
    fp_id = "sha256:" + hashlib.sha256(json.dumps(fp_fields, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    # The id keeps its own fields so that recorded profiles stay valid. The rule for a complete one is doctor's.
    if gap := host_gap({"gpu_type": dev_rec["type"], **fp_fields}, resolution, why):
        fp_fields["unidentified"] = gap
    out = {
        "host": h_doc,
        "configured_device": dev_rec,
        "configured_placement": cfg_placement,
        "host_fingerprint": {"id": fp_id, **fp_fields},
    }
    if probe_timeout:
        out["hardware_probe"] = "hardware_probe_timeout"
    if stats is None:
        _HOST_SUMMARY_CACHE[ckey] = out
    return out


def device_fit_report(
    required_vram_mib: int | None,
    required_ram_mib: int | None = None,
    *,
    stage_vram_mib: int | None = None,
    home: Path | None = None,
    host_summary: dict | None = None,
    model_id: str | None = None,
    profile: dict | None = None,
) -> dict:
    """Report factual VRAM/RAM fit against the configured device without choosing offloads or variants.

    Uses the shared fit rule (fit_rule.py): measured runs and measured OOMs outrank estimates, and an
    estimate above VRAM is `fits_configured_device: None` with a warning, not a refusal.
    """
    import fit_rule
    hs = host_summary or configured_host_summary(home)
    dev = hs["configured_device"]
    cfg_pl = hs["configured_placement"]
    h_doc = hs["host"]
    host_vram = dev.get("vram_mib")
    host_ram = h_doc.get("ram_mib")
    eff_vram = stage_vram_mib if (
        stage_vram_mib is not None
        and cfg_pl == "default"
        and required_ram_mib is not None
        and isinstance(host_ram, (int, float))
        and host_ram >= required_ram_mib
    ) else required_vram_mib

    base = Path(home or runtime_home).resolve()
    evidence = (fit_rule.lookup(base, model_id, profile, host_fingerprint=(hs.get("host_fingerprint") or {}).get("id"),
                                device_name=dev.get("name"))
                if model_id and profile else None)
    decision = fit_rule.decide(eff_vram, host_vram, h_doc.get("ram_available_mib", h_doc.get("ram_mib")),
                               evidence=evidence, device_type=dev.get("type"))
    if dev["type"] == "cpu":
        fits = cfg_pl == "cpu"
    else:
        fits = decision["fits"]

    req: dict = {}
    if eff_vram is not None and eff_vram > 0:
        req["min_vram_mib"] = eff_vram
    if required_ram_mib is not None and required_ram_mib > 0:
        req["min_ram_mib"] = required_ram_mib
    warnings = budget(h_doc, req) if req else []
    return {
        "configured_device": dev,
        "configured_placement": cfg_pl,
        "required_vram_mib": required_vram_mib,
        "effective_stage_vram_mib": eff_vram,
        "configured_vram_mib": host_vram,
        "fits_configured_device": fits,
        "fit_source": decision["fit_source"],
        "stop": bool(decision["stop"]) and dev["type"] != "cpu",
        **({"fit_evidence": {k: decision.get(k) for k in ("measured_on", "server_flags_hash", "peak_vram_mib", "manifest", "date")}}
           if decision["fit_source"] in ("measured_run", "measured_oom") else {}),
        **({"fit_message": decision.get("message") or decision.get("warning")} if decision.get("message") or decision.get("warning") else {}),
        "warnings": warnings,
    }


def compare_hosts(stored, current: dict) -> tuple[bool, str | None]:
    """(another host, why that cannot be told) for a recorded host fingerprint. Only complete ones are compared."""
    stored = stored if isinstance(stored, dict) else {"id": stored}
    if not stored.get("id"):
        return False, None
    if why := current.get("unidentified"):
        return False, f"This host could not be identified this time: {why}."
    if stored.get("unidentified") or stored.get("device_type") and host_gap({"gpu_type": stored["device_type"], **stored}):
        return False, "The host could not be identified when the profile was recorded."
    return stored["id"] != current["id"], None


def comfyui_changed(stored, current: dict) -> str | None:
    """What to say of a `stale_host` whose recorded facts differ from now in the ComfyUI commit alone."""
    if not isinstance(stored, dict) or not (stored.get("comfyui_commit") and current.get("comfyui_commit")):
        return None
    if {k for k in stored.keys() | current.keys() if stored.get(k) != current.get(k)} != {"id", "comfyui_commit"}:
        return None
    return (f"ComfyUI changed from {stored['comfyui_commit'][:12]} to {current['comfyui_commit'][:12]} since the profile was "
            "recorded. The host is the same.")


def tuned_profile_host(tprof: dict | None, home: Path | None = None) -> tuple[bool, str | None]:
    """`compare_hosts` for a tuned profile. One whose host cannot be told stays in use, with a warning."""
    stored = (tprof.get("conditions") or {}).get("host_fingerprint") if isinstance(tprof, dict) else None
    return compare_hosts(stored, configured_host_summary(home)["host_fingerprint"]) if stored else (False, None)


STORE = ROOT / "workflows/artpipe/models"
CIVITAI_DEFAULTS_PATH = ROOT / "workflows/artpipe/tuning/civitai_defaults.json"
BASE = {r["id"]: {slot: f["file"] for slot, f in r["files"].items()} for r in model_records.bases()}
DEFAULT_CONTROLNET = "xinsir-union"
CONTROL_TYPES = {"xinsir-union": ("pose", "depth", "canny"), "openposexl2": ("pose",)}
FOLDERS = {"checkpoint":"checkpoints", "lego":"checkpoints", "denoiser":"diffusion_models",
           "encoder":"text_encoders", "language":"text_encoders", "vae":"vae", "texture_vae":"vae",
           "vision":"clip_vision", "matte":"background_removal",
           "depth":"geometry_estimation", "upscaler":"upscale_models", "controlnet":"controlnet", "lora":"loras",
           "distill":"loras"}
DRAW_ALIASES = "background character portrait icon prop texture illustration".split()
DRAW = ["image", *DRAW_ALIASES]
REPAIR_ALIASES = ["inpaint", "outpaint", "img2img"]
REPAIR = ["repair", *REPAIR_ALIASES]
AUDIO_ALIASES = ["music", "sfx"]
AUDIO = ["audio", *AUDIO_ALIASES]
ACE_ENGINES = ("acestep_base", "acestep_xl", "acestep", "acestep_turbo")
IMAGE_KINDS = DRAW + REPAIR + ["edit", "pose"]
IMAGE_SIZES = {
    "image": (1024, 1024),
    "background": (1536, 864),
    "character": (832, 1216),
    "portrait": (896, 1152),
    "icon": (1024, 1024),
    "prop": (1024, 1024),
    "texture": (1024, 1024),
    "illustration": (1024, 1024),
}
SD15_IMAGE_SIZES = {
    "image": (512, 512),
    "background": (768, 512),
    "character": (512, 768),
    "portrait": (512, 768),
    "icon": (512, 512),
    "prop": (512, 512),
    "texture": (512, 512),
    "illustration": (512, 512),
}
REPAIR_DENOISE = {"inpaint": 0.95, "outpaint": 0.88, "img2img": 0.45}
# SDXL and its anime finetunes were trained near one megapixel. Below that,
# faces and fine structure fragment, so small repair sources are sampled larger.
REPAIR_WORK_PIXELS = 1024 * 1024
AUDIO_SECONDS = {"sfx": 3, "music": 24}
ALIASES = {
    "image": {k: {"size": list(IMAGE_SIZES[k])} for k in DRAW_ALIASES},
    "repair": {k: {"mode": k, "denoise": REPAIR_DENOISE[k]} for k in REPAIR_ALIASES},
    "audio": {
        "sfx": {"mode": "sfx", "model": "sfx", "seconds": AUDIO_SECONDS["sfx"]},
        "music": {"mode": "music", "engine": "acestep_base", "seconds": AUDIO_SECONDS["music"]},
    },
}
ALIAS_OF = {alias: tool for tool, mapping in ALIASES.items() for alias in mapping}
PROMPT_FACTS = {r["id"]: r["prompt"]["facts"] for r in model_records.shipped().values()
                if "facts" in r.get("prompt", {})}
SDXL_SETTINGS = {"regions", "cfg", "negative", "sampler", "scheduler"}
FAMILIES = model_records.families()
FAMILIES.update({k: tuple(spec["models"]) for k, spec in registry.PLUGINS.items() if "model" in spec["options"]})
repair_families.complete(FAMILIES, registry.PLUGINS["repaint"])
PRECISION = {r["id"]: model_records.as_metadata(r)["precision"] for r in model_records.bases()
             if any("precision" in slot for slot in r["files"].values())}
BUILTIN_VARIANTS = {r["id"] for r in model_records.shipped().values() if r.get("builtin")}
MIB = 2**20


def _name(name):
    if not isinstance(name,str) or not re.fullmatch("[a-z][a-z0-9_-]{0,62}",name) or name=="base":
        raise ValueError("Model IDs use lowercase letters, digits, _ and -, starting with a letter")
    return name


def _model_path_allowed(folder, path):
    # A single model may be linked into a real ComfyUI directory (including a
    # ./art fetch per-download subfolder under models/<slot>/). Allow only the
    # same slot store and filename inside runtime_home.
    base, target = folder.resolve(), path.resolve()
    mirror_slot = (runtime_home / "models" / folder.name).resolve()
    return base.is_relative_to(runtime_home) and (
        target.is_relative_to(base)
        or (target.is_relative_to(mirror_slot) and target.name == path.name)
    )


def _plain_model_path(relative):
    """Only inspect the components below the already-resolved runtime home."""
    if os.name != "posix":
        return False  # Resolve Windows junctions through pathlib.
    current = runtime_home
    for part in relative.parts:
        current /= part
        try:
            if stat.S_ISLNK(current.lstat().st_mode):
                return False
        except FileNotFoundError:
            return True  # Offline checkout. No descendant can be a link.
    return True


def relative_file(slot, value, family=None):
    suffixes = (".safetensors", ".gguf") if slot in placement.GGUF.get(family, ()) else (".safetensors",)
    if (not isinstance(value,str) or not value.endswith(suffixes) or
        any(c in value for c in ("\\",":","\0")) or any(p in ("",".","..") for p in value.split("/"))):
        raise ValueError(f"{slot} needs a relative {' or '.join(suffixes)} filename")
    return "comfyui/models/" + FOLDERS[slot] + "/" + value


def _file(slot, value, family=None):
    relative = relative_file(slot, value, family)
    folder = runtime_home / "comfyui/models" / FOLDERS[slot]
    path = folder/value
    if not _plain_model_path(Path(relative)) and not _model_path_allowed(folder, path):
        raise ValueError(f"{slot} file outside project model folder")
    # Keep the loader path in lock rows even when the folder is an internal link.
    return relative


_PROFILE_SAMPLING_FIELDS = frozenset({
    "distilled", "steps", "cfg", "guidance", "sampler", "scheduler", "clip_skip", "prediction", "zsnr", "shift",
})
_PROFILE_PREDICTIONS = frozenset({"eps", "v_prediction", "lcm", "x0"})


def _validate_sampling(sampling):
    if not isinstance(sampling, dict) or set(sampling) - _PROFILE_SAMPLING_FIELDS:
        raise ValueError(f"sampling accepts {', '.join(sorted(_PROFILE_SAMPLING_FIELDS))}")
    if "distilled" in sampling and type(sampling["distilled"]) is not bool:
        raise ValueError("sampling.distilled must be boolean")
    if "steps" in sampling and (type(sampling["steps"]) is not int or sampling["steps"] <= 0):
        raise ValueError("sampling.steps must be a positive integer")
    for key in ("cfg", "guidance", "shift"):
        if key in sampling and (type(sampling[key]) not in (int, float) or isinstance(sampling[key], bool)
                                or not math.isfinite(sampling[key]) or sampling[key] <= 0):
            raise ValueError(f"sampling.{key} must be positive")
    for key in ("sampler", "scheduler"):
        if key in sampling and (not isinstance(sampling[key], str) or not sampling[key].strip()):
            raise ValueError(f"sampling.{key} must be nonempty text")
    if "clip_skip" in sampling and (type(sampling["clip_skip"]) is not int or not 1 <= sampling["clip_skip"] <= 24):
        raise ValueError("sampling.clip_skip must be an integer in 1..24")
    if "prediction" in sampling and sampling["prediction"] not in _PROFILE_PREDICTIONS:
        raise ValueError(f"sampling.prediction must be one of {sorted(_PROFILE_PREDICTIONS)}")
    if "zsnr" in sampling and type(sampling["zsnr"]) is not bool:
        raise ValueError("sampling.zsnr must be boolean")


def _validate(profile):
    if (not isinstance(profile,dict) or set(profile)-{"family","files","pins","source","license","budget",
                                                    "variant_of","precision","costs","sampling"}):
        raise ValueError("Invalid profile fields")
    family = profile.get("family")
    if (not isinstance(family,str) or family not in BASE or not isinstance(profile.get("files"),dict)
            or profile["files"].keys()!=BASE[family].keys()):
        raise ValueError("Profile files must match a known family and its slots")
    if profile.get("variant_of",family) != family:
        raise ValueError("variant_of must name the base family")
    pins=profile.get("pins",{})
    if not isinstance(pins,dict) or set(pins)-profile["files"].keys():
        raise ValueError("Unexpected model pin")
    precision=profile.get("precision",{})
    if (not isinstance(precision,dict) or set(precision)-profile["files"].keys() or
            any(not isinstance(v,str) or not re.fullmatch("[a-zA-Z0-9_.-]{1,48}",v) for v in precision.values())):
        raise ValueError("Expected precision by file slot")
    for slot,value in profile["files"].items():
        relative_file(slot, value, family)
        if slot in pins:
            pin=pins[slot]
            if (not isinstance(pin,dict) or set(pin)!={"bytes","sha256"} or type(pin["bytes"]) is not int
                or pin["bytes"]<=0 or not isinstance(pin["sha256"],str) or not re.fullmatch("[0-9a-f]{64}",pin["sha256"])):
                raise ValueError(f"Invalid pin for {slot}")
        elif value!=BASE[family][slot]:
            raise ValueError(f"Missing pin for {slot}. Use ./art register")
    for key in ("source","license"):
        if (pins or key in profile) and (not isinstance(profile.get(key),str) or not profile[key].strip()):
            raise ValueError(f"{key} must be nonempty text")
    if "sampling" in profile:
        _validate_sampling(profile["sampling"])
    budget({},profile.get("budget",{}))
    placement.validate_costs(profile)
    return profile


_bound = ContextVar("validated_profiles", default=None)


@contextmanager
def validated_profiles():
    """Use the same validated filenames throughout one job. Never cache across jobs."""
    token = _bound.set({})
    try:
        yield
    finally:
        _bound.reset(token)


def load(name):
    cache = _bound.get()
    if cache is None or not isinstance(name, str):
        return _read(name)
    if name not in cache:
        cache[name] = _read(name)
    return deepcopy(cache[name])


def load_tuned_profile(name, *, home=None):
    """Read a locally measured `artpipe.tuned_profile/1` record if one exists."""
    if not isinstance(name, str) or not name:
        return None
    base = Path(home).resolve() if home is not None else runtime_home
    path = base / model_records.TUNED / f"{name}.json"
    try:
        if not path.is_file():
            return None
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        return doc if isinstance(doc, dict) and doc.get("schema") == "artpipe.tuned_profile/1" else None
    except (OSError, ValueError):
        return None


def load_civitai_defaults(root=ROOT):
    """Load checked-in reaction-weighted Civitai settings distributions (pure code-root metadata)."""
    path = CIVITAI_DEFAULTS_PATH if root == ROOT else root / "workflows/artpipe/tuning/civitai_defaults.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return {}
        if (root / "workflows/artpipe/models/terms.json").is_file():
            doc["by_artpipe_model"] = model_records.civitai_families(root)
        return doc
    except (OSError, ValueError):
        return {}


def community_priors_for(name, *, family=None, civitai_doc=None):
    """Resolve evidence-backed Civitai candidate defaults and distributions for a model or engine."""
    doc = load_civitai_defaults() if civitai_doc is None else civitai_doc
    families = doc.get("families") or {}
    by_model = doc.get("by_artpipe_model") or {}
    fid = by_model.get(name)
    if not fid and isinstance(name, str):
        low = name.lower()
        for token, cand_fid in (
            ("krea2-turbo", "krea2_turbo"),
            ("krea2_turbo", "krea2_turbo"),
            ("krea-2-turbo", "krea2_turbo"),
            ("krea2", "krea2"),
            ("krea-2", "krea2"),
            ("flux-1-krea", "flux1_krea"),
            ("flux1-krea", "flux1_krea"),
            ("flux1-schnell", "flux1_schnell"),
            ("flux1", "flux1_dev"),
            ("flux-1", "flux1_dev"),
            ("flux2-dev", "flux2_dev"),
            ("chroma", "chroma"),
            ("noob", "noobai"),
            ("illustrious", "illustrious"),
            ("hassaku", "illustrious"),
            ("wai-", "illustrious"),
            ("pony", "pony"),
            ("animagine", "animagine"),
            ("lightning", "sdxl_lightning"),
            ("sdxl-turbo", "sdxl_turbo"),
            ("dreamshaper-xl", "sdxl_turbo"),
            ("sdxl-hyper", "sdxl_hyper"),
            ("dreamshaper-8", "sd15"),
            ("ghostmix", "sd15"),
            ("sd15", "sd15"),
            ("sd-1.5", "sd15"),
            ("klein-base", "klein_4b_base"),
            ("klein-9b-base", "klein_9b_base"),
            ("klein-9b", "klein_9b"),
            ("klein", "klein_4b"),
            ("qwen-2.1", "qwen_21"),
            ("qwen_image", "qwen_image"),
            ("qwen", "qwen_edit"),
            ("zimage-base", "zimage_base"),
            ("z-image-base", "zimage_base"),
            ("zimage", "zimage_turbo"),
            ("anima", "anima"),
            ("hidream", "hidream"),
            ("sd35", "sd35_large"),
            ("ernie", "ernie"),
        ):
            if token in low and cand_fid in families:
                fid = cand_fid
                break
    if not fid and family:
        fid = by_model.get(family)
    if not fid or fid not in families:
        return None
    entry = deepcopy(families[fid])
    entry["family_id"] = fid
    entry["civitai_family"] = fid
    if doc.get("seed_noise_note"):
        entry["seed_noise_note"] = doc["seed_noise_note"]
    return entry


def community_priors_for_families(engine_families):
    """Return all relevant Civitai mined distributions for a step kind's supported engine families."""
    doc = load_civitai_defaults()
    families = doc.get("families") or {}
    if not families:
        return {}
    by_engine = {
        "sdxl": ("sdxl_base", "sdxl_ecosystem", "sdxl_lightning", "sdxl_turbo", "sdxl_hyper",
                 "illustrious", "noobai", "pony", "animagine"),
        "klein": ("klein_4b", "klein_4b_base", "klein_9b", "klein_9b_base"),
        "qwenedit": ("qwen_edit", "qwen_image", "qwen_21"),
        "zimage": ("zimage_turbo", "zimage_base"),
        "anime": ("anima",),
        "flux1": ("flux1_dev", "flux1_krea", "flux1_schnell"),
        "krea2": ("krea2_turbo", "krea2"),
        "chroma": ("chroma",),
        "sd15": ("sd15",),
    }
    selected = {}
    for eng in engine_families:
        for fid in by_engine.get(eng, ()):
            if fid in families and fid not in selected:
                selected[fid] = deepcopy(families[fid])
    if not selected:
        return {}
    return {
        "updated": doc.get("updated"),
        "seed_noise_note": doc.get("seed_noise_note"),
        "families": selected,
    }


def _profile_names():
    return model_records.profile_names(runtime_home)


def metadata(name):
    """Validate the profile view of a shipped or local model record."""
    return _validate(model_records.metadata(_name(name), runtime_home))


def installed(name):
    """True when every weight file of the profile is there."""
    from paths import loader_path
    profile = metadata(name)
    return all(loader_path(Path(runtime_home), relative_file(slot, file, profile["family"])).is_file()
               for slot, file in profile["files"].items())


def _read(name):
    """Validate loader paths, including the exact slot of each linked model."""
    profile = metadata(name)
    for slot, value in profile["files"].items():
        _file(slot, value, profile["family"])
    return profile


def licenses(profiles=None):
    if profiles is None:
        profiles = {name: metadata(name) for name in BASE}
    return {name: p.get("license", "unknown") for name, p in profiles.items()}


def usual_steps(family):
    """The step count a family's cost figures are for."""
    if family == "qwenedit":
        return 4
    return model_records.graph_defaults(family)["steps"] if family in repair_families.ROWS else None


def _estimates(name, profile, sizes, total):
    """Comparable transfer scenarios, not measurements or auto-placement rules."""
    family = profile["family"]
    workload = {"batch":1}
    if family in ("anime", "sdxl", "klein", "zimage", *repair_families.PICTURES):
        width, height = SD15_IMAGE_SIZES["image"] if family == "sd15" else IMAGE_SIZES["icon"]
        workload.update(width=width, height=height, steps=usual_steps(family))
    elif family == "mesh":
        workload.update(resolution=512, material="pbr", texture_size=1024)
    elif family in ("music", "sfx"):
        workload.update(seconds=24 if family == "music" else 3)
    # Allow for a complete CPU mirror. A 2 GiB working set on each side
    # includes staging and active layers. See docs/artpipe/MODELS.md#placement for assumptions.
    def scenario(method, resident, ratio=None):
        # Midpoints of the reference ranges in docs/dev/map/models.md.
        # Never transfer timing between file variants or assume CPU speed.
        seconds = {"klein":6.5,"mesh":40,"sfx":3.5,"upscale":2}.get(name)
        row = {"method":method, "vram_mib":0 if method=="cpu" else 2048+resident,
                "ram_mib":2048+total, "slowdown":ratio, "estimated":True,
                "measured_on":dict(REFERENCE_MEASURED_ON),
                "source":"docs/artpipe/MODELS.md#placement", "hardware":"24 GiB/s serial PCIe",
                "workload":workload}
        if seconds is not None and ratio is not None:
            row["seconds"] = round(seconds*ratio,2)
        return row
    yield scenario("default",total,1)
    if "encoder_cpu" in placement.controls(profile)[0]:
        yield scenario("encoder_cpu",total-sizes["encoder"])
    if "vae" in sizes:
        yield scenario("cpu_vae", total-sizes["vae"]-sizes.get("texture_vae",0))
    # Read half of the denoiser every 0.5 s, or the entire denoiser on
    # every forward. Exclude CPU encoding, overlap and dequantization.
    repeated = sizes.get("denoiser",sizes.get("checkpoint",total))
    for method, fraction in (("lowvram",0.5), ("dynamic",0.5), ("novram",1)):
        streamed = math.ceil(repeated*fraction)
        resident = total-streamed-(sizes.get("encoder",0) if method in ("lowvram","novram") else 0)
        yield scenario(method, resident, round(1+streamed/(24*1024*0.5), 3))
    yield scenario("cpu",0)


def facts(name, profile, locks, invalid=()):
    """Compute footprint from unique pins even for files absent on this host."""
    rows = weight_rows({name:profile},locks)
    sizes = {r["path"]:r["bytes"] for r in rows}
    total = math.ceil(sum(sizes.values())/MIB)
    missing = 0
    stale = False
    for path, size in sizes.items():
        file = loader_path(runtime_home, path)
        if not file.is_file():
            missing += size or 1        # the size of a file a step names itself is unknown until it is here
        elif file.stat().st_size != size or path in invalid:
            missing += size
            stale = True
    info = {"weights_mib":total, "installed":not missing}
    if missing:
        info["missing_mib"] = math.ceil(missing/MIB)
    gguf = [placement.GGUF_NODES[k] for k,v in profile["files"].items() if v.endswith(".gguf")]
    if gguf:
        info["requires"] = ["ComfyUI-GGUF", "gguf", *gguf]
        if (not (runtime_home/"comfyui/custom_nodes/ComfyUI-GGUF/__init__.py").is_file()
                or importlib.util.find_spec("gguf") is None):
            info["installed"] = False
    slots = {k: sizes.get(f"comfyui/models/{FOLDERS[k]}/{v}") for k,v in profile["files"].items()}
    costs = profile.get("costs",[])
    if not costs and (name in BASE or name in BUILTIN_VARIANTS) and all(slots.values()):
        costs = list(_estimates(name,profile,{k:n//MIB for k,n in slots.items()},total))
    info["costs"] = [] if stale else costs
    if stale:
        info["stale"] = True
    return info


def variants(locks, families=None):
    """Compact catalog. Named lookup retains provenance and workload details."""
    entries = {}
    hs = configured_host_summary(runtime_home)
    for name in [*BASE,*_profile_names()]:
        p = metadata(name)
        if p["family"] not in PRECISION or (families is not None and p["family"] not in families):
            continue
        info = facts(name,p,locks)
        info["precision"] = p.get("precision",{})
        if name!=p["family"]:
            info["variant_of"] = p["family"]
        if families is not None:
            methods,casts=placement.controls(p)
            if name in BASE or "requires" in info:
                info["offload"] = methods
                info["weight_dtype"] = casts
        def_row = next((r for r in info["costs"] if r.get("method") == "default"), None)
        dyn_row = next((r for r in info["costs"] if r.get("method") == "dynamic"), None)
        if def_row is not None:
            info["device_fit"] = device_fit_report(
                def_row.get("vram_mib"),
                def_row.get("ram_mib"),
                stage_vram_mib=dyn_row.get("vram_mib") if dyn_row else None,
                host_summary=hs,
                model_id=name,
                profile=p,
            )
        if name in BASE or name in BUILTIN_VARIANTS:
            info["costs"] = [{k:v for k,v in row.items() if k not in ("hardware","source","workload","estimated")}
                             for row in info["costs"]]
            info["estimated"] = True
        entries[name] = info
    return entries


def variant_table(locks, families=None):
    """Share column names once for the overview. Named lookups use full rows."""
    entries = variants(locks,families)
    columns = ["method","vram_mib","ram_mib","slowdown","seconds","measured_on"]
    for info in entries.values():
        for row in info["costs"]:
            columns.extend(k for k in row if k not in columns)
    for info in entries.values():
        info["costs"] = [[row.get(k) for k in columns] for row in info["costs"]]
    out = {"cost_columns":columns,"variants":entries}
    if fact := configured_host_summary(runtime_home).get("hardware_probe"):
        out["hardware_probe"] = fact
    return out


def catalog(name=None, discover=False, locks=None):
    import model_fetch
    import model_registry
    models = model_registry.Registry()
    fetched = model_fetch.fetched_records(runtime_home)
    if name is None:
        if discover:
            raise ValueError("For local candidates use ./art models NAME --local")
        local=_profile_names()
        hs = configured_host_summary(runtime_home)
        info = {
            "ok": True,
            "configured_device": hs["configured_device"],
            "host_fingerprint": hs["host_fingerprint"],
            "base": list(BASE),
            "profiles": local,
            **models.summary(local),
        }
        civitai_doc = load_civitai_defaults()
        if civitai_doc.get("families"):
            info["community_defaults"] = {
                fid: {
                    "label": fdoc.get("label"),
                    "artpipe_models": fdoc.get("artpipe_models", []),
                    **dict(fdoc.get("candidate_defaults") or {}),
                }
                for fid, fdoc in civitai_doc["families"].items()
            }
        if locks is not None:
            info.update(variant_table(locks))
        if fetched:
            info["fetched"] = {
                fid: {
                    "type": rec["type"],
                    "base_model": rec["base_model"],
                    "version": rec["version"],
                    "vram_mib": rec["vram_mib"],
                    "measured_on": rec.get("measured_on") or dict(REFERENCE_MEASURED_ON),
                    "device_fit": device_fit_report(rec.get("vram_mib"), host_summary=hs),
                    "weights_mib": rec["weights_mib"],
                    "license": rec["license"]["name"],
                    "license_url": rec["license"]["url"],
                    "source": rec["source_url"],
                }
                for fid, rec in sorted(fetched.items())
            }
        return info
    if isinstance(name, str) and name.lower().startswith(("civitai:", "sha256:", "https://civitai.com/", "http://civitai.com/")):
        import civitai
        return civitai.priors(name, home=runtime_home)
    hs = configured_host_summary(runtime_home)
    if name in fetched and name not in BASE and name not in models.ids and not model_records.has_profile(name, runtime_home):
        rec_f = fetched[name]
        out_f = {
            "ok": True,
            "model": name,
            **rec_f,
            "measured_on": rec_f.get("measured_on") or dict(REFERENCE_MEASURED_ON),
            "device_fit": device_fit_report(rec_f.get("vram_mib"), host_summary=hs),
            "host_fingerprint": hs["host_fingerprint"],
        }
        cpri = community_priors_for(name, family=rec_f.get("base_model"))
        if cpri is not None:
            out_f["community_priors"] = cpri
        return out_f
    detail=models.resolve(name)
    profile=metadata(name) if name in BASE or name not in models.ids else {"files":{}}
    info={"ok":True,"model":name,"configured_device":hs["configured_device"],"host_fingerprint":hs["host_fingerprint"],**profile,**detail,"slots":{k:FOLDERS[k] for k in profile["files"]}}
    cpri = community_priors_for(name, family=profile.get("family"))
    if cpri is not None:
        info["community_priors"] = cpri
    tprof = load_tuned_profile(name)
    if tprof is not None:
        stale_h, unknown = tuned_profile_host(tprof, runtime_home)
        info["tuned_profile"] = {
            "date": tprof.get("date"),
            "confidence": tprof.get("confidence"),
            "promoted": tprof.get("promoted"),
            "stale_host": None if unknown else stale_h,
            **({"host_unidentified": unknown} if unknown else {}),
            **({"stale_reason": changed} if stale_h and (changed := comfyui_changed(
                (tprof.get("conditions") or {}).get("host_fingerprint"), hs["host_fingerprint"])) else {}),
            **({"retune_command": f"./art tune {name}"} if stale_h else {}),
            "recommended_settings": tprof.get("recommended_settings"),
            "ranking": tprof.get("ranking"),
            "conditions": tprof.get("conditions"),
        }
    if name in fetched:
        rec = fetched[name]
        info.update(
            fetched_version=rec["version"],
            fetched_type=rec["type"],
            base_model=rec["base_model"],
            vram_mib=info.get("vram_mib") or rec["vram_mib"],
            measured_on=rec.get("measured_on") or dict(REFERENCE_MEASURED_ON),
            license_detail=rec["license"],
            use=rec.get("use"),
        )
    if profile.get("family") in CONTROL_TYPES:
        info["control_types"] = CONTROL_TYPES[profile["family"]]
    if locks is not None and profile.get("family") in PRECISION:
        info.update(facts(name,profile,locks))
        info["offload"],info["weight_dtype"] = placement.controls(profile)
        def_row = next((r for r in info.get("costs", []) if r.get("method") == "default"), None)
        dyn_row = next((r for r in info.get("costs", []) if r.get("method") == "dynamic"), None)
        if def_row is not None:
            info["device_fit"] = device_fit_report(
                def_row.get("vram_mib"),
                def_row.get("ram_mib"),
                stage_vram_mib=dyn_row.get("vram_mib") if dyn_row else None,
                host_summary=hs,
                model_id=name,
                profile=profile,
            )
    elif info.get("vram_mib"):
        info["device_fit"] = device_fit_report(info.get("vram_mib"), host_summary=hs)
    if discover:
        # Physical presence is not an architecture match.
        candidates={}
        for slot,folder in info["slots"].items():
            base=runtime_home/"comfyui/models"/folder
            formats=["*.safetensors"]
            if slot in placement.GGUF.get(profile["family"],()):
                formats.append("*.gguf")
            stores = [base, shared_models(runtime_home, folder)]
            candidates[folder]=sorted({p.relative_to(store).as_posix() for store in stores if store
                                       for pattern in formats for p in store.rglob(pattern)
                                       if p.is_file() and _model_path_allowed(store, p)})
        info["unclassified"]=candidates
    return info


def register(name, parent, changes):
    _name(name)
    if model_records.has_profile(name, runtime_home) or name in model_records.fetched_records(runtime_home):
        raise ValueError("Choose a new model ID. Existing profiles are preserved")
    if not isinstance(changes,dict) or set(changes)-{"files","budget","source","license","precision","costs","variant_of","sampling"}:
        raise ValueError("Expected files and optional precision, costs, variant_of, budget, sampling, source and license")
    override=changes.get("files")
    base=load(parent)
    if not isinstance(override,dict) or not override or set(override)-base["files"].keys():
        raise ValueError(f"Provide overrides for slots {list(base['files'])}")
    # Overrides invalidate prior costs, budgets and the changed slots' precision.
    data={"family":base["family"],"variant_of":base["family"],"files":{**base["files"],**override},
          "pins":dict(base.get("pins",{})), "license":"unreviewed", "source":"local",
          **{k:v for k,v in changes.items() if k!="files"}}
    if not isinstance(data.get("precision",{}),dict):
        raise ValueError("Expected precision by file slot")
    data["precision"]={**{k:v for k,v in base.get("precision",{}).items() if k not in override},
                       **data.get("precision",{})}
    for slot,value in override.items():
        p=loader_path(runtime_home, _file(slot,value,base["family"]))
        if not p.resolve().is_relative_to(runtime_home):
            raise ValueError("Weight outside project")
        if not p.is_file() or not p.stat().st_size:
            raise ValueError(f"Missing local weight {p.relative_to(runtime_home)}")
        with p.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        data["pins"][slot]={"sha256":digest,"bytes":p.stat().st_size}
    # For multi-part models, select the encoder from the denoiser file's own layers and refuse bad pairs.
    chosen_encoder = {}
    if "denoiser" in data["files"] and "encoder" in data["files"]:
        import encoder_compat
        den_p = loader_path(runtime_home, _file("denoiser", data["files"]["denoiser"], base["family"]))
        if "denoiser" in override and "encoder" not in override:
            matched_enc, enc_extra = encoder_compat.matching_encoder_for_denoiser(
                den_p, base["family"], home=runtime_home, fallback_encoder=data["files"]["encoder"]
            )
            if matched_enc and matched_enc != data["files"]["encoder"]:
                data["files"]["encoder"] = matched_enc
                chosen_encoder = {"encoder": matched_enc}      # not the parent's: say so
                if "precision" in enc_extra:
                    data["precision"]["encoder"] = enc_extra["precision"]
                else:
                    data["precision"].pop("encoder", None)
                if "pin" in enc_extra:
                    data["pins"]["encoder"] = enc_extra["pin"]
                else:
                    data["pins"].pop("encoder", None)
        if err := encoder_compat.check_profile_pair(name, data, home=runtime_home):
            raise ValueError(err)
    _validate(data)
    from render_lock import render_lock
    lock = contained(runtime_home, "data/artpipe/install.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with render_lock(lock):
        path = model_records.save(runtime_home, model_records.profile_record(name, data, relative_file))
    return {"ok":True,"model":name,"profile":path,
            "family":data["family"],"compatibility":"declared, render unverified", **chosen_encoder}


def default_canvas_size(j):
    """Native canvas size for a draw step, respecting SD 1.5's 512-based native resolution."""
    kind = j.get("kind")
    eng = j.get("engine")
    if not eng and j.get("model"):
        try:
            eng = metadata(j["model"]).get("family")
        except ValueError:
            eng = None
    if eng == "sd15":
        return SD15_IMAGE_SIZES.get(kind, (512, 512))
    return IMAGE_SIZES.get(kind, (1024, 1024))


EDIT_PIXELS = 1250000           # an edit without a size of its own keeps its picture's, up to this many pixels
UNKNOWN_EDIT = (1120, 1120)     # that limit as a square, for a picture that is not there yet


def capped_canvas(size):
    """The canvas an edit takes from its picture when the step names no size."""
    width, height = size
    r = min(1, (EDIT_PIXELS / (width * height)) ** 0.5)
    return max(64, round(width * r / 16) * 16), max(64, round(height * r / 16) * 16)


def canvas_size(j, default=None):
    base = default or default_canvas_size(j)
    if "size" in j and j.get("kind") in (*DRAW, "pose", "edit"):
        if "width" in j or "height" in j:
            raise ValueError("Use size or width/height, not both.")
        raw = j["size"]
        if type(raw) is int:
            dims = (raw, raw)
        elif isinstance(raw, (list, tuple)) and len(raw) == 2:
            dims = tuple(raw)
        elif isinstance(raw, str) and (pair := re.fullmatch(r"\s*(\d{1,5})\s*(?:[xX×,]|\s)\s*(\d{1,5})\s*", raw)):
            dims = (int(pair[1]), int(pair[2]))
        else:
            dims = (0, 0)
    else:
        dims = (j.get("width", base[0]), j.get("height", base[1]))
    if any(type(n) is not int or n < 64 or n % 16 for n in dims):
        raise ValueError('Use width and height in pixels, multiples of 16 (minimum 64), such as "size":[832,1216].')
    return dims


def repair_mode(j):
    k = j["kind"]
    if k in REPAIR_ALIASES:
        if "mode" in j and j["mode"] != k:
            raise ValueError(f"{k} sets mode={k}. Use repair to choose mode")
        return k
    return j.get("mode", "inpaint")


def audio_mode(j):
    k = j["kind"]
    if k in AUDIO_ALIASES:
        return k
    if j.get("engine") in ACE_ENGINES or j.get("mode") in ("music", "generate", "repaint", "extend", "stems"):
        return "music"
    if j.get("model") in ("music", "acestep"):
        return "music"
    if "variant" in j:
        try:
            if metadata(j["variant"])["family"] in ("music", "acestep"):
                return "music"
        except ValueError:
            pass
    return "sfx"


def resolved_audio_engine(j):
    if "engine" in j:
        return j["engine"]
    for key in ("variant", "model"):
        if key in j:
            try:
                fam = metadata(j[key])["family"]
                return "stable_audio" if fam in ("music", "sfx") else fam
            except ValueError:
                pass
    return "acestep_base" if audio_mode(j) == "music" else "stable_audio"


def fixed_audio_engine(j):
    """ACE-Step XL resolves its own four split components outside the 2B base profile."""
    return j["kind"] in ("music", "audio") and resolved_audio_engine(j) == "acestep_xl"


def _families(j):
    if isinstance(j, registry.CPUFill):
        return ()
    if j["kind"] == "edit" and ({"transform", "repose", "canvas", "cleanup"} & j.keys()):
        return ()
    if j["kind"] == "edit" and (j.get("rejoin") or j.get("outline_only")):
        return ()
    if j["kind"] == "edit" and (j.get("edit_model") or j.get("drafts")):
        import remove_shared
        if remove_shared.named(j):      # the drafts load the models they name (`removal_drafts`)
            return ()
    if "recolor" in j and (
        j["kind"] in ("edit", "pose", "multiview", *DRAW)
        or (j["kind"] in REPAIR and repair_mode(j) == "img2img")
    ):
        return ()
    if j["kind"] == "upscale":
        import upscale
        if upscale.cpu_engine(j):
            return ()
    if j["kind"] == "depth":
        import depth_map
        if depth_map.small(j):      # runs outside ComfyUI, from its own lock
            return ()
    if j["kind"] in registry.PLUGINS:
        enabled = registry.hook(j["kind"], "uses_profile")
        if enabled and not enabled(registry.normalize(j)):
            return ()
    if j["kind"] == "litsprite":
        import litsprite
        return FAMILIES["depth"] if litsprite.engine(j) in ("da3", "da3_mono") else ()
    if j["kind"] == "tile":
        return ("klein",) if j.get("redraw") else ()
    return FAMILIES.get(j["kind"], ())


def default_engine(j):
    if j["kind"] in DRAW and SDXL_SETTINGS & j.keys():
        return "sdxl"
    families = _families(j)
    return families[0] if families else None


def fixed_video_engine(j):
    """These engines resolve their own locked components outside the 5B profile."""
    return j["kind"] in ("video", "guidedvideo") and j.get("engine", "ti2v") != "ti2v"


def model_id(j):
    """CPU-only routes such as masked recolor have no model profile to catalog."""
    if j["kind"] == "mesh" and (j.get("loading") == "lean" or j.keys() & {"left", "right", "back"}):
        return "pixal3d"
    default = default_engine(j)
    if default is None:
        return None
    if "variant" in j:
        return j["variant"]
    if j["kind"] == "upscale":
        import upscale
        return upscale.variant_of(j)
    if j["kind"] == "video":
        return j.get("model", "wan")
    if j["kind"] in ("cutout", "depth"):  # their engine names a tool, not a profile
        return j.get("model", default)
    if j["kind"] == "litsprite":
        import litsprite
        return litsprite.model(j)
    if j["kind"] in AUDIO:
        if "model" in j:
            return j["model"]
        eng = resolved_audio_engine(j)
        if eng in ACE_ENGINES:
            return "acestep"
        return audio_mode(j)
    return j.get("model", j.get("engine", default))


TUNED_OVERLAY_FIELDS = ("steps", "cfg", "guidance", "sampler", "scheduler", "clip_skip", "prediction", "zsnr", "shift")


def apply_tuned_overlay(j) -> dict | None:
    """Overlay unset sampling hyperparameters from a promoted validated tuned profile only when opted in (`use_tuned_profile: true`)."""
    if j.get("kind") not in IMAGE_KINDS or j.get("use_tuned_profile") is not True:
        return None
    if {"recolor", "transform"} & j.keys():
        return None
    mid = model_id(j)
    if not mid:
        return None
    tprof = load_tuned_profile(mid)
    if not (tprof and tprof.get("promoted") and tprof.get("confidence") == "validated" and tprof.get("recommended_model") == mid):
        return None
    stale, unknown = tuned_profile_host(tprof, runtime_home)
    if stale:
        return None
    rec = tprof.get("recommended_settings") or {}
    distilled = is_distilled(j)
    overlaid = {}
    for k in TUNED_OVERLAY_FIELDS:
        if k not in rec or k in j:
            continue
        if distilled and k == "cfg":
            continue
        j[k] = rec[k]
        overlaid[k] = rec[k]
    if not overlaid:
        return None
    return {
        "profile_id": mid,
        "profile_path": (model_records.TUNED / f"{mid}.json").as_posix(),
        "confidence": tprof.get("confidence"),
        "date": tprof.get("date"),
        "fields": overlaid,
        **({"warning": f"{unknown} The tuned profile {mid} is used all the same ({', '.join(overlaid)}). "
                       f"If the graphics card is another one, run ./art tune {mid}."} if unknown else {}),
    }


def profile_sampling(j) -> dict:
    """Return technical sampling defaults declared by the profile, overlaid with any promoted validated tuned profile."""
    mid = model_id(j)
    if not mid:
        return {}
    out = {}
    try:
        out.update(metadata(mid).get("sampling", {}))
    except ValueError:
        pass
    if j.get("use_tuned_profile") is not True:
        return out
    tprof = load_tuned_profile(mid)
    if tprof and tprof.get("promoted") and tprof.get("confidence") == "validated" and not tuned_profile_host(tprof, runtime_home)[0]:
        rec = tprof.get("recommended_settings") or {}
        # Project rule: auto-pickup applies only sampling hyperparameters for the exact configured model,
        # never switching model variant, precision, offload placement, or device.
        if tprof.get("recommended_model") == mid:
            distilled = is_distilled(j)
            for k in TUNED_OVERLAY_FIELDS:
                if k in rec and not (distilled and k == "cfg"):
                    out[k] = rec[k]
    return out


def is_distilled(j) -> bool:
    """True when the step uses a step-distilled Klein or Qwen-Edit configuration."""
    if j.get("distill") is False:
        return False
    mid = model_id(j)
    if mid:
        try:
            prof = metadata(mid)
            samp = prof.get("sampling") or {}
            if "distilled" in samp:
                return bool(samp["distilled"])
            return prof["family"] in ("klein", "qwenedit")
        except ValueError:
            pass
    return j.get("engine", default_engine(j)) in ("klein", "qwenedit")


def controlnet(j):
    """Select the adapter independently of the SDXL checkpoint."""
    profile = metadata(j.get("controlnet", DEFAULT_CONTROLNET))
    allowed = CONTROL_TYPES.get(profile["family"])
    if not allowed or j.get("control_type", "pose") not in allowed:
        raise ValueError(f"Choose a compatible controlnet and control_type from {CONTROL_TYPES}")
    return profile


def global_control(j):
    if "recolor" in j:
        return False
    return j["kind"] == "pose" and (bool({"control", "pose", "keypoints"} & j.keys())
                                    or not any("control" in r for r in j.get("regions", [])))


def _sdxl_regions(j):
    if j.get("regions") and j["kind"] in ("pose", *DRAW):
        if j.get("engine", default_engine(j)) == "sdxl":
            return j["regions"]
    return ()


def _repair_control(j):
    eng = j.get("engine") or default_engine(j) or "sdxl"
    if j["kind"] not in (*REPAIR, "repaint") or eng != "sdxl":
        return False
    if j.get("control"):
        return True
    hr = j.get("hand_repair")
    return bool(hr) and (not isinstance(hr, dict) or float(hr.get("control_strength", 1.0)) > 0)


def controls(j):
    if global_control(j):
        yield j
    elif _repair_control(j):
        yield {
            "controlnet": j.get("controlnet") or DEFAULT_CONTROLNET,
            "control_type": j.get("control_type") or "pose",
        }
    yield from (r for r in _sdxl_regions(j) if "control" in r)


def ip_references(j):
    if j["kind"] == "pose" and "recolor" not in j:
        if "reference" in j:
            yield j
        elif "views" in j and (len(j["views"]) > 1 or "base" in j):
            yield {"reference_fit": "pad", **j}
    if j["kind"] == "repaint" and j.get("references") and (j.get("engine") or default_engine(j) or "sdxl") == "sdxl":
        yield {"reference": j["references"][0], **j}
    yield from (r for r in _sdxl_regions(j) if "reference" in r)


def bind(j):
    """Infer an omitted engine. Reject conflicting graphs before rendering."""
    k=j["kind"]
    if not _families(j):
        return
    if fixed_audio_engine(j):
        if "variant" in j or j.get("model") not in (None, "acestep_xl"):
            raise ValueError(f"{j['id']}: acestep_xl uses locked split components and does not accept a custom model profile")
        return
    name=model_id(j)
    p=metadata(name)
    family=p["family"]
    engine = "stable_audio" if family in ("music", "sfx") else family
    allowed_engines = ACE_ENGINES if family == "acestep" else (engine,)
    if family not in _families(j) or (
            k not in ("video", "cutout", "depth", "litsprite") and "engine" in j and j["engine"] not in allowed_engines):
        raise ValueError(f"{j['id']}: {name} uses {family}, incompatible with {k} or explicit engine")
    if "variant" in j and "model" in j and j["model"] not in (name,family):
        raise ValueError(f"{j['id']}: variant {name} does not match model {j['model']}")
    if k != "multiview":
        placement.validate(j,p)
    if k in DRAW + REPAIR or (k in ("music", "audio") and ("model" in j or "variant" in j) and "engine" not in j):
        j["engine"]=engine
    if k == "pose":
        controlnet(j)


def files(j):
    chosen = {k:str(Path(v)) for k,v in placement.own_files(load(model_id(j))["files"], j).items()}
    if parts := ace_parts(j):
        del chosen["checkpoint"]
        chosen.update(parts)
    return chosen


def loader(j, emit):
    specs=placement.loaders(load(model_id(j)),j)
    def add(slot, **links):
        node,inputs=specs[slot]
        return emit(node,**inputs,**links)
    return add


def needs_cutout(j):
    return (j.get("cutout") or (j["kind"] == "mesh" and j.get("loading") != "lean"
            and model_id(j) != "pixal3d" and j.get("matte", "auto") != "alpha")
            or (j["kind"] == "vid2sheet" and j.get("alpha") == "matte"))


def assignments(steps):
    """Keep distinct placements and auxiliaries before deduplicating file checks."""
    for j in steps:
        if (j["kind"] != "multiview" and not (j["kind"] == "mesh" and j.get("loading") == "lean")
                and _families(j) and metadata(model_id(j))["family"] in PRECISION):
            yield j,model_id(j)
        if needs_cutout(j):
            aux={"id":j.get("id"),"kind":"cutout","engine":"birefnet"}
            if placement.options(j)["method"] in ("cpu","lowvram","novram","dynamic","server"):
                aux["offload"]=j["offload"]
            yield aux,"cutout"


def ace_parts(j):
    """The text encoders and VAE as files of their own, for a generated acestep_base piece and for stems. Otherwise {}.

    They hold the weights of the Turbo checkpoint without its 4.8 GB denoiser, which these two do not use.
    A home that has the checkpoint keeps using it, and repaint and extend draw with its denoiser."""
    if j["kind"] not in ("music", "audio") or model_id(j) != "acestep":
        return {}
    if j.get("mode") == "stems":
        slots = ("encoder", "vae")          # the source replaces the audio codes that the language model writes
    elif resolved_audio_engine(j) == "acestep_base" and j.get("mode", "generate") in ("generate", "music"):
        slots = ("encoder", "language", "vae")
    else:
        return {}
    if loader_path(runtime_home, relative_file("checkpoint", BASE["acestep"]["checkpoint"])).is_file():
        return {}
    parts = model_records.shipped()["acestep_base"]["graph_components"]
    return {slot: model_records.component_filename(parts[slot]) for slot in slots}


def selected(steps):
    names={}
    lego = set()
    ace = []
    own = {}        # model: the weight files its steps name themselves, None for a step that takes the model's own
    for j in steps:
        if _families(j) and not fixed_video_engine(j) and not fixed_audio_engine(j):
            names[model_id(j)]=None
            own.setdefault(model_id(j), []).append(j.get("checkpoint"))
            if model_id(j) == "acestep":
                ace.append(ace_parts(j))
            if j["kind"] in ("music", "audio") and (
                j.get("mode") == "stems" or resolved_audio_engine(j) == "acestep_base"
            ):
                lego.add(model_id(j))
        if j["kind"] == "diorama":
            import diorama
            names.update(dict.fromkeys(diorama.models(j)))
        for guide in controls(j):
            names[guide.get("controlnet", DEFAULT_CONTROLNET)] = None
        if needs_cutout(j):
            names["cutout"]=None
    chosen = {name:metadata(name) for name in names}
    for name, profile in chosen.items():
        if profile["family"] == "acestep" and name not in lego:
            profile["files"].pop("lego")
            profile.get("pins", {}).pop("lego", None)
        if name == "acestep" and all(ace):      # one step that needs the checkpoint serves the others with it
            del profile["files"]["checkpoint"]
            for parts in ace:
                profile["files"].update(parts)
        if named := [file for file in own.get(name, ()) if file]:
            profile["own"] = named
            if None not in own[name]:
                profile["files"] = placement.own_files(profile["files"], {"checkpoint": named[0]})
    return chosen


def _own_row(name, path):
    """The row of a weight file a step names itself: its record when it was fetched, else what lies on the disk."""
    import model_records
    leaf = path.partition("/models/")[2].partition("/")[2]
    record = next((r for r in model_records.fetched_records(runtime_home).values() if r.get("slot_file") == leaf), None)
    if record and record.get("sha256") and record.get("bytes"):
        return {"path": path, "group": name, "install_id": record["id"], "source": record.get("source_url"),
                "license": (record.get("license") or {}).get("name", "unknown"), "sha256": record["sha256"], "bytes": record["bytes"]}
    for known in model_records.profile_names(runtime_home):
        profile = metadata(known)
        for slot, pin in profile.get("pins", {}).items():
            if relative_file(slot, profile["files"][slot], profile["family"]) == path and {"sha256", "bytes"} <= pin.keys():
                return {"path": path, "group": name, "source": profile.get("source", "local"), "license": profile.get("license", "unknown"),
                        "sha256": pin["sha256"], "bytes": pin["bytes"]}
    here = loader_path(runtime_home, path)
    return {"path": path, "group": name, "source": "local", "license": "unknown", "own": True,
            "bytes": here.stat().st_size if here.is_file() else 0}


def register_command(row):
    """The finished command that pins a weight file which a step names itself. `row` is what `_own_row` gives without a digest."""
    import shlex
    import model_records
    leaf = row["path"].partition("/models/")[2].partition("/")[2]
    slot = "checkpoint" if "checkpoint" in metadata(row["group"])["files"] else "denoiser"
    stem = re.sub(r"[^a-z0-9]+", "-", Path(leaf).stem.lower()).strip("-")[:56].rstrip("-")
    stem = stem if stem[:1].isalpha() else f"model-{stem}".rstrip("-")
    taken = {*model_records.profile_names(runtime_home), *model_records.fetched_records(runtime_home), "base"}
    name = next(name for name in (stem, *(f"{stem}-{n}" for n in range(2, 10000))) if name not in taken)
    return shlex.join(["./art", "register", name, row["group"], json.dumps({"files": {slot: leaf}}, ensure_ascii=False)])


def locks():
    from model_registry import load_locks
    return load_locks(STORE.parent)


def weight_rows(profiles, locks):
    index={r["path"]:r for r in locks}
    required={}
    for name,profile in profiles.items():
        for file in profile.get("own", ()):
            path = relative_file("checkpoint" if "checkpoint" in profile["files"] else "denoiser", file, profile["family"])
            required[path] = index.get(path) or _own_row(name, path)
        for slot,v in profile["files"].items():
            path=relative_file(slot, v, profile["family"])
            if v in profile.get("own", ()):
                continue
            pin=profile.get("pins",{}).get(slot)
            if pin and path in index and all(index[path].get(k) == v for k, v in pin.items()):
                # Preserve the reviewed download URL and ancestry of a locked variant.
                row = index[path]
            elif pin:
                row={"path":path,"group":name,"license":profile.get("license","unknown"),
                     "source":profile.get("source","local"),**pin}
                original=relative_file(slot,BASE[profile["family"]][slot])
                if original in index:
                    row["replaces"]=index[original]["sha256"]
            elif path in index:
                row=index[path]
            else:
                raise ValueError(f"Unpinned {path}")
            if path in required and any(required[path][k]!=row[k] for k in ("sha256","bytes")):
                raise ValueError(f"Conflicting model digests for {path}")
            # Keep an explicit pin even if another profile also names this base file.
            if pin or path not in required:
                required[path]=row
    return list(required.values())


def derive(doc, name, step=None, overrides=None):
    """Fork steps without ever mutating the source job or graph."""
    job=deepcopy(doc)
    profile=metadata(name)
    family=profile["family"]
    adapter = family in CONTROL_TYPES
    matches=[]
    for j in job["steps"]:
        k=j["kind"]
        if step is not None and j["id"] != step:
            continue
        compatible = k == "pose" if adapter else family in _families(j)
        if not compatible:
            if step is None:
                continue
            raise ValueError(f"{family} cannot drive {k}")
        if step is None and not adapter and metadata(model_id(j))["family"] != family:
            continue
        if not adapter:
            j.pop("variant",None)
        if overrides is not None:
            if not isinstance(overrides,dict) or set(overrides)&{"id","kind","engine","model"}:
                raise ValueError("--set expects step fields excluding id/kind/engine/model")
            if adapter and "controlnet" in overrides:
                raise ValueError("Choose the controlnet with --model")
            j.update(overrides)
        if k in DRAW+REPAIR:
            j["engine"]=family
        if k in ("music", "audio"):
            j["engine"] = "stable_audio" if family in ("music", "sfx") else family
        j["controlnet" if adapter else "model"]=name
        matches.append(j["id"])
    if not matches:
        raise ValueError(f"No matching {family} step. Use --step ID to switch an eligible step's family")
    return job,matches
