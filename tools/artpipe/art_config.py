"""Layered settings, roles and endpoints for `./art config` (docs/dev/design/CONFIG.md).

Precedence, lowest first: built-in defaults < install file (data/artpipe/setup.json) < project file
(EXTENSIONS/projects/NAME/config.json, selected by ARTPIPE_PROJECT or --project) < environment
variables < job fields and flags. Every effective value keeps the name of the layer it came from.

A role (generate, vision, describe, judge, ...) names one endpoint. Two endpoints are built in:
`local` (in-process models) and `comfy` (the managed ComfyUI at http://127.0.0.1:8188, address
configurable). Others are OpenAI-compatible services. Keys are referenced by environment variable
or file and dot path; their values are read only to send a request and are never stored, printed
or logged. An endpoint's location (local, self-hosted, third-party) is declared, never inferred from
its address, because a tunnel makes a remote service look like loopback. Sending inputs to any
endpoint other than the built-in `local`, a ComfyUI on this host and an endpoint whose user-declared
`operator` is `self` (their own server) or whose recorded `metered` fact is false needs the user's
recorded acceptance of its terms, asked once per endpoint and host.

The setup file keeps the `artpipe.setup/1` `answers` shape, so older readers in other checkouts that
share the runtime home keep working; new settings live under `settings`, with `by` and `at` per key
in `by`. Stdlib only; safe to import from worker processes.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from reply_text import redact

SCHEMA = "artpipe.setup/2"
OLD_SCHEMAS = ("artpipe.setup/1",)
DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
BUILTIN = {"local": {"type": "local"}, "comfy": {"type": "comfy", "url": DEFAULT_COMFY_URL}}
ANSWER_KEYS = ("downloads", "model_storage_gb", "commercial_use", "gpu_device", "small_gpu_device", "vlm_max_slots")
INSTALL_ONLY = frozenset({"downloads", "model_storage_gb", "extensions", "three_d"})
PROBE_TTL = 60.0
PROBE_TIMEOUT = 3.0
RIGHTS = ("yes", "no", "conditional", "unknown")
LOCATIONS = ("local", "self-hosted", "third-party")
OPERATORS = ("self", "third_party")

# role: endpoint types it can use today, default endpoint, the role it inherits from, help.
ROLES = {
    "generate": {"types": ("comfy",), "default": "comfy",
                 "help": "image, edit, video, audio and mesh graphs (a ComfyUI endpoint)"},
    "vision": {"types": ("openai",), "default": None,
               "help": "vision questions with no pixel check (the vlm check); describe inherits it"},
    "describe": {"types": ("openai",), "default": None, "inherit": "vision",
                 "help": "reference description in ./art brief intake"},
    "judge": {"types": ("openai",), "default": None,
              "help": "optional reviewer for ranked picks; off when unset"},
    "gate": {"types": ("local", "openai"), "default": None,
             "help": "optional hint on a picture (vision_mode gate), unproven and never deciding; off when unset"},
    "ground": {"types": ("local",), "default": "local", "help": "VLM-grounded segmentation (local models today)"},
    "ocr": {"types": ("local",), "default": "local", "help": "text reading in lookreview (local model today)"},
    "compare": {"types": ("local",), "default": "local", "help": "reference comparison (local model today)"},
    "caption": {"types": ("local",), "default": "local", "help": "captions and tags in loraprep (local model today)"},
    "embed": {"types": ("local",), "default": "local", "help": "similarity embeddings such as DINOv3 (local today)"},
}
TYPES = ("local", "comfy", "openai")
VLM_DEFAULTS = {"max_tokens": 32768, "timeout": None, "temperature": 0.0, "retry_temperature": None}


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- key table ------------------------------------------------------------------------------

def _p_choice(choices):
    def parse(raw):
        if raw not in choices:
            raise ValueError(f"is one of {', '.join(choices)}")
        return raw
    parse.choices = choices
    return parse


def _p_num(raw):
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise ValueError("is a number") from None
    if val != val or val < 0 or val == float("inf"):
        raise ValueError("cannot be negative")
    return int(val) if val.is_integer() else val


def _p_posint(raw):
    try:
        val = int(raw)
    except (TypeError, ValueError):
        raise ValueError("is a positive integer") from None
    if isinstance(raw, bool) or val < 1 or (isinstance(raw, float) and raw != val):
        raise ValueError("is a positive integer")
    return val


def _p_speed(raw):
    val = _p_num(raw)
    if isinstance(raw, bool) or not math.isfinite(val) or val <= 0:
        raise ValueError("is a positive number")
    return val


def _p_timeout(raw):
    val = _p_num(raw)
    if isinstance(raw, bool) or not math.isfinite(val) or val <= 0:
        raise ValueError("is a positive duration in seconds")
    return val


def _p_temperature(raw):
    val = _p_num(raw)
    if isinstance(raw, bool) or val > 2:
        raise ValueError("is a temperature between 0 and 2")
    return val


def _p_device(raw):
    raw = str(raw).strip()
    if raw.lower() == "auto":
        raise ValueError("must name a device ID from ./art host or 'cpu', never 'auto'")
    if not raw:
        raise ValueError("needs a device ID")
    return raw


def _p_text(raw):
    raw = str(raw).strip()
    if not raw or len(raw) > 512 or any(ord(c) < 32 for c in raw):
        raise ValueError("is one line of text")
    return raw


def _p_url(raw):
    raw = str(raw).strip().rstrip("/")
    parts = urllib.parse.urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.query or parts.fragment:
        raise ValueError("is an http or https URL without query or fragment")
    if parts.username or parts.password:
        raise ValueError("must not carry credentials; reference a key instead")
    try:
        parts.port
    except ValueError:
        raise ValueError("has an invalid port") from None
    return raw


def _p_bool(raw):
    if isinstance(raw, bool):
        return raw
    low = str(raw).strip().lower()
    if low in ("true", "yes", "1"):
        return True
    if low in ("false", "no", "0"):
        return False
    raise ValueError("is true or false")


def _p_metered(raw):
    return "unknown" if str(raw).strip().lower() == "unknown" else _p_bool(raw)


def _p_env(raw):
    raw = str(raw).strip()
    if not ENV_NAME.fullmatch(raw):
        raise ValueError("is an environment variable name")
    return raw


def _p_endpoint_ref(raw):
    raw = str(raw).strip()
    if raw in ("off", "none"):
        return None
    if not NAME.fullmatch(raw):
        raise ValueError("names an endpoint (lowercase letters, digits, - and _), or off")
    return raw


def _p_path(raw):
    raw = str(raw).strip()
    if not raw or "\0" in raw:
        raise ValueError("is a file path")
    return raw


def _p_dotpath(raw):
    raw = str(raw).strip()
    if not raw or not all(part for part in raw.split(".")):
        raise ValueError("is a dot path such as auth.key")
    return raw


def _p_endpoint_type(raw):
    if isinstance(raw, str) and raw.startswith("adapter:") and NAME.fullmatch(raw[8:]):
        return raw
    return _p_choice(("comfy", "openai"))(raw)


def _p_default(raw):
    json.dumps(raw, allow_nan=False)
    return raw


def _p_limit(raw):
    if type(raw) not in (int, float, str):
        raise ValueError("expects a finite number")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError("expects a finite number")
    return val


# (pattern, parser, json schema, default, help). `*` stands for an endpoint name.
KEYS = [
    ("downloads", _p_choice(("yes", "no", "ask_each_time")), {"enum": ["yes", "no", "ask_each_time"]}, None,
     "user answer: may Artpipe download more models (./art setup)"),
    ("model_storage_gb", _p_num, {"type": "number", "minimum": 0}, None,
     "user answer: disk space cap for stored models, GB (./art setup)"),
    ("commercial_use", _p_choice(("yes", "no", "unsure")), {"enum": ["yes", "no", "unsure"]}, None,
     "user answer: will outputs be used commercially; unset counts as unsure"),
    ("gpu_device", _p_device, {"type": "string", "minLength": 1}, None,
     "target device ID from ./art host (cuda:0, rocm:0) or cpu; omit on single-GPU hosts"),
    ("small_gpu_device", _p_device, {"type": "string", "minLength": 1}, None,
     "optional device ID from ./art host (cuda:0, rocm:0) or cpu for finder and matte workers inside a run; unset uses gpu_device"),
    ("vlm_max_slots", _p_posint, {"type": "integer", "minimum": 1}, 1,
     "machine-wide cap on concurrent vision requests"),
    ("gate_looks", _p_posint, {"type": "integer", "minimum": 1}, 1,
     "looks per hint of role gate; the first one with a remark ends it"),
    ("gate_rule", _p_choice(("strict", "text_hands")), {"enum": ["strict", "text_hands"]}, None,
     "which remarks count in the hint: strict all, text_hands only lettering and hands; unset means strict"),
    ("threads", _p_posint, {"type": "integer", "minimum": 1}, None,
     "CPU threads for CPU-heavy steps; unset uses the detected count"),
    ("host_speed", _p_speed, {"type": "number", "exclusiveMinimum": 0}, None,
     "declared speed factor of this machine for unmeasured time estimates: 1 matches the fallback ranges,"
     " 2.5 is 2.5 times slower; unset uses the factor measured from local runs"),
    ("civitai_sfw", _p_bool, {"type": "boolean"}, False,
     "opt-in content filter: when true, Civitai queries ask for SFW-rated entries and the cache drops others"),
    ("civitai_key_file", _p_path, {"type": "string", "minLength": 1}, None,
     "file that holds a Civitai API key (plain text); used only by the gap-research collector, sent as a header"),
    ("extensions", _p_path, {"type": "string", "minLength": 1}, None,
     "folder of user extensions and project files; default data/artpipe/extensions"),
    ("three_d", _p_bool, {"type": "boolean"}, True,
     "offer 3D kinds, goals, chains and character steps 4-6; set false to hide them (docs/artpipe/RELEASE-1.0.md#3d)"),
    ("roles.*", _p_endpoint_ref, {"type": ["string", "null"]}, None, "endpoint name for this role, or off"),
    ("endpoints.*.type", _p_endpoint_type,
     {"oneOf": [{"enum": ["comfy", "openai"]}, {"type": "string", "pattern": "^adapter:" + NAME.pattern + "$"}]}, None,
     "comfy, openai or adapter:NAME"),
    ("defaults.*.*", _p_default, {}, None, "project default for a step field"),
    *((f"limits.*.{bound}", _p_limit, {"type": "number"}, None, "project limit for a user check")
      for bound in ("min", "max", "eq")),
    ("endpoints.*.url", _p_url, {"type": "string", "pattern": "^https?://"}, None,
     "base URL; for openai it ends in /v1"),
    ("endpoints.*.model", _p_text, {"type": "string", "minLength": 1}, None, "model name sent to an openai endpoint"),
    ("endpoints.*.image_max_pixels", _p_posint, {"type": "integer", "minimum": 1}, None,
     "maximum pixels per vision input image for this endpoint model"),
    ("endpoints.*.image_cap_source", _p_text, {"type": "string", "minLength": 1}, None,
     "source of the endpoint model's image pixel cap"),
    ("endpoints.*.thinking_control", _p_choice(("chat_template_kwargs", "none")),
     {"enum": ["chat_template_kwargs", "none"]}, None,
     "thinking request field; use none for endpoints that cannot toggle thinking"),
    ("endpoints.*.max_tokens", _p_posint, {"type": "integer", "minimum": 1}, VLM_DEFAULTS["max_tokens"],
     "openai completion token budget"),
    ("endpoints.*.timeout", _p_timeout, {"type": "number", "exclusiveMinimum": 0}, None,
     "openai wall-clock limit in seconds per attempt, from sending the request; default the larger of"
     " 1200 and max_tokens / 25 (the slowest measured tokens per second)"),
    ("endpoints.*.temperature", _p_temperature, {"type": "number", "minimum": 0, "maximum": 2},
     VLM_DEFAULTS["temperature"], "openai initial sampling temperature"),
    ("endpoints.*.retry_temperature", _p_temperature, {"type": "number", "minimum": 0, "maximum": 2},
     None, "openai retry sampling temperature; set only when the endpoint supports it"),
    ("endpoints.*.key.env", _p_env, {"type": "string"}, None, "environment variable that holds the key"),
    ("endpoints.*.key.file", _p_path, {"type": "string"}, None, "file that holds the key (JSON with key.path, or plain text)"),
    ("endpoints.*.key.path", _p_dotpath, {"type": "string"}, None, "dot path to the key inside a JSON key file"),
    ("endpoints.*.location", _p_choice(LOCATIONS), {"enum": list(LOCATIONS)}, None,
     "declared, never inferred from the address: local (this machine), self-hosted (your own server, "
     "also through a tunnel) or third-party"),
    ("endpoints.*.operator", _p_choice(OPERATORS), {"enum": list(OPERATORS)}, None,
     "who runs this endpoint, set only by your user (--by user): self (your own machine or server, no terms) "
     "or third_party (a hosted service)"),
    ("endpoints.*.operator_at", _p_text, {"type": "string"}, None, "when the operator was declared (set automatically)"),
    ("endpoints.*.operator_host", _p_text, {"type": "string"}, None,
     "host the operator declaration applies to (set automatically)"),
    ("endpoints.*.metered", _p_metered, {"enum": [True, False, "unknown"]}, "unknown",
     "whether the endpoint has per-token or per-request costs; set false when you know there are none"),
    ("endpoints.*.metered_by", _p_choice(("caller", "user")), {"enum": ["caller", "user"]}, None,
     "who recorded metered (set automatically)"),
    ("endpoints.*.metered_at", _p_text, {"type": "string"}, None, "when metered was recorded (set automatically)"),
    ("endpoints.*.metered_host", _p_text, {"type": "string"}, None,
     "host the metered fact applies to (set automatically)"),
    ("endpoints.*.shared_files", _p_bool, {"type": "boolean"}, None,
     "comfy only: the server reads and writes this project's comfyui/ folders (default: true when loopback)"),
    ("endpoints.*.terms.url", _p_text, {"type": "string"}, None, "fact: the service terms URL"),
    ("endpoints.*.terms.retention", _p_text, {"type": "string"}, None, "fact: how long the service keeps inputs"),
    ("endpoints.*.terms.commercial_outputs", _p_choice(RIGHTS), {"enum": list(RIGHTS)}, None,
     "fact: may outputs be used commercially"),
    ("endpoints.*.terms.accepted_by", _p_choice(("user",)), {"const": "user"}, None,
     "set to user only after your user accepts sending inputs to this endpoint"),
    ("endpoints.*.terms.at", _p_text, {"type": "string"}, None, "when the terms were accepted (set automatically)"),
    ("endpoints.*.terms.host", _p_text, {"type": "string"}, None, "host the acceptance applies to (set automatically)"),
]
# Settings that no list of ./art config offers; docs/dev names them.
UNLISTED = frozenset()
# Environment aliases, lowest first within the env layer (a later one wins on the same key).
ENV = [
    ("ARTPIPE_GPU_DEVICE", "gpu_device"),
    ("ARTPIPE_SMALL_GPU_DEVICE", "small_gpu_device"),
    ("ARTPIPE_VLM_MAX_SLOTS", "vlm_max_slots"),
    ("ARTPIPE_THREADS", "threads"),
    ("ARTPIPE_HOST_SPEED", "host_speed"),
    ("ARTPIPE_CIVITAI_SFW", "civitai_sfw"),
    ("ARTPIPE_THREE_D", "three_d"),
    ("ARTPIPE_CIVITAI_KEY_FILE", "civitai_key_file"),
    ("ARTPIPE_EXTENSIONS", "extensions"),
    ("COMFY_PORT", "endpoints.comfy.url"),
    ("ARTPIPE_COMFY_URL", "endpoints.comfy.url"),
    ("ARTPIPE_VLM_URL", "endpoints.env.url"),
    ("ARTPIPE_VLM_MODEL", "endpoints.env.model"),
    ("ARTPIPE_VLM_KEY_FILE", "endpoints.env.key.file"),
    ("ARTPIPE_VLM_KEY_PATH", "endpoints.env.key.path"),
]


PAGE_ADDRESS = "ARTPIPE_PAGE_ADDRESS"     # set by the nodes of the simple screens for what they start; it wins over everything


def spec(path: str):
    """(pattern, parser, schema, default, help) for a dotted key, or None."""
    parts = path.split(".")
    for row in KEYS:
        pat = row[0].split(".")
        if len(pat) != len(parts):
            continue
        ok = True
        for p, q in zip(pat, parts):
            if p == "*":
                if not NAME.fullmatch(q) or (pat[0] == "roles" and q not in ROLES):
                    ok = False
                    break
            elif p != q:
                ok = False
                break
        if ok:
            return row
    return None


def parse(path: str, raw):
    row = spec(path)
    if row is None:
        raise ValueError(f"Unknown setting {path!r}; ./art config --full lists the keys")
    if path.startswith("endpoints.") and path.split(".")[1] == "local":
        raise ValueError("The local endpoint is built in and has no settings")
    if path.startswith("endpoints.") and path.split(".")[1] == "comfy" and path.endswith(".type"):
        raise ValueError("endpoints.comfy is always type comfy")
    try:
        return row[1](json.loads(raw) if path.startswith("defaults.") else raw)
    except ValueError as exc:
        raise ValueError(f"{path} {exc}") from None


# ---- layers ---------------------------------------------------------------------------------

def _flatten(obj, prefix="", out=None):
    out = {} if out is None else out
    for k, v in obj.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and not (key.startswith("defaults.") and key.count(".") == 2):
            _flatten(v, key + ".", out)
        else:
            out[key] = v
    return out


def _unflatten(flat):
    out = {}
    for key, val in flat.items():
        cur = out
        parts = key.split(".")
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
            if not isinstance(cur, dict):
                break
        else:
            cur[parts[-1]] = val
    return out


def _home(home=None) -> Path:
    if home is not None:
        return Path(home)
    import paths
    return Path(paths.resolve_runtime_home())


def install_path(home=None) -> Path:
    import setup_settings
    return setup_settings.path(home)


def _read_doc(path: Path) -> dict:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read settings file {Path(path).name}: {exc}") from None
    return doc if isinstance(doc, dict) else {}


def _doc_values(doc: dict) -> dict:
    """Flat {dotted key: value} from a setup or project document of either schema."""
    flat = {}
    answers = doc.get("answers")
    if isinstance(answers, dict):
        for k, v in answers.items():
            flat[k] = v["value"] if isinstance(v, dict) and "value" in v else v
    elif "settings" not in doc:   # the oldest flat form
        flat.update({k: doc[k] for k in ANSWER_KEYS if k in doc})
    settings = doc.get("settings")
    if isinstance(settings, dict):
        flat.update(_flatten(settings))
    return flat


def extensions_dir(home=None, env=None, install=None) -> Path:
    """User extension folder: ARTPIPE_EXTENSIONS, then the install file's `extensions`, then the default."""
    env = os.environ if env is None else env
    raw = env.get("ARTPIPE_EXTENSIONS") or (install or {}).get("extensions")
    h = _home(home)
    if raw:
        p = Path(str(raw)).expanduser()
        return (h / p).resolve() if not p.is_absolute() else p.resolve()
    return h / "data/artpipe/extensions"


def project_path(name: str, home=None, env=None, install=None) -> Path:
    if not NAME.fullmatch(name or ""):
        raise ValueError("A project name uses lowercase letters, digits, - and _ (at most 32)")
    return extensions_dir(home, env, install) / "projects" / name / "config.json"


def env_layer(env=None) -> dict:
    """{key: (value, env var)} from environment aliases. Unparseable values are reported, not dropped."""
    env = os.environ if env is None else env
    out, bad = {}, []
    for var, key in ENV:
        raw = env.get(var)
        if raw is None or not str(raw).strip():
            continue
        raw = str(raw).strip()
        try:
            if var == "COMFY_PORT":
                port = int(raw)
                if not 0 < port < 65536:
                    raise ValueError
                value = f"http://127.0.0.1:{port}"
            elif var in ("ARTPIPE_GPU_DEVICE", "ARTPIPE_SMALL_GPU_DEVICE") and raw.lower() in ("none", "unset"):
                value = None
            else:
                value = parse(key, raw)
        except ValueError:
            bad.append({"var": var, "key": key})
            continue
        out[key] = (value, var)
    comfy_url_entry = out.get("endpoints.comfy.url")
    if comfy_url_entry and comfy_url_entry[1] == "COMFY_PORT":
        out["endpoints.comfy.location"] = ("local", "COMFY_PORT")   # a port of a server Artpipe runs here
    elif comfy_url_entry and comfy_url_entry[1] == "ARTPIPE_COMFY_URL":
        parsed = urllib.parse.urlsplit(comfy_url_entry[0])
        if (is_loopback(comfy_url_entry[0]) and ":" not in (parsed.hostname or "")
                and parsed.scheme == "http" and parsed.path in ("", "/")):
            out["endpoints.comfy.location"] = ("local", "ARTPIPE_COMFY_URL")
    if "endpoints.env.url" in out and "endpoints.env.model" in out:
        out["endpoints.env.type"] = ("openai", "ARTPIPE_VLM_URL")
        out["roles.vision"] = ("env", "ARTPIPE_VLM_URL")
        out["roles.judge"] = ("env", "ARTPIPE_VLM_URL")
    return {"values": out, "invalid": bad}


class Config:
    """Effective settings: `values` {dotted key: value} and `origin` {dotted key: layer}."""

    def __init__(self, values, origin, *, unknown=(), invalid=(), files=None, project=None, home=None):
        self.values, self.origin = values, origin
        self.unknown, self.invalid = list(unknown), list(invalid)
        self.files, self.project, self.home = files or {}, project, home

    def get(self, key, default=None):
        return self.values.get(key, default)

    def endpoint_names(self):
        names = set(BUILTIN)
        names.update(k.split(".")[1] for k in self.values if k.startswith("endpoints."))
        return sorted(names)

    def endpoint(self, name):
        """Merged endpoint dict (built-in fields first) or None when undefined."""
        if name is None:
            return None
        prefix = f"endpoints.{name}."
        own = {k[len(prefix):]: v for k, v in self.values.items() if k.startswith(prefix)}
        for key in ("metered_by", "metered_at", "metered_host"):
            if self.origin.get(prefix + key) != self.origin.get(prefix + "metered"):
                own.pop(key, None)
        if name not in BUILTIN and not own:
            return None
        flat = {**_flatten(BUILTIN.get(name, {})), **own}
        if name == "comfy":
            flat["type"] = "comfy"
            if "url" not in own:
                from gpu_cards import index
                if number := index(self.get("gpu_device")):
                    # 8189 belongs to the sandbox.
                    flat["url"] = f"http://127.0.0.1:{8189 + number}"
                    flat.setdefault("location", "local")
        ep = _unflatten(flat)
        if ep.get("type") == "openai":
            ep = {**VLM_DEFAULTS, **{key: value for key, value in ep.items() if value is not None}}
        ep["name"] = name
        return ep

    def role(self, name):
        """(endpoint name or None, origin) after inheritance."""
        if name not in ROLES:
            raise ValueError(f"Unknown role {name!r}; roles are {', '.join(ROLES)}")
        key = f"roles.{name}"
        if key in self.values:
            return self.values[key], self.origin[key]
        if name == "generate" and key in self.origin:
            return None, self.origin[key]
        parent = ROLES[name].get("inherit")
        if parent:
            ref, origin = self.role(parent)
            if ref is not None:
                return ref, f"{origin} (via {parent})"
        return ROLES[name]["default"], "default"

    def group(self, prefix):
        return {key[len(prefix):]: value for key, value in self.values.items() if key.startswith(prefix)}


def load(home=None, *, project=None, env=None, job=None) -> Config:
    """Merge the layers. `job` is {dotted key: value} from job fields or flags (highest)."""
    env = os.environ if env is None else env
    h = _home(home)
    values, origin, unknown, invalid = {}, {}, [], []

    def merge(flat, layer):
        for key, val in flat.items():
            row = spec(key)
            if row is None or key.startswith("endpoints.local."):
                unknown.append({"key": key, "from": layer})
                continue
            if val is not None:
                try:
                    val = row[1](val)
                except ValueError as exc:
                    invalid.append({"key": key, "from": layer, "error": str(exc)})
                    continue
            values[key] = val
            origin[key] = layer

    for row in KEYS:
        if row[3] is not None and "*" not in row[0]:
            values[row[0]], origin[row[0]] = row[3], "default"
    files = {}
    try:
        ipath = install_path(h if home is not None else None)
    except ValueError as exc:
        invalid.append({"key": "ARTPIPE_SETUP_FILE", "from": "env:ARTPIPE_SETUP_FILE", "error": str(exc)})
        ipath = None
    install = {}
    if ipath is not None:
        files["install"] = ipath
        try:
            install = _doc_values(_read_doc(ipath))
        except ValueError as exc:
            invalid.append({"key": "(file)", "from": "install", "error": str(exc)})
        merge(install, "install")
    name = project if project is not None else (env.get("ARTPIPE_PROJECT") or None)
    if name:
        ppath = project_path(name, h, env, install)
        files["project"] = ppath
        try:
            pvals = _doc_values(_read_doc(ppath))
        except ValueError as exc:
            invalid.append({"key": "(file)", "from": f"project:{name}", "error": str(exc)})
            pvals = {}
        for key in [k for k in pvals if k in INSTALL_ONLY]:
            invalid.append({"key": key, "from": f"project:{name}", "error": "is set for the whole install"})
            pvals.pop(key)
        merge(pvals, f"project:{name}")
    layer = env_layer(env)
    given = (layer["values"].get("endpoints.comfy.url") or ("",))[0].rstrip("/")
    if given and given != (values.get("endpoints.comfy.url") or DEFAULT_COMFY_URL).rstrip("/"):
        values.pop("endpoints.comfy.location", None)   # it describes the stored address, not this one
        origin.pop("endpoints.comfy.location", None)
    for key, (val, var) in layer["values"].items():
        if key == "endpoints.comfy.location" and var == "ARTPIPE_COMFY_URL" and key in values:
            continue   # the stored word for this same address (e.g. self-hosted for a tunnel) wins
        values[key], origin[key] = val, f"env:{var}"   # None (ARTPIPE_GPU_DEVICE=none) clears the key
    invalid.extend({"key": b["key"], "from": f"env:{b['var']}", "error": "unparseable value"} for b in layer["invalid"])
    if job:
        job = dict(job)
        for key in [k for k in job if re.fullmatch(r"endpoints\.[^.]+\.metered(?:_by|_at|_host)?", k)]:
            invalid.append({"key": key, "from": "job", "error": "is recorded only in a settings file"})
            job.pop(key)
        for key in [k for k in job if ".terms." in k or ".operator" in k]:
            invalid.append({"key": key, "from": "job", "error": "is recorded only in a settings file, by your user"})
            job.pop(key)
        merge(job, "job")
    if page := env.get(PAGE_ADDRESS):
        _only_this_page(values, origin, page)
    for key in [k for k, v in values.items() if v is None]:
        values.pop(key)
    return Config(values, origin, unknown=unknown, invalid=invalid, files=files, project=name, home=h)


def _only_this_page(values, origin, address):
    """Work that a simple screen started belongs to the ComfyUI it runs in: no role, alias or service of the settings counts."""
    if not is_loopback(address):
        raise ConfigProblem("page_address", PAGE_ADDRESS, "a simple screen works only with the ComfyUI on this computer",
                            "open the screen at http://127.0.0.1")
    for key in [k for k in values if k.startswith(("roles.", "endpoints."))]:
        values.pop(key)
        origin.pop(key, None)
    # Its input and output folders may be other ones than ours, so files go through its address.
    for key, value in (("roles.generate", "comfy"), ("endpoints.comfy.url", address), ("endpoints.comfy.location", "local"),
                       ("endpoints.comfy.shared_files", False)):
        values[key], origin[key] = value, f"env:{PAGE_ADDRESS}"


# ---- endpoints, keys and terms --------------------------------------------------------------

class ConfigProblem(RuntimeError):
    """A configuration problem with a stable code and a fix hint (never a secret)."""

    def __init__(self, code, key, fact, fix):
        super().__init__(f"{code}: {fact}. Fix: {fix}")
        self.code, self.key, self.fact, self.fix = code, key, fact, fix

    def as_dict(self):
        return {"code": self.code, "key": self.key, "fact": self.fact, "fix": self.fix}


def is_loopback(url) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower() if url else ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def read_key(ep) -> str:
    """The endpoint's key ("" when none is referenced). Never print, log or store the result."""
    ref = (ep or {}).get("key") or {}
    name = ep.get("name") if ep else "?"
    if ref.get("env"):
        val = os.environ.get(ref["env"], "")
        if not val.strip():
            raise ConfigProblem("key_missing", f"endpoints.{name}.key.env",
                                f"environment variable {ref['env']} is unset or empty",
                                f"set {ref['env']} in the environment that runs ./art")
        return val.strip()
    if ref.get("file"):
        path = Path(ref["file"]).expanduser()
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise ConfigProblem("key_missing", f"endpoints.{name}.key.file", f"key file {path.name} does not exist",
                                f"create it or ./art config --set endpoints.{name}.key.file=PATH") from None
        except OSError as exc:
            raise ConfigProblem("key_unreadable", f"endpoints.{name}.key.file",
                                f"key file {path.name} cannot be read ({exc.strerror})", "fix its permissions") from None
        if ref.get("path"):
            try:
                val = json.loads(text)
                for part in ref["path"].split("."):
                    val = val[part]
            except (ValueError, KeyError, TypeError, IndexError):
                raise ConfigProblem("key_unreadable", f"endpoints.{name}.key.path",
                                    f"no value at dot path {ref['path']!r} in {path.name}",
                                    f"fix endpoints.{name}.key.path") from None
            val = str(val)
        else:
            val = text
        if not val.strip():
            raise ConfigProblem("key_missing", f"endpoints.{name}.key", f"the key in {path.name} is empty",
                                "write the key into the file")
        return val.strip()
    return ""


def key_state(ep) -> str:
    """A printable description of the key reference; the value is never included."""
    ref = (ep or {}).get("key") or {}
    if not ref.get("env") and not ref.get("file"):
        return "none"
    label = f"env {ref['env']}" if ref.get("env") else "file" + (f" ({ref['path']})" if ref.get("path") else "")
    try:
        read_key(ep)
        return label + " present"
    except ConfigProblem as exc:
        return f"{label} {exc.code.split('_')[1]}"


def scrub_env(env: dict, cfg: Config | None = None) -> dict:
    """Remove key-holding variables referenced by endpoints from a child process environment."""
    cfg = cfg or load()
    out = dict(env)
    for name in cfg.endpoint_names():
        var = ((cfg.endpoint(name) or {}).get("key") or {}).get("env")
        if var:
            out.pop(var, None)
    return out


def on_host(ep) -> bool:
    """The built-in local endpoint, or a ComfyUI declared (or defaulted) to run on this machine."""
    if ep is None or ep.get("type") == "local":
        return True
    if ep.get("type") == "comfy":
        loc = ep.get("location")
        return loc == "local" or (loc is None and (ep.get("url") or "").rstrip("/") == DEFAULT_COMFY_URL)
    if ep.get("type", "").startswith("adapter:"):
        return ep.get("location") == "local" and not ep.get("url")
    return False


def _host(url):
    return (urllib.parse.urlsplit(url or "").hostname or "").lower()


def operator(ep):
    """Who runs the endpoint: "self", "third_party", or None when unknown.

    The built-in local endpoint and a ComfyUI on this host are self. Any other endpoint is what your user
    declared, for the host they declared it for; the address alone never decides (a tunnel looks like loopback).
    """
    if on_host(ep):
        return "self"
    if ep.get("operator") in OPERATORS and ep.get("operator_host") == _host(ep.get("url")):
        return ep["operator"]
    return None


def terms_needed(ep) -> bool:
    """Whether sending inputs here needs your user's recorded acceptance of terms."""
    return operator(ep) != "self" and metering(ep)["metered"] is not False


def metering(ep):
    """An explicit metering fact and its provenance for the current URL host."""
    host = _host(ep.get("url"))
    if (host and ep.get("metered_host") == host and ep.get("metered_by") in ("caller", "user")
            and ep.get("metered_at") and "metered" in ep):
        return {key: ep[key] for key in ("metered", "metered_by", "metered_at", "metered_host")}
    return {"metered": "unknown"}


def terms_ok(ep) -> bool:
    if not terms_needed(ep):
        return True
    terms = ep.get("terms") or {}
    return terms.get("accepted_by") == "user" and terms.get("host") == _host(ep.get("url"))


def require_terms(ep):
    """Stop before inputs leave the machine without the user's recorded acceptance."""
    if not terms_ok(ep):
        name = ep["name"]
        host = _host(ep.get("url"))
        if operator(ep) is None:
            raise ConfigProblem("terms_unrecorded", f"endpoints.{name}.operator",
                                f"inputs would be sent to {name} at {host}, without a record of an unmetered endpoint "
                                "or user approval for that host",
                                f"ask your user who runs {host}, then ./art config --set endpoints.{name}.operator=self "
                                f"--by user for their own server, or endpoints.{name}.terms.accepted_by=user --by user "
                                f"for a third party, or record endpoints.{name}.metered=false --by caller "
                                "if you know there are no per-token or per-request costs")
        raise ConfigProblem("terms_unrecorded", f"endpoints.{name}.terms.accepted_by",
                            f"inputs would be sent to {name} at {host}, and no user acceptance of its terms "
                            "is recorded for that host",
                            f"ask your user, then ./art config --set endpoints.{name}.terms.accepted_by=user --by user")


def resolve(role, cfg: Config | None = None) -> dict:
    """The configured endpoint for a role, or raise ConfigProblem. Never falls back to another."""
    cfg = cfg or load()
    ref, origin = cfg.role(role)
    if ref is None:
        raise ConfigProblem("role_unset", f"roles.{role}", f"no endpoint is configured for {role}",
                            f"define an endpoint and ./art config --set roles.{role}=NAME (./art config --explain roles.{role})")
    ep = cfg.endpoint(ref)
    if ep is None:
        raise ConfigProblem("endpoint_unknown", f"roles.{role}", f"roles.{role} names {ref!r}, which is not defined",
                            f"./art config --set endpoints.{ref}.type=openai endpoints.{ref}.url=URL, or point roles.{role} elsewhere")
    types = ROLES[role]["types"]
    adapter = (ep.get("type") or "").startswith("adapter:")
    if ep.get("type") not in types and not (adapter and role in ("judge", "vision", "describe", "generate")):
        raise ConfigProblem("provider_unsupported", f"roles.{role}",
                            f"{role} can use {'/'.join(types)} endpoints today; {ref} is {ep.get('type') or 'untyped'}",
                            f"point roles.{role} at a {types[0]} endpoint")
    missing = [f for f in (("url", "model") if ep["type"] == "openai" else ("url",) if ep["type"] == "comfy" else ())
               if not ep.get(f)]
    if missing:
        raise ConfigProblem("endpoint_incomplete", f"endpoints.{ref}.{missing[0]}",
                            f"endpoint {ref} has no {' or '.join(missing)}",
                            f"./art config --set endpoints.{ref}.{missing[0]}=...")
    ep["role_origin"] = origin
    if adapter:
        from user_extensions import load as load_extension
        ext = load_extension("adapters", ep["type"][8:], cfg)
        if role not in ext.manifest["roles"]:
            raise ConfigProblem("provider_unsupported", f"roles.{role}", f"{ext.name} does not declare {role}",
                                f"choose an adapter declaring {role}")
    return ep


def comfy(cfg: Config | None = None) -> dict:
    """The ComfyUI address used by every caller: url, scheme, host, port, prefix, local, shared_files."""
    cfg = cfg or load()
    problem = None
    try:
        ep = resolve("generate", cfg)
    except ConfigProblem as exc:   # reported by problems(); requests refuse to run (comfy_server.api)
        problem, ep = exc, cfg.endpoint("comfy")
    if ep["type"] != "comfy":
        problem = ConfigProblem("provider_unsupported", "roles.generate", "this operation requires ComfyUI",
                                "select a ComfyUI endpoint or plan a provider step")
        ep = cfg.endpoint("comfy")
    url = ep["url"].rstrip("/")
    parts = urllib.parse.urlsplit(url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    loop = is_loopback(url)
    loc = ep.get("location")
    local = (loop and loc in (None, "local") and ":" not in (parts.hostname or "") and parts.scheme == "http"
             and parts.path in ("", "/"))
    shared = ep.get("shared_files")
    return {"name": ep["name"], "url": url, "scheme": parts.scheme, "host": parts.hostname, "port": port,
            "prefix": parts.path.rstrip("/"), "local": local,
            "shared_files": local if shared is None else bool(shared), "key": ep.get("key"), "problem": problem,
            "location": loc, "on_host": on_host(ep), "operator": operator(ep), "terms_needed": terms_needed(ep),
            "terms_ok": terms_ok(ep), "endpoint": ep}


def comfy_url() -> str:
    return comfy()["url"]


def free_local_comfy(timeout=15) -> bool:
    """Ask the local ComfyUI to unload models so this process can use the GPU. A remote server is left alone."""
    info = comfy()
    if not info["local"]:
        return False
    req = urllib.request.Request(info["url"] + "/free", method="POST",
                                 data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=timeout).read()
        return True
    except OSError:
        return False


# ---- probes and problems --------------------------------------------------------------------

def _probe_cache(home):
    return Path(home) / "data/artpipe/cache/config_probe.json"


def probe(ep, *, home=None, timeout=None, fresh=False, live=False) -> dict:
    """One cheap request (`GET /v1/models` or `/system_stats`), cached for PROBE_TTL seconds."""
    h = _home(home)
    ident = hashlib.sha256(json.dumps([ep.get("type"), ep.get("url"), ep.get("model"),
                                       key_state(ep)]).encode()).hexdigest()[:16]
    cache_file = _probe_cache(h)
    try:
        cache = json.loads(cache_file.read_text())
    except (OSError, ValueError):
        cache = {}
    hit = cache.get(ident)
    if hit and not live and not fresh and time.time() - hit.get("at", 0) < PROBE_TTL:
        return hit["result"]
    path = "/models" if ep["type"] == "openai" else "/system_stats"
    headers = {"Accept": "application/json"}
    try:
        key = read_key(ep)
    except ConfigProblem:
        key = ""
    if key:
        headers["Authorization"] = "Bearer " + key
    started = time.monotonic()
    try:
        with urllib.request.urlopen(urllib.request.Request(ep["url"].rstrip("/") + path, headers=headers),
                                    timeout=timeout or PROBE_TIMEOUT) as resp:
            body = json.loads(resp.read(4_000_000))
        result = {"reachable": True, "ms": round((time.monotonic() - started) * 1000)}
        if ep["type"] == "openai":
            rows = body.get("data") if isinstance(body, dict) else None
            result["models"] = sorted(str(r.get("id")) for r in rows if isinstance(r, dict))[:50] if isinstance(rows, list) else None
        else:
            system = body.get("system", {}) if isinstance(body, dict) else {}
            result["version"] = system.get("comfyui_version")
            result["devices"] = [d.get("name") for d in body.get("devices", []) if isinstance(d, dict)]
            if live:
                result["stats"] = body
    except urllib.error.HTTPError as exc:
        result = {"reachable": exc.code not in (502, 503, 504), "status": exc.code,
                  "auth_failed": exc.code in (401, 403)}
    except (OSError, ValueError) as exc:
        result = {"reachable": False, "error": type(exc).__name__ if not str(exc) else redact(str(exc), key)[:160]}
        if isinstance(getattr(exc, "reason", exc), TimeoutError):
            result["timed_out"] = True
    if live:
        return result
    cache[ident] = {"at": time.time(), "result": result}
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cache))
        tmp.replace(cache_file)
    except OSError:
        pass
    return result


def problems(cfg: Config, *, network=True, devices=None, home=None, fresh=False, probe_comfy=True,
             probe_endpoint=None, roles=ROLES) -> list[dict]:
    """Every configuration problem with a fix hint. `devices` is the detected device list, if known.

    `probe_comfy=False` leaves the ComfyUI request to a caller that already makes it (doctor)."""
    out = []
    for row in cfg.unknown:
        out.append({"code": "setting_unknown", "key": row["key"], "fact": f"{row['key']} in {row['from']} is not a setting",
                    "fix": f"remove it (./art config --unset {row['key']}{_proj_flag(row['from'])})"})
    for row in cfg.invalid:
        out.append({"code": "setting_invalid", "key": row["key"], "fact": f"{row['key']} from {row['from']} {row['error']}",
                    "fix": "./art config --explain " + row["key"] if spec(row["key"]) else "fix the file or variable"})
    used = {}
    for role in roles:
        try:
            ep = resolve(role, cfg)
        except ConfigProblem as exc:
            if exc.code != "role_unset":
                out.append(exc.as_dict())
            continue
        used.setdefault(ep["name"], (ep, role))
    # Invalid settings on an unrelated endpoint cannot stop this job.
    if roles is not ROLES:
        relevant = {cfg.role(r)[0] for r in roles}
        out = [row for row in out if not (
            (row["key"].startswith("roles.") and row["key"].split(".")[1] not in roles) or
            (row["key"].startswith("endpoints.") and row["key"].split(".")[1] not in relevant))]
    for name, (ep, role) in sorted(used.items()):
        if ep["type"] == "local":
            continue
        try:
            read_key(ep)
        except ConfigProblem as exc:
            out.append(exc.as_dict())
        if not on_host(ep):
            if not ep.get("location"):
                out.append({"code": "location_undeclared", "key": f"endpoints.{name}.location",
                            "fact": f"{name}{' at ' + _host(ep['url']) if ep.get('url') else ''} has no declared location; an address "
                                    "(even loopback, through a tunnel) does not say where a service runs",
                            "fix": f"./art config --set endpoints.{name}.location=local|self-hosted|third-party"})
            try:
                require_terms(ep)
            except ConfigProblem as exc:
                out.append(exc.as_dict())
        if ep["type"] == "comfy":
            info = comfy(cfg)
            if not info["local"]:
                out.append({"code": "comfy_unmanaged", "key": f"endpoints.{name}.url", "severity": "fact",
                            "fact": f"{info['url']} is not the local managed server: ./art comfy cannot start, stop or "
                                    "change it, and weight hashes there cannot be checked",
                            "fix": "none needed; keep that server's nodes and models matching comfyui.lock.json"})
        if network and ep["type"] in ("openai", "comfy") and (probe_comfy or ep["type"] != "comfy"):
            res = (probe_endpoint(ep) if probe_endpoint else
                   probe(ep, home=home or cfg.home, fresh=fresh))
            if res is None:  # doctor skipped an endpoint without terms
                continue
            if res.get("timed_out"):
                code = "comfyui_busy" if ep["type"] == "comfy" else "endpoint_probe_timeout"
                out.append({"code": code, "key": f"endpoints.{name}.url", "severity": "fact",
                            "fact": f"{ep['url']} did not answer within the probe budget"})
            elif not res.get("reachable"):
                target_home = Path(home or cfg.home) if (home or cfg.home) else None
                comfy_local = name == "comfy" and comfy(cfg)["local"]
                if comfy_local and target_home is not None and not (target_home / "comfyui/main.py").is_file():
                    fix = f"ComfyUI is not installed here; run ./art setup --tools --stage comfy, or fix endpoints.{name}.url"
                else:
                    fix = (f"start the service or fix endpoints.{name}.url" +
                           ("; ./art comfy start for the local server" if name == "comfy" else ""))
                out.append({"code": "endpoint_unreachable", "key": f"endpoints.{name}.url",
                            "fact": f"{ep['url']} did not answer ({res.get('error') or res.get('status')})",
                            "fix": fix})
            elif res.get("auth_failed"):
                out.append({"code": "key_rejected", "key": f"endpoints.{name}.key",
                            "fact": f"{ep['url']} refused the key (HTTP {res['status']})",
                            "fix": f"check the key referenced by endpoints.{name}.key"})
            elif res.get("status"):
                out.append({"code": "endpoint_error", "key": f"endpoints.{name}.url",
                            "fact": f"{ep['url']} answered HTTP {res['status']}",
                            "fix": "check the service, its URL path (an openai URL ends in /v1) and its logs"})
            elif ep["type"] == "openai" and res.get("models") is not None and ep.get("model") not in res["models"]:
                out.append({"code": "model_not_served", "key": f"endpoints.{name}.model",
                            "fact": f"{ep['url']} serves {res['models'][:8]}, not {ep.get('model')!r}",
                            "fix": f"./art config --set endpoints.{name}.model=NAME"})
    if devices is not None:
        import host_info
        res = host_info.resolve_device(devices, cfg.get("gpu_device"))
        if not res.get("ok"):
            out.append({"code": res.get("code", "device_problem"), "key": "gpu_device", "fact": res.get("error"),
                        "fix": (res.get("fix_cmd") or "").replace("./art setup --set", "./art config --set")
                        .replace(" --by caller", "")})
        if small := cfg.get("small_gpu_device"):
            sres = host_info.resolve_device(devices, small)
            if not sres.get("ok"):
                out.append({"code": sres.get("code", "device_problem"), "key": "small_gpu_device", "fact": sres.get("error"),
                            "fix": (sres.get("fix_cmd") or "").replace("./art setup --set gpu_device=", "./art config --set small_gpu_device=")
                            .replace(" --by caller", "")})
    ext = cfg.get("extensions") or os.environ.get("ARTPIPE_EXTENSIONS")
    if ext and not extensions_dir(cfg.home, None, {"extensions": cfg.get("extensions")}).is_dir():
        out.append({"code": "extensions_missing", "key": "extensions", "fact": f"extension folder {ext} does not exist",
                    "fix": "create it or unset ARTPIPE_EXTENSIONS / extensions"})
    if cfg.project and "project" in cfg.files and not Path(cfg.files["project"]).is_file():
        out.append({"code": "project_missing", "key": "project", "severity": "fact",
                    "fact": f"project {cfg.project} has no config.json yet; install settings apply",
                    "fix": f"./art config --project {cfg.project} --set KEY=VALUE"})
    from user_extensions import SCHEMAS, inventory
    for group in SCHEMAS:
        _, issues = inventory(group, cfg)
        out.extend(p for p in issues if p not in out)
    from model_records import extension_components
    out.extend(extension_components(cfg.home, cfg=cfg)[1])
    return out


def _proj_flag(layer):
    return f" --project {layer.split(':', 1)[1]}" if layer.startswith("project:") else ""


def record(cfg: Config | None = None) -> dict:
    """The effective configuration for a run manifest: roles, used endpoints (no keys), device, project."""
    cfg = cfg or load()
    roles = {r: cfg.role(r)[0] for r in ROLES}
    endpoints = {}
    for name in sorted({v for v in roles.values() if v and v != "local"}):
        ep = cfg.endpoint(name)
        if ep:
            endpoints[name] = {k: ep[k] for k in ("type", "url", "model", "location", "shared_files") if k in ep}
    out = {"roles": roles, "endpoints": endpoints, "gpu_device": cfg.get("gpu_device"), "project": cfg.project}
    if small := cfg.get("small_gpu_device"):
        out["small_gpu_device"] = small
    overrides = {k: v for k, v in cfg.values.items() if k.startswith(("defaults.", "limits."))}
    if overrides:
        out["overrides"] = overrides
    out["sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:16]
    return out


# ---- writing --------------------------------------------------------------------------------

def _write_doc(path: Path, doc: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def migrate(doc: dict) -> dict:
    """artpipe.setup/1 (or the oldest flat form) to /2 in memory; answers keep their /1 shape."""
    settings = doc.get("settings")
    settings = dict(settings) if isinstance(settings, dict) else {}
    answers = doc.get("answers")
    answers = dict(answers) if isinstance(answers, dict) else {k: {"value": doc[k]} for k in ANSWER_KEYS if k in doc}
    for key in ANSWER_KEYS:
        if key in settings:
            answers.setdefault(key, {"value": settings.pop(key)})
    doc = {"schema": SCHEMA, "answers": answers, "settings": settings, "by": doc.get("by", {})}
    return doc


def store(pairs=(), unset=(), *, project=None, home=None, by="caller", env=None) -> dict:
    """Write `key=value` pairs (and remove `unset` keys) to the install or a project file."""
    from render_lock import file_lock

    env = os.environ if env is None else env
    h = _home(home)
    if project:
        install = _doc_values(_read_doc(install_path(h if home is not None else None)))
        path = project_path(project, h, env, install)
    else:
        path = install_path(h if home is not None else None)
    with file_lock(path.with_suffix(".lock"), track=False):
        return _store(path, h, pairs, unset, project=project, home=home, by=by, env=env)


def _store(path, h, pairs, unset, *, project, home, by, env):
    doc = migrate(_read_doc(path))
    stamp = _now()
    parsed = []
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"Expected key=value, got {pair!r}")
        if project and key in INSTALL_ONLY:
            raise ValueError(f"{key} is set for the whole install; set it without --project")
        parsed.append((key, parse(key, raw.strip())))
    if by != "user" and any(k.endswith(".terms.accepted_by") for k, _ in parsed):
        raise ValueError("terms.accepted_by records your user's acceptance: ask your user, then pass --by user")
    if by != "user" and any(re.fullmatch(r"endpoints\.[^.]+\.operator(_at|_host)?", k) for k, _ in parsed):
        raise ValueError("operator records who runs the endpoint, which only your user knows: ask your user, "
                         "then pass --by user")
    for key, _ in parsed:
        if re.fullmatch(r"endpoints\.[^.]+\.metered_(by|at|host)", key):
            raise ValueError(f"{key} is set automatically when recording metered")
        if re.fullmatch(r"endpoints\.[^.]+\.metered", key) and by not in ("caller", "user"):
            raise ValueError("metered requires --by caller or --by user")
    for key in unset:
        if spec(key) is None and key not in _doc_values(doc):
            raise ValueError(f"Unknown setting {key!r}")
    current = load(h if home is not None else None, project=project, env=env)
    pending = dict(parsed)
    for key in pending:
        if match := re.fullmatch(r"endpoints\.([^.]+)\.(operator|metered)", key):
            name, field = match.groups()
            url_key = f"endpoints.{name}.url"
            url = (current.endpoint(name) or {}).get("url")
            if not current.origin.get(url_key, "").startswith("env:"):
                url = pending.get(url_key, url)
            host = _host(url)
            if not host:
                if name == "env":
                    raise ValueError(f"Set ARTPIPE_VLM_URL before recording endpoints.env.{field} "
                                     "(ARTPIPE_VLM_MODEL is also needed to activate the env endpoint)")
                raise ValueError(f"Set {url_key} before recording its {field}")
            for extra, value in ((f"{key}_at", stamp), (f"{key}_host", host)):
                if extra not in pending:
                    parsed.append((extra, value))
            if field == "metered":
                parsed.append((f"{key}_by", by))
        if key.endswith(".terms.accepted_by"):
            name = key.split(".")[1]
            url = dict(current.values, **dict(parsed)).get(f"endpoints.{name}.url")
            ep_now = current.endpoint(name) or {}
            url = url or ep_now.get("url")
            host = _host(url)
            if not host:
                raise ValueError(f"Set endpoints.{name}.url before recording acceptance of its terms")
            parsed_keys = [k for k, _ in parsed]
            if f"endpoints.{name}.terms.at" not in parsed_keys:
                parsed.append((f"endpoints.{name}.terms.at", stamp))
            if host and f"endpoints.{name}.terms.host" not in parsed_keys:
                parsed.append((f"endpoints.{name}.terms.host", host))
    for key, val in parsed:
        _put(doc, key, val, by, stamp)
    for key in unset:
        _drop(doc, key)
        if re.fullmatch(r"endpoints\.[^.]+\.metered", key):
            for suffix in ("by", "at", "host"):
                _drop(doc, f"{key}_{suffix}")
    _write_doc(path, doc)
    return {"ok": True, "file": _label(path, h), "written": [k for k, _ in parsed], "removed": list(unset)}


def _put(doc, key, val, by, stamp):
    if key in ANSWER_KEYS:
        doc["answers"][key] = {"value": val, "by": by, "at": stamp}
        return
    cur = doc["settings"]
    parts = key.split(".")
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = cur[part] = {}
        cur = nxt
    cur[parts[-1]] = val
    doc["by"][key] = {"by": by, "at": stamp}


def _drop(doc, key):
    doc["answers"].pop(key, None)
    doc["by"].pop(key, None)
    for k in [k for k in doc["by"] if k.startswith(key + ".")]:
        doc["by"].pop(k)
    parts = key.split(".")
    stack, cur = [], doc["settings"]
    for part in parts[:-1]:
        if not isinstance(cur.get(part), dict):
            return
        stack.append((cur, part))
        cur = cur[part]
    cur.pop(parts[-1], None)
    while stack and not cur:
        parent, part = stack.pop()
        parent.pop(part, None)
        cur = parent


def _label(path, home):
    path = Path(path)
    for base in (Path(home), Path(__file__).resolve().parents[2]):
        if path.is_relative_to(base):
            return path.relative_to(base).as_posix()
    return str(path)


# ---- reports --------------------------------------------------------------------------------

def summary(cfg: Config, *, full=False) -> dict:
    """Non-default settings with origins, roles and endpoints (keys described, never shown)."""
    settings = {}
    for key in sorted(cfg.values):
        if key.startswith(("roles.", "endpoints.")):
            continue
        if cfg.origin.get(key) != "default" or full and key not in UNLISTED:
            settings[key] = {"value": cfg.values[key], "from": cfg.origin[key]}
    roles, roles_from = {}, {}
    for role in ROLES:
        ref, origin = cfg.role(role)
        roles[role] = ref
        if full or origin != "default":
            roles_from[role] = origin
    endpoints = {}
    for name in cfg.endpoint_names():
        ep = cfg.endpoint(name)
        if name == "local" or (name == "comfy" and not full and not any(k.startswith("endpoints.comfy.") for k in cfg.values)):
            continue
        row = {k: ep[k] for k in ("type", "url", "model", "location", "shared_files") if k in ep}
        row["operator"] = operator(ep)
        row.update(metering(ep))
        row["terms_needed"] = terms_needed(ep)
        if ep.get("type") != "comfy" or ep.get("key"):
            row["key"] = key_state(ep)
        row["terms"] = ("not needed (on this host)" if on_host(ep) else "not needed (operator self)" if row["operator"] == "self"
                        else "not needed (unmetered)" if row["metered"] is False
                        else "accepted" if terms_ok(ep) else "unrecorded")
        froms = sorted({cfg.origin[k] for k in cfg.values if k.startswith(f"endpoints.{name}.")})
        if froms:
            row["from"] = froms[0] if len(froms) == 1 else froms
        endpoints[name] = row
    return {"settings": settings, "roles": roles, **({"roles_from": roles_from} if roles_from else {}),
            "endpoints": endpoints}


def explain(key: str, cfg: Config | None = None) -> dict:
    cfg = cfg or load()
    if key.startswith("roles.") and key.split(".", 1)[1] in ROLES:
        role = key.split(".", 1)[1]
        ref, origin = cfg.role(role)
        info = ROLES[role]
        return {"ok": True, "key": key, "help": info["help"], "endpoint_types": list(info["types"]),
                "default": info["default"], **({"inherits": info["inherit"]} if info.get("inherit") else {}),
                "value": ref, "from": origin, "endpoints": [n for n in cfg.endpoint_names()
                                                           if (cfg.endpoint(n) or {}).get("type") in info["types"]],
                "set": f"./art config --set {key}=NAME"}
    row = spec(key)
    if row is None:
        raise ValueError(f"Unknown setting {key!r}; ./art config --full lists the keys")
    out = {"ok": True, "key": key, "help": row[4], "schema": row[2], "default": row[3],
           "value": cfg.get(key), "from": cfg.origin.get(key, "unset"),
           "env": [var for var, k in ENV if k == key] or None,
           "install_only": key in INSTALL_ONLY, "set": f"./art config --set {key}=VALUE"}
    choices = getattr(row[1], "choices", None)
    if choices:
        out["choices"] = list(choices)
    return {k: v for k, v in out.items() if v not in (None, False)}


def keys() -> list[dict]:
    rows = [{"key": r[0], "help": r[4], **({"default": r[3]} if r[3] is not None else {}),
             **({"env": [v for v, k in ENV if k == r[0]]} if any(k == r[0] for _, k in ENV) else {})}
            for r in KEYS if r[0] not in UNLISTED]
    rows.append({"key": "roles: " + ", ".join(ROLES), "help": "each names an endpoint; ./art config --explain roles.ROLE"})
    return rows


def json_schema() -> dict:
    """JSON Schema (2020-12) for the install file and project files, for offline validation of edits."""
    def node(rows):
        props = {}
        for pat, schema in rows:
            head, _, rest = pat.partition(".")
            if rest:
                props.setdefault(head, []).append((rest, schema))
            else:
                props[head] = schema
        out = {"type": "object", "additionalProperties": False, "properties": {}}
        for k, v in props.items():
            if k == "*":
                out["propertyNames"] = {"pattern": NAME.pattern.join("^$")}
                out["additionalProperties"] = node(v) if isinstance(v, list) else v
                out.pop("properties")
                return out
            out["properties"][k] = node(v) if isinstance(v, list) else v
        return out

    rows = [(r[0], r[2]) for r in KEYS if r[0] not in ANSWER_KEYS and not r[0].startswith("roles.")]
    settings = node(rows)
    settings["properties"]["roles"] = {"type": "object", "additionalProperties": False,
                                       "properties": {r: {"type": ["string", "null"]} for r in ROLES}}
    settings["properties"]["endpoints"]["propertyNames"] = {"pattern": "^(?!local$)" + NAME.pattern + "$"}
    answers = {"type": "object", "additionalProperties": False, "properties": {
        r[0]: {"oneOf": [r[2], {"type": "object", "required": ["value"], "properties": {
            "value": r[2], "by": {"type": "string"}, "at": {"type": "string"},
            "pending_owner_confirmation": {"type": "boolean"}}}]}
        for r in KEYS if r[0] in ANSWER_KEYS}}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": SCHEMA,
            "title": "Artpipe settings (data/artpipe/setup.json and EXTENSIONS/projects/NAME/config.json)",
            "description": "Project files may not set " + ", ".join(sorted(INSTALL_ONLY)) + ". Keys are referenced, never stored.",
            "type": "object", "additionalProperties": False,
            "properties": {"schema": {"enum": [SCHEMA, *OLD_SCHEMAS]}, "answers": answers, "settings": settings,
                           "by": {"type": "object", "additionalProperties": {"type": "object"}}}}


def validate(doc, schema=None, path="$") -> list[str]:
    """A small validator for the subset of JSON Schema that json_schema() uses (no dependencies)."""
    schema = json_schema() if schema is None else schema
    errs = []
    types = schema.get("type")
    if types is not None:
        tl = types if isinstance(types, list) else [types]
        pytypes = {"object": dict, "string": str, "integer": int, "number": (int, float), "boolean": bool,
                   "null": type(None)}
        ok = any(isinstance(doc, pytypes[t]) and not (t in ("integer", "number") and isinstance(doc, bool)) for t in tl)
        if not ok:
            return [f"{path}: expected {'/'.join(tl)}"]
    if "const" in schema and doc != schema["const"]:
        errs.append(f"{path}: must be {schema['const']!r}")
    if "enum" in schema and doc not in schema["enum"]:
        errs.append(f"{path}: must be one of {schema['enum']}")
    if isinstance(doc, (int, float)) and not isinstance(doc, bool) and "minimum" in schema and doc < schema["minimum"]:
        errs.append(f"{path}: below {schema['minimum']}")
    if isinstance(doc, str):
        if "minLength" in schema and len(doc) < schema["minLength"]:
            errs.append(f"{path}: empty")
        if "pattern" in schema and not re.search(schema["pattern"], doc):
            errs.append(f"{path}: does not match {schema['pattern']}")
    if "oneOf" in schema:
        if sum(not validate(doc, s, path) for s in schema["oneOf"]) != 1:
            errs.append(f"{path}: matches none of the allowed forms")
    if isinstance(doc, dict):
        for req in schema.get("required", ()):
            if req not in doc:
                errs.append(f"{path}: missing {req}")
        props = schema.get("properties", {})
        names = schema.get("propertyNames")
        extra = schema.get("additionalProperties", True)
        for k, v in doc.items():
            if names and not re.search(names["pattern"], k):
                errs.append(f"{path}.{k}: invalid name")
                continue
            if k in props:
                errs.extend(validate(v, props[k], f"{path}.{k}"))
            elif extra is False:
                errs.append(f"{path}.{k}: unknown key")
            elif isinstance(extra, dict):
                errs.extend(validate(v, extra, f"{path}.{k}"))
    return errs


# ---- CLI ------------------------------------------------------------------------------------

def facts(cfg: Config, hardware=None, *, network=True, probe_endpoint=None) -> dict:
    """Detected facts beside the settings: files, ComfyUI, devices, disk. `hardware(stats)` is main.hardware_info."""
    import shutil
    h = cfg.home
    info = comfy(cfg)
    out = {"home": str(h), "settings_file": _label(cfg.files.get("install", ""), h)}
    if cfg.project:
        out["project"] = {"name": cfg.project, "file": _label(cfg.files["project"], h),
                          "exists": Path(cfg.files["project"]).is_file()}
    ext = extensions_dir(h, None, {"extensions": cfg.get("extensions")})
    out["extensions"] = {"path": _label(ext, h), "exists": ext.is_dir()}
    c = {"url": info["url"], "managed": info["local"], "shared_files": info["shared_files"]}
    stats = None
    if network and info["problem"] is None:
        res = (probe_endpoint(info["endpoint"]) if probe_endpoint else
               probe(info["endpoint"], home=h, live=True))
        c["reachable"] = bool(res.get("reachable"))
        if res.get("timed_out"):
            c["probe"] = "comfyui_busy"
        if res.get("version"):
            c["version"] = res["version"]
        if not info["local"] and res.get("devices"):
            c["devices"] = res["devices"]   # the remote server's, not this machine's
        if info["local"]:
            stats = res.get("stats")
    out["comfy"] = c
    if hardware is not None:
        hw = hardware(stats)
        if hw.get("hardware_probe"):
            out["hardware_probe"] = hw["hardware_probe"]
        out["devices"] = [{k: d.get(k) for k in ("id", "name", "vram_mib") if d.get(k) is not None}
                          for d in hw.get("devices", []) if d.get("type") != "cpu"] or ["cpu"]
        out["_device_rows"] = hw.get("devices", [])
    try:
        out["free_gb"] = round(shutil.disk_usage(h).free / 1e9)
    except OSError:
        pass
    return out


def endpoint_probes(cfg, budget, *, include_comfy=True, roles=ROLES):
    """Start independent probes together and reuse their responses within the command."""
    from diagnostics import SECONDS

    pending, results, by_name = {}, {}, {}
    types = {"openai", "comfy"} if include_comfy else {"openai"}
    for role in roles:
        try:
            ep = resolve(role, cfg)
            if ep["type"] not in types or ep["name"] in by_name or (not include_comfy and not terms_ok(ep)):
                continue
        except ConfigProblem:
            continue
        # Only the request URL and credential affect this GET, not the role or selected model.
        try:
            key = read_key(ep)
        except ConfigProblem:
            key = ""  # probe uses anonymous access in this case and problems reports the bad key
        identity = (ep["type"], ep["url"].rstrip("/"), hashlib.sha256(key.encode()).digest())
        by_name[ep["name"]] = identity
        if identity not in pending:
            pending[identity] = budget.start(probe, ep, home=cfg.home, timeout=SECONDS, live=True)

    def endpoint(ep):
        identity = by_name.get(ep["name"])
        if identity is None:
            return None
        if identity not in results:
            try:
                results[identity] = pending[identity]()
            except TimeoutError:
                results[identity] = {"reachable": False, "timed_out": True}
        return results[identity]

    return endpoint


def command(args, hardware=None) -> dict:
    """`./art config [--set K=V ...] [--unset K ...] [--project NAME] [--explain K] [--full] [--json-schema] [--offline]`."""
    project = getattr(args, "project", None)
    if getattr(args, "json_schema", False):
        return {"ok": True, "schema": json_schema()}
    if args.set or args.unset:
        written = store(args.set or (), args.unset or (), project=project, by=args.by)
        cfg = load(project=project)
        return {**written, "problems": problems(cfg, network=False)}
    cfg = load(project=project)
    if args.explain:
        return explain(args.explain, cfg)
    network = not args.offline
    from diagnostics import Budget
    endpoint = endpoint_probes(cfg, Budget()) if network else None
    f = facts(cfg, hardware, network=network, probe_endpoint=endpoint)
    rows = f.pop("_device_rows", None)
    probs = problems(cfg, network=network, devices=rows, probe_endpoint=endpoint)
    out = {"ok": not [p for p in probs if p.get("severity") != "fact"], "facts": f, **summary(cfg, full=args.full),
           "problems": probs}
    if args.full:
        out["keys"] = keys()
    out["next"] = "./art config --set KEY=VALUE | --unset KEY | --explain KEY | --full | --json-schema"
    return out


def add_parser(sub):
    p = sub.add_parser("config", help="detected facts, current settings and problems; --set to change")
    p.add_argument("--set", nargs="+", action="extend", metavar="KEY=VALUE", help="store settings (install file, or --project)")
    p.add_argument("--unset", nargs="+", action="extend", metavar="KEY", help="remove settings from the same file")
    p.add_argument("--project", help="read or write EXTENSIONS/projects/NAME/config.json (default ARTPIPE_PROJECT)")
    p.add_argument("--explain", metavar="KEY", help="help, type, default and current value of one key")
    p.add_argument("--full", action="store_true", help="every key with its value and origin")
    p.add_argument("--json-schema", action="store_true", help="JSON Schema for the settings files")
    p.add_argument("--offline", action="store_true", help="skip endpoint and ComfyUI requests")
    p.add_argument("--by", default="caller", help="who chose the values: user, or caller when the agent chose")
    return p
