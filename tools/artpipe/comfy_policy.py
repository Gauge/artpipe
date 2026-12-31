"""Classify ComfyUI core and custom node changes against the managed-change policy.

Automatic: pinned commits from the ComfyUI registry, core or local project repositories under
permissive or GPL-family licences (AGPL recorded), with no install-time network or system changes,
no runtime contact with unknown hosts and no changes to installed packages.
Owner approval: everything else. Callers pass approval explicitly; nothing here grants it.
"""
import ast
import json
from pathlib import Path
import re
import tomllib
from urllib.parse import urlsplit
import warnings

LICENSE_FILES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst", "LICENCE", "LICENCE.txt",
                 "LICENCE.md", "COPYING", "COPYING.txt", "COPYING.md")
# Order matters: specific families before the general ones they mention.
TEXT_RULES = (
    ("noncommercial", "CC-BY-NC", r"attribution[- ]non-?commercial|creativecommons\.org/licenses/by-nc"),
    ("noncommercial", "NonCommercial", r"\bnon-?commercial\s+(?:use|purposes?)\s+only|research\s+(?:use|purposes?)\s+only"
                                         r"|not\s+(?:be\s+)?used\s+for\s+(?:any\s+)?commercial"),
    ("agpl", "AGPL-3.0", r"gnu\s+affero\s+general\s+public\s+license"),
    ("copyleft", "LGPL-3.0", r"gnu\s+lesser\s+general\s+public\s+license\s+version\s+3"),
    ("copyleft", "LGPL-2.1", r"gnu\s+lesser\s+general\s+public\s+license|gnu\s+library\s+general"),
    ("copyleft", "GPL-3.0", r"gnu\s+general\s+public\s+license\s+version\s+3|gpl-3\.0"),
    ("copyleft", "GPL-2.0", r"gnu\s+general\s+public\s+license\s+version\s+2|gpl-2\.0"),
    ("copyleft", "MPL-2.0", r"mozilla\s+public\s+license(?:,)?\s+v(?:ersion)?\.?\s*2\.0"),
    ("permissive", "Apache-2.0", r"apache\s+license,?\s+version\s+2\.0|apache-2\.0"),
    ("permissive", "MIT", r"permission\s+is\s+hereby\s+granted,\s+free\s+of\s+charge"),
    ("permissive", "BSD-3-Clause", r"neither\s+the\s+name\s+of\s+.{0,120}\s+nor\s+the\s+names\s+of\s+its"),
    ("permissive", "BSD-2-Clause", r"redistribution\s+and\s+use\s+in\s+source\s+and\s+binary\s+forms"),
    ("permissive", "ISC", r"permission\s+to\s+use,\s+copy,\s+modify,\s+and/?or\s+distribute\s+this\s+software"),
    ("permissive", "Unlicense", r"this\s+is\s+free\s+and\s+unencumbered\s+software"),
    ("permissive", "CC0-1.0", r"cc0\s+1\.0\s+universal"),
)
SPDX = {
    "mit": "MIT", "apache-2.0": "Apache-2.0", "apache 2.0": "Apache-2.0", "apache": "Apache-2.0",
    "bsd": "BSD-3-Clause", "bsd-2-clause": "BSD-2-Clause", "bsd-3-clause": "BSD-3-Clause", "isc": "ISC",
    "unlicense": "Unlicense", "cc0-1.0": "CC0-1.0", "zlib": "Zlib", "mpl-2.0": "MPL-2.0",
    "gpl-2.0": "GPL-2.0", "gpl-2.0-only": "GPL-2.0", "gpl-2.0-or-later": "GPL-2.0", "gpl-3.0": "GPL-3.0",
    "gpl-3.0-only": "GPL-3.0", "gpl-3.0-or-later": "GPL-3.0", "gplv3": "GPL-3.0", "gpl v3": "GPL-3.0",
    "gpl": "GPL-3.0", "lgpl-2.1": "LGPL-2.1", "lgpl-3.0": "LGPL-3.0", "agpl-3.0": "AGPL-3.0",
    "agpl-3.0-only": "AGPL-3.0", "agpl-3.0-or-later": "AGPL-3.0", "agplv3": "AGPL-3.0",
}
CLASSES = {"MIT": "permissive", "Apache-2.0": "permissive", "BSD-2-Clause": "permissive",
           "BSD-3-Clause": "permissive", "ISC": "permissive", "Unlicense": "permissive",
           "CC0-1.0": "permissive", "Zlib": "permissive", "MPL-2.0": "copyleft", "GPL-2.0": "copyleft",
           "GPL-3.0": "copyleft", "LGPL-2.1": "copyleft", "LGPL-3.0": "copyleft", "AGPL-3.0": "agpl"}
AUTOMATIC = {"permissive", "copyleft", "agpl"}

# Hosts that ComfyUI and established nodes use for pinned downloads. The servers run with
# --offline and HF_HUB_OFFLINE, so these are recorded but never contacted by Artpipe renders.
KNOWN_HOSTS = {"github.com", "raw.githubusercontent.com", "objects.githubusercontent.com",
               "huggingface.co", "hf.co", "cdn-lfs.huggingface.co", "pypi.org", "files.pythonhosted.org",
               "download.pytorch.org", "registry.comfy.org", "api.comfy.org", "comfy.org",
               "127.0.0.1", "localhost", "0.0.0.0", "example.com", "www.w3.org"}
NETWORK = re.compile(r"\b(?:urllib\.request|urlopen|requests\.(?:get|post|put|head|request|Session)"
                     r"|httpx\.|aiohttp\.ClientSession|http\.client|socket\.create_connection"
                     r"|hf_hub_download|snapshot_download|torch\.hub\.(?:load|download)|download_url_to_file"
                     r"|urlretrieve|websocket)\b")
SYSTEM = re.compile(r"\b(?:apt-get|apt\s+install|yum\s+install|dnf\s+install|pacman\s+-S|brew\s+install"
                    r"|sudo|ldconfig|modprobe|systemctl|nvidia-smi\s+-[a-z]|choco\s+install)\b"
                    r"|['\"]/(?:etc|usr|opt|lib|bin|sbin)/")
INSTALLS = re.compile(r"\bpip['\"]?\s*,?\s*['\"]?install\b|\bpip\s+install\b|ensurepip|\bget-pip\b"
                      r"|\bmim\s+install\b|\bconda\s+install\b|\bgit\s+clone\b|['\"]clone['\"]")
URL = re.compile(r"https?://([A-Za-z0-9.-]+)")
INSTALL_SCRIPTS = ("install.py", "setup.py", "prestartup_script.py")
# Package changes the dry run never accepts automatically.
PROTECTED = re.compile(r"(?:torch|torchvision|torchaudio|triton|xformers|nvidia-.+|cuda-.+|jax|jaxlib"
                       r"|onnxruntime-gpu|tensorrt.*|flash[-_]attn|sageattention)")


def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def classify_license(repo):
    """Return {spdx, class, source}. Text matches outrank metadata, unknown never passes."""
    repo = Path(repo)
    for name in LICENSE_FILES:
        path = repo / name
        if path.is_file():
            text = re.sub(r"\s+", " ", path.read_text(encoding="utf-8", errors="replace")[:20000]).lower()
            for klass, spdx, pattern in TEXT_RULES:
                if re.search(pattern, text):
                    return {"spdx": spdx, "class": klass, "source": name}
            return {"spdx": "unknown", "class": "unknown", "source": name}
    project = repo / "pyproject.toml"
    if project.is_file():
        try:
            data = tomllib.loads(project.read_text(encoding="utf-8")).get("project", {})
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):
            data = {}
        value = data.get("license")
        if isinstance(value, dict):
            value = value.get("text")
        if isinstance(value, str) and value.strip():
            return classify_spdx(value, "pyproject.toml")
    return {"spdx": "unknown", "class": "unknown", "source": None}


def classify_spdx(value, source="declared"):
    text = value.strip()
    key = text.lower()
    if re.search(r"non-?commercial|research only|\bnc\b|cc-by-nc", key):
        return {"spdx": text, "class": "noncommercial", "source": source}
    spdx = SPDX.get(key) or next((v for k, v in SPDX.items() if key.startswith(k + " ")), None)
    if not spdx:
        for klass, name, pattern in TEXT_RULES:
            if re.search(pattern, key):
                return {"spdx": name, "class": klass, "source": source}
        return {"spdx": text[:80], "class": "unknown", "source": source}
    return {"spdx": spdx, "class": CLASSES[spdx], "source": source}


def catalog(core):
    """ComfyUI-Manager's registry snapshot shipped with the pinned Manager node (read-only)."""
    folder = Path(core) / "custom_nodes/ComfyUI-Manager"
    result = {"listed": {}, "nodes": {}}
    try:
        for item in json.loads((folder / "custom-node-list.json").read_text(encoding="utf-8"))["custom_nodes"]:
            for url in [item.get("reference"), *item.get("files", [])]:
                if isinstance(url, str) and url.startswith("https://"):
                    result["listed"][_repo_key(url)] = item.get("title") or item.get("id")
        mapping = json.loads((folder / "extension-node-map.json").read_text(encoding="utf-8"))
        for url, row in mapping.items():
            if isinstance(row, list) and row and isinstance(row[0], list):
                for cls in row[0]:
                    result["nodes"].setdefault(cls, url)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return result


def _repo_key(url):
    parts = urlsplit(url)
    return (parts.hostname or "").lower() + parts.path.lower().removesuffix(".git").rstrip("/")


def origin(url, root, registry):
    """registry, core or local are automatic. Unlisted repositories need approval."""
    parts = urlsplit(url)
    if parts.scheme in ("", "file"):
        path = Path(parts.path).resolve()
        return "local" if path.is_relative_to(Path(root).resolve()) else "unknown"
    key = _repo_key(url)
    if key.startswith(("github.com/comfyanonymous/", "github.com/comfy-org/")):
        return "core"  # ComfyUI's own organisation, including the Manager
    if key in registry.get("listed", {}):
        return "registry"
    return "unlisted"


def _sources(path):
    """Strip comments, keep code and literals. Unreadable files count as one finding."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".py":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)  # invalid escapes in third-party code
                tree = ast.parse(text)
        except SyntaxError:
            return text, set()
        hosts = {m.group(1).lower() for node in ast.walk(tree)
                 if isinstance(node, ast.Constant) and isinstance(node.value, str)
                 for m in URL.finditer(node.value)}
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        return code, hosts
    return text, {m.group(1).lower() for m in URL.finditer(text)}


def scan(repo, *, limit=4000):
    """Find install-time network or system changes and runtime contact with unknown hosts."""
    repo = Path(repo)
    findings, known = [], set()
    files = sorted(p for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts
                   and p.suffix in (".py", ".sh", ".bat", ".ps1"))[:limit]
    for path in files:
        rel = path.relative_to(repo).as_posix()
        if any(part in ("tests", "test", "examples", "docs") for part in path.relative_to(repo).parts[:-1]):
            continue
        code, hosts = _sources(path)
        install_time = path.name in INSTALL_SCRIPTS or path.suffix != ".py"
        network = bool(NETWORK.search(code)) or (path.suffix != ".py" and re.search(r"\b(?:curl|wget)\b", code))
        if SYSTEM.search(code):
            findings.append({"file": rel, "kind": "system_change",
                             "detail": SYSTEM.search(code).group(0).strip("'\"")[:60]})
        if INSTALLS.search(code):
            findings.append({"file": rel, "kind": "runtime_install" if not install_time else "install_script",
                             "detail": INSTALLS.search(code).group(0)[:60]})
        if network:
            unknown = sorted(h for h in hosts if h not in KNOWN_HOSTS and not h.endswith(".huggingface.co"))
            if install_time:
                findings.append({"file": rel, "kind": "install_network", "hosts": sorted(hosts)[:10]})
            elif unknown:
                findings.append({"file": rel, "kind": "unknown_host", "hosts": unknown[:10]})
            else:
                known.update(hosts)
    return {"files": len(files), "findings": findings[:40], "known_hosts": sorted(known)[:20]}


def requirement_flags(paths):
    """Requirements that bypass PyPI or skip pins need review regardless of the resolver."""
    flags = []
    for path in paths:
        if not Path(path).is_file():
            continue
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.split("#", 1)[0].strip()
            if re.match(r"--(?:extra-)?index-url|--find-links|-f\s", line) or re.search(r"\b(?:git|hg|svn)\+", line):
                flags.append({"file": Path(path).parent.name + "/" + Path(path).name, "line": line[:120]})
            elif re.match(r"-e\s|--editable", line):
                flags.append({"file": Path(path).parent.name + "/" + Path(path).name, "line": line[:120]})
    return flags


def parse_dry_run(text):
    """Parse uv's `Would install` listing into removed and added versions by package."""
    removed, added = {}, {}
    for line in text.splitlines():
        match = re.match(r"\s*([+-])\s+([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?==([^\s;]+)", line)
        if match:
            (added if match[1] == "+" else removed)[_norm(match[2])] = match[3]
    return removed, added


def _major(version):
    match = re.match(r"(\d+)", version or "")
    return int(match[1]) if match else None


def dependency_changes(removed, added, pinned):
    """New packages are automatic. Changing installed or protected packages needs approval."""
    pinned = {_norm(k): v for k, v in pinned.items()}
    rows, reasons = [], []
    for name in sorted(removed.keys() | added.keys()):
        old, new = removed.get(name, pinned.get(name)), added.get(name)
        row = {"package": name, "from": old, "to": new}
        if PROTECTED.fullmatch(name):
            row["blocked"] = "protected"
            reasons.append(f"{name} {old} -> {new} changes torch, CUDA or another protected runtime")
        elif name == "numpy" and old and new and _major(old) != _major(new):
            row["blocked"] = "numpy_major"
            reasons.append(f"numpy {old} -> {new} changes the major version")
        elif old is not None:
            row["blocked"] = "pinned"
            reasons.append(f"{name} {old} -> {new or 'removed'} changes a pinned package")
        rows.append(row)
    return rows, reasons


def freeze_pins(freeze):
    pins = {}
    for line in freeze.splitlines():
        match = re.match(r"([A-Za-z0-9_.-]+)==(\S+)", line.strip())
        if match:
            pins[_norm(match[1])] = match[2]
    return pins


def decide(changes, dependencies=None, flags=()):
    """Combine per-repository checks into one decision with every reason listed."""
    reasons = []
    for change in changes:
        name = change["name"]
        lic = change.get("license") or {}
        if lic.get("class") not in AUTOMATIC:
            label = {"noncommercial": "non-commercial or research-only", "unknown": "unknown"}.get(
                lic.get("class"), lic.get("class"))
            reasons.append(f"{name}: {label} licence ({lic.get('spdx')})")
        if change.get("origin") not in ("registry", "core", "local"):
            reasons.append(f"{name}: repository is not in the ComfyUI registry ({change.get('origin')})")
        for item in (change.get("scan") or {}).get("findings", []):
            detail = item.get("detail") or ", ".join(item.get("hosts", []))
            reasons.append(f"{name}: {item['kind'].replace('_', ' ')} in {item['file']} ({detail})")
    for flag in flags:
        reasons.append(f"requirement outside PyPI pins in {flag['file']}: {flag['line']}")
    if dependencies:
        reasons.extend(dependencies.get("reasons", []))
    notes = [f"{c['name']}: AGPL-3.0 recorded for local use" for c in changes
             if (c.get("license") or {}).get("class") == "agpl"]
    return {"decision": "approval" if reasons else "automatic", "reasons": reasons, "notes": notes}
