"""Shared local Civitai REST API cache (`data/artpipe/civitai/`).

Stores raw JSON API responses keyed deterministically by canonical endpoint and query
parameters, timestamped in UTC, using lock-free atomic `.tmp` writes so multiple workers
can read and populate the cache concurrently without SQLite lock contention on shared drives.

On-disk layout under `<runtime_home>/data/artpipe/civitai/` (untracked):
  responses/<resource>/<key[:2]>/<key>.json

Envelope schema (`artpipe.civitai_cache_entry/1`):
  {
    "schema": "artpipe.civitai_cache_entry/1",
    "key": "<64-char sha256 of 'GET <endpoint>?<query>'>",
    "endpoint": "/api/v1/images",
    "query": "baseModels=Illustrious&limit=100",
    "params": [["baseModels", "Illustrious"], ["limit", "100"]],
    "url": "https://civitai.com/api/v1/images?baseModels=Illustrious&limit=100",
    "fetched_at": "2026-12-18T08:17:00.123456Z",
    "fetched_epoch": 1797581820.123456,
    "status": 200,
    "response": { ... raw JSON payload ... }
  }

Authentication parameters (`token`, `api_key`, `apikey`) are stripped from cache keys
and stored URLs so credentials are never persisted to disk.

Content filtering is opt-in. Responses are stored as received and queries go out as given. With
`sfw_only=True` (or `./art config --set civitai_sfw=true`, or ARTPIPE_CIVITAI_SFW=1 when `sfw_only`
is left unset) queries are limited to SFW-rated entries and the stored responses drop the rest.
`is_sfw_image` reports the rating of one image as a fact.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import paths
from reply_text import redact

SCHEMA = "artpipe.civitai_cache_entry/1"
BASE_URL = "https://civitai.com"
USER_AGENT = "artpipe-civitai-cache/1.0"
_SECRET_PARAMS = frozenset({"token", "api_key", "apikey", "access_token", "authorization"})
_FORBIDDEN_NSFW_VALUES = frozenset({"true", "1", "soft", "mature", "x", "xxx"})
_RESOURCE_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
_RATE_LOCK = threading.Lock()
_LAST_FETCH_MONO = 0.0


def sfw_enabled(sfw_only: bool | None = None, *, home: str | Path | None = None) -> bool:
    """The caller's `sfw_only` when set, else the opt-in `civitai_sfw` setting (default off)."""
    if sfw_only is not None:
        return bool(sfw_only)
    try:
        import art_config
        return art_config.load(home).get("civitai_sfw") is True
    except Exception:
        return False


def is_sfw_image(item: Any) -> bool:
    """Return True iff an image object has SFW/None rating (`nsfwLevel <= 1`, `browsingLevel <= 1`, `nsfw != True`)."""
    if not isinstance(item, dict):
        return False
    nsfw = item.get("nsfw")
    if nsfw is True or (isinstance(nsfw, str) and nsfw.strip().lower() not in ("none", "false", "")):
        return False
    lvl = item.get("nsfwLevel")
    if isinstance(lvl, int) and not isinstance(lvl, bool) and lvl > 1:
        return False
    if isinstance(lvl, str) and lvl.strip().lower() not in ("none", "pg", "1", "false", ""):
        return False
    bl = item.get("browsingLevel")
    if isinstance(bl, int) and not isinstance(bl, bool) and bl > 1:
        return False
    return True


def scrub_nsfw(payload: Any) -> Any:
    """Opt-in filter: strip NSFW-rated models, versions and nested showcase images from a payload."""
    if not isinstance(payload, dict):
        return payload
    if payload.get("nsfw") is True:
        return {"id": payload.get("id"), "nsfw": True, "filtered_nsfw": True}
    out = dict(payload)
    if isinstance(out.get("items"), list):
        cleaned_items = []
        for item in out["items"]:
            if not isinstance(item, dict):
                cleaned_items.append(item)
                continue
            if item.get("nsfw") is True:
                continue
            # Image list items carry url/browsingLevel without modelVersions
            if ("browsingLevel" in item or ("url" in item and "modelVersions" not in item and "modelCount" not in item)):
                if not is_sfw_image(item):
                    continue
            cleaned_items.append(scrub_nsfw(item))
        out["items"] = cleaned_items
    if isinstance(out.get("images"), list):
        out["images"] = [im for im in out["images"] if is_sfw_image(im)]
    if isinstance(out.get("modelVersions"), list):
        out["modelVersions"] = [scrub_nsfw(v) if isinstance(v, dict) else v for v in out["modelVersions"]]
    if isinstance(out.get("model"), dict) and out["model"].get("nsfw") is True:
        return {"id": out.get("id"), "modelId": out.get("modelId"), "nsfw": True, "filtered_nsfw": True}
    return out


def _enforce_sfw_query(norm_ep: str, pairs: list[list[str]]) -> list[list[str]]:
    """Opt-in filter: reject NSFW-widening query params and make list endpoints ask for None/false."""
    has_nsfw = False
    for k, v in pairs:
        kl = k.lower()
        vl = v.strip().lower()
        if kl == "nsfw":
            has_nsfw = True
            if vl in _FORBIDDEN_NSFW_VALUES:
                raise ValueError(f"the SFW filter is on (got nsfw={v!r}); use nsfw=None or nsfw=false")
        elif kl in ("nsfwlevel", "browsinglevel"):
            if vl not in ("1", "none", "pg", "false"):
                raise ValueError(f"the SFW filter is on (got {k}={v!r}); use level 1")
    if not has_nsfw:
        if norm_ep == "/api/v1/images":
            pairs = sorted([*pairs, ["nsfw", "None"]], key=lambda pair: (pair[0], pair[1]))
        elif norm_ep == "/api/v1/models":
            pairs = sorted([*pairs, ["nsfw", "false"]], key=lambda pair: (pair[0], pair[1]))
    return pairs


def default_cache_dir(home: str | Path | None = None) -> Path:
    """Resolve the shared `data/artpipe/civitai` directory across canonical and staged checkouts."""
    if home is not None:
        return Path(home).resolve() / "data/artpipe/civitai"
    override = os.environ.get("ARTPIPE_CIVITAI_CACHE")
    if override:
        return Path(override).expanduser().resolve()
    for env_key in ("ARTPIPE_CANONICAL", "ARTPIPE_HOME"):
        val = os.environ.get(env_key)
        if val:
            cand = Path(val).expanduser().resolve()
            if (cand / "art.py").is_file() or env_key == "ARTPIPE_HOME":
                return cand / "data/artpipe/civitai"
    return paths.runtime_home / "data/artpipe/civitai"


def _normalize_endpoint(endpoint: str) -> tuple[str, list[tuple[str, str]]]:
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("endpoint must be a non-empty string")
    raw = endpoint.strip()
    extra_pairs: list[tuple[str, str]] = []
    if raw.startswith(("http://", "https://")):
        parsed = urllib.parse.urlsplit(raw)
        if parsed.hostname and parsed.hostname.lower() not in ("civitai.com", "www.civitai.com"):
            raise ValueError(f"Unsupported Civitai host: {parsed.hostname}")
        path = parsed.path
        if parsed.query:
            extra_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    else:
        path, _, q = raw.partition("?")
        if q:
            extra_pairs = urllib.parse.parse_qsl(q, keep_blank_values=True)
    path = "/" + path.lstrip("/")
    if not path.startswith("/api/"):
        path = "/api/v1/" + path.lstrip("/")
    # Collapse duplicate slashes and strip trailing slash (except root).
    path = re.sub(r"/+", "/", path)
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    if ".." in path.split("/"):
        raise ValueError(f"Unsafe endpoint path: {endpoint}")
    return path, extra_pairs


def _normalize_params(
    params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None,
    extra_pairs: Sequence[tuple[str, str]] = (),
) -> list[list[str]]:
    pairs: list[list[str]] = []
    for k, v in extra_pairs:
        if str(k).lower() not in _SECRET_PARAMS:
            pairs.append([str(k), str(v)])
    if params is not None:
        items = params.items() if isinstance(params, Mapping) else params
        for k, v in items:
            ks = str(k)
            if ks.lower() in _SECRET_PARAMS or v is None:
                continue
            if isinstance(v, (list, tuple, set, frozenset)):
                for item in v:
                    if item is not None:
                        pairs.append([ks, _scalar_str(item)])
            else:
                pairs.append([ks, _scalar_str(v)])
    pairs.sort(key=lambda pair: (pair[0], pair[1]))
    return pairs


def _scalar_str(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def make_key(
    endpoint: str,
    params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
) -> tuple[str, str, list[list[str]], str]:
    """Return `(sha256_key, normalized_endpoint, sorted_param_pairs, canonical_query)`."""
    norm_ep, extra_pairs = _normalize_endpoint(endpoint)
    pairs = _normalize_params(params, extra_pairs)
    query = urllib.parse.urlencode([(k, v) for k, v in pairs])
    canonical = f"GET {norm_ep}?{query}" if query else f"GET {norm_ep}"
    key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return key, norm_ep, pairs, query


def _resource_bucket(norm_endpoint: str) -> str:
    parts = [p for p in norm_endpoint.split("/") if p]
    if len(parts) >= 3 and parts[0] == "api" and parts[1].startswith("v"):
        seg = parts[2].lower()
        if _RESOURCE_RE.fullmatch(seg):
            return seg
    return "other"


def entry_path(
    endpoint: str,
    params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    *,
    cache_dir: str | Path | None = None,
) -> Path:
    """Deterministic file path for `(endpoint, params)` under `cache_dir`."""
    base = Path(cache_dir).resolve() if cache_dir is not None else default_cache_dir()
    key, norm_ep, _, _ = make_key(endpoint, params)
    bucket = _resource_bucket(norm_ep)
    return base / "responses" / bucket / key[:2] / f"{key}.json"


def _parse_iso_epoch(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    text = ts.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def read_entry(
    endpoint: str,
    params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    *,
    max_age_s: float | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Read a cached envelope, returning `None` on cache miss, corrupt JSON, or TTL expiry."""
    key, norm_ep, pairs, query = make_key(endpoint, params)
    path = entry_path(norm_ep, [(k, v) for k, v in pairs], cache_dir=cache_dir)
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or doc.get("key") != key:
        return None
    if doc.get("endpoint") != norm_ep or doc.get("query") != query:
        return None
    if max_age_s is not None:
        epoch = doc.get("fetched_epoch")
        if not isinstance(epoch, (int, float)):
            epoch = _parse_iso_epoch(doc.get("fetched_at"))
        if epoch is None or (time.time() - float(epoch)) > float(max_age_s):
            return None
    return doc


def get_cached(
    endpoint: str,
    params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    *,
    max_age_s: float | None = None,
    cache_dir: str | Path | None = None,
) -> Any | None:
    """Return the raw cached JSON `response` payload, or `None` on miss/expiry."""
    entry = read_entry(endpoint, params, max_age_s=max_age_s, cache_dir=cache_dir)
    return None if entry is None else entry.get("response")


def write_entry(
    endpoint: str,
    params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None,
    response: Any,
    *,
    status: int = 200,
    fetched_at: str | None = None,
    cache_dir: str | Path | None = None,
    sfw_only: bool | None = None,
) -> Path:
    """Atomically write a timestamped cache entry and return its file path."""
    base = Path(cache_dir).resolve() if cache_dir is not None else default_cache_dir()
    key, norm_ep, pairs, query = make_key(endpoint, params)
    if sfw_enabled(sfw_only):
        _enforce_sfw_query(norm_ep, pairs)
        response = scrub_nsfw(response)
    bucket = _resource_bucket(norm_ep)
    dest = base / "responses" / bucket / key[:2] / f"{key}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    iso_ts = fetched_at or now.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    epoch = _parse_iso_epoch(iso_ts) if fetched_at else now.timestamp()
    if epoch is None:
        epoch = now.timestamp()

    url = f"{BASE_URL}{norm_ep}?{query}" if query else f"{BASE_URL}{norm_ep}"
    envelope = {
        "schema": SCHEMA,
        "key": key,
        "endpoint": norm_ep,
        "query": query,
        "params": pairs,
        "url": url,
        "fetched_at": iso_ts,
        "fetched_epoch": round(float(epoch), 6),
        "status": int(status),
        "response": response,
    }
    payload = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    tmp = dest.parent / f".{key}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return dest


def fetch_entry(
    endpoint: str,
    params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    *,
    max_age_s: float | None = None,
    refresh: bool = False,
    cache_dir: str | Path | None = None,
    token: str | None = None,
    timeout: float = 30.0,
    retries: int = 4,
    min_interval_s: float = 0.2,
    sfw_only: bool | None = None,
) -> dict[str, Any]:
    """Return cached envelope on hit, or fetch from Civitai HTTP API, store atomically, and return it."""
    global _LAST_FETCH_MONO
    _, norm_ep_init, pairs_init, _ = make_key(endpoint, params)
    if sfw_enabled(sfw_only):
        pairs_init = _enforce_sfw_query(norm_ep_init, pairs_init)
    eff_params = [(k, v) for k, v in pairs_init]
    if not refresh:
        hit = read_entry(norm_ep_init, eff_params, max_age_s=max_age_s, cache_dir=cache_dir)
        if hit is not None:
            return {**hit, "cached": True}

    _, norm_ep, pairs, query = make_key(norm_ep_init, eff_params)
    pairs_t = [(k, v) for k, v in pairs]
    url = f"{BASE_URL}{norm_ep}?{query}" if query else f"{BASE_URL}{norm_ep}"
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"

    last_err: Exception | None = None
    for attempt in range(max(1, int(retries))):
        if min_interval_s > 0:
            with _RATE_LOCK:
                now_m = time.monotonic()
                wait_s = (_LAST_FETCH_MONO + float(min_interval_s)) - now_m
                if wait_s > 0:
                    time.sleep(wait_s)
                _LAST_FETCH_MONO = time.monotonic()
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                raw_bytes = resp.read()
            parsed = json.loads(raw_bytes.decode("utf-8"))
            write_entry(norm_ep, pairs_t, parsed, status=status, cache_dir=cache_dir, sfw_only=sfw_only)
            stored = read_entry(norm_ep, pairs_t, cache_dir=cache_dir)
            if stored is None:
                raise RuntimeError(f"Failed reading back newly written Civitai cache entry for {url}")
            return {**stored, "cached": False}
        except urllib.error.HTTPError as exc:
            exc.msg = redact(exc.msg, (token or "").strip())
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_after) if (retry_after and retry_after.isdigit()) else (1.5 * (2 ** attempt))
                time.sleep(min(delay, 30.0))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(1.0 * (2 ** attempt), 15.0))
                continue
            raise
    assert last_err is not None
    raise last_err


def fetch_json(
    endpoint: str,
    params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    **kwargs: Any,
) -> Any:
    """Convenience wrapper returning only the parsed JSON `response` object."""
    return fetch_entry(endpoint, params, **kwargs)["response"]


def iter_entries(
    *,
    resource: str | None = None,
    cache_dir: str | Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield all valid cached envelopes on disk, optionally filtered by top-level resource."""
    base = Path(cache_dir).resolve() if cache_dir is not None else default_cache_dir()
    resp_root = base / "responses"
    if not resp_root.is_dir():
        return
    if resource is not None:
        if not _RESOURCE_RE.fullmatch(resource):
            raise ValueError(f"Invalid resource bucket name: {resource}")
        roots = [resp_root / resource]
    else:
        roots = sorted(p for p in resp_root.iterdir() if p.is_dir())
    for rdir in roots:
        if not rdir.is_dir():
            continue
        for file_path in sorted(rdir.rglob("*.json")):
            if file_path.name.startswith("."):
                continue
            try:
                doc = json.loads(file_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(doc, dict) and doc.get("schema") == SCHEMA:
                yield doc


def _cli(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="civitai_cache", description="Read or fetch entries in the shared Civitai API cache.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dir = sub.add_parser("dir", help="Print the resolved shared cache directory")
    p_dir.add_argument("--cache-dir", help="Override cache directory")

    p_get = sub.add_parser("get", help="Fetch or read a cached Civitai API response")
    p_get.add_argument("endpoint", help="Endpoint path or full civitai.com URL (e.g. /api/v1/models)")
    p_get.add_argument("-p", "--param", action="append", default=[], help="Query parameter KEY=VALUE (repeatable)")
    p_get.add_argument("--cache-only", action="store_true", help="Return non-zero on cache miss without network call")
    p_get.add_argument("--refresh", action="store_true", help="Bypass cache and overwrite with fresh response")
    p_get.add_argument("--max-age", type=float, default=None, help="Maximum cache age in seconds")
    p_get.add_argument("--sfw", action="store_true", default=None, help="Opt in: limit the query and the stored response to SFW-rated entries")
    p_get.add_argument("--envelope", action="store_true", help="Print the full cache envelope instead of just response")
    p_get.add_argument("--cache-dir", help="Override cache directory")

    p_stats = sub.add_parser("stats", help="Count cached responses by resource")
    p_stats.add_argument("--cache-dir", help="Override cache directory")

    args = ap.parse_args(argv)
    cdir = Path(args.cache_dir).resolve() if getattr(args, "cache_dir", None) else default_cache_dir()

    if args.cmd == "dir":
        print(cdir)
        return 0
    if args.cmd == "stats":
        counts: dict[str, int] = {}
        for entry in iter_entries(cache_dir=cdir):
            bucket = _resource_bucket(entry.get("endpoint", ""))
            counts[bucket] = counts.get(bucket, 0) + 1
        print(json.dumps({"ok": True, "cache_dir": str(cdir), "total": sum(counts.values()), "by_resource": counts}))
        return 0
    if args.cmd == "get":
        pairs: list[tuple[str, str]] = []
        for raw in args.param:
            if "=" not in raw:
                raise SystemExit(f"--param requires KEY=VALUE, got {raw!r}")
            k, _, v = raw.partition("=")
            pairs.append((k, v))
        if args.cache_only:
            entry = read_entry(args.endpoint, pairs, max_age_s=args.max_age, cache_dir=cdir)
            if entry is None:
                print(json.dumps({"ok": False, "cached": False, "error": "cache_miss"}))
                return 1
            out = {**entry, "cached": True} if args.envelope else entry["response"]
        else:
            entry = fetch_entry(args.endpoint, pairs, max_age_s=args.max_age, refresh=args.refresh, cache_dir=cdir, sfw_only=args.sfw)
            out = entry if args.envelope else entry["response"]
        print(json.dumps(out, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(_cli())
