"""Minimal client for an OpenAI-compatible vision chat endpoint (one request at a time).

The endpoint comes from configuration, never from code (tools/artpipe/art_config.py, `./art config`):
the role in use (`vision` by default; `with use_role("judge"):` for the reviewer, `describe` for
intake) names an endpoint with `url`, `model` and a key reference. ARTPIPE_VLM_URL, ARTPIPE_VLM_MODEL,
ARTPIPE_VLM_KEY_FILE and ARTPIPE_VLM_KEY_PATH still work: they define the endpoint `env` and point
`vision` and `judge` at it. A key is read only from its referenced file or variable (a raw
ARTPIPE_VLM_KEY is ignored) and is never printed or logged. Inputs go to a non-loopback endpoint
only after the user's acceptance of its terms is recorded.

Every request is logged in the review log (tools/artpipe/reviewlog.py); an identical request is
answered from it. Every request holds one of `vlm_max_slots` machine-wide slots: lock files under the
project's `data/artpipe/locks/`, shared by all checkouts of the project and by every client that uses `slot()`.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import http.client
import io
import json
import os
from pathlib import Path
import socket
import threading
import time
import urllib.error
import urllib.request
import vision_detail
from reply_text import preview, redact

MAX_SLOTS = 1
THINKING_TOKENS = 32768
HTTP_ERROR_PARSE_LIMIT = 8192
HTTP_ERROR_PREVIEW_LIMIT = 300
_INPROC_LOCK = threading.Lock()
_INPROC_HELD: set[Path] = set()
_ROLE = contextvars.ContextVar("artpipe_vlm_role", default="vision")
_CHECKED = contextvars.ContextVar("artpipe_vlm_endpoint", default=None)
_DEADLINE = contextvars.ContextVar("artpipe_vlm_deadline", default=None)
_CAP_LOCK = threading.Lock()
_PROBED_CAPS = {}


def image_profile(ep, *, api_key=None):
    cap, source = vision_detail.profile(ep)
    url, model = ep.get("url", ""), ep.get("model")
    if cap or not url or not model or not url.startswith(("http://", "https://")) or ep.get("type") != "openai":
        return cap, source
    models_url = url.rstrip("/") + "/models"
    with _CAP_LOCK:
        if (models_url, model) not in _PROBED_CAPS:
            import art_config

            key = art_config.read_key(ep) if api_key is None else api_key
            headers = {"Authorization": "Bearer " + key} if key else {}
            raw = _probe_models(models_url, headers)
            rows = raw.get("data", []) if isinstance(raw, dict) else []
            rows = rows if isinstance(rows, list) else []
            matched = next((row for row in rows if isinstance(row, dict) and row.get("id") == model), {})
            value = matched.get("image_max_pixels")
            if type(value) is not int or value < 1:
                tokens, patch = matched.get("image_max_tokens"), matched.get("image_token_edge")
                value = (tokens * patch**2 if type(tokens) is int and type(patch) is int
                         and tokens > 0 and patch > 0 else None)
            _PROBED_CAPS[models_url, model] = value, models_url
        return _PROBED_CAPS[models_url, model]


def _probe_models(url, headers):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=_seconds_left(2)) as response:
            return json.load(response)
    except (OSError, ValueError, TypeError, http.client.HTTPException):
        return None


def _seconds_left(timeout=None):
    """`timeout`, or less when the block around the request ends sooner; None without either."""
    end = _DEADLINE.get()
    if end is None:
        return timeout
    left = end - time.monotonic()
    if left <= 0:
        raise TimeoutError("no time left for the request")
    return left if timeout is None else min(timeout, left)


@contextlib.contextmanager
def use_role(role: str, endpoint: dict | None = None, within: float | None = None):
    """Send requests made inside this block to the endpoint configured for `role`.

    `endpoint` is the resolved endpoint a caller has checked: the requests go there even if the configuration changes.
    `within` limits all requests in the block together to that many seconds, with the wait for a free slot."""
    import art_config
    if role not in art_config.ROLES:
        raise ValueError(f"Unknown role {role!r}")
    token, checked = _ROLE.set(role), _CHECKED.set(endpoint)
    limit = _DEADLINE.set(None if within is None else time.monotonic() + within)
    try:
        yield
    finally:
        _DEADLINE.reset(limit)
        _CHECKED.reset(checked)
        _ROLE.reset(token)


def default_max_slots(home=None) -> int:
    """Machine-wide vision request cap: ARTPIPE_VLM_MAX_SLOTS > project > install `vlm_max_slots` > 1."""
    try:
        import art_config
        val = art_config.load(home).get("vlm_max_slots")
        if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
            return val
    except Exception:
        pass
    return MAX_SLOTS


def _endpoint_for(role=None, *, terms=True) -> dict:
    import art_config
    checked = _CHECKED.get() if role in (None, _ROLE.get()) else None
    ep = checked or art_config.resolve(role or _ROLE.get())
    if terms:
        art_config.require_terms(ep)
    return ep


def configured(role: str | None = None) -> bool:
    """True when the role names a complete endpoint (terms are checked when a request is sent)."""
    import art_config
    try:
        _endpoint_for(role, terms=False)
        return True
    except art_config.ConfigProblem:
        return False


def endpoint(role: str | None = None) -> tuple[str, str]:
    """(base URL, model) for the role; raises art_config.ConfigProblem (a RuntimeError) with a fix hint."""
    ep = _endpoint_for(role)
    if ep["type"].startswith("adapter:"):
        return ep.get("url", ""), ep.get("model") or ep["type"]
    return ep["url"].rstrip("/"), ep["model"]


def key(role: str | None = None) -> str:
    """The API key for the role's endpoint ("" when none is referenced). Never print or log it."""
    return _key(role)


def _key(role=None) -> str:
    import art_config
    try:
        ep = _endpoint_for(role, terms=False)
    except art_config.ConfigProblem:
        ep = art_config.load().endpoint("env")   # key settings without a complete endpoint
        if ep is None:
            return ""
    return art_config.read_key(ep)


def lock_dir(folder=None) -> Path:
    """The machine-wide slot folder; any other folder must stay under the project."""
    from paths import contained, resolve_runtime_home

    home = resolve_runtime_home()
    if folder is None:
        return contained(home, "data/artpipe/locks")
    path = Path(folder).expanduser().resolve()
    code = Path(__file__).resolve().parents[2]
    if not any(path.is_relative_to(base) for base in (home, code)):
        raise ValueError(f"Lock folder must be under the project: {folder}")
    return path


def _try_lock(fh) -> None:
    if os.name == "nt":
        from render_lock import _acquire_windows

        _acquire_windows(fh, 0, time.sleep, False)
    else:
        import fcntl
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(fh) -> None:
    if os.name == "nt":
        from render_lock import _release_windows

        _release_windows(fh)
    else:
        import fcntl
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def slot(folder=None, max_slots: int | None = None, *, name: str = "vlm", poll_interval: float = 0.05,
         timeout: float | None = None):
    """Hold one of `max_slots` machine-wide request slots (file-lock semaphore); yields (index, path)."""
    if max_slots is None:
        max_slots = default_max_slots()
    if max_slots < 1:
        raise ValueError("max_slots must be at least 1")
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")
    folder = lock_dir(folder)
    folder.mkdir(parents=True, exist_ok=True)
    deadline = None if timeout is None else time.monotonic() + float(timeout)
    while True:
        for index in range(max_slots):
            path = folder / f"{name}.{index}.lock"
            with _INPROC_LOCK:
                if path in _INPROC_HELD:
                    continue
                fh = path.open("a+b")
                try:
                    _try_lock(fh)
                except BlockingIOError:
                    fh.close()
                    continue
                except Exception:
                    fh.close()
                    raise
                _INPROC_HELD.add(path)
            try:
                yield index, path
            finally:
                with _INPROC_LOCK:
                    try:
                        _unlock(fh)
                    finally:
                        fh.close()
                        _INPROC_HELD.discard(path)
            return
        delay = poll_interval
        if deadline is not None:
            delay = min(delay, deadline - time.monotonic())
            if delay <= 0:
                raise TimeoutError(f"Timed out waiting for a request slot in {folder} (max_slots={max_slots})")
        time.sleep(delay)


def image_part(image, max_side: int | None = None) -> dict:
    """A data-URL image part from a path or PIL image, downscaled to `max_side`."""
    from PIL import Image

    im = vision_detail.open_image(image).convert("RGBA")
    flat = Image.new("RGB", im.size, (255, 255, 255))
    flat.paste(im, mask=im.getchannel("A"))
    if max_side is not None:
        flat.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    flat.save(buf, "PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}


class Cached(str):
    """A reply served from the review log instead of the endpoint."""
    cached = True


class CachedDict(dict):
    cached = True


class CachedList(list):
    cached = True


class RequestFailed(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__(result["error"])


class Reply(str):
    pass


def ask(prompt: str, images=(), **options) -> str:
    """Return reply text with request facts in .result."""
    result = ask_result(prompt, images, **options)
    if not result["ok"]:
        raise RequestFailed(result)
    text = Cached(result["text"]) if result.get("cached") else Reply(result["text"])
    text.result = result
    return text


def ask_result(prompt: str, images=(), *, max_tokens: int | None = None, timeout: float | None = None,
               temperature: float | None = None, cache: bool = True, fresh: bool = False,
               checks=None, meta=None, parse=None, thinking=False, max_side=None, seed=0) -> dict:
    """Return text, outcome and attempt facts, with optional parsing and review-log caching.

    `seed` asks for another sample of the same question."""
    import art_config
    ep = _endpoint_for()
    originals = images = tuple(images)
    cap, cap_source = image_profile(ep) if any(not isinstance(i, dict) for i in images) else (None, None)
    if cap is not None or max_side is not None:
        prompt, images = vision_detail.prepare(prompt, images, cap, max_side)
    detail = {"image_max_pixels": cap, "image_cap_source": cap_source}
    if ep["type"].startswith("adapter:"):
        from user_extensions import adapter_for, invalid_reply, invoke
        cfg, role = art_config.load(), _ROLE.get()
        ext = adapter_for(role, "ask", cfg, ep)
        content = tuple(image_part(i) if not isinstance(i, dict) else i for i in images)
        control = ep.get("thinking_control") != "none"
        settings = {"max_tokens": max(max_tokens or ep.get("max_tokens") or 0, THINKING_TOKENS) if thinking
                    else max_tokens or ep.get("max_tokens"),
                    **({"thinking": thinking} if control else {}),
                    "temperature": temperature if temperature is not None else ep.get("temperature")}

        def call():
            with slot(max_slots=cfg.get("vlm_max_slots"), timeout=_seconds_left()):
                started = time.monotonic()
                reply = invoke(ext, {"role": role, "block": "ask", "prompt": prompt, "images": content, **settings},
                               cfg=cfg, endpoint=ep, timeout=_seconds_left(timeout or ep.get("timeout")))
            answer = reply.get("text")
            if not isinstance(answer, str):
                raise invalid_reply(ext, "expected text in the vision reply")
            thinking_status = ("unsupported" if not control or reply.get("thinking_supported") is False else
                               "confirmed" if reply.get("thinking") is thinking else "requested")
            if reply.get("finish_reason") in ("length", "max_tokens") or not answer.strip():
                outcome = "length" if reply.get("finish_reason") in ("length", "max_tokens") else "empty"
                return {"ok": False, "error": outcome, "outcome": outcome, "thinking": thinking,
                        "thinking_status": thinking_status}
            parsed = parse(answer) if parse else None
            invalid = parse is not None and parsed is None
            return {"ok": not invalid, "text": answer, "parsed": parsed,
                    "thinking": thinking, "thinking_status": thinking_status,
                    "error": "unparseable adapter reply" if invalid else None,
                    "outcome": "unparseable" if invalid else "success", "attempts": [],
                    "seconds": round(time.monotonic() - started, 3), "extension": ext.record(), **detail}

        if not cache:
            return call()
        import reviewlog
        hashes = [reviewlog.text_hash(json.dumps(i, sort_keys=True)) for i in content]
        version = [role, ep.get("url"), ext.sha256, settings, parse is not None, *([seed] if seed else [])]
        answer, _ = reviewlog.cached_call(
            reviewlog.ReviewLog(), call=call, checks=checks, meta=meta, fresh=fresh,
            image=hashes[0] if hashes else "", refs=hashes[1:], question=prompt,
            model=ep.get("model") or ep["type"], prompt_version=reviewlog.text_hash(json.dumps(version)))
        return answer
    tokens = ep["max_tokens"] if max_tokens is None else art_config.parse("endpoints.env.max_tokens", max_tokens)
    if thinking:
        tokens = max(tokens, THINKING_TOKENS)
    limit = ep["timeout"] if timeout is None else art_config.parse("endpoints.env.timeout", timeout)
    temp = ep["temperature"] if temperature is None else art_config.parse("endpoints.env.temperature", temperature)
    images = tuple(images)

    def call():
        result = _request(ep, prompt, images, tokens, limit, temp, parse, thinking, None, seed)
        if images:
            result.update(detail)
        parsed = result.get("parsed")
        if isinstance(parsed, dict):
            result.update({k: parsed[k] for k in ("accept", "verdict", "score") if k in parsed})
        return result

    if not cache:
        return call()
    import reviewlog
    hashes = [reviewlog.pixel_hash(i) for i in originals]
    settings = [ep["url"], tokens, temp, ep["retry_temperature"], parse is not None,
                thinking, max_side, ep.get("thinking_control"), cap, *([seed] if seed else [])]
    key = dict(image=hashes[0] if hashes else "", refs=hashes[1:], question=prompt, model=ep["model"],
               prompt_version=reviewlog.text_hash(json.dumps(settings)))
    answer, _ = reviewlog.cached_call(reviewlog.ReviewLog(), call=call, checks=checks, fresh=fresh, meta=meta, **key)
    return answer


def _request(ep, prompt, images, max_tokens, timeout, temperature, parse, thinking, max_side, seed=0):
    import art_config
    content = [image_part(i, max_side) if not isinstance(i, dict) else i for i in images] + [{"type": "text", "text": prompt}]
    body = {"model": ep["model"], "max_tokens": max_tokens, "temperature": temperature, **({"seed": seed} if seed else {}),
            "messages": [{"role": "user", "content": content}]}
    return complete(ep["url"].rstrip("/"), art_config.read_key(ep), body, timeout=timeout,
                    retry_temperature=ep["retry_temperature"], parse=parse, thinking=thinking,
                    thinking_control=ep.get("thinking_control"))


def _http_error(exc, key):
    stream = exc
    if exc.code == 400:
        # Parse only a complete, bounded body before making the diagnostic preview.
        raw = exc.read(HTTP_ERROR_PARSE_LIMIT + 1)
        if len(raw) > HTTP_ERROR_PARSE_LIMIT:
            return exc.code, f"HTTP 400: response body exceeds {HTTP_ERROR_PARSE_LIMIT} bytes", {}
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            body = None
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict) and error.get("type") == "model_in_use":
            fields = {"error_type": "model_in_use"}
            profile = error.get("model_in_service")
            if isinstance(profile, str) and profile.strip():
                fields["model_in_service"] = redact(profile, key).strip()
            return exc.code, "HTTP 400: model_in_use", fields
        stream = io.BytesIO(raw)
    detail = preview(stream, HTTP_ERROR_PREVIEW_LIMIT, key) or redact(exc.reason, key)
    return exc.code, f"HTTP {exc.code}: {detail}", {}


def _read_until(req, deadline):
    """Bound the whole HTTP exchange, including DNS and slowly arriving response bytes."""
    done = threading.Event()
    lock = threading.Lock()
    sockets = []
    cancelled = False
    result = None
    error = None

    class TrackSocket:
        def connect(self):
            super().connect()
            with lock:
                if cancelled or time.monotonic() >= deadline:
                    self.close()
                    raise TimeoutError
                sockets.append(self.sock)

    class HTTPConnection(TrackSocket, http.client.HTTPConnection):
        pass

    class HTTPSConnection(TrackSocket, http.client.HTTPSConnection):
        pass

    class HTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, request):
            return self.do_open(HTTPConnection, request)

    class HTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, request):
            return self.do_open(HTTPSConnection, request)

    key = req.get_header("Authorization", "").removeprefix("Bearer ")

    def read():
        nonlocal result, error
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            opener = urllib.request.build_opener(HTTPHandler(), HTTPSHandler())
            try:
                with opener.open(req, timeout=remaining) as response:
                    result = json.load(response)
                    if not isinstance(result, dict):
                        raise ValueError("expected a JSON response object")
            except urllib.error.HTTPError as exc:
                with exc:
                    error = _http_error(exc, key)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            error = (None, f"{type(exc).__name__}: {exc}", {})
        finally:
            done.set()

    threading.Thread(target=read, daemon=True).start()
    if not done.wait(max(0, deadline - time.monotonic())) or time.monotonic() >= deadline:
        with lock:
            cancelled = True
            for sock in sockets:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
        raise TimeoutError
    return result, error


# The slowest generation measured on a local thinking reviewer was 25 completion tokens per second
# (calls of 2000 tokens or more under load). A full budget at that rate is the time a call can take
# while it is still generating; the floor covers slow prompt processing on small budgets.
SLOWEST_TOKENS_PER_SECOND = 25
MIN_TIMEOUT = 1200


def default_timeout(max_tokens: int) -> int:
    """Seconds one attempt may take: the larger of MIN_TIMEOUT and max_tokens at the slowest measured rate."""
    return max(MIN_TIMEOUT, -(-int(max_tokens) // SLOWEST_TOKENS_PER_SECOND))


def complete(url, api_key, body, *, timeout=None, retry_temperature=None, lock_folder=None, max_slots=None,
             retries=0, retry_delay=0, use_slots=True, parse=None, thinking=False, thinking_control=None):
    """Run a chat completion and report each attempt.

    Each attempt has its own wall-clock limit (`timeout`, default `default_timeout(max_tokens)`), counted
    from when the request is sent; the slot wait and retry delays are not counted. An attempt that has
    no complete reply by then is disconnected and the call ends with outcome "stalled"."""
    started = time.monotonic()
    control = thinking_control != "none"
    body = dict(body)
    if control:
        body["chat_template_kwargs"] = {**body.get("chat_template_kwargs", {}), "enable_thinking": thinking}
    if thinking:
        body["max_tokens"] = max(body["max_tokens"], THINKING_TOKENS)
    if timeout is None:
        timeout = default_timeout(body["max_tokens"])
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    attempts = []
    response = {"ok": False, "text": "", "model": body["model"], "usage": {}, "timeout": timeout,
                "finish_reason": None, "reasoning_chars": 0, "attempts": attempts,
                "thinking": thinking, "thinking_status": "requested" if control else "unsupported"}
    payload = {"seed": 0, **body}
    answer_retry = False
    context = slot(lock_folder, max_slots, timeout=_seconds_left()) if use_slots else contextlib.nullcontext()
    with context:
        response["slot_seconds"] = round(time.monotonic() - started, 3)
        while True:
            req = urllib.request.Request(url + "/chat/completions", data=json.dumps(payload).encode(),
                                         headers=headers)
            timeout = _seconds_left(timeout)
            before = time.monotonic()
            fact = {"max_tokens": payload["max_tokens"], "seed": payload["seed"],
                    "temperature": payload["temperature"], "usage": {}, "finish_reason": None}
            attempts.append(fact)
            try:
                raw, error = _read_until(req, before + timeout)
            except TimeoutError:
                fact.update(outcome="stalled", seconds=round(time.monotonic() - before, 3))
                response.update(outcome="stalled", error=f"no complete reply within {timeout:g} s")
                break
            fact["seconds"] = round(time.monotonic() - before, 3)
            if error is not None:
                code, detail, fields = error
                if api_key:
                    detail = detail.replace(api_key, "[REDACTED]")
                fact.update(outcome="request_failed", error=detail)
                if retries and (code is None or code in (408, 429, 500, 502, 503, 504)):
                    retries -= 1
                    time.sleep(retry_delay)
                    continue
                if code in (400, 422) and any(field in detail.lower() for field in
                                                 ("chat_template_kwargs", "enable_thinking")):
                    response["thinking_status"] = "rejected"
                response.update(error=detail, outcome="request_failed", **fields)
                break

            choice = (raw.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            text = msg.get("content") or ""
            finish = choice.get("finish_reason")
            parsed = None
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            if control:
                response["thinking_status"] = (
                    "unsupported" if raw.get("thinking_supported") is False else
                    "confirmed" if msg.get("thinking") is thinking or (thinking and reasoning) else
                    "ignored" if reasoning or msg.get("thinking") is (not thinking) else "requested"
                )
            if finish in ("length", "max_tokens"):
                outcome = "length"
            elif finish in ("content_filter", "tool_calls", "function_call"):
                outcome = finish
            elif not text.strip():
                outcome = "empty"
            else:
                parsed = parse(text) if parse else None
                outcome = "unparseable" if parse and parsed is None else "answered"
            fact.update(outcome=outcome, finish_reason=finish, usage=raw.get("usage") or {})
            if outcome in ("length", "empty") and not answer_retry:
                answer_retry = True
                payload["seed"] += 1
                if retry_temperature is not None:
                    payload["temperature"] = retry_temperature
                continue
            response.update(ok=outcome == "answered", outcome=outcome, text=text, usage=fact["usage"],
                            finish_reason=finish, reasoning_chars=len(reasoning),
                            model=raw.get("model") or body["model"], infer_seconds=fact["seconds"])
            if parse:
                response["parsed"] = parsed
            if not response["ok"]:
                response["error"] = outcome
            break
    response["seconds"] = round(time.monotonic() - started, 3)
    return response


def parse_json(text: str):
    """The first JSON object or array in a reply (None if there is none)."""
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if 0 <= start < end:
            try:
                return json.loads(text[start:end + 1])
            except ValueError:
                continue
    return None


def ask_json(prompt: str, images=(), **options):
    """Return parsed JSON or None for invalid JSON. Request failures carry facts in the exception."""
    answer = ask_result(prompt, images, parse=parse_json, **options)
    if answer.get("error") and answer["outcome"] != "unparseable":
        raise RequestFailed(answer)
    parsed = answer["parsed"]
    if answer.get("cached"):
        return CachedDict(parsed) if isinstance(parsed, dict) else CachedList(parsed) if isinstance(parsed, list) else parsed
    return parsed



def load_reviewer_client():
    """Load the standard judge lazily, or use the configured judge adapter."""
    import art_config
    from user_extensions import adapter_for, invalid_reply, invoke, numeric
    cfg = art_config.load()
    ep = art_config.resolve("judge", cfg)
    if ep["type"] == "openai":
        from standard_reviewer import ReviewerClient
        return ReviewerClient
    ext = adapter_for("judge", "review_view", cfg, ep)
    art_config.require_terms(ep)

    class AdapterReviewer:
        def __init__(self, *, log=None):
            self.log = log

        def review_image(self, candidate, *, mode="accurate"):
            from visual_review import review_image

            with use_role("judge"):
                return review_image(candidate, mode)

        def review_view(self, image, *, front=None, fresh=False, checks=None, **options):
            import reviewlog
            image, front = Path(image).resolve(), Path(front).resolve() if front else None

            def call():
                with slot(max_slots=cfg.get("vlm_max_slots")):
                    reply = invoke(ext, {"role": "judge", "block": "review_view", "image": str(image),
                                         "front": str(front) if front else None, "checks": checks, **options},
                                   cfg=cfg, endpoint=ep, timeout=ep.get("timeout"))
                if (type(reply.get("accept")) is not bool or not numeric(reply.get("score"))
                        or not 0 <= reply["score"] <= 10 or not isinstance(reply.get("summary"), str)):
                    raise invalid_reply(ext, "expected accept, score from 0 to 10, and summary")
                return {**reply, "ok": True, "extension": ext.record()}

            settings = {"options": options, "extension": ext.sha256, "url": ep.get("url")}
            answer, _ = reviewlog.cached_call(
                self.log or reviewlog.ReviewLog(), call=call, checks=checks, fresh=fresh,
                image=reviewlog.pixel_hash(image), refs=[reviewlog.pixel_hash(front)] if front else [],
                model=ep.get("model") or ep["type"], question="review_view",
                prompt_version=reviewlog.text_hash(json.dumps(settings, sort_keys=True)))
            return answer

    return AdapterReviewer
