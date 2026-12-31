"""Keep an echoed request credential out of diagnostics, including saved JSON replies."""


def redact(value, key):
    if not key:
        return value
    if isinstance(value, str):
        return value.replace(key, "[REDACTED]")
    if isinstance(value, list):
        return [redact(item, key) for item in value]
    if isinstance(value, dict):
        return {redact(k, key): redact(v, key) for k, v in value.items()}
    return value


def preview(response, limit, key):
    """Read past the cutoff so a key crossing it is still replaced as a whole."""
    secret = key.encode("utf-8")
    raw = response.read(limit + len(secret))
    if secret:
        # Never print lookahead bytes, even if an earlier replacement shortened the text.
        start = raw.find(secret, max(0, limit - len(secret) + 1))
        end = start + len(secret) if 0 <= start < limit else limit
        raw = raw[:end].replace(secret, b"[REDACTED]")
    return raw[:limit].decode("utf-8", errors="replace")
