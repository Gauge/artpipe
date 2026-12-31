"""CPU step converting Artpipe cues.json to WebVTT, SubRip or TTML subtitles."""

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
import math
from pathlib import Path
import re
import unicodedata

FIELDS = "input format offset_ms structured line_length"
REQUIRED = "input"

FORMATS = ("vtt", "srt", "ttml")
MAX_SRT_MS = 99 * 3600 * 1000 + 59 * 60 * 1000 + 59 * 1000 + 999
MAX_VTT_MS = 9999 * 3600 * 1000 + 59 * 60 * 1000 + 59 * 1000 + 999

_LINE_BREAKS = re.compile(r"[\r\n\x0b\x0c\x85\u2028\u2029]+")
_MULTI_SPACE = re.compile(r" {2,}")
_SRT_ARROW = re.compile(r"-{2,}>")
LINE_LENGTH = 42                                                     # broadcast practice: two lines of about 42 letters
_CJK = "\u3005-\u30ff\u3400-\u9fff\uff66-\uff9f"                     # written without spaces, may break after any letter
_UNITS = re.compile(rf"[{_CJK}][、。，．！？）」』ー]*|[^\s{_CJK}]+")


def _params(job: dict) -> tuple[str, int | float]:
    if not isinstance(job, dict):
        raise ValueError("subtitles job must be a JSON object")
    if "input" in job and (not isinstance(job["input"], str) or not job["input"].strip()):
        raise ValueError("subtitles input must be a non-empty path or @step reference")
    fmt = job["format"] if "format" in job else "vtt"
    if not isinstance(fmt, str) or fmt not in FORMATS:
        raise ValueError("format must be vtt, srt or ttml")
    if type(job.get("structured", False)) is not bool:
        raise ValueError("structured must be a boolean")
    length = job.get("line_length", LINE_LENGTH)
    if type(length) is not int or length and not 10 <= length <= 200:
        raise ValueError("line_length must be 0 (leave the text as it is) or an integer from 10 to 200")
    offset_ms = job["offset_ms"] if "offset_ms" in job else 0
    if isinstance(offset_ms, bool) or not isinstance(offset_ms, (int, float)):
        raise ValueError("offset_ms must be a finite number")
    if not math.isfinite(offset_ms):
        raise ValueError("offset_ms must be finite")
    if abs(offset_ms) > MAX_SRT_MS:
        raise ValueError(f"offset_ms must be within +/-{MAX_SRT_MS}")
    return fmt, offset_ms


def validate(job: dict) -> None:
    """Lightweight preflight parameter check (paths/references checked by core)."""
    _params(job)


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON number: {token}")


def _to_ms(seconds: int | float, offset_ms: int | float, label: str) -> int:
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise ValueError(f"cue {label} must be a number")
    if not math.isfinite(seconds):
        raise ValueError(f"cue {label} must be finite")
    if seconds < 0:
        raise ValueError(f"cue {label} must be non-negative")
    try:
        exact = Decimal(str(seconds)) * Decimal(1000) + Decimal(str(offset_ms))
        if exact < 0:
            raise ValueError(f"shifted cue {label} is negative")
        return int(exact.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    except InvalidOperation as exc:
        raise ValueError(f"invalid cue {label} timestamp") from exc


def _timestamp(ms: int, sep: str) -> str:
    total_s, millis = divmod(ms, 1000)
    total_m, secs = divmod(total_s, 60)
    hours, mins = divmod(total_m, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d}{sep}{millis:03d}"


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def _tear(before: str, after: str) -> float:
    """Price of a break between two units. Japanese has no spaces: a word mostly starts where the small letters (hiragana) end."""
    last, first = before.rstrip()[-1:], after[:1]
    if last in ".,;:!?。、，．！？…」』）":
        return 0.
    kana = lambda c: "\u3041" <= c <= "\u309f"  # noqa: E731
    if before != before.rstrip() or not re.match(f"[{_CJK}]", last) or kana(last) and not kana(first):
        return .15
    return .5


def _divide(units: list[str], parts: int, limit: int) -> list[list[str]] | None:
    """Split into even parts of at most limit, rather after punctuation. None if that is impossible."""
    ends = [0]
    for unit in units:
        ends.append(ends[-1] + _width(unit))
    mean = ends[-1] / parts
    best = {0: (0, [])}
    for part in range(parts):
        after = {}
        for start, (cost, cuts) in best.items():
            for stop in range(start + 1, len(units) + 1):
                width = ends[stop] - ends[start]
                if _width("".join(units[start:stop]).strip()) > limit:
                    break
                if (part == parts - 1) != (stop == len(units)):
                    continue
                price = cost + ((width - mean) / mean) ** 2
                if stop < len(units):
                    price += _tear(units[stop - 1], units[stop])
                if stop not in after or price < after[stop][0]:
                    after[stop] = price, [*cuts, stop]
        best = after
    if len(units) not in best:
        return None
    cuts = [0, *best[len(units)][1]]
    return [units[a:b] for a, b in zip(cuts, cuts[1:])]


def pages(text: str, limit: int) -> list[str]:
    """The text as captions of one or two lines. A single word longer than a line stays whole."""
    matches = list(_UNITS.finditer(text))
    units = [text[m.start():n.start()] for m, n in zip(matches, matches[1:])] + [m.group() for m in matches[-1:]]
    if not limit or _width(text) <= limit or not units:
        return [text]
    limit = max(limit, max(_width(u.strip()) for u in units))

    def lines(part):
        whole = "".join(part).strip()
        if _width(whole) <= limit:
            return whole
        halves = _divide(part, 2, limit)
        return halves and "\n".join("".join(h).strip() for h in halves)

    for count in range(max(1, math.ceil(_width(text) / (2 * limit + 1))), len(units) + 1):
        parts = _divide(units, count, 2 * limit + 1)
        if parts and all(shown := [lines(p) for p in parts]):
            return shown
    return [text]


def _spread(start, end, shown: list[str]):
    """Give each caption time by its length. Speech is even enough for that inside one sentence."""
    digits = None if type(start) is type(end) is int and end - start >= 10 * len(shown) else 3
    total, done, at = sum(map(_width, shown)), 0, start
    for text in shown:
        done += _width(text)
        stop = end if done == total else round(start + (end - start) * done / total, digits)
        yield at, stop, text
        at = stop


def _structured(raw_cues: object, limit: int) -> object:
    """Long cues of a structured document in readable pieces. Cues with word times or own line breaks stay."""
    cues = raw_cues.get("cues") if isinstance(raw_cues, dict) else raw_cues
    if not limit or not isinstance(cues, list):
        return raw_cues
    out = []
    last_start = -math.inf
    for cue in cues:
        if not isinstance(cue, dict) or type(cue.get("start")) not in (int, float):
            return raw_cues  # Let the delivery validator diagnose the invalid source cue.
        if cue["start"] < last_start:
            raise ValueError("Cue starts must be monotonic")
        last_start = cue["start"]
        if (cue.get("words") or not isinstance(cue.get("text"), str) or _LINE_BREAKS.search(cue["text"])
                or not all(type(cue.get(k)) in (int, float) for k in ("start", "end")) or not cue["text"].strip()):
            out.append(cue)
        else:
            out.extend(dict(cue, start=a, end=b, text=t) for a, b, t in _spread(cue["start"], cue["end"], pages(cue["text"], limit)))
    out.sort(key=lambda cue: cue["start"])
    return dict(raw_cues, cues=out) if isinstance(raw_cues, dict) else out


def _clean_text(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("cue text must be a string")
    no_breaks = _LINE_BREAKS.sub(" ", raw).replace("\t", " ")
    cleaned = "".join(ch for ch in no_breaks if unicodedata.category(ch) != "Cc")
    text = _MULTI_SPACE.sub(" ", cleaned).strip()
    if not text:
        raise ValueError("cue text must be non-empty")
    return text


def _two_speakers(raw: str, limit: int) -> str | None:
    """Two lines that both begin with a dash are two people talking: they stay two lines when they fit."""
    lines = [_clean_text(line) for line in _LINE_BREAKS.split(raw) if line.strip()]
    if len(lines) == 2 and all(re.match(r"[-\u2010-\u2015]\s*\w", line) and _width(line) <= limit for line in lines):
        return "\n".join(lines)
    return None


def _escape(text: str, fmt: str) -> str:
    if fmt == "vtt":
        text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    else:
        text = _SRT_ARROW.sub(lambda m: m.group(0)[:-1] + " >", text)
    return text


def _parse_cues(raw_cues: object, fmt: str, offset_ms: int | float, limit: int = 0) -> list[tuple[int, int, str]]:
    if not isinstance(raw_cues, list) or not raw_cues:
        raise ValueError("cues.json must be a non-empty JSON array")
    max_ms = MAX_SRT_MS if fmt == "srt" else MAX_VTT_MS
    parsed = []
    prev_raw_start = None
    prev_start_ms = None
    for idx, item in enumerate(raw_cues):
        if not isinstance(item, dict):
            raise ValueError(f"cue {idx} must be a JSON object")
        for key in ("start", "end", "text"):
            if key not in item:
                raise ValueError(f"cue {idx} missing {key}")
        raw_start = item["start"]
        raw_end = item["end"]
        start_ms = _to_ms(raw_start, offset_ms, f"{idx} start")
        end_ms = _to_ms(raw_end, offset_ms, f"{idx} end")
        if raw_end <= raw_start or end_ms <= start_ms:
            raise ValueError(f"cue {idx} end must be strictly after start")
        if end_ms > max_ms:
            raise ValueError(f"cue {idx} end exceeds {fmt.upper()} timestamp limit")
        if prev_raw_start is not None and (raw_start < prev_raw_start or start_ms < prev_start_ms):
            raise ValueError(f"cue {idx} starts before previous cue")
        text = _clean_text(item["text"])
        pair = _two_speakers(item["text"], limit) if limit else None
        shown = [pair] if pair else pages(text, limit)
        if end_ms - start_ms < 100 * len(shown):
            shown = [" ".join(shown)]
        parsed.extend((a, b, _escape(text, fmt)) for a, b, text in _spread(start_ms, end_ms, shown))
        prev_raw_start = raw_start
        prev_start_ms = start_ms
    return sorted(parsed, key=lambda cue: cue[0])


def files(job):
    fmt = job.get("format", "vtt")
    return [f"subtitles.{fmt}"] + (["timing.json"] if job.get("structured") or fmt == "ttml" else [])


def format_cues(raw_cues: object, fmt: str = "vtt", offset_ms: int | float = 0, *, structured=False,
                line_length: int = 0) -> str:
    """Convert parsed Artpipe cues to timed text."""
    fmt, offset_ms = _params({"format": fmt, "offset_ms": offset_ms})
    if structured or fmt == "ttml":
        from timed_text import prepare, encode
        return encode(prepare(_structured(raw_cues, line_length), fmt, offset_ms))
    cues = _parse_cues(raw_cues, fmt, offset_ms, line_length)
    sep = "." if fmt == "vtt" else ","
    blocks = ["WEBVTT"] if fmt == "vtt" else []
    for idx, (start_ms, end_ms, text) in enumerate(cues, 1):
        blocks.append(f"{idx}\n{_timestamp(start_ms, sep)} --> {_timestamp(end_ms, sep)}\n{text}")
    return "\n\n".join(blocks) + "\n"


def subtitles(job: dict, dest: Path, resolve: callable, render: callable) -> Path:
    """Step entrypoint: read Artpipe cues.json and write subtitles in the requested format."""
    del render
    fmt, offset_ms = _params(job)
    if not job.get("input"):
        raise ValueError("subtitles requires input cues.json")
    src = Path(resolve(job["input"]))
    if not src.is_file():
        raise ValueError(f"subtitles input must be a file: {src}")
    try:
        raw_text = src.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"cues file must be valid UTF-8: {src}") from exc
    try:
        raw_cues = json.loads(raw_text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid cues JSON: {exc.msg}") from exc
    limit = job.get("line_length", LINE_LENGTH)
    if len(files(job)) > 1:
        from timed_text import prepare, encode, verify
        prepared = prepare(_structured(raw_cues, limit), fmt, offset_ms)
        content = encode(prepared)
    else:
        prepared = None
        content = format_cues(raw_cues, fmt=fmt, offset_ms=offset_ms, line_length=limit)
    out = Path(dest) / f"subtitles.{fmt}"
    out.write_text(content, encoding="utf-8", newline="\n")
    if prepared:
        report = verify(prepared, out.read_text(encoding="utf-8"))
        report.update(source=raw_cues, offset_ms=offset_ms)
        (out.parent / "timing.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                         allow_nan=False) + "\n", encoding="utf-8")
    return out
