"""Generate a self-contained static HTML review gallery for Artpipe outputs.

Scans runtime runs, review bundles, validation reports, archived worktree
evidence, and (optionally) live worktrees read-only. Uses Python stdlib only.
"""

import argparse
import array
from datetime import datetime, timezone
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import struct
import sys
from urllib.parse import quote
import wave
import zlib

import paths as art_paths
from paths import code_root as CODE_ROOT, resolve_runtime_home


IMAGE_EXTS = {".png", ".webp", ".jpg", ".jpeg", ".gif", ".bmp"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".m4v"}
AUDIO_EXTS = {".wav", ".ogg", ".opus", ".mp3", ".flac"}
MESH_EXTS = {".glb", ".gltf"}

AUDIO_KINDS = {"audio", "voice", "music", "sfx", "audioloop", "audiopack", "sfxvar", "uisound"}
PIXEL_KINDS = {"pixelize", "voxstack"}
GALLERY_HEADER = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Artpipe Review Gallery</title>
<style>
"""
AGENT_MARKERS = {
    "agent", "worker", "codex", "claude", "gemini", "bot",
    "automated", "auto", "llm", "ai",
}
REVIEWED_STATES = {"reviewed", "accepted", "approved", "technical_review"}

BEFORE_HEADERS = ("before", "control", "baseline", "original", "old")
AFTER_HEADERS = ("after", "new result", "new", "fixed", "changed", "candidate", "patched")

RUN_ID_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z(?:-[0-9a-fA-F]+)?$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
MONTH_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),\s*(\d{4})\b"
)
MONTH_NUM = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}

# Maps common validation report workflow labels to capability kinds for linking/filtering.
WORKFLOW_KIND_HINTS = {
    "sprite": "cutout",
    "pixel": "pixelize",
    "identity": "edit",
    "backdrop": "depth",
    "material": "normalmap",
    "model": "mesh",
    "gameprop": "meshprep",
    "reconstruct": "mesh",
    "turntable": "flipbook",
    "motion": "flipbook",
    "fx": "flipbook",
    "spritesheet": "vid2sheet",
    "dialogue": "voice",
    "qwen": "voice",
    "score": "music",
    "foley": "sfx",
}


def bind_host(value):
    import ipaddress
    try:
        return str(ipaddress.ip_address("127.0.0.1" if value == "localhost" else value))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not an IP address") from None


def add_parser(sub):
    cmd = sub.add_parser(
        "gallery",
        allow_abbrev=False,
        help="export a static gallery or serve the local review app",
    )
    cmd.add_argument("--serve", action="store_true", help="review runtime outputs (loopback unless --host)")
    cmd.add_argument("--host", type=bind_host, default="127.0.0.1", metavar="ADDR",
                     help="with --serve, bind this IP address; anything but loopback (for example 0.0.0.0 "
                          "for a phone on the home network) requires an access key, which is never printed")
    cmd.add_argument("--no-tags", action="store_true",
                     help="with --serve, do not tag images in the background (Florence-2 on the GPU, WD tagger on the CPU)")
    cmd.add_argument("--samples-only", action="store_true",
                     help="with --serve, serve nothing but the sample reports: no index, no background work")
    cmd.add_argument("--port", type=int, default=8765, help="local port for --serve (0 picks a free port)")
    cmd.add_argument(
        "--watch",
        action="append",
        default=[],
        metavar="DIR",
        help="with --serve, also show new media from this folder or quoted glob (repeatable)",
    )
    cmd.add_argument(
        "--kind",
        action="append",
        help="filter to one or more capability kinds (repeatable or comma-separated)",
    )
    cmd.add_argument("--date", help="filter to a single UTC date (YYYY-MM-DD)")
    cmd.add_argument("--since", help="include outputs on or after YYYY-MM-DD")
    cmd.add_argument("--until", help="include outputs on or before YYYY-MM-DD")
    cmd.add_argument(
        "--worktrees",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include live worktrees under .worktrees/<project>/*/ (default: true)",
    )
    cmd.add_argument(
        "--limit",
        type=int,
        default=1,
        help="maximum cards per capability kind (default: 1)",
    )
    cmd.add_argument(
        "--out",
        default="output/gallery/index.html",
        help="new or previously generated gallery HTML path relative to runtime home (default: output/gallery/index.html)",
    )


def _parse_date_opt(value, name):
    if value is None:
        return None
    if not isinstance(value, str) or not DATE_RE.fullmatch(value):
        raise ValueError(f"{name} must be YYYY-MM-DD, got {value!r}")
    datetime.strptime(value, "%Y-%m-%d")
    return value


def _parse_kinds(raw):
    if not raw:
        return None
    kinds = []
    for item in raw:
        for part in str(item).split(","):
            name = part.strip().lower()
            if name:
                kinds.append(name)
    return sorted(set(kinds)) if kinds else None


def command(root, home, args):
    kinds = _parse_kinds(args.kind)
    return build(
        code_root=root,
        home=home,
        kinds=kinds,
        date=args.date,
        since=args.since,
        until=args.until,
        include_worktrees=bool(args.worktrees),
        limit=args.limit,
        out=args.out,
    )


def _resolve_under_home(home, rel_or_abs):
    if home is None or Path(home) == art_paths.runtime_home:
        return art_paths.runtime_path(rel_or_abs)
    home = art_paths._resolve(Path(home))
    p = Path(rel_or_abs)
    resolved = art_paths._resolve(p if p.is_absolute() else (home / p))
    if not resolved.is_relative_to(home):
        raise ValueError(f"Output path must stay under runtime home {home}: {rel_or_abs}")
    return resolved


def _write_export(path, data, *, replace=True):
    """Replace a completed export using a temporary file owned by this writer."""
    temp = path.with_name(f".gallery-{secrets.token_hex(8)}.tmp")
    stream = temp.open("xb")
    try:
        with stream:
            stream.write(data)
        if replace:
            temp.replace(path)
        else:
            art_paths.publish_new(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _gallery_exists(path):
    if not path.exists():
        return False
    if path.is_file():
        signature = GALLERY_HEADER.encode("utf-8")
        with path.open("rb") as stream:
            if stream.read(2 * len(signature)).replace(b"\r\n", b"\n").startswith(signature):
                return True
    raise ValueError(f"Refusing to replace {path}: choose a new gallery output file")


def _timestamp_from_run_id(run_id):
    m = RUN_ID_RE.match(str(run_id or ""))
    if not m:
        return None, None
    y, mo, d, hh, mm, ss = m.groups()
    return f"{y}-{mo}-{d}", f"{y}-{mo}-{d}T{hh}:{mm}:{ss}Z"


def _timestamp_from_mtime(path):
    try:
        dt = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    except OSError:
        return "1970-01-01", "1970-01-01T00:00:00Z"
    return dt.strftime("%Y-%m-%d"), dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _date_from_text_or_path(path, text=""):
    for part in path.parts:
        if DATE_RE.fullmatch(part):
            return part, f"{part}T00:00:00Z"
    m = MONTH_DATE_RE.search(text[:2000])
    if m:
        mo = MONTH_NUM[m.group(1)]
        day = int(m.group(2))
        yr = int(m.group(3))
        d = f"{yr:04d}-{mo:02d}-{day:02d}"
        return d, f"{d}T00:00:00Z"
    return _timestamp_from_mtime(path)


def _worktree_branch(wt_dir):
    """Read a Git worktree's branch name without invoking git."""
    marker = wt_dir / ".git"
    try:
        if marker.is_file():
            key, _, val = marker.read_text(encoding="utf-8").partition(":")
            if key.strip() == "gitdir" and val.strip():
                gitdir = Path(os.path.normpath(os.path.join(str(wt_dir), val.strip())))
                head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
                if head.startswith("ref: refs/heads/"):
                    return head[len("ref: refs/heads/"):]
                if head.startswith("ref: "):
                    return head[5:]
                return f"{wt_dir.name} ({head[:7]})"
    except OSError:
        pass
    return wt_dir.name


def is_human_review(reviewed, reviewer, state=None, *, human_reviewed=None, reviewer_type=None):
    """Return True only when an explicit human review is recorded."""
    if human_reviewed is True:
        return True
    if human_reviewed is False:
        return False
    if reviewer_type:
        return str(reviewer_type).strip().lower() == "human"
    if not reviewed:
        return False
    st = str(state or "").strip().lower()
    if st in ("pending", "superseded", "technical_review"):
        return False
    name = str(reviewer or "").strip()
    if not name:
        return False
    lowered = name.lower()
    if any(neg in lowered for neg in ("no human", "needs human", "awaiting human", "pending human", "unreviewed", "none")):
        return False
    if "human" in lowered or "owner" in lowered:
        return True
    tokens = set(re.findall(r"[a-z]+", lowered))
    if tokens & AGENT_MARKERS:
        return False
    return True


def _load_lock_licenses(code_root):
    """Index model license metadata for gallery displays."""
    by_file = {}
    by_group = {}
    wf_dir = Path(code_root) / "workflows/artpipe"
    for name in ("weights.lock.json", "voice.lock.json", "sdxl.lock.json"):
        if (wf_dir / "models/terms.json").is_file():
            from model_records import lock_rows
            rows = lock_rows(f"workflows/artpipe/{name}", root=Path(code_root))
        else:
            rows = _read_json(wf_dir / name)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            fname = Path(str(row.get("path", ""))).name
            info = {
                "id": row.get("path") or fname,
                "license": row.get("license") or "unknown",
                "source": row.get("url") or row.get("source") or "",
                "commercial_use": row.get("commercial_use") or "unknown",
            }
            if fname:
                by_file[fname] = info
            grp = row.get("group")
            if grp:
                by_group.setdefault(grp, []).append(info)
    return by_file, by_group


def _extract_model_licenses(step_row, manifest_data, lock_by_file, lock_by_group):
    """Collect factual license entries from provenance or manifest model slots."""
    out = []
    seen = set()
    prov = step_row.get("provenance") if isinstance(step_row, dict) else None
    if isinstance(prov, dict) and isinstance(prov.get("models"), list):
        for m in prov["models"]:
            if not isinstance(m, dict):
                continue
            mid = str(m.get("id") or "")
            key = (mid, str(m.get("license") or ""))
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "id": mid,
                "license": str(m.get("license") or "unknown"),
                "commercial_use": str(m.get("commercial_use") or "unknown"),
                "source": str(m.get("source") or ""),
            })
        if out:
            return out

    models = manifest_data.get("models") if isinstance(manifest_data, dict) else None
    if isinstance(models, dict):
        for group, profile in models.items():
            if not isinstance(profile, dict):
                continue
            files = profile.get("files") if isinstance(profile.get("files"), dict) else {}
            matched = False
            for fname in files.values():
                base = Path(str(fname)).name
                info = lock_by_file.get(base)
                if info:
                    matched = True
                    key = (info["id"], info["license"])
                    if key not in seen:
                        seen.add(key)
                        out.append(dict(info))
            if not matched and group in lock_by_group:
                for info in lock_by_group[group][:2]:
                    key = (info["id"], info["license"])
                    if key not in seen:
                        seen.add(key)
                        out.append(dict(info))
            elif not matched and profile.get("license"):
                key = (group, str(profile["license"]))
                if key not in seen:
                    seen.add(key)
                    out.append({
                        "id": group,
                        "license": str(profile["license"]),
                        "commercial_use": "unknown",
                        "source": str(profile.get("source") or ""),
                    })
    return out


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _rel_href(target, gallery_dir):
    """Build a relative URL from gallery_dir to target, falling back to file:// URI."""
    try:
        rel = os.path.relpath(str(target), str(gallery_dir))
    except ValueError:
        return Path(target).resolve().as_uri()
    posix = Path(rel).as_posix()
    return quote(posix, safe="/:@-._~")


def _image_dimensions(path):
    """Read (width, height) from PNG, GIF, WEBP, or JPEG headers using stdlib only."""
    try:
        with open(path, "rb") as f:
            head = f.read(65536)
    except OSError:
        return None
    return _image_dimensions_bytes(head)


def _image_dimensions_bytes(head):
    """Parse (width, height) from raw PNG, GIF, WEBP, or JPEG header bytes."""
    if len(head) < 24:
        return None
    # PNG
    if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        w, h = struct.unpack(">II", head[16:24])
        return (w, h)
    # GIF
    if head[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", head[6:10])
        return (w, h)
    # WEBP
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP" and len(head) >= 30:
        chunk = head[12:16]
        if chunk == b"VP8X":
            w = 1 + int.from_bytes(head[24:27], "little")
            h = 1 + int.from_bytes(head[27:30], "little")
            return (w, h)
        if chunk == b"VP8 " and len(head) >= 30 and head[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack("<HH", head[26:30])
            return (w & 0x3FFF, h & 0x3FFF)
        if chunk == b"VP8L" and len(head) >= 25 and head[20] == 0x2F:
            bits = int.from_bytes(head[21:25], "little")
            return ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
    # JPEG
    if head[:2] == b"\xff\xd8":
        i = 2
        n = len(head)
        while i + 9 < n:
            if head[i] != 0xFF:
                i += 1
                continue
            while i < n and head[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = head[i]
            i += 1
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", head[i:i + 2])[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3) and i + 7 <= n:
                h, w = struct.unpack(">HH", head[i + 3:i + 7])
                return (w, h)
            i += max(seg_len, 2)
    return None


def _encode_png_rgb(width, height, rgb_rows, text_meta=None):
    """Minimal pure-stdlib RGB PNG encoder with optional tEXt metadata chunk."""
    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    for row in rgb_rows:
        raw.append(0)
        raw.extend(row)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    parts = [b"\x89PNG\r\n\x1a\n", chunk(b"IHDR", ihdr)]
    if text_meta:
        payload = b"artpipe_wav\x00" + json.dumps(text_meta, separators=(",", ":")).encode("latin1", errors="ignore")
        parts.append(chunk(b"tEXt", payload))
    parts.append(chunk(b"IDAT", zlib.compress(bytes(raw), level=6)))
    parts.append(chunk(b"IEND", b""))
    return b"".join(parts)


def _read_png_wav_meta(png_path):
    """Read embedded artpipe_wav JSON metadata from a cached waveform PNG."""
    try:
        with open(png_path, "rb") as f:
            head = f.read(512)
    except OSError:
        return None
    if len(head) < 33 or head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    while pos + 8 <= len(head):
        length = struct.unpack_from(">I", head, pos)[0]
        tag = head[pos + 4:pos + 8]
        body_end = pos + 8 + length
        if tag == b"tEXt" and body_end <= len(head):
            body = head[pos + 8:body_end]
            if body.startswith(b"artpipe_wav\x00"):
                try:
                    return json.loads(body[12:].decode("latin1"))
                except ValueError:
                    return None
        if tag == b"IDAT":
            break
        pos = body_end + 4
    return None


def _read_wav_envelope(wav_path, bins=320):
    """Return (meta_dict, [(peak, rms), ...]) from a WAV file using stdlib only."""
    try:
        data = Path(wav_path).read_bytes()
    except OSError:
        return None, None
    return _read_wav_envelope_bytes(data, bins=bins)


def _read_wav_envelope_bytes(data, bins=320):
    """Return (meta_dict, [(peak, rms), ...]) from WAV bytes using stdlib only."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if ch <= 0 or sr <= 0 or nframes <= 0:
                return None, None
            raw = wf.readframes(nframes)
        fmt_tag = 1
    except (wave.Error, EOFError, OSError):
        parsed = _parse_riff_wav_bytes(data)
        if not parsed:
            return None, None
        fmt_tag, ch, sr, sw, raw = parsed
        nframes = len(raw) // (ch * sw) if (ch * sw) else 0
        if nframes <= 0:
            return None, None

    meta = {
        "duration_s": round(nframes / sr, 3),
        "sample_rate": sr,
        "channels": ch,
        "sample_width": sw,
    }
    total_samples = nframes * ch
    if total_samples <= 0:
        return meta, [(0.0, 0.0)] * bins

    # Decode into a flat sequence of normalized floats only over sampled points per bin
    # so even multi-minute WAVs run in a few milliseconds.
    envelope = []
    frames_per_bin = nframes / bins
    frame_bytes = ch * sw
    for b in range(bins):
        f0 = int(b * frames_per_bin)
        f1 = max(f0 + 1, int((b + 1) * frames_per_bin))
        f1 = min(f1, nframes)
        span = f1 - f0
        # Cap per-bin sampling at 256 frames to stay O(bins * 256) = fast for long audio
        step = max(1, span // 256)
        peak = 0.0
        sq_sum = 0.0
        count = 0
        if fmt_tag == 1 and sw == 2:
            # Fast path for 16-bit PCM using array('h')
            slice_bytes = raw[f0 * frame_bytes:f1 * frame_bytes]
            vals = array.array("h")
            vals.frombytes(slice_bytes)
            if sys.byteorder != "little":
                vals.byteswap()
            stride = step * ch
            for idx in range(0, len(vals), stride):
                # Mix channels by taking max abs across channels at this frame
                s = 0.0
                for c in range(ch):
                    if idx + c < len(vals):
                        v = abs(vals[idx + c]) / 32768.0
                        if v > s:
                            s = v
                if s > peak:
                    peak = s
                sq_sum += s * s
                count += 1
        elif fmt_tag == 1 and sw == 1:
            for f in range(f0, f1, step):
                off = f * frame_bytes
                s = max(abs(raw[off + c] - 128) / 128.0 for c in range(ch))
                if s > peak:
                    peak = s
                sq_sum += s * s
                count += 1
        elif fmt_tag == 1 and sw == 3:
            for f in range(f0, f1, step):
                off = f * frame_bytes
                s = 0.0
                for c in range(ch):
                    o = off + c * 3
                    v = int.from_bytes(raw[o:o + 3], "little", signed=True)
                    av = abs(v) / 8388608.0
                    if av > s:
                        s = av
                if s > peak:
                    peak = s
                sq_sum += s * s
                count += 1
        elif fmt_tag == 1 and sw == 4:
            for f in range(f0, f1, step):
                off = f * frame_bytes
                s = 0.0
                for c in range(ch):
                    v = struct.unpack_from("<i", raw, off + c * 4)[0]
                    av = abs(v) / 2147483648.0
                    if av > s:
                        s = av
                if s > peak:
                    peak = s
                sq_sum += s * s
                count += 1
        elif fmt_tag == 3 and sw == 4:
            for f in range(f0, f1, step):
                off = f * frame_bytes
                s = 0.0
                for c in range(ch):
                    v = struct.unpack_from("<f", raw, off + c * 4)[0]
                    if math.isfinite(v):
                        av = min(1.0, abs(v))
                        if av > s:
                            s = av
                if s > peak:
                    peak = s
                sq_sum += s * s
                count += 1
        rms = math.sqrt(sq_sum / count) if count else 0.0
        envelope.append((min(1.0, peak), min(1.0, rms)))
    return meta, envelope


def _parse_riff_wav_bytes(data):
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    pos = 12
    fmt = None
    pcm = None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        csz = struct.unpack_from("<I", data, pos + 4)[0]
        body = data[pos + 8:pos + 8 + csz]
        if cid == b"fmt " and len(body) >= 16:
            ftag, ch, sr, _, _, bps = struct.unpack_from("<HHIIHH", body, 0)
            fmt = (ftag, ch, sr, bps // 8)
        elif cid == b"data":
            pcm = body
            break
        pos += 8 + csz + (csz & 1)
    if fmt and pcm is not None:
        return (*fmt, pcm)
    return None


def _render_waveform_png(envelope, width=320, height=64, meta=None):
    bg = (22, 27, 34)
    grid = (36, 44, 56)
    mid_col = (56, 68, 84)
    peak_col = (56, 152, 184)
    rms_col = (118, 224, 210)
    clip_col = (232, 93, 93)

    mid = height // 2
    max_h = mid - 4
    rows = [bytearray(bg * width) for _ in range(height)]
    # Subtle horizontal quarter lines and center line
    for y in (height // 4, (3 * height) // 4):
        rows[y] = bytearray(grid * width)
    rows[mid] = bytearray(mid_col * width)

    for x in range(min(width, len(envelope))):
        peak, rms = envelope[x]
        ph = int(round(peak * max_h))
        rh = int(round(rms * max_h))
        pcol = clip_col if peak >= 0.99 else peak_col
        for dy in range(-ph, ph + 1):
            y = mid + dy
            if 0 <= y < height:
                col = rms_col if abs(dy) <= rh else pcol
                off = x * 3
                rows[y][off:off + 3] = bytes(col)
    return _encode_png_rgb(width, height, rows, text_meta=meta)


def _get_or_make_waveform(wav_path, thumbs_dir, stats):
    """Return (thumb_path_or_None, wav_meta_or_None), caching under thumbs_dir."""
    try:
        st = wav_path.stat()
    except OSError:
        return None, None
    norm = os.path.normpath(str(wav_path))
    key = hashlib.sha256(f"{norm}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:16]
    thumb_path = thumbs_dir / f"wave-{key}.png"
    cached_meta = _read_png_wav_meta(thumb_path)
    if isinstance(cached_meta, dict):
        stats["thumbs_cached"] += 1
        return thumb_path, cached_meta

    meta, envelope = _read_wav_envelope(wav_path)
    if not envelope:
        return None, meta
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    png_bytes = _render_waveform_png(envelope, meta=meta)
    _write_export(thumb_path, png_bytes)
    stats["thumbs_generated"] += 1
    return thumb_path, meta


def _safe_resolve_step_file(step_dir, rel_str, run_root, home):
    """Resolve a path recorded in a manifest/review without escaping known roots."""
    if not rel_str:
        return None
    p = Path(rel_str)
    if p.is_absolute():
        return p if p.exists() else None
    # 1. Directly inside step_dir by basename or relative suffix
    cand = step_dir / p.name
    if cand.exists():
        return cand
    # 2. If rel_str is output/artpipe/<run>/<step>/<leaf>, look relative to run_dir
    parts = p.parts
    if len(parts) >= 4 and parts[:2] == ("output", "artpipe"):
        run_dir = step_dir.parent
        if parts[2] == run_dir.name:
            cand2 = run_dir.joinpath(*parts[3:])
            if cand2.exists():
                return cand2
    # 3. Relative to run_root (e.g., worktree root or archived worktree)
    if run_root is not None:
        cand3 = run_root / p
        if cand3.exists():
            return cand3
    # 4. Relative to shared runtime home
    cand4 = home / p
    if cand4.exists():
        return cand4
    return None


def _scan_manifest_dirs(home, include_worktrees):
    """Yield (source_type, source_label, run_root, manifest_path) fast and read-only."""
    def iter_runs(art_dir, src_type, src_label, run_root):
        try:
            entries = sorted(os.scandir(art_dir), key=lambda e: e.name)
        except OSError:
            return
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                yield (src_type, src_label, run_root, Path(entry.path) / "manifest.json")

    # 1. Runtime output/artpipe/*/manifest.json
    yield from iter_runs(home / "output/artpipe", "runtime", "runtime", home)

    # 2. Archived worktree evidence under output/worktrees/<name>/
    try:
        wt_archives = sorted(os.scandir(home / "output/worktrees"), key=lambda e: e.name)
    except OSError:
        wt_archives = []
    for wt in wt_archives:
        if not wt.is_dir(follow_symlinks=False):
            continue
        wt_path = Path(wt.path)
        label = f"archived:{wt.name}"
        for sub in ("artpipe", "output/artpipe", "test-evidence/test-runs"):
            yield from iter_runs(wt_path / sub, "archived_worktree", label, wt_path)

    # 3. Live worktrees under .worktrees/<project>/*/output/artpipe/*/manifest.json
    if include_worktrees:
        try:
            live_wts = sorted(os.scandir(home / ".worktrees" / home.name), key=lambda e: e.name)
        except OSError:
            live_wts = []
        for wt in live_wts:
            if not wt.is_dir(follow_symlinks=False):
                continue
            wt_path = Path(wt.path)
            art_dir = wt_path / "output/artpipe"
            try:
                run_entries = sorted(os.scandir(art_dir), key=lambda e: e.name)
            except OSError:
                continue
            branch = _worktree_branch(wt_path)
            for run_ent in run_entries:
                if run_ent.is_dir(follow_symlinks=False):
                    yield ("worktree", branch, wt_path, Path(run_ent.path) / "manifest.json")


def _scan_review_files(home, include_worktrees):
    """Yield (source_type, source_label, run_root, review_path) fast and read-only."""
    def iter_revs(rev_dir, src_type, src_label, run_root):
        try:
            entries = sorted(os.scandir(rev_dir), key=lambda e: e.name)
        except OSError:
            return
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                yield (src_type, src_label, run_root, Path(entry.path) / "review.json")

    yield from iter_revs(home / "output/review", "runtime", "runtime", home)

    try:
        wt_archives = sorted(os.scandir(home / "output/worktrees"), key=lambda e: e.name)
    except OSError:
        wt_archives = []
    for wt in wt_archives:
        if not wt.is_dir(follow_symlinks=False):
            continue
        wt_path = Path(wt.path)
        label = f"archived:{wt.name}"
        for sub in ("review", "output/review"):
            yield from iter_revs(wt_path / sub, "archived_worktree", label, wt_path)

    if include_worktrees:
        try:
            live_wts = sorted(os.scandir(home / ".worktrees" / home.name), key=lambda e: e.name)
        except OSError:
            live_wts = []
        for wt in live_wts:
            if not wt.is_dir(follow_symlinks=False):
                continue
            wt_path = Path(wt.path)
            rev_dir = wt_path / "output/review"
            try:
                rev_entries = sorted(os.scandir(rev_dir), key=lambda e: e.name)
            except OSError:
                continue
            branch = _worktree_branch(wt_path)
            for rev_ent in rev_entries:
                if rev_ent.is_dir(follow_symlinks=False):
                    yield ("worktree", branch, wt_path, Path(rev_ent.path) / "review.json")


def _scan_validation_reports(home):
    """Find output/validation/**/REPORT.md without walking heavy render subtrees."""
    reports = []
    skip_dirs = {"run", "frames", "views", "slices", "layers", "previews", "recovery", ".git"}
    val_root = home / "output/validation"
    if val_root.is_dir():
        stack = [(val_root, 0)]
        while stack:
            folder, depth = stack.pop()
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            for entry in entries:
                if entry.is_symlink():
                    continue
                if entry.is_file() and entry.name == "REPORT.md":
                    reports.append(Path(entry.path))
                elif entry.is_dir() and depth < 4 and entry.name not in skip_dirs:
                    stack.append((Path(entry.path), depth + 1))

    # Also check shallow REPORT.md under output/worktrees/<name>/validation/
    wt_archive = home / "output/worktrees"
    if wt_archive.is_dir():
        for wt in sorted(os.scandir(wt_archive), key=lambda e: e.name):
            if not wt.is_dir(follow_symlinks=False):
                continue
            vdir = Path(wt.path) / "validation"
            if vdir.is_dir():
                for p in sorted(vdir.glob("*/REPORT.md")):
                    if p.is_file():
                        reports.append(p)
                if (vdir / "REPORT.md").is_file():
                    reports.append(vdir / "REPORT.md")
    return sorted(set(reports))


def _parse_md_tables(text):
    """Extract markdown tables as list of (headers, rows)."""
    lines = text.splitlines()
    tables = []
    i = 0
    while i + 1 < len(lines):
        line = lines[i].strip()
        nxt = lines[i + 1].strip()
        if line.startswith("|") and nxt.startswith("|") and "---" in nxt:
            headers = [c.strip() for c in line.strip("|").split("|")]
            sep = [c.strip() for c in nxt.strip("|").split("|")]
            if len(headers) >= 2 and all(set(s) <= set("-: ") and "-" in s for s in sep):
                i += 2
                rows = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    rows.append(cells)
                    i += 1
                tables.append((headers, rows))
                continue
        i += 1
    return tables


def _strip_md(text):
    return MD_LINK_RE.sub(r"\1", text).replace("`", "").strip()


def _extract_links(cell, base_dir):
    out = []
    for label, href in MD_LINK_RE.findall(cell):
        href_clean = href.strip()
        if href_clean.startswith(("http://", "https://", "#")):
            continue
        target = Path(os.path.normpath(os.path.join(str(base_dir), href_clean)))
        out.append({"label": label.strip(), "href": href_clean, "path": target})
    return out


def _infer_kind_from_text(text):
    low = text.lower()
    for word in re.findall(r"[a-z0-9_]+", low):
        if word in WORKFLOW_KIND_HINTS:
            return WORKFLOW_KIND_HINTS[word]
    tokens = re.findall(r"[a-z][a-z0-9_]+", low)
    return tokens[0] if tokens else None


def _parse_report(report_path, home):
    """Parse a REPORT.md for before/after comparisons and validation workflow rows."""
    try:
        text = report_path.read_text(encoding="utf-8")
    except OSError:
        return [], []
    provenance = _read_json(report_path.parent / "provenance.json") or {}
    return _parse_report_text(text, report_path, provenance=provenance)


def _parse_report_text(text, report_path, *, provenance=None, check_files=True):
    """Parse REPORT.md markdown text into (before_after_items, validation_rows)."""
    report_path = Path(report_path)
    base_dir = report_path.parent
    date_str, ts_str = _date_from_text_or_path(report_path, text)
    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    report_title = title_match.group(1).strip() if title_match else base_dir.name
    provenance = provenance or {}
    before_after = []
    val_rows = []

    for headers, rows in _parse_md_tables(text):
        low_headers = [h.lower() for h in headers]

        # Check for before/after comparison table
        before_idx = next(
            (idx for idx, h in enumerate(low_headers) if any(k in h for k in BEFORE_HEADERS)),
            None,
        )
        after_idx = next(
            (idx for idx, h in enumerate(low_headers) if idx != before_idx and any(k in h for k in AFTER_HEADERS)),
            None,
        )
        if before_idx is not None and after_idx is not None:
            verdict_idx = next(
                (idx for idx, h in enumerate(low_headers) if "verdict" in h or "status" in h),
                None,
            )
            notes_idx = next(
                (
                    idx for idx, h in enumerate(low_headers)
                    if any(k in h for k in ("limit", "note", "comment", "detail"))
                ),
                None,
            )
            for row in rows:
                if max(before_idx, after_idx) >= len(row):
                    continue
                b_links = _extract_links(row[before_idx], base_dir)
                a_links = _extract_links(row[after_idx], base_dir)
                b_imgs = [lk for lk in b_links if lk["path"].suffix.lower() in IMAGE_EXTS]
                a_imgs = [lk for lk in a_links if lk["path"].suffix.lower() in IMAGE_EXTS]
                if not b_imgs and not a_imgs:
                    continue
                row_title = _strip_md(row[0]) if row else "Comparison"
                seed_m = re.search(r"\b(\d{2,})\b", row_title)
                before_after.append({
                    "title": row_title,
                    "kind_hint": _infer_kind_from_text(row_title),
                    "seed": int(seed_m.group(1)) if seed_m else None,
                    "verdict": _strip_md(row[verdict_idx]) if verdict_idx is not None and verdict_idx < len(row) else "",
                    "before_image": b_imgs[0]["path"] if b_imgs else None,
                    "before_label": b_imgs[0]["label"] if b_imgs else headers[before_idx],
                    "before_text": _strip_md(row[before_idx]),
                    "after_image": a_imgs[0]["path"] if a_imgs else None,
                    "after_label": a_imgs[0]["label"] if a_imgs else headers[after_idx],
                    "after_text": _strip_md(row[after_idx]),
                    "notes": _strip_md(row[notes_idx]) if notes_idx is not None and notes_idx < len(row) else "",
                    "report_path": report_path,
                    "report_title": report_title,
                    "date": date_str,
                    "timestamp": ts_str,
                })
            continue

        # Check for workflow validation table (Workflow | Status | Seed | ... | Output | Review)
        wf_idx = next((idx for idx, h in enumerate(low_headers) if "workflow" in h or "kind" in h), None)
        st_idx = next((idx for idx, h in enumerate(low_headers) if "status" in h), None)
        out_idx = next((idx for idx, h in enumerate(low_headers) if "output" in h), None)
        rev_idx = next((idx for idx, h in enumerate(low_headers) if "review" in h), None)
        seed_idx = next((idx for idx, h in enumerate(low_headers) if "seed" in h), None)
        if wf_idx is not None and st_idx is not None and out_idx is not None:
            for row in rows:
                if max(wf_idx, st_idx, out_idx) >= len(row):
                    continue
                wf_links = _extract_links(row[wf_idx], base_dir)
                wf_key = wf_links[0]["href"].split("/")[0] if wf_links and "/" in wf_links[0]["href"] else _strip_md(row[wf_idx]).split("·")[0].strip().lower()
                wf_name = _strip_md(row[wf_idx])
                status_text = _strip_md(row[st_idx])
                seed_val = None
                if seed_idx is not None and seed_idx < len(row):
                    sm = re.search(r"\d+", row[seed_idx])
                    if sm:
                        seed_val = int(sm.group(0))
                out_links = _extract_links(row[out_idx], base_dir)
                rev_links = _extract_links(row[rev_idx], base_dir) if rev_idx is not None and rev_idx < len(row) else []
                review_text = _strip_md(row[rev_idx]) if rev_idx is not None and rev_idx < len(row) else ""

                prov_entry = provenance.get(wf_key) if isinstance(provenance, dict) else None
                run_id = None
                step_types = []
                if isinstance(prov_entry, dict):
                    mf_rel = prov_entry.get("manifest") or ""
                    parts = Path(mf_rel).parts
                    if len(parts) >= 3 and parts[:2] == ("output", "artpipe"):
                        run_id = parts[2]
                    step_types = list(prov_entry.get("step_types") or [])

                preview_imgs = [
                    lk["path"] for lk in (out_links + rev_links)
                    if lk["path"].suffix.lower() in IMAGE_EXTS and (not check_files or lk["path"].is_file())
                ]
                spectrograms = [p for p in preview_imgs if "spectro" in p.name.lower()]
                non_spec_imgs = [p for p in preview_imgs if "spectro" not in p.name.lower()]

                val_rows.append({
                    "workflow": wf_name,
                    "workflow_key": wf_key,
                    "kind_hint": WORKFLOW_KIND_HINTS.get(wf_key) or (step_types[-1] if step_types else _infer_kind_from_text(wf_name)),
                    "step_types": step_types,
                    "status": status_text,
                    "seed": seed_val,
                    "run_id": run_id,
                    "outputs": [lk["path"] for lk in out_links],
                    "preview_images": non_spec_imgs,
                    "spectrograms": spectrograms,
                    "review_text": review_text,
                    "report_path": report_path,
                    "report_title": report_title,
                    "date": date_str,
                    "timestamp": ts_str,
                })

    return before_after, val_rows


def _build_flipbook_anim(flipbook_path, step_dir, step_row, run_root, home):
    """Parse flipbook.json and locate its atlas image."""
    meta = _read_json(flipbook_path)
    if not isinstance(meta, dict):
        return None
    image_name = meta.get("image")
    if not image_name:
        return None
    atlas_img = None
    # 1. Check sibling in same directory (e.g. review bundle)
    cand = flipbook_path.parent / image_name
    if cand.is_file():
        atlas_img = cand
    # 2. Check recorded step inputs
    if atlas_img is None and isinstance(step_row, dict):
        for inp in (step_row.get("inputs") or {}).values():
            if not isinstance(inp, dict):
                continue
            p = _safe_resolve_step_file(step_dir, inp.get("path"), run_root, home)
            if p and p.is_file():
                if p.name == image_name:
                    atlas_img = p
                    break
                sib = p.parent / image_name
                if sib.is_file():
                    atlas_img = sib
                    break
    if atlas_img is None:
        return None

    atlas_size = meta.get("atlas_size") or _image_dimensions(atlas_img)
    frame_size = meta.get("frame_size")
    uvs = meta.get("uvs") or []
    timeline = meta.get("timeline") or {}
    durations = timeline.get("durations_ms") or []
    fps = timeline.get("fps") or meta.get("fps") or 12
    default_ms = max(16, int(round(1000.0 / fps))) if fps else 83

    if not atlas_size or not uvs:
        return None
    aw, ah = atlas_size[0], atlas_size[1]
    frames = []
    for idx, uv in enumerate(uvs):
        if not isinstance(uv, list) or len(uv) != 4:
            continue
        x = int(round(uv[0] * aw))
        y = int(round(uv[1] * ah))
        w = max(1, int(round((uv[2] - uv[0]) * aw)))
        h = max(1, int(round((uv[3] - uv[1]) * ah)))
        ms = int(durations[idx]) if idx < len(durations) and durations[idx] else default_ms
        frames.append({"x": x, "y": y, "w": w, "h": h, "ms": max(16, ms), "ox": 0, "oy": 0, "rot": False})
    if not frames:
        return None
    fw = frame_size[0] if frame_size else frames[0]["w"]
    fh = frame_size[1] if frame_size else frames[0]["h"]
    return {
        "mode": "atlas",
        "atlas_path": atlas_img,
        "sheet_w": aw,
        "sheet_h": ah,
        "frame_w": fw,
        "frame_h": fh,
        "frames": frames,
        "loop": bool(meta.get("loop", True)),
        "fps": round(float(fps), 2) if fps else None,
    }


def _build_atlas_anim(atlas_json_path, sheet_path):
    """Parse atlas.json paired with atlas.png / sheet.png."""
    meta = _read_json(atlas_json_path)
    if not isinstance(meta, dict) or not sheet_path or not sheet_path.is_file():
        return None
    raw_frames = meta.get("frames")
    if not isinstance(raw_frames, list) or len(raw_frames) < 2:
        return None
    dims = _image_dimensions(sheet_path)
    if not dims:
        return None
    aw, ah = dims
    frames = []
    max_w, max_h = 0, 0
    for fr in raw_frames:
        if not isinstance(fr, dict) or not isinstance(fr.get("frame"), dict):
            continue
        rect = fr["frame"]
        w, h = int(rect.get("w", 0)), int(rect.get("h", 0))
        if w <= 0 or h <= 0:
            continue
        ss = fr.get("sourceSize") if isinstance(fr.get("sourceSize"), dict) else {}
        so = fr.get("sourceOffset") if isinstance(fr.get("sourceOffset"), dict) else {}
        sw = int(ss.get("w", w))
        sh = int(ss.get("h", h))
        max_w = max(max_w, sw)
        max_h = max(max_h, sh)
        ms = int(fr.get("duration") or 83)
        frames.append({
            "x": int(rect.get("x", 0)),
            "y": int(rect.get("y", 0)),
            "w": w,
            "h": h,
            "ms": max(16, ms),
            "ox": int(so.get("x", 0)),
            "oy": int(so.get("y", 0)),
            "rot": bool(fr.get("rotated", False)),
        })
    if len(frames) < 2:
        return None
    avg_ms = sum(f["ms"] for f in frames) / len(frames)
    return {
        "mode": "atlas",
        "atlas_path": sheet_path,
        "sheet_w": aw,
        "sheet_h": ah,
        "frame_w": max_w or frames[0]["w"],
        "frame_h": max_h or frames[0]["h"],
        "frames": frames,
        "loop": bool(meta.get("loop", True)),
        "fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else None,
    }


def _build_25d_anim(record_path):
    """Parse 25d.json if it contains an animated clip with >= 2 keys."""
    meta = _read_json(record_path)
    if not isinstance(meta, dict) or meta.get("schema") != "artpipe.25d.v1":
        return None
    pages = meta.get("pages") or []
    rframes = meta.get("frames") or []
    clips = meta.get("clips") or []
    if not pages or not rframes or not clips:
        return None
    clip = next((c for c in clips if isinstance(c, dict) and len(c.get("keys") or []) >= 2), None)
    if not clip:
        return None
    first_idx = int(clip["keys"][0]["frame"])
    if not 0 <= first_idx < len(rframes):
        return None
    first_f = rframes[first_idx]
    page_idx = int(first_f.get("page", 0))
    if page_idx >= len(pages):
        return None
    page = pages[page_idx]
    atlas_img = record_path.parent / str(page.get("image", ""))
    if not atlas_img.is_file():
        return None
    size = page.get("size") or _image_dimensions(atlas_img)
    if not size:
        return None
    frames = []
    max_w, max_h = 0, 0
    for key in clip["keys"]:
        fi = int(key["frame"])
        if fi >= len(rframes):
            continue
        fobj = rframes[fi]
        if int(fobj.get("page", 0)) != page_idx:
            continue
        x, y, w, h = [int(v) for v in fobj["rect"]]
        ss = fobj.get("source_size") or [w, h]
        off = fobj.get("offset") or [0, 0]
        max_w = max(max_w, int(ss[0]))
        max_h = max(max_h, int(ss[1]))
        frames.append({
            "x": x, "y": y, "w": w, "h": h,
            "ms": max(16, int(key.get("duration_ms", 83))),
            "ox": int(off[0]), "oy": int(off[1]),
            "rot": bool(fobj.get("rotated", False)),
        })
    if len(frames) < 2:
        return None
    avg_ms = sum(f["ms"] for f in frames) / len(frames)
    return {
        "mode": "atlas",
        "atlas_path": atlas_img,
        "sheet_w": int(size[0]),
        "sheet_h": int(size[1]),
        "frame_w": max_w,
        "frame_h": max_h,
        "frames": frames,
        "loop": bool(clip.get("loop", True)),
        "fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else None,
    }


def _build_frames_anim(frame_paths, frames_json_path=None, default_fps=12):
    """Build frame-sequence animation spec from ordered PNG paths."""
    existing = [p for p in frame_paths if p.is_file()]
    if len(existing) < 2:
        return None
    fps = default_fps
    loop = True
    durations = None
    if frames_json_path and frames_json_path.is_file():
        meta = _read_json(frames_json_path)
        if isinstance(meta, dict):
            if meta.get("fps"):
                fps = float(meta["fps"])
            if "loop" in meta:
                loop = bool(meta["loop"])
            if isinstance(meta.get("durations_ms"), list):
                durations = [max(16, int(d)) for d in meta["durations_ms"]]
    default_ms = max(16, int(round(1000.0 / fps))) if fps > 0 else 83
    if not durations or len(durations) != len(existing):
        durations = [default_ms] * len(existing)
    dims = _image_dimensions(existing[0])
    return {
        "mode": "frames",
        "frame_paths": existing,
        "durations_ms": durations,
        "frame_w": dims[0] if dims else 256,
        "frame_h": dims[1] if dims else 256,
        "loop": loop,
        "fps": round(float(fps), 2) if fps else None,
    }


def _find_step_files(step_dir, recorded_files, review_files_dir=None):
    """Return sorted relative_leaf -> Path mapping via shallow scandir (fast on slow FS)."""
    found = {}

    def scan_dir(base):
        if not base or not base.is_dir():
            return
        try:
            top = sorted(os.scandir(base), key=lambda e: e.name)
        except OSError:
            return
        for entry in top:
            if entry.is_file(follow_symlinks=False):
                found.setdefault(entry.name, Path(entry.path))
            elif entry.is_dir(follow_symlinks=False) and entry.name in ("frames", "previews", "cues", "variations", "layers"):
                try:
                    subs = sorted(os.scandir(entry.path), key=lambda e: e.name)
                except OSError:
                    continue
                for sub in subs:
                    if sub.is_file(follow_symlinks=False):
                        found.setdefault(f"{entry.name}/{sub.name}", Path(sub.path))

    scan_dir(step_dir)
    if review_files_dir is not None and review_files_dir != step_dir:
        scan_dir(review_files_dir)
    if not found and isinstance(recorded_files, dict):
        for leaf in sorted(recorded_files):
            p = step_dir / leaf
            if p.is_file():
                found[leaf] = p
    return found


def _extract_step_media(entry, sibling_entries, glb_preview_index, thumbs_dir, thumb_stats, missing_media):
    """Resolve media presentation (animation, video, audio, glb+preview, image, or data)."""
    kind = entry["kind"]
    step_dir = entry["step_dir"]
    files_map = _find_step_files(step_dir, entry.get("files"), entry.get("review_files_dir"))
    primary = entry.get("primary_path")
    if primary is not None:
        # Resolve against already-scanned files_map before hitting stat()
        if primary.name in files_map:
            primary = files_map[primary.name]
        else:
            raw_rel = (entry.get("result") or {}).get("path")
            resolved_p = _safe_resolve_step_file(step_dir, raw_rel, entry.get("run_root"), entry.get("home")) if raw_rel else None
            if resolved_p is not None:
                primary = resolved_p
            elif not primary.exists():
                missing_media.append(str(primary))
                primary = None

    # Helper to extract audio tracks for any audio-producing step
    audio_files = [
        (leaf, p) for leaf, p in sorted(files_map.items())
        if p.suffix.lower() in AUDIO_EXTS
    ]
    if primary and primary.suffix.lower() in AUDIO_EXTS and all(p != primary for _, p in audio_files):
        audio_files.insert(0, (primary.name, primary))

    # 1. Video
    video_files = [
        (leaf, p) for leaf, p in sorted(files_map.items())
        if p.suffix.lower() in VIDEO_EXTS
    ]
    if primary and primary.suffix.lower() in VIDEO_EXTS and all(p != primary for _, p in video_files):
        video_files.insert(0, (primary.name, primary))
    if video_files:
        _, vpath = video_files[0]
        return {
            "type": "video",
            "src_path": vpath,
            "companions": [p for _, p in video_files[1:4]],
        }

    # 2. Audio
    if kind in AUDIO_KINDS or (primary and primary.suffix.lower() in AUDIO_EXTS):
        tracks = []
        # Prefer .wav first for waveform generation; keep .ogg/.opus as extra links
        wav_by_stem = {p.stem: p for _, p in audio_files if p.suffix.lower() == ".wav"}
        ordered_audio = sorted(
            audio_files,
            key=lambda item: (0 if item[1].suffix.lower() == ".wav" else 1, item[0]),
        )
        # If audiopack has master.wav + master.ogg + master.opus, put wav first and still expose others
        for leaf, apath in ordered_audio[:6]:
            wav_for_wave = apath if apath.suffix.lower() == ".wav" else wav_by_stem.get(apath.stem)
            thumb_path, wav_meta = (
                _get_or_make_waveform(wav_for_wave, thumbs_dir, thumb_stats)
                if wav_for_wave is not None
                else (None, None)
            )
            tracks.append({
                "label": leaf,
                "path": apath,
                "waveform_path": thumb_path,
                "wav_meta": wav_meta,
            })
        audio_json = _read_json(files_map["audio.json"]) if "audio.json" in files_map else None
        cues_text = _read_audio_cues(files_map)
        spectrograms = list(entry.get("validation_spectrograms") or [])
        for leaf, p in files_map.items():
            if p.suffix.lower() in IMAGE_EXTS and "spectro" in leaf.lower() and p not in spectrograms:
                spectrograms.append(p)
        return {
            "type": "audio",
            "tracks": tracks,
            "extra_audio_count": max(0, len(ordered_audio) - 6),
            "audio_json": audio_json if isinstance(audio_json, dict) else None,
            "cues_text": cues_text,
            "spectrograms": spectrograms[:2],
        }

    # 3. 3D GLB (use existing preview image or turntable frames, NEVER a JS 3D viewer)
    if (primary and primary.suffix.lower() in MESH_EXTS) or any(p.suffix.lower() in MESH_EXTS for p in files_map.values()):
        glb_path = primary if (primary and primary.suffix.lower() in MESH_EXTS) else next(
            p for p in files_map.values() if p.suffix.lower() in MESH_EXTS
        )
        preview = _find_glb_preview(entry, files_map, sibling_entries, glb_preview_index, glb_path)
        mesh_meta = _read_mesh_meta(files_map, entry.get("result"))
        return {
            "type": "glb",
            "glb_path": glb_path,
            "preview": preview,
            "mesh_meta": mesh_meta,
        }

    # 4. Flipbook / Sprite sheet animations
    anim = _detect_animation(files_map, step_dir, entry)
    if anim:
        return {"type": "animation", "anim": anim, "primary_path": primary}

    # 5. Raster Images (including JSON-primary visual kinds like litsprite/impostor/animexport)
    img_candidates = _rank_step_images(primary, files_map, entry.get("validation_images") or [])
    if img_candidates:
        main_img = img_candidates[0]
        dims = _image_dimensions(main_img)
        is_pixel = kind in PIXEL_KINDS or (dims is not None and max(dims) <= 128)
        return {
            "type": "image",
            "src_path": main_img,
            "dims": dims,
            "pixel_art": is_pixel,
            "companions": img_candidates[1:8],
        }

    # 6. Reports / text / packages
    summary = _read_data_summary(primary, files_map)
    return {
        "type": "data",
        "primary_path": primary,
        "files": list(files_map.values())[:10],
        "summary": summary,
    }


def _read_audio_cues(files_map):
    if "cues.json" in files_map:
        data = _read_json(files_map["cues.json"])
        if isinstance(data, list):
            parts = [str(item.get("text", "")).strip() for item in data if isinstance(item, dict) and item.get("text")]
            if parts:
                return " / ".join(parts)[:240]
        elif isinstance(data, dict) and isinstance(data.get("cues"), list):
            parts = [str(item.get("text", "")).strip() for item in data["cues"] if isinstance(item, dict) and item.get("text")]
            if parts:
                return " / ".join(parts)[:240]
    return ""


def _read_mesh_meta(files_map, result):
    meta = {}
    for name in ("mesh.json", "glbcheck.json", "meshprep.json", "lathe.json"):
        if name in files_map:
            data = _read_json(files_map[name])
            if isinstance(data, dict):
                for k in ("triangles", "vertices", "open_edges", "nonmanifold_edges", "degenerate_faces", "primitives", "materials"):
                    if k in data and k not in meta:
                        meta[k] = data[k]
                topo = data.get("topology")
                if isinstance(topo, dict):
                    for k in ("triangles", "open_edges", "nonmanifold_edges", "degenerate_faces"):
                        if k in topo and k not in meta:
                            meta[k] = topo[k]
    if isinstance(result, dict):
        for k in ("triangles", "open_edges", "nonmanifold_edges", "bytes"):
            if k in result and k not in meta:
                meta[k] = result[k]
    return meta


def _detect_animation(files_map, step_dir, entry):
    # Priority 1: flipbook.json
    if "flipbook.json" in files_map:
        anim = _build_flipbook_anim(
            files_map["flipbook.json"], step_dir, entry.get("raw_step"), entry.get("run_root"), entry.get("home")
        )
        if anim:
            return anim
    # Priority 2: atlas.json + atlas.png / sheet.png
    if "atlas.json" in files_map:
        sheet = files_map.get("atlas.png") or files_map.get("sheet.png")
        anim = _build_atlas_anim(files_map["atlas.json"], sheet)
        if anim:
            return anim
    # Priority 3: 25d.json with animated clips
    if "25d.json" in files_map:
        anim = _build_25d_anim(files_map["25d.json"])
        if anim:
            return anim
    # Priority 4: frames/*.png or previews/angle_*.png
    frame_paths = [p for leaf, p in sorted(files_map.items()) if leaf.startswith("frames/") and p.suffix.lower() in IMAGE_EXTS]
    if len(frame_paths) >= 2:
        return _build_frames_anim(frame_paths, files_map.get("frames.json"))
    preview_angles = [p for leaf, p in sorted(files_map.items()) if leaf.startswith("previews/") and p.suffix.lower() in IMAGE_EXTS]
    if len(preview_angles) >= 2:
        return _build_frames_anim(preview_angles, default_fps=6)
    return None


def _find_glb_preview(entry, files_map, sibling_entries, glb_preview_index, glb_path):
    """Locate an existing preview image or turntable animation for a GLB without a 3D viewer."""
    # 1. Frames / previews / atlas inside the same step directory
    anim = _detect_animation(files_map, entry["step_dir"], entry)
    if anim:
        return {"kind": "animation", "anim": anim, "source": "step"}
    local_imgs = _rank_step_images(None, files_map, [])
    if local_imgs:
        return {"kind": "image", "src_path": local_imgs[0], "dims": _image_dimensions(local_imgs[0]), "source": "step"}

    # 2. Sibling atlas/flipbook/voxstack step in the same run
    for sib in sibling_entries:
        if sib["step_id"] == entry["step_id"] or sib["state"] != "ok":
            continue
        if sib["kind"] in ("atlas", "flipbook", "voxstack", "dirsprite"):
            sib_files = _find_step_files(sib["step_dir"], sib.get("files"), sib.get("review_files_dir"))
            sib_anim = _detect_animation(sib_files, sib["step_dir"], sib)
            if sib_anim:
                return {"kind": "animation", "anim": sib_anim, "source": f"sibling:{sib['step_id']}"}
            sib_imgs = _rank_step_images(sib.get("primary_path"), sib_files, [])
            if sib_imgs:
                return {"kind": "image", "src_path": sib_imgs[0], "dims": _image_dimensions(sib_imgs[0]), "source": f"sibling:{sib['step_id']}"}

    # 3. Validation preview images (e.g. views/run/*/atlas.png or views/frames.png)
    for vimg in entry.get("validation_images") or []:
        if not vimg.is_file():
            continue
        atlas_json = vimg.with_name("atlas.json")
        if atlas_json.is_file():
            vanim = _build_atlas_anim(atlas_json, vimg)
            if vanim:
                return {"kind": "animation", "anim": vanim, "source": "validation"}
        return {"kind": "image", "src_path": vimg, "dims": _image_dimensions(vimg), "source": "validation"}

    # 4. Cross-run bake/preview that took this GLB as input
    res = entry.get("result") or {}
    sha = res.get("sha256")
    rel_path = res.get("path")
    for key in (sha, rel_path, str(glb_path)):
        if key and key in glb_preview_index:
            other = glb_preview_index[key]
            other_files = _find_step_files(other["step_dir"], other.get("files"), other.get("review_files_dir"))
            oanim = _detect_animation(other_files, other["step_dir"], other)
            if oanim:
                return {"kind": "animation", "anim": oanim, "source": f"run:{other['run_id']}"}
            oimgs = _rank_step_images(other.get("primary_path"), other_files, [])
            if oimgs:
                return {"kind": "image", "src_path": oimgs[0], "dims": _image_dimensions(oimgs[0]), "source": f"run:{other['run_id']}"}

    return None


def _rank_step_images(primary, files_map, validation_images):
    """Order candidate preview PNGs with primary/albedo/preview/atlas first."""
    candidates = []
    seen = set()

    def add(p):
        if p and p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            rp = os.path.normpath(str(p))
            if rp not in seen:
                seen.add(rp)
                candidates.append(p)

    add(primary)
    preferred = (
        "pixel.png", "preview.png", "albedo.png", "pass-01.png", "retouched.png",
        "upscaled.png", "normal.png", "depth.png", "atlas.png", "sheet.png",
        "light-left.png", "light-right.png", "strip.png",
    )
    for name in preferred:
        if name in files_map:
            add(files_map[name])
    for leaf, p in sorted(files_map.items()):
        if not leaf.startswith("frames/") and not leaf.startswith("slices/"):
            add(p)
    for p in validation_images:
        add(p)
    return candidates


def _read_data_summary(primary, files_map):
    if primary and primary.is_file():
        suf = primary.suffix.lower()
        if suf in (".vtt", ".srt", ".txt"):
            try:
                return primary.read_text(encoding="utf-8", errors="replace").strip()[:400]
            except OSError:
                return ""
        if suf == ".json":
            data = _read_json(primary)
            if isinstance(data, dict):
                compact = {}
                for k, v in data.items():
                    if isinstance(v, (str, int, float, bool)) or v is None:
                        compact[k] = v
                    elif isinstance(v, list) and len(v) <= 5 and all(isinstance(x, (str, int, float)) for x in v):
                        compact[k] = v
                    if len(compact) >= 8:
                        break
                if compact:
                    return json.dumps(compact, ensure_ascii=False)
    return ""


def collect(
    *,
    code_root=CODE_ROOT,
    home=None,
    kinds=None,
    date=None,
    since=None,
    until=None,
    include_worktrees=True,
):
    """Scan all configured Artpipe sources read-only and return structured items."""
    home = art_paths._resolve(Path(home if home is not None else art_paths.runtime_home))
    date = _parse_date_opt(date, "--date")
    since = _parse_date_opt(since, "--since")
    until = _parse_date_opt(until, "--until")
    if date:
        since = date if since is None else max(since, date)
        until = date if until is None else min(until, date)
    kind_filter = None
    if kinds:
        import showcase
        kind_filter = set(kinds)
        for k in list(kind_filter):
            if k in showcase.MERGED:
                kind_filter.update(showcase.MERGED[k][2])

    lock_by_file, lock_by_group = _load_lock_licenses(code_root)
    source_counts = {"manifests": 0, "reviews": 0, "reports": 0}

    entries = []
    entries_by_run_step = {}
    entries_by_run = {}
    glb_preview_index = {}

    # 1. Scan manifests
    for src_type, src_label, run_root, mf_path in _scan_manifest_dirs(home, include_worktrees):
        data = _read_json(mf_path)
        if not isinstance(data, dict):
            continue
        source_counts["manifests"] += 1
        run_id = str(data.get("id") or mf_path.parent.name)
        date_str, ts_str = _timestamp_from_run_id(run_id)
        if not date_str:
            date_str, ts_str = _timestamp_from_mtime(mf_path)
        job_steps = {
            s["id"]: s for s in (data.get("job") or {}).get("steps", [])
            if isinstance(s, dict) and "id" in s
        }
        run_entries = []
        for step in data.get("steps") or []:
            if not isinstance(step, dict) or "id" not in step:
                continue
            sid = str(step["id"])
            jstep = job_steps.get(sid) or {}
            kind = str(jstep.get("kind") or (step.get("provenance") or {}).get("kind") or "unknown").lower()
            step_dir = mf_path.parent / sid
            res = step.get("result") if isinstance(step.get("result"), dict) else {}
            primary_rel = res.get("path")
            primary = (step_dir / Path(primary_rel).name) if primary_rel else None

            checks = step.get("checks") if isinstance(step.get("checks"), list) else []
            warnings = res.get("warnings") if isinstance(res.get("warnings"), list) else []
            licenses = _extract_model_licenses(step, data, lock_by_file, lock_by_group)
            entry = {
                "uid": f"{src_type}:{src_label}:{run_id}:{sid}",
                "kind": kind,
                "step_id": sid,
                "run_id": run_id,
                "state": str(step.get("state") or "unknown"),
                "date": date_str,
                "timestamp": ts_str,
                "seed": jstep.get("seed"),
                "seconds": step.get("seconds"),
                "source_type": src_type,
                "source_label": src_label,
                "run_root": run_root,
                "home": home,
                "manifest_path": mf_path,
                "step_dir": step_dir,
                "primary_path": primary,
                "result": res,
                "files": step.get("files") if isinstance(step.get("files"), dict) else {},
                "checks": checks,
                "warnings": warnings,
                "licenses": licenses,
                "rights": "",
                "defects": "",
                "manual_edits": "",
                "reviewer": "",
                "review_state": "",
                "reviewed": False,
                "human_reviewed": False,
                "review_path": None,
                "review_files_dir": None,
                "validation_status": "",
                "validation_notes": "",
                "validation_report": None,
                "validation_images": [],
                "validation_spectrograms": [],
                "raw_step": step,
            }
            entries.append(entry)
            run_entries.append(entry)
            entries_by_run.setdefault(run_id, []).append(entry)
            # Prefer runtime over worktree/archived when mapping by (run_id, step_id)
            key = (run_id, sid)
            if key not in entries_by_run_step or src_type == "runtime":
                entries_by_run_step[key] = entry

            # Index cross-run GLB previews (atlas/voxstack steps that consumed a .glb)
            if entry["state"] == "ok" and kind in ("atlas", "voxstack", "dirsprite"):
                for inp in (step.get("inputs") or {}).values():
                    if not isinstance(inp, dict):
                        continue
                    ipath = str(inp.get("path") or "")
                    if Path(ipath).suffix.lower() in MESH_EXTS:
                        if inp.get("sha256"):
                            glb_preview_index.setdefault(inp["sha256"], entry)
                        glb_preview_index.setdefault(ipath, entry)

        # Attach sibling step list reference on each run entry
        for ent in run_entries:
            ent["siblings"] = run_entries

    # 2. Scan review bundles and merge onto runs (or add standalone if run absent)
    for src_type, src_label, run_root, rf_path in _scan_review_files(home, include_worktrees):
        data = _read_json(rf_path)
        if not isinstance(data, dict):
            continue
        source_counts["reviews"] += 1
        top_state = str(data.get("state") or "pending")
        top_reviewer = str(data.get("reviewer") or "")
        mf_rel = str(data.get("manifest") or "")
        mf_parts = Path(mf_rel).parts
        run_id = mf_parts[2] if len(mf_parts) >= 3 and mf_parts[:2] == ("output", "artpipe") else "-".join(rf_path.parent.name.split("-")[:2])
        date_str, ts_str = _timestamp_from_run_id(run_id)
        if not date_str:
            date_str, ts_str = _timestamp_from_mtime(rf_path)
        top_warnings = data.get("warnings") if isinstance(data.get("warnings"), dict) else {}

        for asset in data.get("assets") or []:
            if not isinstance(asset, dict):
                continue
            sid = str(asset.get("id") or "asset")
            kind = str(asset.get("kind") or "unknown").lower()
            reviewer = str(asset.get("reviewer") or top_reviewer or "")
            asset_reviewed = bool(asset.get("reviewed"))
            is_rev = top_state.lower() != "superseded" and (
                asset_reviewed or top_state.lower() in REVIEWED_STATES
            )
            human_rev = is_human_review(
                is_rev,
                reviewer,
                top_state,
                human_reviewed=asset.get("human_reviewed"),
                reviewer_type=asset.get("reviewer_type") or data.get("reviewer_type"),
            )
            asset_dir = rf_path.parent / sid
            target = entries_by_run_step.get((run_id, sid))
            if target is not None:
                # Upgrade review metadata (prefer human > reviewed > pending, or newer)
                should_update = (
                    (human_rev and not target["human_reviewed"])
                    or (is_rev and not target["reviewed"])
                    or not target["review_path"]
                    or (is_rev and target["reviewed"] and ts_str >= target["timestamp"])
                )
                if should_update:
                    target["reviewed"] = target["reviewed"] or is_rev
                    target["human_reviewed"] = target["human_reviewed"] or human_rev
                    if reviewer:
                        target["reviewer"] = reviewer
                    target["review_state"] = top_state
                    target["review_path"] = rf_path
                    target["review_files_dir"] = asset_dir if asset_dir.is_dir() else None
                    if asset.get("rights"):
                        target["rights"] = str(asset["rights"])
                    if asset.get("defects"):
                        target["defects"] = str(asset["defects"])
                    if asset.get("manual_edits"):
                        target["manual_edits"] = str(asset["manual_edits"])
                    if not target["checks"] and isinstance(asset.get("checks"), list):
                        target["checks"] = asset["checks"]
                    if not target["licenses"] and isinstance(asset.get("provenance"), dict):
                        target["licenses"] = _extract_model_licenses(asset, {}, lock_by_file, lock_by_group)
                continue

            # Standalone review bundle (original run not present)
            files_dict = asset.get("files") if isinstance(asset.get("files"), dict) else {}
            primary_leaf = next(iter(files_dict), None)
            primary_path = (asset_dir / primary_leaf) if primary_leaf else None
            entry = {
                "uid": f"review:{src_label}:{rf_path.parent.name}:{sid}",
                "kind": kind,
                "step_id": sid,
                "run_id": run_id,
                "state": "ok",
                "date": date_str,
                "timestamp": ts_str,
                "seed": asset.get("seed"),
                "seconds": None,
                "source_type": "review" if src_type == "runtime" else src_type,
                "source_label": "review" if src_type == "runtime" else src_label,
                "run_root": run_root,
                "home": home,
                "manifest_path": None,
                "step_dir": asset_dir,
                "primary_path": primary_path,
                "result": {},
                "files": files_dict,
                "checks": asset.get("checks") if isinstance(asset.get("checks"), list) else [],
                "warnings": top_warnings.get(sid) if isinstance(top_warnings.get(sid), list) else [],
                "licenses": _extract_model_licenses(asset, {}, lock_by_file, lock_by_group),
                "rights": str(asset.get("rights") or ""),
                "defects": str(asset.get("defects") or ""),
                "manual_edits": str(asset.get("manual_edits") or ""),
                "reviewer": reviewer,
                "review_state": top_state,
                "reviewed": is_rev,
                "human_reviewed": human_rev,
                "review_path": rf_path,
                "review_files_dir": asset_dir if asset_dir.is_dir() else None,
                "validation_status": "",
                "validation_notes": "",
                "validation_report": None,
                "validation_images": [],
                "validation_spectrograms": [],
                "raw_step": {},
                "siblings": [],
            }
            entries.append(entry)
            entries_by_run_step[(run_id, sid)] = entry

    # 3. Scan validation REPORT.md files
    before_after = []
    for report_path in _scan_validation_reports(home):
        source_counts["reports"] += 1
        ba_items, val_rows = _parse_report(report_path, home)
        before_after.extend(ba_items)
        for vrow in val_rows:
            matched_entries = entries_by_run.get(vrow["run_id"], []) if vrow["run_id"] else []
            matched = False
            for ent in matched_entries:
                if ent["kind"] == vrow["kind_hint"] or len(matched_entries) == 1 or ent["kind"] in vrow["step_types"]:
                    # Attach validation review metadata onto the primary step of the run
                    if ent["kind"] == vrow["kind_hint"] or ent is matched_entries[-1]:
                        ent["validation_status"] = vrow["status"]
                        ent["validation_notes"] = vrow["review_text"]
                        ent["validation_report"] = vrow["report_path"]
                        ent["validation_images"].extend(vrow["preview_images"])
                        ent["validation_spectrograms"].extend(vrow["spectrograms"])
                        if not ent["reviewed"]:
                            ent["reviewed"] = True
                            ent["review_state"] = vrow["status"] or "validation"
                        if not ent["reviewer"]:
                            ent["reviewer"] = "validation agent"
                        matched = True
            if not matched and vrow["kind_hint"] and vrow["outputs"]:
                out_primary = vrow["outputs"][0]
                entries.append({
                    "uid": f"validation:{vrow['report_path'].parent.name}:{vrow['workflow_key']}",
                    "kind": vrow["kind_hint"],
                    "step_id": vrow["workflow_key"],
                    "run_id": vrow["run_id"] or vrow["workflow_key"],
                    "state": "ok" if "broken" not in vrow["status"].lower() else "failed",
                    "date": vrow["date"],
                    "timestamp": vrow["timestamp"],
                    "seed": vrow["seed"],
                    "seconds": None,
                    "source_type": "validation",
                    "source_label": f"validation:{vrow['report_path'].parent.name}",
                    "run_root": home,
                    "home": home,
                    "manifest_path": None,
                    "step_dir": out_primary.parent,
                    "primary_path": out_primary,
                    "result": {},
                    "files": {out_primary.name: ""},
                    "checks": [],
                    "warnings": [],
                    "licenses": [],
                    "rights": "",
                    "defects": vrow["review_text"] if "defect" in vrow["status"].lower() or "broken" in vrow["status"].lower() else "",
                    "manual_edits": "",
                    "reviewer": "validation agent",
                    "review_state": vrow["status"] or "validation",
                    "reviewed": True,
                    "human_reviewed": False,
                    "review_path": None,
                    "review_files_dir": None,
                    "validation_status": vrow["status"],
                    "validation_notes": vrow["review_text"],
                    "validation_report": vrow["report_path"],
                    "validation_images": list(vrow["preview_images"]),
                    "validation_spectrograms": list(vrow["spectrograms"]),
                    "raw_step": {},
                    "siblings": [],
                })

    filtered_entries, filtered_ba = _filter_items(
        entries, before_after, kinds=kinds, date=date, since=since, until=until
    )
    return filtered_entries, filtered_ba, glb_preview_index, source_counts


def _is_audio_entry(entry):
    if entry["kind"] in AUDIO_KINDS:
        return True
    p = entry.get("primary_path")
    if p and p.suffix.lower() in AUDIO_EXTS:
        return True
    return any(Path(leaf).suffix.lower() in AUDIO_EXTS for leaf in (entry.get("files") or {}))


def _filter_items(entries, before_after, *, kinds=None, date=None, since=None, until=None):
    """Apply explicit kind and date filters with no implicit quality policy."""
    date = _parse_date_opt(date, "--date")
    since = _parse_date_opt(since, "--since")
    until = _parse_date_opt(until, "--until")
    if date:
        since = date if since is None else max(since, date)
        until = date if until is None else min(until, date)
    kind_filter = None
    if kinds:
        import showcase
        kind_filter = set(kinds)
        for k in list(kind_filter):
            if k in showcase.MERGED:
                kind_filter.update(showcase.MERGED[k][2])

    def match_filters(item_kind, item_date):
        if kind_filter and item_kind not in kind_filter:
            return False
        if since and item_date < since:
            return False
        if until and item_date > until:
            return False
        return True

    filtered_entries = [e for e in entries if match_filters(e["kind"], e["date"])]
    filtered_ba = [
        item for item in before_after
        if (not since or item["date"] >= since)
        and (not until or item["date"] <= until)
        and (not kind_filter or (item["kind_hint"] in kind_filter))
    ]
    return filtered_entries, filtered_ba


def _select_cards_and_ear(entries, *, limit=1):
    """Select capability cards (reviewed first, else latest ok) and needs-a-human-ear audio."""
    by_kind = {}
    for ent in entries:
        if ent["reviewed"] or ent["state"] == "ok":
            by_kind.setdefault(ent["kind"], []).append(ent)

    selected_cards = []
    for kind in sorted(by_kind):
        ranked = sorted(
            by_kind[kind],
            key=lambda e: (
                1 if e["reviewed"] else 0,
                e["timestamp"],
                1 if e["source_type"] == "runtime" else 0,
                e["run_id"],
                e["step_id"],
            ),
            reverse=True,
        )
        selected_cards.extend(ranked[:limit])

    needs_ear = []
    seen_ear = set()
    audio_candidates = sorted(
        [e for e in entries if (e["state"] == "ok" or e["reviewed"]) and _is_audio_entry(e) and not e["human_reviewed"]],
        key=lambda e: (e["timestamp"], e["run_id"], e["step_id"]),
        reverse=True,
    )
    for ent in audio_candidates:
        dedup_key = (ent["run_id"], ent["step_id"], ent["source_label"])
        if dedup_key in seen_ear:
            continue
        seen_ear.add(dedup_key)
        needs_ear.append(ent)
    return by_kind, selected_cards, needs_ear


def build(
    *,
    code_root=CODE_ROOT,
    home=None,
    kinds=None,
    date=None,
    since=None,
    until=None,
    include_worktrees=True,
    limit=1,
    out="output/gallery/index.html",
):
    """Build the static HTML gallery and return machine-readable summary JSON."""
    if type(limit) is not int or limit < 1:
        raise ValueError("--limit must be a positive integer")
    home = art_paths._resolve(Path(home if home is not None else resolve_runtime_home(code_root)))
    out_path = _resolve_under_home(home, out)
    _gallery_exists(out_path)
    gallery_dir = out_path.parent
    thumbs_dir = gallery_dir / "thumbs"

    entries, before_after, glb_preview_index, source_counts = collect(
        code_root=code_root,
        home=home,
        kinds=kinds,
        date=date,
        since=since,
        until=until,
        include_worktrees=include_worktrees,
    )

    import showcase
    entries = [e for e in entries if e["kind"] not in showcase.HIDDEN]
    before_after = [e for e in before_after if e.get("kind_hint") not in showcase.HIDDEN]
    by_kind, selected_cards, needs_ear = _select_cards_and_ear(entries, limit=limit)

    import quality
    summaries = quality.records(home, by_kind)
    for entry in selected_cards:
        entry["quality"] = quality.display(summaries[entry["kind"]])

    thumb_stats = {"thumbs_generated": 0, "thumbs_cached": 0}
    missing_media = []
    media_cache = {}

    def get_media(ent):
        uid = ent["uid"]
        if uid not in media_cache:
            media_cache[uid] = _extract_step_media(
                ent, ent.get("siblings") or [], glb_preview_index, thumbs_dir, thumb_stats, missing_media
            )
        return media_cache[uid]

    card_pairs = [(ent, get_media(ent)) for ent in selected_cards]
    ear_pairs = [(ent, get_media(ent)) for ent in needs_ear]

    # Check before/after images for existence
    for item in before_after:
        for key in ("before_image", "after_image"):
            p = item.get(key)
            if p is not None and not p.is_file():
                missing_media.append(str(p))

    missing_media = sorted(set(missing_media))
    filters_meta = {
        "kinds": kinds,
        "date": _parse_date_opt(date, "--date"),
        "since": _parse_date_opt(since, "--since"),
        "until": _parse_date_opt(until, "--until"),
        "worktrees": bool(include_worktrees),
        "limit": limit,
    }
    showcase_html = _showcase_html(home, gallery_dir, kinds, thumb_stats)
    counts = {
        "capabilities": len(by_kind),
        "cards": len(card_pairs),
        "needs_human_ear": len(ear_pairs),
        "before_after": len(before_after),
        "sources_scanned": source_counts,
        "thumbs_generated": thumb_stats["thumbs_generated"],
        "thumbs_cached": thumb_stats["thumbs_cached"],
        "missing_media": len(missing_media),
    }

    html_doc = _render_html(
        showcase_html=showcase_html, gallery_dir=gallery_dir,
        card_pairs=card_pairs,
        ear_pairs=ear_pairs,
        before_after=before_after,
        counts=counts,
        filters_meta=filters_meta,
        missing_media=missing_media,
    )
    gallery_dir.mkdir(parents=True, exist_ok=True)
    _write_export(out_path, html_doc.encode("utf-8"), replace=_gallery_exists(out_path))

    return {
        "ok": True,
        "gallery": out_path.relative_to(home).as_posix(),
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "counts": counts,
        "missing_media": missing_media[:50],
        "filters": filters_meta,
    }


def _e(value):
    return html.escape("" if value is None else str(value), quote=True)


def _json_for_script(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def _render_anim_block(anim, gallery_dir, pixel_default=False):
    if anim["mode"] == "atlas":
        payload = {
            "mode": "atlas",
            "src": _rel_href(anim["atlas_path"], gallery_dir),
            "sheet_w": anim["sheet_w"],
            "sheet_h": anim["sheet_h"],
            "frame_w": anim["frame_w"],
            "frame_h": anim["frame_h"],
            "frames": anim["frames"],
            "loop": anim["loop"],
            "fps": anim["fps"],
        }
        sheet_href = payload["src"]
        count = len(anim["frames"])
    else:
        payload = {
            "mode": "frames",
            "srcs": [_rel_href(p, gallery_dir) for p in anim["frame_paths"]],
            "durations_ms": anim["durations_ms"],
            "frame_w": anim["frame_w"],
            "frame_h": anim["frame_h"],
            "loop": anim["loop"],
            "fps": anim["fps"],
        }
        sheet_href = payload["srcs"][0]
        count = len(anim["frame_paths"])

    fw, fh = anim["frame_w"], anim["frame_h"]
    fps_label = f"{anim['fps']} fps" if anim.get("fps") else "stored timing"
    pix_cls = " pixelated" if pixel_default or max(fw, fh) <= 128 else ""
    pix_active = " is-on" if pix_cls else ""
    sheet_btn = (
        f'<button type="button" class="btn anim-sheet-btn">Sheet</button>'
        if anim["mode"] == "atlas"
        else ""
    )
    sheet_view = (
        f'<div class="sheet-wrap" hidden><img src="{_e(sheet_href)}" alt="Full sprite sheet" loading="lazy" class="native-img{pix_cls}"></div>'
        if anim["mode"] == "atlas"
        else ""
    )
    return (
        f'<div class="media-box anim-player" data-pixelated="{"1" if pix_cls else "0"}">'
        f'<div class="stage checker">'
        f'<canvas class="anim-canvas{pix_cls}" width="{fw}" height="{fh}" style="width:{fw}px;height:{fh}px"></canvas>'
        f'{sheet_view}'
        f'</div>'
        f'<div class="media-bar">'
        f'<button type="button" class="btn anim-play">Pause</button>'
        f'<button type="button" class="btn anim-prev" title="Previous frame">&lsaquo;</button>'
        f'<button type="button" class="btn anim-next" title="Next frame">&rsaquo;</button>'
        f'<button type="button" class="btn pix-toggle{pix_active}">Pixelated</button>'
        f'<span class="zoom-group">'
        f'<button type="button" class="btn zoom-btn is-on" data-zoom="1">1&times;</button>'
        f'<button type="button" class="btn zoom-btn" data-zoom="2">2&times;</button>'
        f'<button type="button" class="btn zoom-btn" data-zoom="4">4&times;</button>'
        f'</span>'
        f'{sheet_btn}'
        f'<span class="anim-info">{count}f &middot; {fw}&times;{fh} &middot; {_e(fps_label)}</span>'
        f'<a class="file-link" href="{_e(sheet_href)}">Open</a>'
        f'</div>'
        f'<script type="application/json" class="anim-data">{_json_for_script(payload)}</script>'
        f'</div>'
    )


def _render_image_block(src_path, dims, pixel_art, gallery_dir, companions=None):
    href = _rel_href(src_path, gallery_dir)
    w_attr = f' width="{dims[0]}" height="{dims[1]}"' if dims else ""
    dim_label = f"{dims[0]}&times;{dims[1]} px" if dims else src_path.suffix.lstrip(".").upper()
    pix_cls = " pixelated" if pixel_art else ""
    pix_on = " is-on" if pixel_art else ""
    comp_html = ""
    if companions:
        links = [
            f'<a class="chip-link" href="{_e(_rel_href(c, gallery_dir))}">{_e(c.name)}</a>'
            for c in companions
        ]
        comp_html = f'<div class="companion-strip">Maps: {" ".join(links)}</div>'
    return (
        f'<div class="media-box img-viewer" data-nat-w="{dims[0] if dims else 0}" data-nat-h="{dims[1] if dims else 0}">'
        f'<div class="stage checker">'
        f'<img src="{_e(href)}" alt="{_e(src_path.name)}"{w_attr} loading="lazy" class="native-img{pix_cls}">'
        f'</div>'
        f'<div class="media-bar">'
        f'<span class="zoom-group">'
        f'<button type="button" class="btn img-zoom is-on" data-zoom="native">1&times;</button>'
        f'<button type="button" class="btn img-zoom" data-zoom="fit">Fit</button>'
        f'<button type="button" class="btn img-zoom" data-zoom="2">2&times;</button>'
        f'<button type="button" class="btn img-zoom" data-zoom="4">4&times;</button>'
        f'<button type="button" class="btn img-zoom" data-zoom="8">8&times;</button>'
        f'</span>'
        f'<button type="button" class="btn pix-toggle{pix_on}">Pixelated</button>'
        f'<button type="button" class="btn bg-toggle">BG</button>'
        f'<span class="dim-info">{dim_label}</span>'
        f'<a class="file-link" href="{_e(href)}">{_e(src_path.name)}</a>'
        f'</div>'
        f'{comp_html}'
        f'</div>'
    )


def _render_audio_block(media, gallery_dir):
    parts = ['<div class="media-box audio-box">']
    for track in media.get("tracks") or []:
        ahref = _rel_href(track["path"], gallery_dir)
        meta = track.get("wav_meta") or {}
        meta_bits = []
        if meta.get("duration_s") is not None:
            meta_bits.append(f"{meta['duration_s']:.2f}s")
        if meta.get("sample_rate"):
            meta_bits.append(f"{meta['sample_rate']} Hz")
        if meta.get("channels"):
            meta_bits.append("stereo" if meta["channels"] == 2 else f"{meta['channels']}ch")
        meta_str = " &middot; ".join(meta_bits)
        wave_html = ""
        if track.get("waveform_path"):
            whref = _rel_href(track["waveform_path"], gallery_dir)
            wave_html = f'<img class="waveform" src="{_e(whref)}" alt="Waveform for {_e(track["label"])}" width="320" height="64" loading="lazy">'
        parts.append(
            f'<div class="audio-track">'
            f'<div class="audio-head"><span class="track-name">{_e(track["label"])}</span>'
            f'<span class="track-meta">{meta_str}</span>'
            f'<a class="file-link" href="{_e(ahref)}">File</a></div>'
            f'{wave_html}'
            f'<audio controls preload="metadata" src="{_e(ahref)}"></audio>'
            f'</div>'
        )
    if media.get("extra_audio_count"):
        parts.append(f'<div class="muted">+ {media["extra_audio_count"]} more audio file(s) in step folder</div>')
    aj = media.get("audio_json")
    if isinstance(aj, dict):
        stats = []
        for k, label in (("peak_dbfs", "peak"), ("rms_dbfs", "RMS"), ("duration_s", "len"), ("lufs", "LUFS")):
            if k in aj and aj[k] is not None:
                val = f"{aj[k]:.2f}" if isinstance(aj[k], float) else str(aj[k])
                stats.append(f"{label}: {val}")
        if stats:
            parts.append(f'<div class="audio-stats">{_e(" · ".join(stats))}</div>')
    if media.get("cues_text"):
        parts.append(f'<div class="cue-quote">&ldquo;{_e(media["cues_text"])}&rdquo;</div>')
    if media.get("spectrograms"):
        slinks = [
            f'<a class="chip-link" href="{_e(_rel_href(sp, gallery_dir))}">{_e(sp.name)}</a>'
            for sp in media["spectrograms"]
        ]
        parts.append(f'<div class="companion-strip">Spectrogram: {" ".join(slinks)}</div>')
    parts.append("</div>")
    return "".join(parts)


def _render_media(media, gallery_dir, kind):
    mtype = media["type"]
    if mtype == "animation":
        return _render_anim_block(media["anim"], gallery_dir, pixel_default=(kind in PIXEL_KINDS))
    if mtype == "image":
        return _render_image_block(
            media["src_path"], media.get("dims"), media.get("pixel_art"), gallery_dir, media.get("companions")
        )
    if mtype == "video":
        vhref = _rel_href(media["src_path"], gallery_dir)
        return (
            f'<div class="media-box video-box">'
            f'<div class="stage"><video controls loop playsinline preload="metadata" src="{_e(vhref)}"></video></div>'
            f'<div class="media-bar"><span class="dim-info">Video</span>'
            f'<a class="file-link" href="{_e(vhref)}">{_e(media["src_path"].name)}</a></div>'
            f'</div>'
        )
    if mtype == "audio":
        return _render_audio_block(media, gallery_dir)
    if mtype == "glb":
        ghref = _rel_href(media["glb_path"], gallery_dir)
        prev = media.get("preview")
        if prev and prev["kind"] == "animation":
            prev_html = _render_anim_block(prev["anim"], gallery_dir)
            src_note = f"Turntable ({prev['source']})"
        elif prev and prev["kind"] == "image":
            prev_html = _render_image_block(prev["src_path"], prev.get("dims"), False, gallery_dir)
            src_note = f"Preview ({prev['source']})"
        else:
            prev_html = '<div class="glb-empty">No existing preview image or turntable frames found for this GLB.</div>'
            src_note = "3D GLB"
        mmeta = media.get("mesh_meta") or {}
        mbits = [f"{k.replace('_', ' ')}: {v}" for k, v in list(mmeta.items())[:5]]
        mstr = f' &middot; {_e(" · ".join(mbits))}' if mbits else ""
        return (
            f'<div class="glb-wrap">{prev_html}'
            f'<div class="glb-bar"><span>{_e(src_note)}{mstr}</span>'
            f'<a class="file-link" href="{_e(ghref)}">{_e(media["glb_path"].name)}</a></div>'
            f'</div>'
        )
    # data / report fallback
    files = media.get("files") or []
    flinks = [f'<a class="chip-link" href="{_e(_rel_href(p, gallery_dir))}">{_e(p.name)}</a>' for p in files]
    summary = f'<pre class="data-preview">{_e(media["summary"])}</pre>' if media.get("summary") else ""
    return (
        f'<div class="media-box data-box">{summary}'
        f'<div class="companion-strip">{(" ".join(flinks)) if flinks else "<span class=muted>No deliverable files found</span>"}</div>'
        f'</div>'
    )


def _render_checks(entry):
    checks = entry.get("checks") or []
    warnings = entry.get("warnings") or []
    if not checks and not warnings:
        return '<span class="muted">none recorded</span>'
    ok_n = sum(1 for c in checks if isinstance(c, dict) and c.get("ok") is True)
    fail_n = sum(1 for c in checks if isinstance(c, dict) and c.get("ok") is False)
    badges = []
    if checks:
        if fail_n:
            badges.append(f'<span class="badge badge-fail">{fail_n} failed</span>')
        if ok_n:
            badges.append(f'<span class="badge badge-ok">{ok_n} ok</span>')
    if warnings:
        badges.append(f'<span class="badge badge-warn">{len(warnings)} warn</span>')

    items = []
    for c in checks:
        if not isinstance(c, dict):
            continue
        cls = "chk-ok" if c.get("ok") else "chk-fail"
        mark = "OK" if c.get("ok") else "FAIL"
        fpart = f" ({c['file']})" if c.get("file") else ""
        detail = f"{c.get('name', '?')}{fpart}: {c.get('actual')} {c.get('op', '')} {c.get('threshold')}"
        items.append(f'<li class="{cls}"><b>{mark}</b> {_e(detail)}</li>')
    for w in warnings:
        items.append(f'<li class="chk-warn"><b>WARN</b> {_e(w)}</li>')

    return (
        f'<details class="checks-details"><summary>{" ".join(badges)}</summary>'
        f'<ul class="checks-list">{"".join(items)}</ul></details>'
    )


def _render_licenses(entry):
    bits = []
    for m in entry.get("licenses") or []:
        mid = Path(m["id"]).name if "/" in m["id"] else m["id"]
        lic = m.get("license") or "unknown"
        comm = m.get("commercial_use")
        extra = f", commercial: {comm}" if comm and comm != "unknown" else ""
        bits.append(f'<span class="lic-chip" title="{_e(m.get("source") or m["id"])}">{_e(mid)}: {_e(lic)}{_e(extra)}</span>')
    if entry.get("rights"):
        bits.append(f'<div class="rights-note">{_e(entry["rights"])}</div>')
    return "".join(bits) if bits else '<span class="muted">none recorded</span>'


def _review_badge(entry):
    if entry["human_reviewed"]:
        return '<span class="badge badge-ok">human reviewed</span>'
    vs = (entry.get("validation_status") or "").lower()
    if vs:
        cls = "badge-fail" if "broken" in vs else ("badge-warn" if "defect" in vs else "badge-ok")
        return f'<span class="badge {cls}">{_e(entry["validation_status"])}</span>'
    if entry["reviewed"]:
        st = entry.get("review_state") or "reviewed"
        return f'<span class="badge badge-info">{_e(st)}</span>'
    if entry.get("review_state") == "pending":
        return '<span class="badge badge-muted">review pending</span>'
    if entry["state"] == "ok":
        return '<span class="badge badge-muted">unreviewed run</span>'
    return f'<span class="badge badge-fail">{_e(entry["state"])}</span>'


def _render_card(entry, media, gallery_dir, *, ear_mode=False):
    src_badge_cls = "src-wt" if entry["source_type"] == "worktree" else (
        "src-arch" if entry["source_type"] == "archived_worktree" else "src-rt"
    )
    run_link = (
        f'<a class="mono-link" href="{_e(_rel_href(entry["manifest_path"], gallery_dir))}">{_e(entry["run_id"])}</a>'
        if entry.get("manifest_path")
        else f'<code>{_e(entry["run_id"])}</code>'
    )
    rev_link = ""
    if entry.get("review_path"):
        rev_link = f' &middot; <a class="mono-link" href="{_e(_rel_href(entry["review_path"], gallery_dir))}">review.json</a>'
    elif entry.get("validation_report"):
        rev_link = f' &middot; <a class="mono-link" href="{_e(_rel_href(entry["validation_report"], gallery_dir))}">REPORT.md</a>'

    reviewer_txt = entry.get("reviewer") or ("none recorded" if not entry["reviewed"] else "recorded")
    if ear_mode and entry["reviewed"] and not entry["human_reviewed"]:
        reviewer_txt = f"{reviewer_txt} (no human ear yet)"

    notes_parts = []
    if entry.get("quality"):
        first, *lines = entry["quality"]
        notes_parts.append(f'<details><summary>Evidence · {_e(first)}</summary>' +
                           "".join(f'<p>{_e(line)}</p>' for line in lines) + '</details>')
    if entry.get("defects"):
        notes_parts.append(f'<div class="note-row"><b>Defects:</b> {_e(entry["defects"])}</div>')
    elif entry.get("validation_notes"):
        notes_parts.append(f'<div class="note-row"><b>Notes:</b> {_e(entry["validation_notes"])}</div>')
    if entry.get("manual_edits"):
        notes_parts.append(f'<div class="note-row"><b>Edits:</b> {_e(entry["manual_edits"])}</div>')

    search_blob = " ".join([
        entry["kind"], entry["step_id"], entry["run_id"], entry["source_label"],
        entry.get("reviewer") or "", entry.get("review_state") or "", entry["date"],
    ]).lower()
    return (
        f'<article class="card" data-kind="{_e(entry["kind"])}" data-source="{_e(entry["source_type"])}" '
        f'data-search="{_e(search_blob)}">'
        f'<header class="card-head">'
        f'<div class="card-title"><span class="kind-name">{_e(entry["kind"])}</span>'
        f'<span class="step-id">{_e(entry["step_id"])}</span></div>'
        f'<div class="card-badges">'
        f'<span class="badge {src_badge_cls}">{_e(entry["source_label"])}</span>'
        f'{_review_badge(entry)}'
        f'</div>'
        f'</header>'
        f'{_render_media(media, gallery_dir, entry["kind"])}'
        f'<dl class="meta-grid">'
        f'<dt>Date</dt><dd>{_e(entry["timestamp"])}</dd>'
        f'<dt>Seed</dt><dd>{_e(entry["seed"] if entry["seed"] is not None else "—")}</dd>'
        f'<dt>Run</dt><dd>{run_link}{rev_link}</dd>'
        f'<dt>Checks</dt><dd>{_render_checks(entry)}</dd>'
        f'<dt>Reviewer</dt><dd>{_e(reviewer_txt)}</dd>'
        f'<dt>License</dt><dd>{_render_licenses(entry)}</dd>'
        f'</dl>'
        f'{"".join(notes_parts)}'
        f'</article>'
    )


def _render_before_after(items, gallery_dir):
    if not items:
        return '<p class="empty-msg">No validation fix reports with before/after images matched the active filters.</p>'
    blocks = []
    for item in items:
        rep_href = _rel_href(item["report_path"], gallery_dir)
        verdict = item.get("verdict") or "Comparison"
        vlow = verdict.lower()
        vcls = "badge-ok" if "fixed" in vlow and "part" not in vlow else ("badge-warn" if "part" in vlow else "badge-info")

        def side_html(role, img_path, label, text):
            if img_path and img_path.is_file():
                dims = _image_dimensions(img_path)
                img_block = _render_image_block(img_path, dims, False, gallery_dir)
            else:
                img_block = f'<div class="glb-empty">Missing image: {_e(img_path.name if img_path else "none")}</div>'
            return (
                f'<div class="ba-side">'
                f'<div class="ba-side-head"><b>{_e(role)}:</b> {_e(label)}</div>'
                f'{img_block}'
                f'<div class="ba-caption">{_e(text)}</div>'
                f'</div>'
            )

        notes = f'<div class="note-row"><b>Remaining limitation:</b> {_e(item["notes"])}</div>' if item.get("notes") else ""
        blocks.append(
            f'<article class="ba-card">'
            f'<header class="card-head">'
            f'<div class="card-title"><span class="kind-name">{_e(item["title"])}</span>'
            f'<span class="step-id">{_e(item["report_title"])}</span></div>'
            f'<div class="card-badges"><span class="badge {vcls}">{_e(verdict)}</span>'
            f'<span class="badge src-rt">{_e(item["date"])}</span>'
            f'<a class="mono-link" href="{_e(rep_href)}">REPORT.md</a></div>'
            f'</header>'
            f'<div class="ba-grid">'
            f'{side_html("Before", item.get("before_image"), item.get("before_label", "Before"), item.get("before_text", ""))}'
            f'{side_html("After", item.get("after_image"), item.get("after_label", "After"), item.get("after_text", ""))}'
            f'</div>'
            f'{notes}'
            f'</article>'
        )
    return "".join(blocks)


def _showcase_html(home, gallery_dir, kinds, stats):
    """Offline counterparts of the live cards, with links to every source file."""
    import review_index
    import showcase
    shelf = showcase.Shelf(home, review_index.TYPES, review_index.AREAS["2.5D"].split())
    shelf.update()

    def side(title, refs):
        parts = [f"<strong>{title}</strong>"]
        for i, ref in enumerate(refs):
            try:
                path = art_paths.contained(home, ref["path"])
            except ValueError:
                continue
            url = _e(_rel_href(path, gallery_dir))
            label = _e(ref["label"])
            if i:
                parts.append(f"<details><summary>{label}</summary>")
            if ref["type"] == "image":
                parts.append(f'<img loading="lazy" src="{url}" alt="{label}">')
            elif ref["type"] == "audio":
                if path.suffix.lower() == ".wav":
                    wave_path, _ = _get_or_make_waveform(path, gallery_dir / "thumbs", stats)
                    if wave_path:
                        parts.append(f'<img loading="lazy" src="{_e(_rel_href(wave_path, gallery_dir))}" alt="Waveform">')
                parts.append(f'<audio controls preload="none" src="{url}"></audio>')
            elif ref["type"] == "video":
                parts.append(f'<video controls preload="none" src="{url}"></video>')
            elif ref["type"] == "text" and path.is_file():
                with path.open(encoding="utf8", errors="replace") as f:
                    parts.append(f'<pre>{_e(f.read(1800))}</pre>')
            elif ref["type"] == "model":
                parts.append("<p>Open the live gallery to rotate this model.</p>")
            parts.append(f'<a href="{url}" download>{label}</a>')
            if i:
                parts.append("</details>")
        return '<div>' + ''.join(parts) + '</div>'

    cards = []
    emitted = set()
    wanted = set(kinds) if kinds else None
    for raw_kind, (_, meta, examples) in shelf.entries.items():
        tool = showcase.ALIAS_OF.get(raw_kind, raw_kind if raw_kind in showcase.MERGED else None)
        if tool is None:
            if wanted and raw_kind not in wanted:
                continue
            parts = [f'<h2>{_e(meta["title"])}</h2><p>{_e(meta["summary"])}</p>']
            for i, item in enumerate(examples):
                label = _e(item["title"]) + " · " + _e(item["style"])
                if item["result"] == "limitation":
                    label += ' <b class="warn">Limitation</b>'
                parts.append(f'<details{" open" if not i else ""}><summary>{label}</summary>')
                parts.append('<div class="io">' + side("Input", item["inputs"]) + side("Output", item["outputs"]) + '</div>')
                parts.append(f'<p>{_e(item["caption"])}</p><p>{_e(item["context"])}</p></details>')
            if not examples:
                parts.append("<p>No examples yet.</p>")
            cards.append('<article class="ba-card">' + ''.join(parts) + '</article>')
            continue
        if tool in emitted:
            continue
        emitted.add(tool)
        tool_title, tool_summary, aliases = showcase.MERGED[tool]
        members = [m for m in (tool, *aliases) if m in shelf.entries and (not wanted or tool in wanted or m in wanted)]
        if not members:
            continue
        parts = [f'<header class="merged-head"><span class="kind-name">{_e(tool)}</span> — {_e(tool_title)}'
                 f'<p>{_e(tool_summary)}</p></header>']
        for sec in members:
            _, sec_meta, sec_examples = shelf.entries[sec]
            sec_parts = [f'<div class="sec-label"><code>{_e(sec)}</code></div>'
                         f'<h2>{_e(sec_meta["title"])}</h2><p>{_e(sec_meta["summary"])}</p>']
            for i, item in enumerate(sec_examples):
                label = _e(item["title"]) + " · " + _e(item["style"])
                if item["result"] == "limitation":
                    label += ' <b class="warn">Limitation</b>'
                sec_parts.append(f'<details{" open" if not i else ""}><summary>{label}</summary>')
                sec_parts.append('<div class="io">' + side("Input", item["inputs"]) + side("Output", item["outputs"]) + '</div>')
                sec_parts.append(f'<p>{_e(item["caption"])}</p><p>{_e(item["context"])}</p></details>')
            if not sec_examples:
                sec_parts.append("<p>No examples yet.</p>")
            parts.append(f'<section class="former-kind" data-section="{_e(sec)}">' + ''.join(sec_parts) + '</section>')
        cards.append(f'<article class="ba-card merged-tool" data-kind="{_e(tool)}">' + ''.join(parts) + '</article>')
    return ''.join(cards)


def _render_html(*, showcase_html="", gallery_dir, card_pairs, ear_pairs, before_after, counts, filters_meta, missing_media):
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    active_filters = []
    if filters_meta["kinds"]:
        active_filters.append("kinds=" + ",".join(filters_meta["kinds"]))
    if filters_meta["date"]:
        active_filters.append("date=" + filters_meta["date"])
    else:
        if filters_meta["since"]:
            active_filters.append("since=" + filters_meta["since"])
        if filters_meta["until"]:
            active_filters.append("until=" + filters_meta["until"])
    active_filters.append("worktrees=" + ("on" if filters_meta["worktrees"] else "off"))
    active_filters.append(f"limit={filters_meta['limit']}")

    if card_pairs:
        import showcase
        grouped_caps = {tool: [] for tool in showcase.MERGED}
        plain_caps = []
        for ent, med in card_pairs:
            tool = showcase.ALIAS_OF.get(ent["kind"], ent["kind"] if ent["kind"] in showcase.MERGED else None)
            if tool:
                grouped_caps[tool].append((ent, med))
            else:
                plain_caps.append(_render_card(ent, med, gallery_dir))
        merged_blocks = []
        for tool, (tool_title, tool_summary, aliases) in showcase.MERGED.items():
            pairs = grouped_caps[tool]
            if not pairs:
                continue
            by_sec = {}
            for ent, med in pairs:
                by_sec.setdefault(ent["kind"], []).append(_render_card(ent, med, gallery_dir))
            sec_html = []
            for sec in (tool, *aliases):
                if sec in by_sec:
                    sec_html.append(
                        f'<section class="former-kind" data-section="{_e(sec)}">'
                        f'<h3>{_e(sec)}</h3>'
                        f'<div class="grid">{"".join(by_sec[sec])}</div>'
                        f'</section>'
                    )
            merged_blocks.append(
                f'<section class="merged-cap" data-kind="{_e(tool)}">'
                f'<h3>{_e(tool)} — {_e(tool_title)}</h3>'
                f'<p class="sec-sub">{_e(tool_summary)}</p>'
                f'{"".join(sec_html)}'
                f'</section>'
            )
        cap_parts = []
        if merged_blocks:
            cap_parts.append("".join(merged_blocks))
        if plain_caps:
            cap_parts.append(f'<div class="grid">{"".join(plain_caps)}</div>')
        cap_html = "".join(cap_parts)
    else:
        cap_html = '<p class="empty-msg">No capability outputs matched the active filters.</p>'
    ear_html = (
        "".join(_render_card(ent, med, gallery_dir, ear_mode=True) for ent, med in ear_pairs)
        if ear_pairs
        else '<p class="empty-msg">All matching audio outputs have a recorded human review (or no audio outputs matched).</p>'
    )
    ba_html = _render_before_after(before_after, gallery_dir)

    missing_html = ""
    if missing_media:
        mlist = "".join(f"<li><code>{_e(m)}</code></li>" for m in missing_media[:50])
        missing_html = (
            f'<section id="missing" class="section">'
            f'<h2>Missing media ({len(missing_media)})</h2>'
            f'<ul class="missing-list">{mlist}</ul>'
            f'</section>'
        )

    src = counts["sources_scanned"]
    return f"""{GALLERY_HEADER}:root {{
  --bg: #0f1318; --panel: #161c24; --panel-2: #1c242f; --border: #2a3442;
  --text: #e6edf5; --muted: #93a1b3; --accent: #5cc8ff; --ok: #3fb950;
  --warn: #d29922; --fail: #f85149; --info: #58a6ff;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font: 14px/1.45 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }}
a {{ color: var(--accent); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }}
.topbar {{ position: sticky; top: 0; z-index: 20; background: rgba(15,19,24,0.96); border-bottom: 1px solid var(--border); padding: 12px 20px; display: flex; flex-wrap: wrap; align-items: center; gap: 12px 20px; }}
.topbar h1 {{ margin: 0; font-size: 18px; letter-spacing: 0.2px; }}
.topnav {{ display: flex; gap: 14px; flex-wrap: wrap; }}
.topnav a {{ color: var(--text); font-weight: 600; font-size: 13px; }}
.filter-bar {{ margin-left: auto; display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
.filter-bar input {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 10px; font-size: 13px; min-width: 190px; }}
.btn {{ background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 5px; padding: 3px 8px; font-size: 12px; cursor: pointer; }}
.btn:hover {{ border-color: var(--accent); }}
.btn.is-on {{ background: #1f3b52; border-color: var(--accent); color: #fff; }}
main {{ max-width: 1680px; margin: 0 auto; padding: 18px 20px 60px; }}
.summary-strip {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 18px; }}
.stat {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; }}
.stat-val {{ font-size: 22px; font-weight: 700; }}
.stat-lbl {{ font-size: 12px; color: var(--muted); }}
.meta-banner {{ font-size: 12px; color: var(--muted); margin-bottom: 18px; display: flex; flex-wrap: wrap; gap: 8px 18px; }}
.section {{ margin-top: 28px; }}
.section h2 {{ margin: 0 0 12px; font-size: 17px; border-bottom: 1px solid var(--border); padding-bottom: 6px; display: flex; align-items: baseline; gap: 10px; }}
.section h2 .sec-sub {{ font-size: 12px; font-weight: 400; color: var(--muted); }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(430px, 1fr)); gap: 16px; align-items: start; }}
.card, .ba-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }}
.card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; flex-wrap: wrap; }}
.card-title {{ display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }}
.kind-name {{ font-size: 16px; font-weight: 700; }}
.step-id {{ font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace; }}
.card-badges {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
.badge {{ font-size: 11px; font-weight: 600; padding: 2px 7px; border-radius: 999px; border: 1px solid transparent; }}
.badge-ok {{ background: rgba(63,185,80,0.16); color: #7ee787; border-color: rgba(63,185,80,0.35); }}
.badge-warn {{ background: rgba(210,153,34,0.16); color: #f2cc60; border-color: rgba(210,153,34,0.35); }}
.badge-fail {{ background: rgba(248,81,73,0.16); color: #ff7b72; border-color: rgba(248,81,73,0.35); }}
.badge-info {{ background: rgba(88,166,255,0.16); color: #79c0ff; border-color: rgba(88,166,255,0.35); }}
.badge-muted {{ background: rgba(147,161,179,0.12); color: var(--muted); border-color: var(--border); }}
.src-rt {{ background: #1d2836; color: #b8d4f0; border-color: #31455c; }}
.src-arch {{ background: #262235; color: #c7b8f0; border-color: #463a66; }}
.src-wt {{ background: #1e2e26; color: #9be0b8; border-color: #325444; }}
.media-box {{ background: #0c1015; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }}
.stage {{ overflow: auto; max-height: 460px; min-height: 84px; display: flex; align-items: safe center; justify-content: safe center; padding: 10px; }}
.stage.checker {{ background-image: linear-gradient(45deg, #1b2129 25%, transparent 25%), linear-gradient(-45deg, #1b2129 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #1b2129 75%), linear-gradient(-45deg, transparent 75%, #1b2129 75%); background-size: 16px 16px; background-position: 0 0, 0 8px, 8px -8px, -8px 0; background-color: #131820; }}
.stage.bg-dark {{ background: #090b0e; }}
.stage.bg-light {{ background: #e8ecef; }}
.native-img {{ display: block; max-width: none; height: auto; }}
.native-img.fit-mode {{ max-width: 100%; max-height: 420px; width: auto !important; height: auto !important; object-fit: contain; }}
.pixelated {{ image-rendering: pixelated; image-rendering: crisp-edges; }}
.anim-canvas {{ display: block; max-width: none; }}
.sheet-wrap {{ width: 100%; overflow: auto; }}
video {{ max-width: 100%; max-height: 420px; display: block; }}
.media-bar {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; padding: 6px 10px; background: var(--panel-2); border-top: 1px solid var(--border); font-size: 12px; }}
.zoom-group {{ display: inline-flex; gap: 3px; }}
.dim-info, .anim-info {{ color: var(--muted); margin-left: auto; font-family: ui-monospace, monospace; font-size: 11px; }}
.file-link, .mono-link {{ font-family: ui-monospace, monospace; font-size: 11px; }}
.companion-strip {{ padding: 6px 10px; background: #131922; border-top: 1px solid var(--border); font-size: 12px; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
.chip-link {{ background: var(--panel-2); border: 1px solid var(--border); border-radius: 4px; padding: 1px 6px; font-size: 11px; font-family: ui-monospace, monospace; }}
.audio-box {{ padding: 10px; display: flex; flex-direction: column; gap: 10px; }}
.audio-track {{ background: var(--panel-2); border: 1px solid var(--border); border-radius: 6px; padding: 8px; display: flex; flex-direction: column; gap: 6px; }}
.audio-head {{ display: flex; align-items: center; gap: 8px; font-size: 12px; }}
.track-name {{ font-weight: 600; font-family: ui-monospace, monospace; }}
.track-meta {{ color: var(--muted); margin-left: auto; font-size: 11px; }}
.waveform {{ width: 100%; max-width: 480px; height: 64px; border-radius: 4px; border: 1px solid var(--border); display: block; }}
audio {{ width: 100%; height: 34px; }}
.audio-stats {{ font-size: 11px; color: var(--muted); font-family: ui-monospace, monospace; }}
.cue-quote {{ font-size: 12px; color: #c9d5e3; font-style: italic; }}
.glb-wrap {{ display: flex; flex-direction: column; gap: 6px; }}
.glb-bar {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); padding: 0 2px; }}
.glb-empty {{ padding: 20px 14px; text-align: center; color: var(--muted); font-size: 12px; background: #0c1015; border: 1px dashed var(--border); border-radius: 8px; }}
.data-box {{ padding: 10px; }}
.data-preview {{ margin: 0 0 8px; padding: 8px; background: #131922; border-radius: 5px; font-size: 11px; overflow: auto; max-height: 160px; white-space: pre-wrap; word-break: break-word; }}
.meta-grid {{ margin: 0; display: grid; grid-template-columns: 74px 1fr; gap: 4px 10px; font-size: 12px; }}
.meta-grid dt {{ color: var(--muted); }}
.meta-grid dd {{ margin: 0; word-break: break-word; }}
.checks-details summary {{ cursor: pointer; list-style: none; display: inline-flex; gap: 5px; align-items: center; }}
.checks-list {{ margin: 6px 0 0; padding-left: 16px; font-size: 11px; font-family: ui-monospace, monospace; }}
.chk-ok {{ color: #7ee787; }}
.chk-fail {{ color: #ff7b72; }}
.chk-warn {{ color: #f2cc60; }}
.lic-chip {{ display: inline-block; background: var(--panel-2); border: 1px solid var(--border); border-radius: 4px; padding: 1px 6px; margin: 1px 4px 2px 0; font-size: 11px; }}
.rights-note, .note-row {{ font-size: 12px; color: #c8d3e0; }}
.ba-list {{ display: flex; flex-direction: column; gap: 16px; }}
.ba-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }}
.ba-side {{ display: flex; flex-direction: column; gap: 6px; }}
.ba-side-head {{ font-size: 12px; }}
.ba-caption {{ font-size: 12px; color: var(--muted); }}
.empty-msg, .muted {{ color: var(--muted); }}
.missing-list {{ font-size: 12px; color: #ff7b72; }}
@media (max-width: 520px) {{ .grid {{ grid-template-columns: 1fr; }} }}
.io {{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:10px}}
.io img,.io video,.io audio {{width:100%;max-height:270px;object-fit:contain;display:block}}
.io pre {{white-space:pre-wrap;overflow-wrap:anywhere;max-height:200px;overflow:auto}}
.io strong,.io a {{display:block;margin:6px 0}}
#showcase .grid {{grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr))}}
#showcase h2,#showcase p {{margin:3px 0}}
#showcase summary,#archive>summary {{cursor:pointer;font-weight:bold;padding:8px 0}}
#archive>summary {{padding:18px 24px;font-size:19px;background:var(--panel)}}
#showcase .warn {{color:var(--warn)}}
.merged-head {{padding-bottom:8px;margin-bottom:10px;border-bottom:1px solid var(--border)}}
.former-kind + .former-kind {{margin-top:14px;padding-top:14px;border-top:1px solid var(--border)}}
.merged-cap {{margin-bottom:22px;padding:14px;border:1px solid var(--border);border-radius:10px;background:var(--panel)}}
.sec-label {{font-size:12px;opacity:0.8}}
</style>
</head>
<body>
<main id="showcase">
  <h1>Showcase</h1>
  <p>Compare the input and output of each example. Use the live gallery to review examples and rotate models.</p>
  <div class="grid">{showcase_html or '<p>No examples yet.</p>'}</div>
</main>
<details id="archive">
<summary>Test runs</summary>
<header class="topbar">
  <h1>Artpipe Review Gallery</h1>
  <nav class="topnav">
    <a href="#capabilities">Capabilities ({counts["cards"]})</a>
    <a href="#human-ear">Needs a Human Ear ({counts["needs_human_ear"]})</a>
    <a href="#before-after">Before &amp; After ({counts["before_after"]})</a>
  </nav>
  <div class="filter-bar">
    <input id="q" type="search" placeholder="Filter kind, branch, reviewer, run..." aria-label="Filter gallery">
    <button type="button" class="btn src-filter is-on" data-src="all">All</button>
    <button type="button" class="btn src-filter" data-src="runtime">Runtime</button>
    <button type="button" class="btn src-filter" data-src="worktree">Worktrees</button>
    <button type="button" class="btn src-filter" data-src="archived_worktree">Archived</button>
  </div>
</header>
<main>
  <section class="summary-strip">
    <div class="stat"><div class="stat-val">{counts["capabilities"]}</div><div class="stat-lbl">Capabilities</div></div>
    <div class="stat"><div class="stat-val">{counts["cards"]}</div><div class="stat-lbl">Capability Cards</div></div>
    <div class="stat"><div class="stat-val">{counts["needs_human_ear"]}</div><div class="stat-lbl">Needs a Human Ear</div></div>
    <div class="stat"><div class="stat-val">{counts["before_after"]}</div><div class="stat-lbl">Before &amp; After Fixes</div></div>
    <div class="stat"><div class="stat-val">{src["manifests"]}</div><div class="stat-lbl">Manifests Scanned</div></div>
    <div class="stat"><div class="stat-val">{src["reviews"]}</div><div class="stat-lbl">Review Bundles</div></div>
    <div class="stat"><div class="stat-val">{counts["missing_media"]}</div><div class="stat-lbl">Missing Media</div></div>
  </section>
  <div class="meta-banner">
    <span>Generated: {_e(generated)}</span>
    <span>Options: <code>{_e(" ".join(active_filters))}</code></span>
    <span>Reports: {src["reports"]} &middot; Waveforms: {counts["thumbs_generated"]} new, {counts["thumbs_cached"]} cached</span>
  </div>

  <section id="capabilities" class="section">
    <h2>Capabilities <span class="sec-sub">Latest reviewed/accepted output, or latest successful run per kind</span></h2>
    {cap_html}
  </section>

  <section id="human-ear" class="section">
    <h2>Needs a Human Ear <span class="sec-sub">Audio outputs with no human review recorded</span></h2>
    <div class="grid">{ear_html}</div>
  </section>

  <section id="before-after" class="section">
    <h2>Before and After <span class="sec-sub">Validation fix reports linking before and after images</span></h2>
    <div class="ba-list">{ba_html}</div>
  </section>
  {missing_html}
</main>
</details>
<script>
(function () {{
  // 1. Client-side quick filter
  const qInput = document.getElementById("q");
  let activeSrc = "all";
  function applyFilters() {{
    const q = (qInput.value || "").trim().toLowerCase();
    document.querySelectorAll(".card").forEach(function (card) {{
      const srcOk = activeSrc === "all" || card.dataset.source === activeSrc;
      const qOk = !q || (card.dataset.search || "").indexOf(q) !== -1;
      card.style.display = (srcOk && qOk) ? "" : "none";
    }});
  }}
  if (qInput) qInput.addEventListener("input", applyFilters);
  document.querySelectorAll(".src-filter").forEach(function (btn) {{
    btn.addEventListener("click", function () {{
      activeSrc = btn.dataset.src;
      document.querySelectorAll(".src-filter").forEach(function (b) {{ b.classList.toggle("is-on", b === btn); }});
      applyFilters();
    }});
  }});

  // 2. Native image zoom, pixelated toggle, and backdrop cycle
  document.querySelectorAll(".img-viewer").forEach(function (box) {{
    const img = box.querySelector(".native-img");
    const stage = box.querySelector(".stage");
    const pixBtn = box.querySelector(".pix-toggle");
    const bgBtn = box.querySelector(".bg-toggle");
    const bgModes = ["checker", "bg-dark", "bg-light"];
    let bgIdx = 0;
    function natW() {{ return Number(box.dataset.natW) || img.naturalWidth || 0; }}
    function natH() {{ return Number(box.dataset.natH) || img.naturalHeight || 0; }}

    box.querySelectorAll(".img-zoom").forEach(function (btn) {{
      btn.addEventListener("click", function () {{
        box.querySelectorAll(".img-zoom").forEach(function (b) {{ b.classList.toggle("is-on", b === btn); }});
        const z = btn.dataset.zoom;
        if (z === "fit") {{
          img.classList.add("fit-mode");
          img.style.width = "";
          img.style.height = "";
        }} else {{
          img.classList.remove("fit-mode");
          const scale = z === "native" ? 1 : Number(z);
          const w = natW(), h = natH();
          if (w && h) {{
            img.style.width = (w * scale) + "px";
            img.style.height = (h * scale) + "px";
          }}
        }}
      }});
    }});
    if (pixBtn) {{
      pixBtn.addEventListener("click", function () {{
        const on = img.classList.toggle("pixelated");
        pixBtn.classList.toggle("is-on", on);
      }});
    }}
    if (bgBtn) {{
      bgBtn.addEventListener("click", function () {{
        stage.classList.remove(bgModes[bgIdx]);
        bgIdx = (bgIdx + 1) % bgModes.length;
        stage.classList.add(bgModes[bgIdx]);
      }});
    }}
  }});

  // 3. Flipbook & sprite-sheet animation players at stored frame timing
  document.querySelectorAll(".anim-player").forEach(function (box) {{
    const script = box.querySelector(".anim-data");
    const canvas = box.querySelector(".anim-canvas");
    if (!script || !canvas) return;
    const data = JSON.parse(script.textContent);
    const ctx = canvas.getContext("2d");
    const playBtn = box.querySelector(".anim-play");
    const prevBtn = box.querySelector(".anim-prev");
    const nextBtn = box.querySelector(".anim-next");
    const pixBtn = box.querySelector(".pix-toggle");
    const sheetBtn = box.querySelector(".anim-sheet-btn");
    const sheetWrap = box.querySelector(".sheet-wrap");
    const infoEl = box.querySelector(".anim-info");
    let playing = true;
    let idx = 0;
    let scale = 1;
    let pixelated = box.dataset.pixelated === "1";
    let elapsed = 0;
    let lastTs = 0;
    let ready = false;
    let sheetImg = null;
    let frameImgs = [];
    const total = data.mode === "atlas" ? data.frames.length : data.srcs.length;

    function applyCanvasSize() {{
      canvas.style.width = (data.frame_w * scale) + "px";
      canvas.style.height = (data.frame_h * scale) + "px";
      canvas.classList.toggle("pixelated", pixelated);
    }}

    function currentMs() {{
      return data.mode === "atlas" ? data.frames[idx].ms : data.durations_ms[idx];
    }}

    function drawFrame() {{
      if (!ready || !total) return;
      ctx.imageSmoothingEnabled = !pixelated;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (data.mode === "atlas") {{
        const f = data.frames[idx];
        if (f.rot) {{
          ctx.save();
          ctx.translate(f.ox + f.h, f.oy);
          ctx.rotate(Math.PI / 2);
          ctx.drawImage(sheetImg, f.x, f.y, f.w, f.h, 0, 0, f.w, f.h);
          ctx.restore();
        }} else {{
          ctx.drawImage(sheetImg, f.x, f.y, f.w, f.h, f.ox || 0, f.oy || 0, f.w, f.h);
        }}
      }} else {{
        const im = frameImgs[idx];
        if (im && im.complete && im.naturalWidth) {{
          ctx.drawImage(im, 0, 0, canvas.width, canvas.height);
        }}
      }}
      if (infoEl) {{
        infoEl.textContent = (idx + 1) + "/" + total + " · " + currentMs() + "ms" + (data.fps ? " · " + data.fps + "fps" : "");
      }}
    }}

    if (data.mode === "atlas") {{
      sheetImg = new Image();
      sheetImg.onload = function () {{ ready = true; drawFrame(); }};
      sheetImg.src = data.src;
    }} else {{
      let loaded = 0;
      frameImgs = data.srcs.map(function (src) {{
        const im = new Image();
        im.onload = function () {{
          loaded += 1;
          if (!ready) {{ ready = true; drawFrame(); }}
        }};
        im.src = src;
        return im;
      }});
    }}

    function step(ts) {{
      if (lastTs && playing && ready && total > 1) {{
        elapsed += Math.min(ts - lastTs, 250);
        const dur = currentMs();
        if (elapsed >= dur) {{
          elapsed %= dur;
          if (idx + 1 < total) idx += 1;
          else if (data.loop) idx = 0;
          else {{ playing = false; if (playBtn) playBtn.textContent = "Play"; }}
          drawFrame();
        }}
      }}
      lastTs = ts;
      requestAnimationFrame(step);
    }}
    requestAnimationFrame(step);

    if (playBtn) playBtn.addEventListener("click", function () {{
      playing = !playing;
      playBtn.textContent = playing ? "Pause" : "Play";
      if (playing && !data.loop && idx === total - 1) idx = 0;
    }});
    if (prevBtn) prevBtn.addEventListener("click", function () {{
      playing = false; if (playBtn) playBtn.textContent = "Play";
      idx = (idx - 1 + total) % total; drawFrame();
    }});
    if (nextBtn) nextBtn.addEventListener("click", function () {{
      playing = false; if (playBtn) playBtn.textContent = "Play";
      idx = (idx + 1) % total; drawFrame();
    }});
    if (pixBtn) pixBtn.addEventListener("click", function () {{
      pixelated = !pixelated;
      pixBtn.classList.toggle("is-on", pixelated);
      applyCanvasSize();
      drawFrame();
    }});
    box.querySelectorAll(".zoom-btn").forEach(function (btn) {{
      btn.addEventListener("click", function () {{
        scale = Number(btn.dataset.zoom) || 1;
        box.querySelectorAll(".zoom-btn").forEach(function (b) {{ b.classList.toggle("is-on", b === btn); }});
        applyCanvasSize();
      }});
    }});
    if (sheetBtn && sheetWrap) sheetBtn.addEventListener("click", function () {{
      const show = sheetWrap.hidden;
      sheetWrap.hidden = !show;
      canvas.hidden = show;
      sheetBtn.classList.toggle("is-on", show);
    }});
    applyCanvasSize();
  }});
}})();
</script>
</body>
</html>
"""
