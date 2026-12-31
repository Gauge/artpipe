"""Prompt musical metadata extraction, DSP tempo/key measurement, and pitch-preserving tempo correction.

Keep top-level imports stdlib-only so ./art plan and contract validation remain lightweight.
"""
from functools import lru_cache
import math
import re
import subprocess

PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLAT_PITCH_CLASSES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
FLAT_TO_SHARP = {
    "Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#",
    "C": "C", "C#": "C#", "D": "D", "D#": "D#", "E": "E", "F": "F",
    "F#": "F#", "G": "G", "G#": "G#", "A": "A", "A#": "A#", "B": "B",
}

_BPM_RE = re.compile(r"(?<!\d)(\d{2,3}(?:\.\d+)?)\s*-?\s*bpm\b", re.IGNORECASE)
_KEY_RE = re.compile(
    r"(?:\bin\s+(?:the\s+key\s+of\s+)?|\bkey\s*(?:of|:)?\s*)([A-Ga-g])([#b♯♭]?)\s*(major|minor|maj|min)\b"
    r"|\b([A-Ga-g])([#b♯♭]?)\s+(major|minor)\b",
    re.IGNORECASE,
)
_METER_SLASH_RE = re.compile(r"(?<!\d)(2|3|4|6)\s*/\s*(4|8)(?!\d)")

_INSTRUMENT_GROUPS = {
    "strings": ("violin", "fiddle", "viola", "cello", "contrabass", "double bass", "upright bass", "strings", "orchestra", "orchestral", "pizzicato", "harp"),
    "woodwinds": ("flute", "piccolo", "tin-whistle", "tin whistle", "whistle", "clarinet", "oboe", "bassoon", "saxophone", "sax", "woodwind"),
    "brass": ("trumpet", "trombone", "french horn", "horn", "tuba", "brass", "fanfare"),
    "keys": ("piano", "rhodes", "electric piano", "clavinet", "organ", "hammond", "harpsichord", "celesta", "accordion", "concertina"),
    "guitar": ("guitar", "nylon", "acoustic guitar", "electric guitar", "mandolin", "banjo", "ukulele", "lute"),
    "bass": ("bass", "bassline", "slap bass", "synth bass", "sub-bass", "808"),
    "mallets": ("marimba", "xylophone", "vibraphone", "glockenspiel", "kalimba", "mallet"),
    "synths": ("synth", "synthwave", "arpeggio", "square-wave", "square wave", "pulse-wave", "chiptune", "8-bit", "16-bit", "pad", "saw lead"),
    "drums": ("drum", "drums", "kick", "snare", "hi-hat", "percussion", "timpani", "tambourine", "shaker", "bodhran", "brushes", "brushed"),
    "vocals": ("vocal", "vocals", "singer", "singing", "choir", "voice", "lead vocal"),
}

_SECTION_TAG_RE = re.compile(
    r"\[(intro|verse|pre-chorus|chorus|bridge|build|drop|climax|outro|interlude|solo)[^\]]*\]",
    re.IGNORECASE,
)

_ATONAL_RE = re.compile(
    r"\b(atonal|non-tonal|nontonal|unpitched|twelve-tone|12-tone|serialist|serialism|"
    r"musique\s+concr[eè]te|pure\s+noise|white\s+noise|pink\s+noise|noise\s+texture)\b",
    re.IGNORECASE,
)
_DRUMS_ONLY_RE = re.compile(
    r"\b(drums?[- ]only|percussion[- ]only|rhythm[- ]only|"
    r"no\s+(?:melody|harmony|chords|pitched\s+instruments?))\b",
    re.IGNORECASE,
)
_TONAL_STYLE_RE = re.compile(
    r"\b(chords?|melod(?:y|ic)|harmon(?:y|ic)|progression|arpeggios?|orchestra(?:l)?|"
    r"jazz|folk|pop|rock|ballad|waltz|classical|symphon(?:y|ic)|sonata|choir|singing|vocals?|tonal)\b",
    re.IGNORECASE,
)


def _normalize_root(letter: str, acc: str) -> str:
    root = letter.upper()
    if acc in ("#", "♯"):
        root += "#"
    elif acc in ("b", "♭"):
        root += "b"
    if root == "E#":
        return "F"
    if root == "B#":
        return "C"
    if root == "Cb":
        return "B"
    if root == "Fb":
        return "E"
    return root


def is_non_tonal_prompt(prompt: str, lyrics: str = "") -> bool:
    """Return True for drums-only, percussion-only, or explicitly atonal/unpitched requests."""
    text = (prompt or "").strip()
    if not text:
        return False
    if _ATONAL_RE.search(text):
        return True
    lyr = (lyrics or "").strip()
    sung_lines = [
        ln.strip() for ln in lyr.splitlines()
        if ln.strip() and not (ln.strip().startswith("[") and ln.strip().endswith("]"))
    ]
    if sung_lines:
        return False
    if _DRUMS_ONLY_RE.search(text):
        return True
    low_clean = re.sub(r"\bbass\s+drums?\b", "kick", text.lower())
    groups = []
    for gname, words in _INSTRUMENT_GROUPS.items():
        if any(re.search(rf"\b{re.escape(w)}\b", low_clean) for w in words):
            groups.append(gname)
    if groups == ["drums"] and not _TONAL_STYLE_RE.search(low_clean):
        return True
    return False


def parse_prompt_metas(prompt: str, lyrics: str = "") -> dict:
    """Extract inline BPM, musical key, beats_per_bar, vocal presence, instrument groups, and structure cues."""
    text = (prompt or "").strip()
    low = text.lower()
    out: dict = {}

    m_bpm = _BPM_RE.search(text)
    if m_bpm:
        val = round(float(m_bpm.group(1)))
        if 10 <= val <= 300:
            out["bpm"] = int(val)

    m_key = _KEY_RE.search(text)
    if m_key:
        if m_key.group(1):
            root = _normalize_root(m_key.group(1), m_key.group(2) or "")
            qual_raw = m_key.group(3).lower()
        else:
            root = _normalize_root(m_key.group(4), m_key.group(5) or "")
            qual_raw = m_key.group(6).lower()
        qual = "major" if qual_raw.startswith("maj") else "minor"
        if root in FLAT_TO_SHARP:
            out["key"] = f"{root} {qual}"

    m_meter = _METER_SLASH_RE.search(text)
    if m_meter:
        num, den = int(m_meter.group(1)), int(m_meter.group(2))
        if den == 8 and num == 6:
            out["beats_per_bar"] = 6
        elif den == 4 and num in (2, 3, 4):
            out["beats_per_bar"] = num
    elif re.search(r"\bwaltz\b", low):
        out["beats_per_bar"] = 3
    elif re.search(r"\bjig\b", low):
        out["beats_per_bar"] = 6

    groups = []
    for gname, words in _INSTRUMENT_GROUPS.items():
        if any(re.search(rf"\b{re.escape(w)}\b", low) for w in words):
            groups.append(gname)
    out["instrument_groups"] = groups

    lyr = (lyrics or "").strip()
    sung_lines = [
        ln.strip() for ln in lyr.splitlines()
        if ln.strip() and not (ln.strip().startswith("[") and ln.strip().endswith("]"))
    ]
    has_vocal = bool(sung_lines) or (
        "vocals" in groups and not re.search(r"\b(no vocals?|instrumental|without vocals?)\b", low)
    )
    out["vocal"] = has_vocal

    sections = _SECTION_TAG_RE.findall(text + "\n" + lyr)
    structured = len(sections) >= 2 or bool(
        re.search(r"\b(three sections|builds? from|intro\b.*\bclimax|verse\b.*\bchorus)\b", low)
    )
    out["structured"] = structured
    out["non_tonal"] = is_non_tonal_prompt(text, lyr)
    return out


def canonical_pc(note: str) -> int:
    return PITCH_CLASSES.index(FLAT_TO_SHARP[note])


def parse_key_str(key_str: str) -> tuple[int, str]:
    parts = key_str.strip().split()
    if len(parts) != 2 or parts[0] not in FLAT_TO_SHARP or parts[1].lower() not in ("major", "minor"):
        raise ValueError(f"Invalid key string: {key_str!r}")
    return canonical_pc(parts[0]), parts[1].lower()


def key_relation(estimated_key: str, target_key: str | None) -> str:
    if not target_key:
        return "unspecified"
    epc, emode = parse_key_str(estimated_key)
    tpc, tmode = parse_key_str(target_key)
    if epc == tpc and emode == tmode:
        return "exact"
    if emode != tmode:
        if tmode == "major" and epc == (tpc + 9) % 12:
            return "relative"
        if tmode == "minor" and epc == (tpc + 3) % 12:
            return "relative"
        if epc == tpc:
            return "parallel"
    if emode == tmode and (epc - tpc) % 12 in (5, 7):
        return "fifth"
    return "miss"


def _signed_semitone_distance(src_pc: int, dst_pc: int) -> int:
    d = (dst_pc - src_pc) % 12
    return d - 12 if d > 6 else d


def key_repair_plan(estimated_key: str | None, tonal: bool, target_key: str | None) -> dict:
    """Rank how close a take is to target_key and compute a safe <=2-semitone shift when needed."""
    if not target_key:
        return {"relation": "unspecified", "rank": (0, 0), "shift_semitones": 0, "needs_retry": False}
    if not tonal or not estimated_key:
        return {"relation": "miss", "rank": (6, 12), "shift_semitones": 0, "needs_retry": True}
    rel = key_relation(estimated_key, target_key)
    if rel == "exact":
        return {"relation": "exact", "rank": (0, 0), "shift_semitones": 0, "needs_retry": False}
    if rel == "relative":
        return {"relation": "relative", "rank": (1, 0), "shift_semitones": 0, "needs_retry": False}
    epc, emode = parse_key_str(estimated_key)
    tpc, tmode = parse_key_str(target_key)
    if emode == tmode:
        d = _signed_semitone_distance(epc, tpc)
        if 1 <= abs(d) <= 2:
            return {"relation": rel, "rank": (2, abs(d)), "shift_semitones": d, "needs_retry": True}
        return {"relation": rel, "rank": (4, abs(d)), "shift_semitones": 0, "needs_retry": True}
    equiv_pc = (epc + 3) % 12 if emode == "minor" else (epc + 9) % 12
    d = _signed_semitone_distance(equiv_pc, tpc)
    if 1 <= abs(d) <= 2:
        return {"relation": rel, "rank": (3, abs(d)), "shift_semitones": d, "needs_retry": True}
    return {"relation": rel, "rank": (5, abs(d)), "shift_semitones": 0, "needs_retry": True}


def _trim_active_mono(samples, rate: int):
    import numpy as np
    mono = np.mean(samples, axis=1, dtype=np.float64) if samples.ndim == 2 else samples.astype(np.float64)
    peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
    if peak < 1e-5:
        return mono
    win = max(1, round(rate * 0.02))
    n_blocks = len(mono) // win
    if n_blocks < 10:
        return mono
    blocks = mono[: n_blocks * win].reshape(n_blocks, win)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    active = np.flatnonzero(rms >= peak * (10.0 ** (-50.0 / 20.0)))
    if len(active) < 4:
        return mono
    s = max(0, int(active[0]) * win)
    e = min(len(mono), (int(active[-1]) + 1) * win)
    return mono[s:e]


def estimate_bpm(samples, rate: int, expected_bpm: float | None = None, beats_per_bar: int | None = None) -> dict:
    """Multi-band spectral-flux onset autocorrelation + harmonic comb tempo estimator."""
    import numpy as np
    from scipy.ndimage import median_filter, uniform_filter1d

    mono = _trim_active_mono(samples, rate)
    if len(mono) < rate * 1.2:
        return {"bpm": 0.0, "confidence": 0.0, "pulse_bpm": 0.0}

    hop = max(64, round(rate / 100.0))
    fps = rate / hop
    n_fft = 2048 if rate >= 32000 else 1024
    if len(mono) < n_fft + hop * 24:
        return {"bpm": 0.0, "confidence": 0.0, "pulse_bpm": 0.0}

    n_frames = 1 + (len(mono) - n_fft) // hop
    window = np.hanning(n_fft)
    strides = (mono.strides[0] * hop, mono.strides[0])
    frames = np.lib.stride_tricks.as_strided(mono, shape=(n_frames, n_fft), strides=strides)
    mag = np.abs(np.fft.rfft(frames * window[None, :], axis=1))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / rate)

    bands = ((30.0, 140.0), (140.0, 500.0), (500.0, 2000.0), (2000.0, 6000.0), (6000.0, 14000.0))
    onset = np.zeros(n_frames, dtype=np.float64)
    hi_flux_total = 0.0
    lo_flux_total = 0.0
    for idx, (f_lo, f_hi) in enumerate(bands):
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            continue
        energy = np.log1p(80.0 * np.mean(mag[:, mask], axis=1))
        diff = np.maximum(0.0, np.diff(energy, prepend=energy[0]))
        local_med = median_filter(diff, size=max(3, round(0.25 * fps)))
        flux = np.maximum(0.0, diff - 0.85 * local_med)
        std = float(np.std(flux))
        if std > 1e-9:
            flux = flux / std
        onset += flux
        if idx <= 1:
            lo_flux_total += float(np.sum(flux))
        elif idx >= 3:
            hi_flux_total += float(np.sum(flux))

    onset = uniform_filter1d(onset, size=max(1, round(0.02 * fps)))
    onset_peak = float(np.max(np.abs(onset))) if len(onset) else 0.0
    onset = onset - np.mean(onset)
    norm0 = float(np.dot(onset, onset))
    if norm0 <= 1e-12 or onset_peak <= 1e-6:
        return {"bpm": 0.0, "confidence": 0.0, "pulse_bpm": 0.0}

    n_pad = 1 << (2 * n_frames - 1).bit_length()
    spec = np.fft.rfft(onset, n=n_pad)
    ac_full = np.fft.irfft(spec * np.conj(spec), n=n_pad)[:n_frames]
    counts = np.arange(n_frames, 0, -1, dtype=np.float64)
    ac = (ac_full / counts) / (norm0 / n_frames)

    max_lag = len(ac) - 2
    if max_lag < 10:
        return {"bpm": 0.0, "confidence": 0.0, "pulse_bpm": 0.0}

    def ac_interp(lag_f: float) -> float:
        if lag_f < 2.0 or lag_f >= max_lag:
            return 0.0
        i = int(lag_f)
        frac = lag_f - i
        v0 = ac[i] * (1.0 - frac) + ac[i + 1] * frac
        vm = ac[max(2, i - 1)]
        vp = ac[min(max_lag, i + 2)]
        return float(max(v0, 0.96 * vm, 0.96 * vp))

    bpms = np.arange(40.0, 240.25, 0.25)
    scores = np.zeros_like(bpms)
    raw_comb = np.zeros_like(bpms)
    triple = beats_per_bar in (3, 6)
    for i, b in enumerate(bpms):
        period = 60.0 * fps / b
        s1 = ac_interp(period)
        shalf = ac_interp(0.5 * period)
        if triple:
            s3 = ac_interp(3.0 * period)
            s6 = max(ac_interp(6.0 * period), 0.85 * ac_interp(2.0 * period))
            comb = 0.46 * s1 + 0.30 * s3 + 0.14 * s6 + 0.10 * max(0.0, shalf)
        else:
            s2 = ac_interp(2.0 * period)
            s4 = max(ac_interp(4.0 * period), 0.92 * ac_interp(3.0 * period))
            comb = 0.50 * s1 + 0.26 * s2 + 0.14 * s4 + 0.10 * max(0.0, shalf)
        raw_comb[i] = comb
        prior = math.exp(-0.5 * (math.log2(b / 118.0) / 0.92) ** 2)
        scores[i] = comb * (0.80 + 0.20 * prior)

    best_idx = int(np.argmax(scores))
    best_bpm = float(bpms[best_idx])
    best_conf = float(np.clip(raw_comb[best_idx], 0.0, 1.0))

    if best_bpm <= 105.0 and best_bpm * 2.0 <= 240.0:
        dbl = best_bpm * 2.0
        dbl_period = 60.0 * fps / dbl
        s_dbl = ac_interp(dbl_period)
        s_base = ac_interp(2.0 * dbl_period)
        if s_dbl >= 0.82 * s_base and hi_flux_total >= 0.75 * lo_flux_total:
            dbl_idx = int(np.argmin(np.abs(bpms - dbl)))
            if raw_comb[dbl_idx] >= 0.86 * raw_comb[best_idx]:
                best_bpm = float(bpms[dbl_idx])
                best_conf = float(np.clip(raw_comb[dbl_idx], 0.0, 1.0))
                best_idx = dbl_idx

    pulse_bpm = best_bpm
    if expected_bpm and 40.0 <= expected_bpm <= 240.0:
        # Only adopt the local peak around expected_bpm when the signal actually contains
        # a genuine strong beat pulse there (e.g. fast kick/snare whose 2-beat backbeat won global argmax),
        # never when the model rendered a slower tempo such as 115 BPM for 172 BPM.
        lo_b = max(40.0, expected_bpm * 0.88)
        hi_b = min(240.0, expected_bpm * 1.12)
        local_mask = (bpms >= lo_b) & (bpms <= hi_b)
        if np.any(local_mask):
            local_sub = np.where(local_mask)[0]
            loc_best = int(local_sub[int(np.argmax(raw_comb[local_sub]))])
            loc_bpm = float(bpms[loc_best])
            s_loc = ac_interp(60.0 * fps / loc_bpm)
            s_best = max(1e-6, ac_interp(60.0 * fps / best_bpm))
            if raw_comb[loc_best] >= 0.88 * raw_comb[best_idx] and s_loc >= 0.78 * s_best:
                pulse_bpm = loc_bpm

    return {
        "bpm": round(best_bpm, 2),
        "confidence": round(best_conf, 3),
        "pulse_bpm": round(pulse_bpm, 2),
    }


def _format_estimated_key(best_pc: int, best_mode: str, prefer_spelling: str | None = None) -> str:
    name = PITCH_CLASSES[best_pc]
    if prefer_spelling:
        try:
            t_root, t_qual = prefer_spelling.strip().split()
            if t_root in FLAT_TO_SHARP and canonical_pc(t_root) == best_pc:
                name = t_root
            elif ("b" in t_root or (t_root == "F" and t_qual.lower() == "major")
                  or (t_root in ("D", "G", "C", "F") and t_qual.lower() == "minor")):
                name = FLAT_PITCH_CLASSES[best_pc]
        except (IndexError, KeyError, ValueError):
            pass
    return f"{name} {best_mode}"


def estimate_key(samples, rate: int, prefer_spelling: str | None = None) -> dict:
    """Octave-unbiased dual-band spectral-peak chroma key estimator.

    Uses frequency-axis median whitening (preserving fast 8th-note melodies while suppressing
    broadband percussion), parabolic peak interpolation, circular-mean tuning compensation,
    non-octave harmonic overtone subtraction (3f, 5f, 6f, 7f), and pitch-class-normalized
    smooth Bass + Harmonic Body register profiles.
    """
    import numpy as np
    from scipy.ndimage import median_filter

    def _norm(v):
        z = v - np.mean(v)
        n = float(np.linalg.norm(z))
        return z / (n if n > 1e-12 else 1.0)

    arr = np.asarray(samples, dtype=np.float64)
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr.ravel()
    if len(mono) < int(rate * 0.6):
        return {"key": "C major", "confidence": 0.0, "tonal": False, "tuning_cents": 0.0}

    win = max(1, int(0.025 * rate))
    nb = len(mono) // win
    if nb >= 4:
        blks = mono[: nb * win].reshape(nb, win)
        b_rms = np.sqrt(np.mean(blks * blks, axis=1))
        peak_rms = float(np.max(b_rms))
        if peak_rms <= 1e-7:
            return {"key": "C major", "confidence": 0.0, "tonal": False, "tuning_cents": 0.0}
        act = np.flatnonzero(b_rms > peak_rms * (10.0 ** (-42.0 / 20.0)))
        if len(act) >= 2:
            s0 = int(act[0]) * win
            s1 = min(len(mono), (int(act[-1]) + 1) * win)
            if s1 - s0 >= int(rate * 0.6):
                mono = mono[s0:s1]

    n_fft = 16384 if rate >= 32000 else 8192
    hop = n_fft // 4
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    n_frames = 1 + (len(mono) - n_fft) // hop
    window = np.hanning(n_fft)
    strides = (mono.strides[0] * hop, mono.strides[0])
    frames = np.lib.stride_tricks.as_strided(mono, shape=(n_frames, n_fft), strides=strides)
    mag = np.abs(np.fft.rfft(frames * window[None, :], axis=1))

    df = float(rate) / n_fft
    k_lo = max(2, int(36.0 / df))
    k_hi = min(mag.shape[1] - 2, int(2400.0 / df))
    raw_sub = mag[:, k_lo - 1 : k_hi + 1]

    freq_floor = median_filter(raw_sub, size=(1, 17))
    whitened = np.maximum(0.0, raw_sub - 1.10 * freq_floor)
    harm_sub = median_filter(whitened, size=(min(3, n_frames | 1), 1)) if n_frames >= 3 else whitened

    sub = harm_sub[:, 1:-1]
    max_sub = float(np.max(sub))
    if max_sub <= 1e-12:
        return {"key": "C major", "confidence": 0.0, "tonal": False, "tuning_cents": 0.0}
    harm_ratio = float(np.sum(sub * sub) / (np.sum(raw_sub[:, 1:-1] ** 2) + 1e-12))

    prev_b = harm_sub[:, :-2]
    next_b = harm_sub[:, 2:]
    is_peak = (sub > prev_b) & (sub >= next_b) & (sub > max_sub * 0.012)
    fi, ki = np.nonzero(is_peak)
    if len(fi) < 4:
        return {"key": "C major", "confidence": 0.0, "tonal": False, "tuning_cents": 0.0}

    a = prev_b[fi, ki]
    b = sub[fi, ki]
    c = next_b[fi, ki]
    denom = np.minimum(a - 2.0 * b + c, -1e-12)
    delta = np.clip(0.5 * (a - c) / denom, -0.5, 0.5)
    f_exact = (k_lo + ki + delta) * df
    midi_exact = 69.0 + 12.0 * np.log2(f_exact / 440.0)

    dev = midi_exact - np.round(midi_exact)
    ang = float(np.angle(np.sum(b * np.exp(1j * 2.0 * np.pi * dev))))
    tuning = float(np.clip(ang / (2.0 * np.pi), -0.35, 0.35))
    midi_tuned = midi_exact - tuning

    # Exact 6-octave span MIDI 24..95 (C1..B6 = 72 semitones) so every pitch class has identical octave count.
    m_base = 24
    n_notes = 72
    note_env = np.zeros((n_frames, n_notes), dtype=np.float64)
    m_round = np.rint(midi_tuned).astype(np.int32)
    in_band = (m_round >= m_base) & (m_round < m_base + n_notes) & (np.abs(midi_tuned - m_round) <= 0.36)
    for f_idx, m_val, amp in zip(fi[in_band], m_round[in_band] - m_base, b[in_band]):
        if amp > note_env[f_idx, m_val]:
            note_env[f_idx, m_val] = amp

    if float(np.max(note_env)) <= 1e-12:
        return {"key": "C major", "confidence": 0.0, "tonal": False, "tuning_cents": round(tuning * 100.0, 1)}

    f0_env = note_env.copy()
    for i in range(n_notes):
        src = note_env[:, i]
        if i + 12 < n_notes and (m_base + i) <= 48:
            has_f0 = src > 0.12 * note_env[:, i + 12]
            eff3 = np.where(has_f0, np.maximum(src, 0.45 * note_env[:, i + 12]), src)
        else:
            eff3 = src
        for shift, alpha in ((19, 0.38), (28, 0.26), (31, 0.18), (34, 0.12)):
            j = i + shift
            if j < n_notes:
                base = eff3 if shift == 19 else src
                f0_env[:, j] = np.maximum(0.0, f0_env[:, j] - alpha * base)

    pos = f0_env[f0_env > 0]
    p90 = float(np.percentile(pos, 90)) if len(pos) else 1.0
    f0_log = np.log1p((14.0 / max(p90, 1e-9)) * f0_env)

    t_weights = np.ones(n_frames, dtype=np.float64)
    edge = max(1, n_frames // 5)
    t_weights[:edge] = 1.25
    t_weights[-edge:] = 1.35
    t_weights /= np.sum(t_weights)
    note_avg = np.dot(t_weights, f0_log)

    midis = np.arange(m_base, m_base + n_notes, dtype=np.float64)
    w_bass_reg = 1.0 / (1.0 + np.exp((midis - 51.0) / 3.0))
    w_body_reg = np.exp(-0.5 * ((midis - 64.0) / 14.0) ** 2)

    bass_chroma = np.zeros(12, dtype=np.float64)
    body_chroma = np.zeros(12, dtype=np.float64)
    bass_wsum = np.zeros(12, dtype=np.float64)
    body_wsum = np.zeros(12, dtype=np.float64)
    for idx in range(n_notes):
        pc = (m_base + idx) % 12
        bass_chroma[pc] += note_avg[idx] * w_bass_reg[idx]
        body_chroma[pc] += note_avg[idx] * w_body_reg[idx]
        bass_wsum[pc] += w_bass_reg[idx]
        body_wsum[pc] += w_body_reg[idx]
    bass_chroma /= np.maximum(bass_wsum, 1e-12)
    body_chroma /= np.maximum(body_wsum, 1e-12)

    max_body = float(np.max(body_chroma))
    max_bass = float(np.max(bass_chroma))
    if max_body <= 1e-12 and max_bass <= 1e-12:
        return {"key": "C major", "confidence": 0.0, "tonal": False, "tuning_cents": round(tuning * 100.0, 1)}

    combined_chroma = body_chroma + 0.5 * bass_chroma
    active_pcs = int(np.sum(combined_chroma > 0.15 * float(np.max(combined_chroma))))

    kk_maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    tp_maj = np.array([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0])
    as_maj = np.array([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081])

    kk_min = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    tp_min = np.array([5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0])
    as_min_nat = np.array([0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.092, 0.022, 0.061, 0.024])
    as_min_harm = np.array([0.225, 0.006, 0.100, 0.130, 0.015, 0.100, 0.012, 0.218, 0.095, 0.018, 0.025, 0.056])

    p_maj_body = _norm(0.35 * _norm(kk_maj) + 0.25 * _norm(tp_maj) + 0.40 * _norm(as_maj))
    p_min_nat = _norm(0.45 * _norm(kk_min) + 0.55 * _norm(as_min_nat))
    p_min_harm = _norm(0.45 * _norm(tp_min) + 0.55 * _norm(as_min_harm))

    bass_maj = _norm(np.array([0.42, 0.00, 0.06, 0.00, 0.07, 0.13, 0.01, 0.21, 0.00, 0.05, 0.01, 0.04]))
    bass_min = _norm(np.array([0.42, 0.00, 0.05, 0.09, 0.00, 0.13, 0.01, 0.21, 0.07, 0.01, 0.02, 0.01]))

    body_n = _norm(body_chroma) if max_body > 1e-12 else _norm(bass_chroma)
    has_bass = max_bass > 0.22 * max(max_body, 1e-12)
    bass_n = _norm(bass_chroma) if has_bass else body_n
    w_body, w_bass = (0.68, 0.32) if has_bass else (1.0, 0.0)

    scored = []
    for root in range(12):
        s_maj = (
            w_body * float(np.dot(body_n, np.roll(p_maj_body, root)))
            + w_bass * float(np.dot(bass_n, np.roll(bass_maj, root)))
        )
        s_min_body = max(
            float(np.dot(body_n, np.roll(p_min_nat, root))),
            float(np.dot(body_n, np.roll(p_min_harm, root))),
        )
        s_min = w_body * s_min_body + w_bass * float(np.dot(bass_n, np.roll(bass_min, root)))
        scored.append((s_maj, root, "major"))
        scored.append((s_min, root, "minor"))
    scored.sort(key=lambda item: item[0], reverse=True)

    best_r, best_pc, best_mode = scored[0]
    ref_c = body_chroma if max_body > 1e-12 else bass_chroma
    flatness = float(np.min(ref_c) / (np.max(ref_c) + 1e-12))
    tonal = bool(active_pcs >= 2 and harm_ratio >= 0.025 and flatness < 0.55 and best_r >= 0.25)
    conf = round(float(np.clip(best_r, 0.0, 1.0)) * (1.0 - 0.5 * flatness), 3) if tonal else 0.0
    return {
        "key": _format_estimated_key(best_pc, best_mode, prefer_spelling=prefer_spelling),
        "confidence": conf,
        "tonal": tonal,
        "runner_up": _format_estimated_key(scored[1][1], scored[1][2], prefer_spelling=prefer_spelling),
        "tuning_cents": round(tuning * 100.0, 1),
    }


def _has_rubberband():
    try:
        return _probe_rubberband()
    except (OSError, subprocess.TimeoutExpired):
        return False


@lru_cache(maxsize=1)
def _probe_rubberband() -> bool:
    from film_encode import PROBE_TIMEOUT

    res = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", "48000", "-ac", "1",
         "-i", "pipe:0", "-af", "rubberband=tempo=1.05:transients=crisp:detector=compound:phase=laminar",
         "-f", "f32le", "pipe:1"],
        input=bytes(8192 * 4), capture_output=True, timeout=PROBE_TIMEOUT)
    return res.returncode == 0 and bool(res.stdout)


def _atempo_chain(ratio: float) -> str:
    stages = []
    rem = float(ratio)
    while rem > 2.0:
        stages.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        stages.append("atempo=0.5")
        rem /= 0.5
    stages.append(f"atempo={rem:.6f}")
    return ",".join(stages)


def stretch_to_bpm(samples, rate: int, actual_bpm: float, target_bpm: float):
    """Pitch-preserving stereo time-stretch via FFmpeg rubberband (with atempo fallback)."""
    import numpy as np

    ratio = float(target_bpm) / float(actual_bpm)
    if not (0.5 <= ratio <= 2.0) or abs(ratio - 1.0) < 1e-4:
        return samples, 1.0

    channels = samples.shape[1] if samples.ndim == 2 else 1
    raw = np.ascontiguousarray(samples, dtype="<f4").tobytes()
    if _has_rubberband():
        af = f"rubberband=tempo={ratio:.6f}:pitch=1.0:transients=crisp:detector=compound:phase=laminar"
    else:
        af = _atempo_chain(ratio)
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(rate), "-ac", str(channels),
         "-i", "pipe:0", "-af", af, "-f", "f32le", "-ar", str(rate), "-ac", str(channels), "pipe:1"],
        input=raw,
        capture_output=True,
        check=True,
    )
    stretched = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, channels).copy()
    return stretched, round(ratio, 5)


def pitch_shift_semitones(samples, rate: int, semitones: float, *, preserve_formants: bool = True):
    """Duration-preserving stereo/mono pitch shift (<= 2 semitones) with vocal formant preservation."""
    import numpy as np

    st = float(semitones)
    if abs(st) < 1e-4 or abs(st) > 2.0 + 1e-6:
        return samples
    ratio = 2.0 ** (st / 12.0)
    orig_ndim = samples.ndim
    arr = samples[:, None] if orig_ndim == 1 else samples
    channels = arr.shape[1]
    n_in = len(arr)
    pad = min(n_in, max(0, round(0.15 * rate)))
    if pad >= 16:
        pre = arr[:pad][::-1].astype(np.float32, copy=True)
        pre *= np.linspace(0.0, 1.0, pad, dtype=np.float32)[:, None]
        post = arr[-pad:][::-1].astype(np.float32, copy=True)
        post *= np.linspace(1.0, 0.0, pad, dtype=np.float32)[:, None]
        work = np.concatenate([pre, arr.astype(np.float32, copy=False), post], axis=0)
    else:
        pad = 0
        work = arr.astype(np.float32, copy=False)
    raw = np.ascontiguousarray(work, dtype="<f4").tobytes()
    if _has_rubberband():
        formant = ":formant=preserved" if preserve_formants else ":formant=shifted"
        af = f"rubberband=pitch={ratio:.8f}{formant}:pitchq=consistency:smoothing=on:channels=together"
    else:
        af = f"asetrate={rate * ratio:.4f},aresample={rate},{_atempo_chain(1.0 / ratio)}"
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(rate), "-ac", str(channels),
         "-i", "pipe:0", "-af", af, "-f", "f32le", "-ar", str(rate), "-ac", str(channels), "pipe:1"],
        input=raw,
        capture_output=True,
        check=True,
    )
    shifted_full = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, channels)
    shifted = shifted_full[pad : pad + n_in].copy() if len(shifted_full) > pad else shifted_full.copy()
    if len(shifted) > n_in:
        shifted = shifted[:n_in]
    elif 0 < len(shifted) < n_in:
        tail_pad = np.repeat(shifted[-1:], n_in - len(shifted), axis=0)
        shifted = np.concatenate([shifted, tail_pad], axis=0)
    return shifted if orig_ndim == 2 else shifted[:, 0]
