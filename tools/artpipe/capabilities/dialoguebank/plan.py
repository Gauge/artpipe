"""Stdlib validation, locale resolution and dependency hooks for dialoguebank."""
import json
from pathlib import Path
import re

from capabilities.voice import plan as voice_plan
from paths import code_root

LINE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}")
LOCALE_RE = re.compile(r"[A-Za-z]{2,8}(?:[-_][A-Za-z0-9]{1,8})*")

LOCALE_LANGUAGE = {
    "en": "English",
    "ja": "Japanese",
    "jp": "Japanese",
    "ko": "Korean",
    "kr": "Korean",
    "zh": "Chinese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "auto": "Auto",
}
_LANG_BY_LOWER = {name.lower(): name for name in voice_plan.LANGUAGES}
_QWEN_BY_LOWER = {name.lower(): name for name in voice_plan.SPEAKERS}
_KOKORO_US_POOL = ("af_heart", "am_michael", "af_bella", "am_fenrir", "af_sarah")
_KOKORO_GB_POOL = ("bf_emma", "bm_george", "bm_fable")


def _default_speaker_voice(speaker_id, speakers, engine, locale, defaults):
    is_gb = locale.lower().startswith("en-gb")
    if engine == "kokoro":
        pool = _KOKORO_GB_POOL if is_gb else _KOKORO_US_POOL
    else:
        pool = voice_plan.SPEAKERS
    if not speaker_id or not speakers or speaker_id not in speakers or len(speakers) <= 1:
        return pool[0]

    used = set()
    for s_prof in speakers.values():
        if not isinstance(s_prof, dict):
            continue
        for key in ("voice", "qwen_voice"):
            val = s_prof.get(key)
            if isinstance(val, str) and val in pool:
                used.add(val)
        s_locs = s_prof.get("locales")
        if isinstance(s_locs, dict):
            for l_cfg in s_locs.values():
                if isinstance(l_cfg, dict) and isinstance(l_cfg.get("voice"), str) and l_cfg["voice"] in pool:
                    used.add(l_cfg["voice"])

    slot = 0
    for sid, s_prof in speakers.items():
        if not isinstance(s_prof, dict):
            continue
        s_loc = s_prof.get("locale") or defaults.get("locale") or "en-US"
        s_locs = s_prof.get("locales") if isinstance(s_prof.get("locales"), dict) else {}
        s_lcfg = {}
        for cand in (s_loc, s_loc.lower(), s_loc.split("-")[0].lower()):
            if isinstance(s_locs.get(cand), dict):
                s_lcfg = s_locs[cand]
                break
        if engine == "kokoro":
            if s_lcfg.get("voice") or s_prof.get("voice"):
                continue
            if s_loc.lower().startswith("en-gb") != is_gb:
                continue
        else:
            if s_lcfg.get("voice") or s_prof.get("qwen_voice"):
                continue
            sv = s_prof.get("voice")
            if isinstance(sv, str) and sv.lower() in _QWEN_BY_LOWER:
                continue
        chosen = next((v for v in pool if v not in used), pool[slot % len(pool)])
        used.add(chosen)
        slot += 1
        if sid == speaker_id:
            return chosen
    return pool[0]


def locale_to_language(locale, explicit=None):
    if explicit is not None:
        if not isinstance(explicit, str) or explicit.strip().lower() not in _LANG_BY_LOWER:
            raise ValueError(f"choose language from {voice_plan.LANGUAGES}")
        return _LANG_BY_LOWER[explicit.strip().lower()]
    if not isinstance(locale, str) or not locale.strip():
        return "English"
    raw = locale.strip()
    if raw.lower() in _LANG_BY_LOWER:
        return _LANG_BY_LOWER[raw.lower()]
    prefix = re.split(r"[-_]", raw, maxsplit=1)[0].lower()
    if prefix in LOCALE_LANGUAGE:
        return LOCALE_LANGUAGE[prefix]
    return "Auto"


def resolve_line_plan(line, speakers, defaults, *, forced_engine=None, forced_voice=None, forced_picked=None):
    """Resolve one line entry to a normalized voice step specification (without text substitution)."""
    if not isinstance(line, dict):
        raise ValueError("each line must be an object")
    line_id = line.get("id")
    if not isinstance(line_id, str) or not LINE_ID.fullmatch(line_id):
        raise ValueError(f"invalid line id {line_id!r}")
    text = line.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"line {line_id}: text must be nonempty string")

    speaker_id = line.get("speaker")
    profile = {}
    if speaker_id is not None:
        if not isinstance(speaker_id, str) or not speaker_id.strip():
            raise ValueError(f"line {line_id}: speaker must be nonempty string")
        if speakers:
            if speaker_id not in speakers:
                raise ValueError(f"line {line_id}: unknown speaker {speaker_id!r}")
            raw_profile = speakers[speaker_id]
            if not isinstance(raw_profile, dict):
                raise ValueError(f"speaker {speaker_id!r} must be an object")
            profile = dict(raw_profile)

    locale = line.get("locale") or profile.get("locale") or defaults.get("locale") or "en-US"
    if not isinstance(locale, str) or not LOCALE_RE.fullmatch(locale):
        raise ValueError(f"line {line_id}: invalid locale {locale!r}")

    locale_overrides = profile.get("locales") or {}
    if locale_overrides and not isinstance(locale_overrides, dict):
        raise ValueError(f"speaker {speaker_id!r}: locales must be an object")
    loc_cfg = {}
    for candidate in (locale, locale.lower(), locale.split("-")[0].lower()):
        if candidate in locale_overrides:
            if not isinstance(locale_overrides[candidate], dict):
                raise ValueError(f"speaker {speaker_id!r} locale {candidate!r} must be an object")
            loc_cfg = locale_overrides[candidate]
            break

    def pick(key, fallback=None):
        for src in (line, loc_cfg, profile, defaults):
            if src and src.get(key) is not None:
                return src[key]
        return fallback

    language = locale_to_language(locale, pick("language"))
    direction_parts = [p.strip() for p in (profile.get("instruction"), loc_cfg.get("instruction"),
                                           line.get("instruction"), line.get("direction"))
                       if isinstance(p, str) and p.strip()]
    instruction = " ".join(direction_parts) if direction_parts else None
    voice_name = asked_voice = pick("voice")
    engine = forced_engine or pick("engine")
    auto_engine = engine is None
    if auto_engine:
        is_qwen_voice = isinstance(voice_name, str) and voice_name.lower() in _QWEN_BY_LOWER
        if (language.lower() != "english" or instruction or is_qwen_voice
                or (voice_name is None and profile.get("qwen_voice") is not None)):
            engine = "qwen"
        else:
            engine = "kokoro"
    if engine not in ("kokoro", "qwen"):
        raise ValueError(f"line {line_id}: engine must be kokoro or qwen")

    if forced_voice is not None:
        voice_name = forced_voice
    else:
        if (engine == "qwen" and line.get("voice") is None and loc_cfg.get("voice") is None
                and isinstance(voice_name, str) and voice_name.lower() not in _QWEN_BY_LOWER
                and profile.get("qwen_voice") is not None):
            voice_name = profile["qwen_voice"]

        if voice_name is None:
            if engine == "kokoro":
                voice_name = _default_speaker_voice(speaker_id, speakers, engine, locale, defaults)
            else:
                voice_name = profile.get("qwen_voice") or _default_speaker_voice(
                    speaker_id, speakers, engine, locale, defaults
                )

    vstep = {"kind": "voice", "engine": engine, "text": text, "voice": voice_name, "language": language}
    speed = pick("speed")
    if speed is not None:
        vstep["speed"] = speed
    if instruction:
        vstep["instruction"] = instruction
    device = pick("device")
    if engine == "qwen" and device is not None:
        vstep["device"] = device
    picked = (voice_name not in (asked_voice, profile.get("qwen_voice"))) if forced_picked is None else forced_picked
    return {"id": line_id, "speaker": speaker_id or voice_name, "has_speaker": speaker_id is not None,
            "locale": locale, "direction": instruction, "voice_step": vstep, "picked": picked}


def _check_voice_entry(entry):
    check_step = dict(entry["voice_step"])
    if check_step["engine"] == "kokoro" and not re.search("[a-zA-Z0-9]", check_step["text"]):
        raise ValueError(f"line {entry['id']}: Kokoro needs English text")
    voice_plan.validate(check_step)


def _try_single_speaker_engine(speaker_id, idxs, lines, speakers, defaults, resolved, cand_engine):
    """Return unified entries if cand_engine can speak every line of speaker_id with one voice, else None."""
    profile = dict(speakers.get(speaker_id) or {}) if speakers else {}
    locale_overrides = profile.get("locales") if isinstance(profile.get("locales"), dict) else {}
    explicit_voices = []
    for i in idxs:
        raw = lines[i]
        locale = resolved[i]["locale"]
        loc_cfg = {}
        for cand in (locale, locale.lower(), locale.split("-")[0].lower()):
            if isinstance(locale_overrides.get(cand), dict):
                loc_cfg = locale_overrides[cand]
                break

        exp_eng = next((s.get("engine") for s in (raw, loc_cfg, profile, defaults)
                        if s and s.get("engine") is not None), None)
        if exp_eng is not None and exp_eng != cand_engine:
            return None

        exp_voice = next((s.get("voice") for s in (raw, loc_cfg, profile, defaults)
                          if s and s.get("voice") is not None), None)
        qwen_prof = profile.get("qwen_voice")
        if cand_engine == "kokoro":
            if exp_voice is not None:
                if not isinstance(exp_voice, str) or exp_voice not in voice_plan.VOICES:
                    return None
                explicit_voices.append(exp_voice)
            elif qwen_prof is not None:
                return None
        else:
            if exp_voice is not None:
                if not isinstance(exp_voice, str) or exp_voice.lower() not in _QWEN_BY_LOWER:
                    return None
                explicit_voices.append(_QWEN_BY_LOWER[exp_voice.lower()])
            elif qwen_prof is not None:
                if not isinstance(qwen_prof, str) or qwen_prof.lower() not in _QWEN_BY_LOWER:
                    return None
                explicit_voices.append(_QWEN_BY_LOWER[qwen_prof.lower()])

    if len(set(explicit_voices)) > 1:
        return None
    if explicit_voices:
        cand_voice, picked = explicit_voices[0], False
    else:
        cand_voice = _default_speaker_voice(speaker_id, speakers, cand_engine, resolved[idxs[0]]["locale"], defaults)
        picked = True

    unified = []
    for i in idxs:
        try:
            entry = resolve_line_plan(lines[i], speakers, defaults,
                                      forced_engine=cand_engine, forced_voice=cand_voice, forced_picked=picked)
            _check_voice_entry(entry)
        except ValueError:
            return None
        unified.append(entry)
    return unified


def validate_bank_spec(speakers, lines, defaults):
    if speakers is not None and not isinstance(speakers, dict):
        raise ValueError("speakers must be an object")
    if not isinstance(lines, list) or not lines:
        raise ValueError("lines must be a nonempty list")
    speakers = speakers or {}
    seen = set()
    resolved = []
    by_speaker = {}
    for idx, item in enumerate(lines):
        entry = resolve_line_plan(item, speakers, defaults)
        key = (entry["locale"].lower(), entry["id"])
        if key in seen:
            raise ValueError(f"duplicate line id {entry['id']!r} for locale {entry['locale']!r}")
        seen.add(key)
        _check_voice_entry(entry)
        resolved.append(entry)
        if entry["has_speaker"]:
            by_speaker.setdefault(entry["speaker"], []).append(idx)

    for speaker_id, idxs in by_speaker.items():
        pairs = {(resolved[i]["voice_step"]["engine"], resolved[i]["voice_step"]["voice"]) for i in idxs}
        if len(pairs) <= 1:
            continue
        for cand_engine in ("kokoro", "qwen"):
            unified = _try_single_speaker_engine(speaker_id, idxs, lines, speakers, defaults, resolved, cand_engine)
            if unified is not None:
                for i, new_entry in zip(idxs, unified):
                    resolved[i] = new_entry
                break
    return resolved


def validate(step):
    has_script = bool(step.get("script"))
    has_lines = step.get("lines") is not None
    if has_script == has_lines:
        raise ValueError("provide either script or inline lines, not both")
    if step.get("placeholder_values") is not None:
        if not isinstance(step["placeholder_values"], dict):
            raise ValueError("placeholder_values must be an object")
    if has_lines:
        defaults = {"locale": step.get("locale"), "engine": step.get("engine"),
                    "device": step.get("device")}
        validate_bank_spec(step.get("speakers") or {}, step["lines"], defaults)


def bank_inputs(step, doc=None):
    """(speakers, lines, defaults) of a step, with its script file's content when it has one."""
    defaults = {"locale": step.get("locale"), "engine": step.get("engine"), "device": step.get("device")}
    if doc is None:
        return dict(step.get("speakers") or {}), step["lines"], defaults
    if not isinstance(doc, dict):
        raise ValueError("dialogue script JSON must be an object")
    for key in ("locale", "engine"):
        defaults[key] = defaults[key] or doc.get(key) or None
    return {**(doc.get("speakers") or {}), **(step.get("speakers") or {})}, doc.get("lines"), defaults


def plan_notes(step):
    """Name the voices Artpipe picked, and warn when no single engine can keep one voice for a speaker."""
    doc = None
    if step.get("script"):
        path = None if step["script"].startswith("@") else code_root / step["script"]
        if path is None or not path.is_file():
            return [f"{step.get('id', step['kind'])}: the script is not written yet. Speakers without a voice get one, and bank.json names it"]
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    entries = validate_bank_spec(*bank_inputs(step, doc))
    picked = {}
    by_speaker = {}
    for entry in entries:
        voice = entry["voice_step"]
        label = f"{voice['voice']} ({voice['engine']})"
        if entry["has_speaker"]:
            by_speaker.setdefault(entry["speaker"], {}).setdefault(label, []).append(entry["id"])
        if entry["picked"]:
            who = entry["speaker"] if entry["has_speaker"] else "lines without a speaker"
            picked.setdefault(who, {}).setdefault(label, []).append(entry["id"])
    notes = []
    prefix = step.get("id", step["kind"])
    if picked:
        said = []
        for who, voices in picked.items():
            if len(voices) == 1:
                said.append(f"{who} {next(iter(voices))}")
            else:
                said.append(f"{who} " + " and ".join(
                    f"{voice} in {', '.join(ids[:3])}{' and more' if len(ids) > 3 else ''}"
                    for voice, ids in voices.items()))
        notes.append(f"{prefix}: voices picked where none was named for the engine: {'; '.join(said)}. "
                     "Set voice (Kokoro) and qwen_voice (Qwen) per speaker to choose, and engine to keep one engine for all lines")
    split = []
    for who, voices in by_speaker.items():
        if len(voices) > 1:
            split.append(f"{who} gets " + " and ".join(
                f"{voice} in {', '.join(ids[:3])}{' and more' if len(ids) > 3 else ''}"
                for voice, ids in voices.items()))
    if split:
        notes.append(f"{prefix}: no single engine can speak all lines with one voice: {'; '.join(split)}")
    return notes


def _engines(step):
    if step.get("lines"):
        defaults = {"locale": step.get("locale"), "engine": step.get("engine"),
                    "device": step.get("device")}
        entries = validate_bank_spec(step.get("speakers") or {}, step["lines"], defaults)
        return {e["voice_step"]["engine"] for e in entries}, {
            e["voice_step"]["voice"] for e in entries if e["voice_step"]["engine"] == "kokoro"
        }
    eng = step.get("engine")
    if eng == "kokoro":
        return {"kokoro"}, set(voice_plan.VOICES)
    if eng == "qwen":
        return {"qwen"}, set()
    return {"kokoro", "qwen"}, set(voice_plan.VOICES)


def needs(step):
    engines, _ = _engines(step)
    packages = ["numpy"]
    commands = ["ffmpeg"]
    if "kokoro" in engines:
        packages.append("onnxruntime")
        commands.append("espeak-ng")
    if "qwen" in engines:
        return {"group": "qwen-" + (step.get("device") or "auto"),
                "packages": packages, "commands": commands, "cacheable": False}
    return {"group": "kokoro", "packages": packages, "commands": commands, "cacheable": True}


def weights(step, locks):
    engines, kokoro_voices = _engines(step)
    selected = []
    if "kokoro" in engines:
        selected.extend(
            r for r in locks if r["group"] == "voice"
            and (Path(r["path"]).suffix != ".bin" or Path(r["path"]).stem in kokoro_voices)
        )
    if "qwen" in engines:
        selected.extend(r for r in locks if r["group"] == "qwen-voice")
    return selected


def route():
    return {"speakers": {"kokoro": voice_plan.VOICES, "qwen": voice_plan.SPEAKERS},
            "locales": sorted(LOCALE_LANGUAGE)}
