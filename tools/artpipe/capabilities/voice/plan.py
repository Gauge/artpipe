"""Conditional speech settings and dependencies, with no speech runtime imports."""
import re

import model_profiles as profiles

PROMPT_FACTS = {k: profiles.PROMPT_FACTS[k] for k in ("kokoro", "qwen")}
VOICES = ("af_heart", "af_bella", "af_sarah", "am_michael", "am_fenrir",
          "bf_emma", "bm_george", "bm_fable")
SPEAKERS = ("Ryan", "Aiden", "Ono_Anna", "Sohee", "Vivian", "Serena", "Dylan", "Eric", "Uncle_Fu")
LANGUAGES = "English Japanese Korean Chinese Spanish French German Italian Portuguese Russian Auto".split()


def route():
    return {"speakers": {"kokoro": VOICES, "qwen": SPEAKERS}, "languages": LANGUAGES}


def outputs(step):
    import speech_fit
    return {"original.wav": {"type": "audio", "deliver": False}} if speech_fit.enabled(step) else {}


def validate(step):
    import speech_fit
    speech_fit.validate(step)
    for term, spoken in step.get("pronunciations", {}).items():
        if not term.strip() or not isinstance(spoken, str) or not spoken.strip():
            raise ValueError("pronunciations requires nonempty terms and spoken spellings")
    if step.get("engine", "kokoro") == "kokoro":
        if "voice" in step and step["voice"] not in VOICES:
            raise ValueError(f"choose voice from {list(VOICES)}")
        if step.get("language", "English").lower() != "english" or step.get("instruction") or step.get("device", "cpu") != "cpu":
            raise ValueError("use qwen for acting, non-English speech or GPU voice")
        if not re.search("[a-zA-Z0-9]", step["text"]):
            raise ValueError("Kokoro needs English text")
    else:
        if "speed" in step:
            raise ValueError("describe Qwen pace in instruction")
        for field, names in (("language", LANGUAGES), ("voice", SPEAKERS)):
            if field in step and step[field].lower() not in {s.lower() for s in names}:
                raise ValueError(f"choose {field} from {names}")


def needs(step):
    if step["engine"] == "qwen":
        # The separate Qwen worker environment has no version fingerprint yet.
        return {"group": "qwen-" + step.get("device", "auto"), "cacheable": False}
    return {"group": "kokoro", "packages": ["numpy", "onnxruntime"], "commands": ["espeak-ng", "ffmpeg"]}


def install_options():
    return [{"engine": "qwen"}, *({"voice": name} for name in VOICES)]


def weights(step, locks):
    if step.get("engine", "kokoro") == "qwen":
        rows = [r for r in locks if r["group"] == "qwen-voice" and not r["path"].endswith(".md")]
        required = {"models/voice/qwen/" + leaf for leaf in
                    ("model.safetensors", "speech_tokenizer/model.safetensors")}
    else:
        voice = step.get("voice", "af_heart")
        required = {"models/voice/kokoro/" + leaf for leaf in ("model.onnx", "tokenizer.json", voice + ".bin")}
        rows = [r for r in locks if r["group"] == "voice" and r["path"] in required]
    missing = required - {r["path"] for r in rows}
    if missing:
        raise ValueError(f"Unpinned voice files {sorted(missing)}")
    return rows
