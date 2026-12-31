"""Synthetic cast contracts and offline dependencies."""

from model_records import lock_rows
import re

from capabilities.voice.plan import LANGUAGES

CODES = dict(zip(LANGUAGES[:-1], "en ja ko zh es fr de it pt ru".split(), strict=True))


def validate(step):
    if step["language"] not in CODES or not step["lines"]:
        raise ValueError(f"Provide lines and an anchor language from {list(CODES)}")
    seen = set()
    for line in step["lines"]:
        if (not isinstance(line, dict) or line.keys() - {"id", "text", "language"}
                or not isinstance(line.get("text"), str) or not line["text"].strip()
                or not isinstance(line.get("id"), str) or not re.fullmatch("[a-zA-Z0-9_-]+", line["id"])
                or line["id"].casefold() in seen or line.get("language", step["language"]) not in tuple(CODES)):
            raise ValueError(f"Each line needs unique id, text and optional language from {list(CODES)}")
        seen.add(line["id"].casefold())


def outputs(step):
    return {f"lines/{line['id']}.wav": {"type": "audio", "deliver": False} for line in step["lines"]}


def weights(step, locks):
    return lock_rows("workflows/artpipe/cast.lock.json")


def needs(step):
    return {"group": "qwen-" + step["device"]}
