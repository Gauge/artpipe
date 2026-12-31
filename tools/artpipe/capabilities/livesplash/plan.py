"""Validate the browser export's per-layer motions (optional when `tree.json` supplies motions)."""

import math
import re

LIGHT = '{"name": "lamp", "at": [60, 200], "reach": 900, "range": [-0.08, 0.1], "seconds": 9, "colour": "#ffd9a0"}'
EFFECTS = ("wave", "drift", "glow", "breathe")


def check_play(play):
    if not isinstance(play, dict) or not play or any(
            not name or not isinstance(value, (int, float)) for name, value in play.items()):
        raise ValueError("play must map names of moving parts, or \"*\" for all others, to seconds, true or false")


def check_lights(lights):
    """Lamps of the picture whose brightness goes up and down on the page."""
    def number(value, least=None):
        return type(value) in (int, float) and math.isfinite(value) and (least is None or value > least)
    if not isinstance(lights, list) or not lights:
        raise ValueError(f"lights is a list such as {LIGHT}")
    for lamp in lights:
        at, span = (lamp.get("at"), lamp.get("range")) if isinstance(lamp, dict) else (None, None)
        if (not isinstance(lamp, dict) or set(lamp) - {"name", "at", "reach", "range", "seconds", "colour", "start"}
                or not (isinstance(at, list) and len(at) == 2 and all(map(number, at))) or not number(lamp.get("reach"), 0) or not number(lamp.get("seconds"), 0)
                or not (isinstance(span, list) and len(span) == 2 and all(map(number, span)) and -1 <= span[0] <= 0 <= span[1] <= 1 and span[0] < span[1])
                or not (number(lamp.get("start", 0)) and 0 <= lamp.get("start", 0) < 1)
                or not re.fullmatch(r"#[0-9a-fA-F]{6}", str(lamp.get("colour", "#ffffff")))):
            raise ValueError(f"each entry of lights reads like {LIGHT}: at [x, y] and reach in pixels, range the share of light lost and gained")


def validate(step):
    if step.get("lights") is not None:
        check_lights(step["lights"])
    motions, play = step.get("motions"), step.get("play")
    if play is not None:
        if motions is not None:
            raise ValueError("play sets the pace of the tree's motions; leave motions out")
        check_play(play)
    if motions is None:
        return
    if not isinstance(motions, dict) or not motions or any(not name or value not in EFFECTS for name, value in motions.items()):
        raise ValueError("motions must map layer names to wave, drift, glow or breathe")
