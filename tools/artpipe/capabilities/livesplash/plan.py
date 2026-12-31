"""Validate the browser export's per-layer motions (optional when `tree.json` supplies motions)."""

EFFECTS = ("wave", "drift", "glow", "breathe")


def check_play(play):
    if not isinstance(play, dict) or not play or any(
            not name or not isinstance(value, (int, float)) for name, value in play.items()):
        raise ValueError("play must map names of moving parts, or \"*\" for all others, to seconds, true or false")


def validate(step):
    motions, play = step.get("motions"), step.get("play")
    if play is not None:
        if motions is not None:
            raise ValueError("play sets the pace of the tree's motions; leave motions out")
        check_play(play)
    if motions is None:
        return
    if not isinstance(motions, dict) or not motions or any(not name or value not in EFFECTS for name, value in motions.items()):
        raise ValueError("motions must map layer names to wave, drift, glow or breathe")
