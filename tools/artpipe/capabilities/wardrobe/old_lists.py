"""Lists written before the rows said how a thing behaves, and lists written by hand, may tell it only by a word.
This belongs to reading a list and is the only place that translates such words. A row that says it by itself is never asked here."""
import re

KINDS = {"boots": "foot", "gloves": "hand", "bracers": "forearm", "mantle": "shoulders", "belt": "ring", "cuff": "wrist"}      # the kind or the trim end of a layer
FREE = re.compile(r"\b(mantle|yoke|cape|cloak|poncho|collar)s?\b", re.I)      # cloth that does not lie on trunk or legs


def hangs(row):
    """whether a row without openings names cloth that hangs from the neck or the shoulders"""
    itself = re.split(r"\b(?:with|over|under|and|from|that)\b", str(row.get("name", "")))[0]      # a shirt with a collar is no collar
    return bool(FREE.search(f"{row['id'].replace('_', ' ')} {itself}"))


def hand(row):
    """whether a row whose take_off does not say it is closed round a hand"""
    return row.get("role") == "gloves"
