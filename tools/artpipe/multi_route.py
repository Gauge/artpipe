"""Offer a linked example only when separate requested results are explicit."""
from functools import lru_cache
import json
import re

from paths import code_root

GUIDE = "docs/artpipe/CHAINING.md"
JOIN = re.compile(r"[,;.!?]+\s*|\b(?:and\s+then|and\s+also|then|and)\s+")
LEAD = r"(?:(?:please|also|now)\s+|(?:can|could|would) you\s+|i (?:need|want)\s+(?:you to\s+|to\s+)?)*"

# Match requests to join named kinds of work. Only a recognized pair
# gets a shortcut. A single operation or merely a depicted activity does not.
CUTOUT = (r"(?:cut|take|lift)\b.*\bout\b|(?:remove|erase|take)\b.*\b(?:background|backdrop|clutter behind)\b"
          r"|(?:isolate|extract)\b|(?:save|give|make)\b.*\b(?:background removed|transparent sticker)\b")
COMPOSE = r"(?:put|place|set|paste|composite|overlay)\b.*\b(?:in|on|over|onto|against)\b"
ICON = r"(?:make|save|render|shrink|convert|turn|use)\b.*\b(?:icon|pixel[- ]art)\b"
REPAIR = r"(?:fix|repair|mend|restore|remove)\b.*\b(?:stain|scratch|blemish|tear|blotch|smudge|marked|damag\w*)\b"
REPAINT = r"(?:paint|repaint|recolou?r)\b"
ENLARGE = r"(?:enlarge|upscale)\b|(?:make|save|give|render)\b.*\b(?:larger|bigger|twice as (?:large|big))\b"
DRAW = r"(?:draw|illustrate)\b|(?:paint|create|make)\b.*\b(?:picture|drawing|illustration|still|image)\b"
ANIMATE = r"animate\b|(?:make|turn|film|render)\b.*\b(?:video|movie|film|clip)\b"
VOICE = r"(?:record|read|speak|say)\b|(?:make|generate|save)\b.*\b(?:spoken line|voice recording|voiceover)\b"
MUX = r"(?:put|lay|mix|add|place|overlay)\b.*\b(?:over|onto|on|to)\b.*\b(?:film|clip|footage|video)\b"
CUT = r"(?:join|trim|edit|cut|combine|splice)\b.*\b(?:clips?|videos?|footage|films?)\b|take\b.*\bseconds?\b.*\bclips?\b"
REFINISH = r"(?:retexture|refinish)\b|(?:paint|repaint|give|change)\b.*\b(?:finish|surface|model|3d)\b"
VIEWS = r"(?:show|render|make|give|export)\b.*\b(?:views|turntable|around|all sides)\b"
LAYERS = r"(?:separate|split|break|divide|cut)\b.*\b(?:layers|parts|pieces)\b"
BROWSER = r"(?:animate|make|open|export)\b.*\b(?:browser|living picture)\b"

LINKS = (
    (CUTOUT, ICON, ("cutout", "pixelicon")),
    (CUTOUT, COMPOSE, ("cutout", "compose")),
    (REPAIR, ENLARGE, ("repair", "upscale")),
    (REPAINT, CUTOUT, ("repaint", "cutout")),
    (DRAW, ANIMATE, ("image", "video")),
    (VOICE, MUX, ("voice", "videoexport")),
    (CUT, ENLARGE, ("videocut", "videoupscale")),
    (REFINISH, VIEWS, ("retexture", "dirsprite")),
    (LAYERS, BROWSER, ("layerise", "livesplash")),
    (DRAW, CUTOUT, COMPOSE, ("image", "cutout", "compose")),
)


@lru_cache(maxsize=1)
def examples():
    guide = (code_root / GUIDE).read_text(encoding="utf-8")
    result = {}
    for source in re.findall(r"^```json\n(.*?)\n```$", guide, re.M | re.S):
        job = json.loads(source)
        if "steps" in job:
            result[tuple(step["kind"] for step in job["steps"])] = job
    return result


def match(request, routes):
    if len(request) > 400:
        return None
    clauses = JOIN.split(request.casefold().strip())
    if len(clauses) < 2:
        return None

    def in_order(actions):
        remaining = iter(clauses)
        return all(any(re.match(LEAD + "(?:" + action + ")", clause.lstrip()) for clause in remaining)
                   for action in actions)

    found = {kinds for *actions, kinds in LINKS if all(kind in routes for kind in kinds) and in_order(actions)}
    # A longer supported chain also matches its two-step suffix.
    longest = [kinds for kinds in found if not any(len(other) > len(kinds) and other[-len(kinds):] == kinds
                                                 for other in found)]
    if len(longest) == 1:
        kinds, = longest
        if example := examples().get(kinds):
            return {"goals": list(kinds), "example": example, "guides": [GUIDE],
                    "error": "If these are your results, adapt the example and plan one job. Save it, then use doctor. For other goals use the catalogue."}
    return None
