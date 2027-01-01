"""Short CLI guidance for ordering one stage at a time."""

import re
import shlex
from dataclasses import dataclass, replace
from difflib import get_close_matches
from itertools import count
from pathlib import Path

import choice
import model_profiles as profiles
import steer
import ways


@dataclass(frozen=True)
class FirstOrder:
    kind: str
    fields: dict
    review: str
    help: str = ""
    sampling: str = ""

    def brief(self):
        return {"goal": self.kind, **self.fields}


DRAW = FirstOrder("image", {"prompt": "<picture>", "seed": 17, "finish": False},
                  "Inspect the draft before editing or finishing.", sampling="draw")
STYLE = FirstOrder("image", {"prompt": "<subject and style to borrow>", "references": ["<style picture>"],
                            "seed": 17, "finish": False},
                   "Check the style and subject.", sampling="draw")
PHOTO_DRAWING = replace(DRAW, fields={**DRAW.fields, "prompt": "<what to draw from the photo>",
                                      "references": ["<source photo>"]},
                        review="Compare the drawing with the source photo and check the requested details.")
HAND = FirstOrder("edit", {"input": "<picture>", "mask": "<hand mask>", "prompt": "<desired hand pose>",
                           "hand_repair": {"tries": 1}, "seed": 17},
                  "Check finger count, pose and the join.",
                  "Use a source-sized mask with the hand in white.", "hand")
EDIT = FirstOrder("edit", {"input": "<picture>", "mask": "<edit mask>", "prompt": "<one change>",
                           "seed": 17},
                  "Compare the changed area and its edge with the source.",
                  "Mark the area in white on a source-sized mask.", "edit")
CUT = FirstOrder("cutout", {"input": "<picture>"},
                 "Open the transparent image over light and dark backgrounds.",
                 'Add "things":["<object>"] to select by name.')
LAYERS = FirstOrder("layerfind", {"input": "<picture>", "elements": ["<one layer name>"]},
                    "Review the proposed layers in tree.json before ordering layerise.",
                    'Name each layer; use {"say":"<background>","role":"scene"} for a scene.')
TURNS = FirstOrder("refset", {"input": "<approved front picture>", "front_method": "keep",
                            "images": ["body_side"], "style": "<style>",
                            "description": "<character features to keep>", "seed": 17},
                   "Check the side view against the front before ordering another view.",
                   "Draft a front first if needed. Styles: anime_realistic, anime_cel, anime_3d_render. "
                   "Use standing_pose=relaxed for arms down. Fit and terms shown are for the built-in anime_realistic style.", "turn")
SPRITE = FirstOrder("sprite", {"prompt": "<one sprite on a plain background>", "seed": 17, "finish": False},
                    "Approve a draft before cutting it out, making more sprites or packing an atlas.",
                    sampling="draw")
MATERIAL = FirstOrder("material", {"prompt": "<surface seen straight on in even light>",
                                  "seed": 17},
                      "Approve the surface, then order tile and inspect the repeat. Route normalmap if you need relief.", sampling="draw")
TILE = FirstOrder("tile", {"input": "<surface picture>"},
                  "Inspect the tiled preview for seams and repeats.")
SOUND = FirstOrder("sfx", {"prompt": "<sound and recording perspective>", "seconds": 3, "seed": 17},
                   "Listen to the take before trimming, looping or using it.", "Set seconds for the requested duration.")
CLIP = FirstOrder("video", {"start": "words", "prompt": "<one motion and camera movement>", "seed": 17},
                  "Watch the clip before asking for more shots.",
                  "Set frames and fps for the shot length. To approve the look first, order an opening image separately.")
STILL_CLIP = replace(CLIP, fields={"input": "<approved opening picture>", "prompt": CLIP.fields["prompt"], "seed": 17},
                     help="Set frames and fps for the shot length. Use the supplied still as the opening frame.")
GUIDED_CLIP = FirstOrder("guidedvideo", {"first": "<opening picture>", "prompt": CLIP.fields["prompt"], "seed": 17},
                        "Watch the movement and the join.", "Set last for a closing still or loop=true for a repeating shot.")
MUSIC = FirstOrder("music", {"prompt": "<instrumentation and mood>", "seconds": 12, "seed": 17},
                   "Audition the take through the ending.", "Use an original brief. Set seconds for duration and add lyrics only for singing.")
VOICE = FirstOrder("voice", {"text": "<words to read>"}, "Listen for pronunciation and pacing.",
                   "Set language and voice if specified. Non-English needs engine=qwen.")
ROOM = FirstOrder("airnoise", {"sound": "room"}, "Listen for the noise floor and looping seam.")
AUDIO_REPAIR = FirstOrder("audiorepair", {"input": "<PCM WAV recording>"},
                          "Compare the noise and speech with the source at the same level.",
                          "Set hum_hz to the measured hum frequency if it is tonal.")
MESH = FirstOrder("mesh", {"input": "<reference picture>", "seed": 17},
                  "Inspect the shape from several sides before mesh cleanup or rigging.",
                  "Use one isolated photo or cutout. Unseen sides are inferred.")
MOVING_SPRITE = FirstOrder("videosprite", {"input": "<approved still of the sprite>", "prompt": "<one movement>", "seed": 17},
                           "Inspect the motion before extracting and packing frames.",
                           "If you have no approved still, route sprite first. Set frames and fps for the animation, then use vid2sheet.")
EXTRACT_SPRITE = FirstOrder("spritesheet", {"input": "<source clip>"}, "Check frame timing and alpha before packing an atlas.")
ATLAS = FirstOrder("atlaspack", {"input": "<folder of sprite frames>"}, "Inspect frame sizes, pivots and padding.",
                  "Supply a folder or replace input with frames, a list of image paths.")
TILESET = FirstOrder("autotile", {"input": "<base tile>", "transition": "<transition tile>"},
                    "Inspect tile edges and corner joins.", "Generate or supply the source tiles first.")
MASK = FirstOrder("segment", {"input": "<picture>", "parts": {"part": {"prompt": "<object to mask>"}}},
                  "Check the selected mask and its edge in preview.png.")
TEXT = FirstOrder("textblock", {"input": "<picture>", "mode": "find"},
                  "Review the detected lettering. To remove only the intended text, isolate its letter mask before ordering removal.")
RESIZE = FirstOrder("transform", {"input": "<picture>", "ops": [{"op": "scale", "size": ["<width>", "<height>"]}]},
                    "Check the image at the requested dimensions.", "Set integer dimensions in pixels. Use filter=nearest for hard pixel edges.")
CROP = replace(RESIZE, fields={"input": "<picture>", "ops": [{"op": "crop", "box": ["<left>", "<top>", "<right>", "<bottom>"]}]},
               review="Check the framing after the crop.", help="Set the four integer pixel coordinates of the crop box.")
EXPORT = FirstOrder("videoexport", {"input": "<video>", "audio": "<approved WAV>"}, "Play the export and check sync.",
                    "Omit audio for a silent export. Set even width and height in pixels for resizing.")
CUT_VIDEO = FirstOrder("videocut", {"clips": ["<source clip>"]}, "Play the cut and check timing and audio.",
                       "Supply clips in order. Set start and end in seconds or use cuts for separate times and reordering.")

# Exact, documented category labels can order directly. A longer request is
# interpreted by the caller, which can choose a named template without loss.
ORDERS = {
    "image": DRAW, "style_image": STYLE, "photo_drawing": PHOTO_DRAWING, "hand_repair": HAND, "edit": EDIT,
    "cutout": CUT, "layerfind": LAYERS, "refset": TURNS, "sprite": SPRITE,
    "material": MATERIAL, "tile": TILE, "sfx": SOUND, "video": CLIP,
    "still_video": STILL_CLIP, "guidedvideo": GUIDED_CLIP, "music": MUSIC,
    "voice": VOICE, "airnoise": ROOM, "audiorepair": AUDIO_REPAIR, "mesh": MESH,
    "videosprite": MOVING_SPRITE, "spritesheet": EXTRACT_SPRITE, "atlaspack": ATLAS,
    "autotile": TILESET, "segment": MASK, "textblock": TEXT, "transform": RESIZE,
    "crop": CROP, "videoexport": EXPORT, "videocut": CUT_VIDEO,
}
CATEGORIES = {
    "a picture from words": "image",
    "a picture in the style of another": "style_image",
    "repair a hand": "hand_repair",
    "change one thing in a picture": "edit",
    "cut out an object": "cutout",
    "split a picture into layers": "layerfind",
    "a character from several sides": "refset",
    "a sprite set": "sprite",
    "a seamless texture": "material",
    "a sound effect": "sfx",
    "a short moving picture": "video",
    "a short video from words": "video",
    "a film with sound": "video",
}
DEFERRED = {
    "split a picture into layers": ["separating layers and filling hidden areas after review"],
    "a character from several sides": ["views beyond the first side"],
    "a sprite set": ["the other sprites and packing the set"],
    "a seamless texture": ["confirming the seamless repeat and correcting it if needed"],
    "a film with sound": ["sound, synchronization and the finished film"],
}


def match_name(request, routes, hidden):
    label = request.strip().casefold()
    name = CATEGORIES.get(label, label)
    order = ORDERS.get(name)
    if order and (order.kind in routes or order.kind in steer.FLOWS) and order.kind not in hidden and name not in hidden:
        return name
    return None


def match(request, routes, hidden):
    name = match_name(request, routes, hidden)
    return ORDERS[name] if name else None


@dataclass(frozen=True)
class MenuEntry:
    number: int
    name: str
    source: str
    output: str
    avoid: str

    @property
    def summary(self):
        return f"{self.source}>{self.output}"

    @property
    def label(self):
        return f"{self.number}. {self.name}"

    @property
    def row(self):
        return f"{self.label} {self.summary} / {self.avoid}"


def menu_groups(routes, hidden):
    from block_jobs import starts

    available = set(routes) | steer.FLOWS.keys()
    aliases = {name: order.kind for name, order in ORDERS.items()}
    numbers = count(1)
    for group, entries in starts(available, aliases, hidden):
        yield group, [MenuEntry(next(numbers), name, source, output, avoid)
                      for name, (source, output, avoid) in entries.items()]


def menu(routes, hidden):
    lines = ["Choose by number, name or quoted row. ./art route CHOICE --for GOAL",
             "Two results in order: ./art route FIRST SECOND --for GOAL", "Input>output / avoid if"]
    for group, entries in menu_groups(routes, hidden):
        if any(entry.name == "mesh" for entry in entries):
            lines.append("For a 3D rebuild from one photo, choose mesh.")
        lines.append(group)
        lines.extend(entry.row for entry in entries)
    lines.append("Outside media work or native Live2D rigs: no order.")
    return {"ok": True, "action": "choose_first_step", "menu": "\n".join(lines),
            "more": "./art route --full"}


# Strip well-formed paired tags from the inside out so an unpaired or crossed
# opener stays visible and cannot consume a copied row's input>output separator.
MENU_WRAPPER = re.compile(
    r"""<(?P<tag>[a-z][\w:.-]*)(?:\s+[\w:.-]+\s*=\s*(?:"[^"<>]*"|'[^'<>]*'))*\s*>"""
    r"(?P<body>[^<]*)</(?P=tag)\s*>"
)
ROW_DELIMITER = r"[<>+/]"


def menu_choice(request, routes, hidden):
    """Read an explicit selection. Spelling suggestions never select a step."""
    shown = [entry for _, group in menu_groups(routes, hidden) for entry in group]
    entries = {entry.name: entry for entry in shown}
    numbers = {str(entry.number): entry.name for entry in shown}
    text = request.casefold()
    while (unwrapped := MENU_WRAPPER.sub(r" \g<body> ", text)) != text:
        text = unwrapped
    text = re.sub(r"</(?:think|thought|thinking|analysis|reasoning)\s*>", " ", text)
    text = " ".join(text.split())
    if text in entries:
        return text
    if text in numbers:
        return numbers[text]
    matches = set()

    # Only a named, intact row can select a step. Recognize distinctive
    # columns of hidden rows too, so they cannot fall through to bare words.
    rows = {}
    columns = {}
    plain_sources = {}
    known = (entry for _, group in menu_groups(routes, ()) for entry in group) if hidden else shown
    for entry in known:
        source, output, avoid = (" ".join(field.casefold().split())
                                 for field in (entry.source, entry.output, entry.avoid))
        if entry.name in entries:
            for tail in (f"{entry.summary} / {entry.avoid}", entry.summary, entry.source):
                rows[" ".join(f"{entry.name} {tail}".casefold().split())] = entry.name

        fragments = [f"{entry.name}{source}"]
        if re.search(r"[ +/]", source):
            fragments.append(source)
        else:
            plain_sources.setdefault(source, set()).add(entry.name)
        for start in (source, source.split()[-1], f"{entry.name}{source}", ""):
            fragments.extend((f"{start}>{output} / {avoid}", f"{start}>{output}"))
            if start:
                fragments.extend((f"{start}>", f"{start} / {avoid}"))
        for fragment in fragments:
            names = columns.setdefault(fragment, set())
            if entry.name in entries:
                names.add(entry.name)

    unresolved = set()
    incomplete_row = False
    if rows:
        named = "|".join(map(re.escape, sorted(rows, key=len, reverse=True)))
        unnamed = "|".join(map(re.escape, sorted(columns, key=len, reverse=True)))
        end = rf"(?!\w|\s*{ROW_DELIMITER})"

        def copied_row(match):
            matches.add(rows[match[0]])
            return " "

        # Claim intact rows before looking for overlapping fragments. A
        # word in the preceding prose can look like a damaged row label.
        text = re.sub(rf"(?<!\w)(?:{named}){end}", copied_row, text)

        def fragment(match):
            nonlocal incomplete_row
            incomplete_row = True
            unresolved.update(columns[match[1]])
            return " "

        text = re.sub(rf"(?<!\w)\w*?({unnamed}){end}", fragment, text)

    # Check adjacent words independently. A rejected label's input may
    # itself start a truncated row, and a near match can only prompt.
    words = []
    previous = None
    for word in re.finditer(r"\w+", text):
        if (word[0] in plain_sources and previous and previous[0] not in entries
                and text[previous.end():word.start()] == " "):
            hints = get_close_matches(previous[0], plain_sources[word[0]], cutoff=0.8)
            if hints:
                incomplete_row = True
                unresolved.update(name for name in hints if name in entries)
                previous = word
                continue
        words.append(word[0])
        previous = word

    unread_row = bool(re.search(ROW_DELIMITER, text))
    matches.update(word for word in words if word in entries)
    digits = re.findall(r"(?<![\w.+-])[0-9]+(?!\w|[.-][0-9])", text)
    matches.update(numbers[number] for number in digits if number in numbers)
    if len(matches) == 1 and not incomplete_row and not unread_row:
        return matches.pop()

    if matches or unresolved:
        choices = [name for name in entries if name in matches]
        choices.extend(name for name in entries if name in unresolved and name not in matches)
    else:
        nearby = (name for word in words for name in get_close_matches(word, entries, n=3))
        choices = list(dict.fromkeys(nearby)) or list(entries)
    return {"ok": True, "action": "choose_first_step", "question": "Which first step should I use?",
            "choices": [entries[name].label for name in choices[:3]], "more": "./art route"}


def unassigned(reply, request):
    if request is None or not reply["ok"]:
        return reply
    result = {**reply, "not_covered": [request]}
    if "brief" in reply or "jobs" in reply:
        result["scope"] = "Fill the template from these wishes. Name any you leave for later."
    return result


def compact_choices(rows, limit=3):
    """Keep the caller's fields, measured ranges and local fit together."""
    from route_fields import _way_fit

    result = []
    for row in rows[:limit]:
        liked = row.get("liked")
        if isinstance(liked, dict):
            liked = {key: value for key, value in liked.items() if key != "pictures"}
            if pairs := liked.get("sampler + scheduler"):
                liked["sampler + scheduler"] = re.sub(r" \d+%", "", pairs)
        item = {key: row[key] for key in ("set", "route", "commercial", "licences", "download_bytes") if row.get(key)}
        if liked:
            item["liked"] = liked
        item["fit"] = _way_fit(row, many=False)
        result.append(item)
    return result


def sampling(order, judge):
    brief = order.brief()
    if order.sampling == "turn":
        # Judge a built-in style. The caller picks a style before ordering;
        # their own style can bring additional dependencies and terms.
        step = steer.expand({**brief, "style": "anime_realistic"})["steps"][0]
        rows, _ = ways.rows(order.kind, [step], judge(), full=True)
        for row in rows:
            engine = row["set"]["engine"]
            liked = choice.liked({"kind": "edit", "engine": engine}, engine)
            row["liked"] = {key: value for key, value in liked.items()
                            if key in ("steps", "cfg", "sampler + scheduler")} if isinstance(liked, dict) else liked
        return rows
    step = steer.expand(brief)["steps"][0]
    if not order.sampling:
        return ways.rows(order.kind, [step], judge(), full=True)[0]
    work = "edit" if order.sampling == "edit" else None
    rows, _ = choice.rows(step, judge(), work=work, full=True)
    if order.sampling == "hand":
        import hand_repair

        # The hand pass delivers its own pose guide through an edit reference.
        rows = [row for row in rows if hand_repair.has_guide(
            {**step, "engine": model_family(row)})]
    return rows


def model_family(row):
    fields = row["set"]
    return profiles.metadata(fields.get("model") or fields["engine"])["family"]


PREFLIGHT = {"airnoise", "cutout", "guidedvideo", "layerfind", "mesh", "music", "segment", "sfx", "textblock",
             "video", "videosprite", "voice"}


def route(order, judge, *, request=None, full=False, way=None):
    from route_fields import one_way

    command = ["./art", "route"]
    target = ["--", request or order.kind]
    result = {"ok": True, "goal": order.kind, "brief": order.brief(),
              "save": "./art plan JSON --save NAME --receipt", "review": order.review,
              "more": f"./art describe {order.kind}" if full else shlex.join([*command, "--full", *target])}
    if left := DEFERRED.get((request or "").strip().casefold()):
        result["not_covered"] = left
    if order.help:
        result["hint"] = order.help
    if order.sampling:
        result["choose"] = "Add one set and your liked settings; split sampler and scheduler."
    if order.sampling or order.kind in PREFLIGHT or way is not None:
        rows = sampling(order, judge)
        if way is not None:
            try:
                return {**result, **one_way({**result, "ways": rows}, way)}
            except ValueError as error:
                error.fix_cmd = shlex.join([*command, *target])
                raise
        numbered = list(enumerate(rows, 1))
        if full:
            result["ways"] = rows
        else:
            shown = numbered[:2]
            if order.sampling in ("draw", "hand", "edit") and len(numbered) > 2:
                first = model_family(rows[0])
                shown[1] = next((item for item in numbered[1:] if model_family(item[1]) != first), shown[1])
            compact = compact_choices([row for _, row in shown], limit=2)
            for row, (number, _) in zip(compact, shown):
                row["way"] = number
            result["models" if order.sampling else "options"] = compact
    return result


def receipt(answer):
    """A saved-order receipt. The complete plan remains available by job name."""
    if not answer.get("saved"):
        return answer
    keys = ("ok", "saved", "job", "steps", "saved_as", "warnings", "next")
    result = {key: answer[key] for key in keys if key in answer}
    result["fit"] = {row["id"]: row["verdict"] for row in answer.get("runnability", ())}
    result["details"] = shlex.join(["./art", "plan", answer.get("saved_as") or Path(answer["job"]).stem])
    return result
