"""What a figure wears, as rows of character.json: the question, and what follows from the answers by rule."""
from pathlib import PurePosixPath
import re

ANGLES = ("000", "090", "180", "270")
BARELY = "nothing covers the"      # a fault that may be the truth: asked about once
SMALL = ("belt", "strap", "pouch", "ornament", "glasses")            # a wrongly named one may simply be left out
PLAIN = {"belt": ("upper waist belt", "lower waist belt"), "ornament": ("pendant", "brooch", "necklace"), "strap": ("crossed straps", "shoulder strap", "leather strap"), "pouch": ("pouch", "bag"),
         "glasses": ("glasses",), "hat": ("hat",), "collar": ("collar",), "hair": ("hair",), "beard": ("beard",)}      # what a search model knows best
ARMOUR = {"shoulders": "shoulder armor", "chest": "chest armor", "arms": "arm armor", "hips": "armored skirt", "legs": "leg armor", "neck": "neck ring"}      # the plain word for plates, by where they sit
PAIRS = ("boots", "shoes", "cuffs", "gloves")
LIMBS = {"shoulders", "arms", "hands", "legs", "feet"}                # armour that covers only these is worn left and right
ON_HEAD = ("hair", "beard", "hairpiece", "hat", "glasses")          # they cover no part of the body that is undressed
GROWS = r"(horn|antler|shell|tail|wing|ear|mane|fur|spike|fin|tusk)s?"      # when the noun of a thing is one of these, it may be a part of the body
KINDS = ("horns", "shell", "spikes", "tail", "wings", "fins", "hooves", "ears", "mane")            # what may grow on the body of a figure that is no human
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
WORN = ("gloves", "gauntlets", "bare")
ZONES = ("neck", "shoulders", "chest", "back", "belly", "arms", "hands", "hips", "legs", "feet")
# of a standing figure, 0 at the top and 1 at the feet: where such a thing is worn, with room to spare
BAND = {"neck": (.08, .24), "shoulders": (.12, .34), "chest": (.14, .42), "back": (.14, .48), "belly": (.28, .52), "arms": (.16, .58), "hands": (.36, .66), "hips": (.36, .68), "legs": (.44, .98), "feet": (.84, 1.01)}
COLOURS = "white black grey gray red blue green brown yellow golden silver purple violet pink orange beige dark light".split()
MATTER = "metal leather silver gold steel iron bronze brass cloth fabric linen wool fur silk wood wooden plate-metal".split()
# type of thing: kind, form, and what else its row says
TYPES = {
    "garment": ("cloth", "object", {}), "legwear": ("cloth", "object", {}), "collar": ("cloth", "object", {}), "armour": ("hard", "object", {}),
    "belt": ("hard", "band", {}), "strap": ("cloth", "band", {}), "pouch": ("hard", "object", {}), "ornament": ("hard", "object", {"views": "flat"}),
    "boots": ("cloth", "limb", {"pair": True}), "shoes": ("hard", "limb", {"pair": True}), "cuffs": ("hard", "limb", {"pair": True}),
    "gloves": ("cloth", "close", {"pair": True}), "hat": ("cloth", "object", {}), "glasses": ("hard", "object", {}),
    "hairpiece": ("hard", "object", {}), "hair": ("hair", "hair", {}), "beard": ("hair", "beard", {})}
# what grows on a figure that is no human and what the dummy, a human one, does not have, in the order it comes off: kind, form, more, and the place it leaves.
# On the trunk the dummy comes out, on the head the head goes on. A mane is hair and stays
NATURAL = {"shell": ("hard", "object", {}, "back"), "wings": ("cloth", "object", {}, "back"), "fins": ("cloth", "object", {}, "back"), "spikes": ("hard", "object", {}, "back"),
           "tail": ("cloth", "limb", {}, "hips"), "hooves": ("hard", "limb", {"pair": True}, "feet"), "horns": ("hard", "object", {}, "head"), "ears": ("cloth", "object", {}, "head")}
ASK = """These pictures show one grown figure from the front, from its left side and from behind. It is undressed thing by thing down to a plain grey dummy. List everything it wears, then its hair, then its beard.
Order: a thing that lies over another one comes before it. Pendants, straps, belts and armour come before the garment they lie on. Boots that reach over the trouser legs come before the trousers, shoes under the trouser legs after them. Hair and beard come last.
One entry is one thing as it lies in a wardrobe. A pair is one entry. Straps that cross each other are one entry. Two belts are two entries. A mantle, a cape or shoulder armour over a coat is an entry of its own, also when it has the same colour. A pouch that hangs on a belt is an entry of its own.
What is fixed to a thing and never comes off alone, such as the visor of a helmet, a buckle or a rivet, belongs to that thing.
Go from head to feet. What shows at the neck, at the wrists or below the hem in another colour or cloth, such as a dark collar under a tunic, is an entry of its own.
Armour is one entry for each plate that comes off by itself: shoulders, chest, upper arms, forearms, hips, thighs, knees, shins and feet are looked at one after the other. When the left and the right one of a pair differ in colour, they are two entries. Cloth that shows between hanging plates or below them, such as a skirt or a tunic, is an entry of its own.
Look at the hands on their own and say in hands what they wear: gloves, gauntlets (armour with fingers) or bare. Gloves and gauntlets are an entry of their own with the type gloves.
Say in bare which of these wear nothing: chest, hips, legs. Whatever is worn there counts as worn, also when it leaves much free. Never invent a thing to cover them.
A band, ribbon, pin, comb or stick in the hair is no hair: each is an entry of its own with the type hairpiece, before the hair, and the hair is named without it.
Name only what you see. Do not name skin, scars or eyes, nor what grows on the body, such as horns, a shell, spikes, wings, fur or a tail.
find uses everyday words a child knows, colour and place first, and never a special term: shoulder armor and not pauldrons, armored skirt and not faulds or tassets, metal shoes and not sabatons.
type is one of: garment (shirt, tunic, coat, mantle, cape, dress), legwear (trousers, skirt), collar (a separate one), armour, belt, strap, pouch, ornament (pendant, brooch, medal), boots, shoes, gloves, cuffs (bracers and all that lies round the forearm), hat, glasses, hairpiece (what is stuck or tied into the hair), hair, beard.
hangs_on is the id of the belt or strap that carries this thing and comes off with it, else null.
covers is every part of the body the whole thing reaches, also where something else hides it now, out of: {zones}. A long-sleeved tunic covers shoulders, chest, back, belly, arms, hips. Trousers cover belly, hips, legs. Cuffs cover arms. A belt covers belly. Boots cover legs, feet.
looks and looks_180 describe the whole thing with nothing over it, from the front and from behind, in one short sentence each. Where it is hidden now, say how it most likely goes on. Never write that something is not visible, and never name another thing there: say how long the trousers are, not that they go into the boots.
Answer with JSON only:
{{"hands": "bare", "bare": [], "layers": [{{"id": "one_word", "type": "garment", "name": "the thing with colour and material", "find": "two to four plain words that find it in the picture", "material": "leather", "colour": "#rrggbb", "hangs_on": null, "looks": "…", "looks_180": "…", "covers": ["chest"]}}]}}"""
BALD = "The head is completely bald: a smooth bare scalp in the figure's own skin colour, round like a natural skull, and both ears are seen whole. The face with its eyebrows and eyes stays the same."
SHAVEN = "The figure is clean-shaven: chin, jaw, cheeks and upper lip are bare smooth skin without stubble. The eyebrows and the eyes stay the same."
HEAD = "The head is a plain grey dummy head, bald and smooth."      # under a closed helmet nobody has seen a face
HANDS = "Both hands are bare, in the figure's own skin colour, with the same fingers in the same places."


def question():
    return ASK.format(zones=", ".join(ZONES))


def validate(step):
    path = PurePosixPath(step["work"])
    if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("output",):
        raise ValueError("work must be a folder under output/")


def written(rows):
    """what a list written by hand lacks, before any long work begins"""
    if not isinstance(rows, list) or not all(isinstance(x, dict) for x in rows):
        return ["layers is no list of rows"]
    bad = []
    for i, x in enumerate(rows, 1):
        who, off = x.get("id") or f"row {i}", x.get("take_off") or {}
        if lacking := [k for k in ("id", "name", "kind", "material", "colour") if not x.get(k) and not (k == "material" and k in x)] + ([] if x.get("with") else [f"take_off {k}" for k in ("say", "parts", "under") if not off.get(k)]):
            bad.append(f"{who} lacks {', '.join(lacking)}")
    return bad


def faults(rows, bare=()):
    """what keeps an answer from being a list one can undress by. bare are the parts of the body the answer says nothing is worn on"""
    if not isinstance(rows, list) or not rows or not all(isinstance(x, dict) for x in rows):
        return ["layers is no list of things"]
    bad, names = [], [x.get("id") for x in rows]
    for x in rows:
        who = x.get("id")
        lacking = [k for k in ("id", "type", "name", "find", "looks") if not isinstance(x.get(k), str) or not x[k].strip()]
        if lacking:
            bad.append(f"{who} lacks {', '.join(lacking)}")
        elif not re.fullmatch(r"[a-z][a-z0-9_]*", who):
            bad.append(f"the id {who} must be one lower-case word")
        elif x["type"] not in TYPES:
            bad.append(f"{who}: unknown type {x['type']}")
        elif x["type"] not in ON_HEAD and not set(x.get("covers") or []) & set(ZONES):
            bad.append(f"{who} covers nothing")
        if x.get("hangs_on") and (x["hangs_on"] not in names or x["hangs_on"] == who):
            bad.append(f"{who} hangs on {x['hangs_on']}, which is not in the list")
    bad += [f"{n} is there twice" for n in sorted({str(n) for n in names if names.count(n) > 1})]
    worn = {z for x in rows if x.get("type") not in ("hair", "beard") for z in x.get("covers") or []}
    return bad + [f"{BARELY} {z}" for z in ("chest", "hips", "legs") if z not in worn and z not in (bare if isinstance(bare, list) else ())]


def paired(rows):
    """Left and right of the same kind and colour are one pair and one entry; two colours stay two things."""
    out, side = [], re.compile(r"(^|[_ ])(left|right|l|r)(?=$|[_ ])")
    plain = lambda t: side.sub("", str(t).lower()).strip("_ ")
    rgb = lambda x: [int(colour(x.get("colour"))[i:i + 2], 16) for i in (1, 3, 5)]
    into = {}
    for x in rows:
        y = next((y for y in out if side.search(x["id"]) and plain(y["id"]) == plain(x["id"]) and y["type"] == x["type"]
                  and (plain(y["find"]) == plain(x["find"]) or max(abs(p - q) for p, q in zip(rgb(x), rgb(y))) < 30)), None)
        if y is None:
            out.append(dict(x))
            continue
        into[x["id"]] = into[y["id"]] = new = plain(y["id"])
        y |= {k: re.sub(r"\s+", " ", side.sub("", y[k])).strip() for k in ("name", "find")} | {"id": new, "covers": [z for z in ZONES if z in {*(y.get("covers") or []), *(x.get("covers") or [])}]}
    if len({x["id"] for x in out}) < len(out):                       # the pair has the name of another thing already
        return rows
    for x in out:                                                    # two colours: the words of one also find the other, the side tells them apart
        if (at := side.search(x["id"])) and any(y is not x and y["type"] == x["type"] and side.search(y["id"]) and plain(y["id"]) == plain(x["id"]) for y in out):
            x["half"] = {"l": "left", "r": "right"}.get(at[2], at[2])
    return [x | ({"hangs_on": into[x["hangs_on"]]} if x.get("hangs_on") in into else {}) for x in out]


def mended(rows):
    """What is left of an answer that was refused to the last: (rows, faults). A row is dropped only when nothing can be made of it."""
    out, open_ = [], []
    for x in rows if isinstance(rows, list) else []:
        if not isinstance(x, dict) or not all(isinstance(x.get(k), str) and x[k].strip() for k in ("type", "name")):
            open_.append("an entry without type or name was dropped")
            continue
        who = re.sub(r"[^a-z0-9_]+", "_", str(x.get("id") or x["name"]).lower()).strip("_0123456789") or "thing"
        while who in {y["id"] for y in out}:
            who += "_b"
        x = {**x, "id": who, **{k: x[k] if isinstance(x.get(k), str) and x[k].strip() else x["name"] for k in ("find", "looks")}}
        if x["type"] not in TYPES:
            open_.append(f"{who}: unknown type {x['type']}, taken as a garment")
            x["type"] = "garment"
        if x["type"] not in ON_HEAD and not set(x.get("covers") or []) & set(ZONES):
            open_.append(f"{who}: what it covers is not known, taken as the chest")
            x["covers"] = ["chest"]
        out.append(x)
    names = {x["id"] for x in out}
    for x in out:
        if x.get("hangs_on") and (x["hangs_on"] not in names or x["hangs_on"] == x["id"]):
            open_.append(f"{x['id']} hangs on {x['hangs_on']}, which is not in the list, it comes off by itself")
            x["hangs_on"] = None
    return out, open_ + faults(out)


def fitted(rows):
    """Armour that covers nothing but the hands is worn like a glove, whatever it was called."""
    return [x | {"type": "gloves"} if x["type"] in ("armour", "cuffs", "garment") and set(x.get("covers") or []) == {"hands"} else x for x in rows]


def handed(rows, hands, covered=False):
    """What is said about the hands, what is in the list and what the picture shows must fit: the fault, or nothing."""
    has = any(x["type"] == "gloves" for x in rows)
    if hands in ("gloves", "gauntlets") and not has:
        return f"the hands wear {hands}, but no entry is of the type gloves"
    if covered and not has:
        return "the hands have quite another colour than the skin of the face, so they are not bare, but no entry is of the type gloves"
    return "the hands were called bare, but there are gloves in the list" if hands == "bare" and has else ""


def told(rows):
    return "; ".join(f"{x['id']}: {x['name']}" for x in rows)


def seeing(rows, marks, pairs=()):
    """The question about the marks. It does not say what a mark should be: whoever is told agrees."""
    names = {x["id"]: x["name"] for x in rows}
    meet = "\nThese things meet on the figure: " + "; ".join(f"{i}: {a} ({names[a]}) and {b} ({names[b]})" for i, (a, b) in enumerate(pairs, 1)) + (
        ". For each pair say in over the id of the one that lies on top where they meet, so that its edge is seen whole and the other one disappears under it. "
        "Trousers whose hem hangs outside over the boots are on top, trousers tucked into the boots are not. An open coat that hangs over a belt is on top. Leave a pair out when neither covers the other.") if pairs else ""
    return f"""The first picture shows a grown figure from the front. A search marked things on it: the second picture has {marks} numbered fields, each leaves one part of the figure bright with a red outline and dims all the rest.
The figure wears: {told(rows)}.
For every number say in shows which of these things the bright part shows: the ids of all that fill a good part of it. Look at the picture only: a bright part can be one thing, several, only a pattern on a thing, or none. An empty list says that it shows none of them.
Give also in words for every id two other wordings of two to four everyday words that name this thing alone, with colour and place.{meet}
Answer with JSON only:
{{"marks": [{{"n": 1, "shows": ["id"]}}], "words": {{"id": ["other words", "still other words"]}}{', "over": [{"pair": 1, "top": "id"}]' if pairs else ''}}}"""


def hanging(x):
    """can it be two pieces, one hanging over the other? Trousers, plates on limbs and what ends at the waist cannot be told so."""
    return x["type"] in ("garment", "legwear", "armour") and "hips" in (x.get("covers") or [])


def hems(names):
    """the question whether one mark holds two pieces of the same kind, one over the other"""
    return f"""The first picture shows a grown figure from the front. The second picture has {len(names)} numbered fields, each leaves one thing of it bright with a red outline and dims all the rest: {'; '.join(f'{i}: {n}' for i, n in enumerate(names, 1))}.
For every number count in hems the separate lower edges of cloth or plates that hang free at different heights: 1 when all of it ends in one edge, 2 when a shorter piece hangs over a longer one and the longer one comes out below it. A pattern, a seam, a border, a fold, a slit, a belt or a ragged edge is no hem of its own, and two trouser legs or two sides of an open coat are one.
Only when there are two, describe both pieces in upper (the shorter one on top) and lower (the longer one under it), each with name (colour and material), find (two to four everyday words with colour and place that name this piece alone), looks (one short sentence on the whole piece with nothing over it), type (garment, legwear or armour; a skirt is legwear, plates are armour), material (one word) and covers: every part of the body this piece alone reaches, also where the other one hides it, out of {", ".join(ZONES)}. A skirt covers hips and legs and not the chest.
Answer with JSON only:
{{"things": [{{"n": 1, "hems": 1, "upper": null, "lower": null}}]}}"""


def may_grow(x):
    """a tail or a shell, by the noun of its name: a horned helmet and a fur coat are none"""
    return bool(re.fullmatch(GROWS, (head(x) or [""])[-1].lower()))


def belongs(rows, doubt, brief=""):
    """the question what never comes off or only with something else. doubt are the ids it is asked about, numbered as in the fourth picture"""
    names = {x["id"]: x["name"] for x in rows}
    one = f"""
The fourth picture has {len(doubt)} numbered fields, each leaves one thing bright and dims all the rest: {"; ".join(f"{i}: {n} ({names[n]})" for i, n in enumerate(doubt, 1))}. For every number say in is one of these words:
worn: it is put on and taken off by itself, as a scarf, a separate collar, bracers or a belt that goes round.
fixed: it is sewn or fastened to another thing of the list and comes off only with it, as a collar or turned-up cuffs of another cloth on a coat, or the ties and the bow at the back that hold an apron. Then say in to the id of that thing.
grown: it grows on the body, as horns, a shell or a tail.""" if doubt else ""
    closed = 'Say in face closed when a helmet, a visor or a mask hides the whole face, so that no skin of it is seen, else seen.\n' if any(x["type"] == "hat" for x in rows) else ""
    return f"""The first three pictures show one grown figure from the front, from its left side and from behind.{f" It is described so: {brief.strip()}" if brief.strip() else ""}
A list says that it wears: {told(rows)}.{one}
Look for each of these on the body of the figure, one after the other, and leave none out: {", ".join(KINDS)}. A human has none of them, then all stay null; the ears count only when they are those of an animal, horns are also antlers, spikes that sit on a shell belong to the shell. For each one that grows on the body give in grown its name with its colour, find, two to four everyday words that find it alone, and id, the id of the list when it is an entry there, else null. When the description says that it is worn, as a shield, a mask or a costume, it does not grow and stays null.
Say in small which small jewellery is seen that is in no entry of the list, such as an earring, a ring or a clasp, each with name and on: what it sits on.
A thing that is there looks so: {{"name": "brown horns", "find": "curled brown horns", "id": null}}.
{closed}Answer with JSON only:
{{"things": [{{"n": 1, "is": "worn", "to": null}}], "grown": {{{", ".join(f'"{k}": null' for k in KINDS)}}}, "small": [{{"name": "silver clasp", "on": "cape"}}]{', "face": "seen"' if closed else ""}}}"""


def own_piece(few):
    """the question about things only one pass named: is each a piece of its own. few is [(row, the thing that has its place or None)], numbered as in the fourth picture"""
    fields = "; ".join(f"{i}: {x['name']}" + (f", in the place of {o['name']}" if o else "") for i, (x, o) in enumerate(few, 1))
    return f"""The first three pictures show one grown figure from the front, from its left side and from behind. The fourth picture has {len(few)} numbered fields, each leaves one place bright and dims all the rest: {fields}.
Look at the edges, the colour, the buttons and the cloth in that place and say for every number what lies there, in one of these words:
own: a thing of its own that can be taken off by itself, as a shirt or a waistcoat seen in the opening of a coat. It has its own edge there, and the thing beside it lies over it or under it.
part: no thing of its own but a part of the other one, as its front, its lining, its pocket or its sleeve.
none: no such thing is there.
Answer with JSON only:
{{"things": [{{"n": 1, "is": "own"}}]}}"""


def follow(rows, lost, places, hands, crops=0):
    """The question about what no mark explains: places, things that were not found, hands."""
    said = [question(), f"\nThe list is nearly done, it has: {told(rows)}.\nAnswer now with JSON of this form only, and leave empty what is not asked for:",
            '{"places": [{"n": "A", "is": "id", "find": "red knee pads"}], "words": {"id": ["other words", "still other words"]}, "layers": []}']
    if places:
        said.append(f"The last picture shows {places} places with the letters {LETTERS[0]} to {LETTERS[places - 1]}, each with a red outline. What lies there is not settled yet. A place that shows two things gets one line for each of them, with the same letter. "
                    "For every letter say in is what lies inside the outline: the id of the list when it is part of that thing, the id of its new entry in layers when the list lacks it, "
                    "figure when it is skin, hair, face, shadow or background, held when it is something the figure carries in the hand. "
                    "A garment that shows again between two other things, as a sleeve between shoulder and forearm, is part of that garment and nothing new. "
                    "find are two to four everyday words with colour and place that find it in the picture.\n"
                    "Every new thing also gets its entry in layers, with all fields, and over: the id of the thing in the list it lies on, or null. Several places can be one thing: then it is one entry. Things that are in the list already get no entry.")
    if lost:
        said.append(f"These were not found in the pictures by their words: {'; '.join(lost)}. Give for each id in words two other wordings of two to four everyday words, with colour and place. An empty list says that it is not there.")
    if hands or crops:
        shown = f"The last picture shows the hands under {', '.join(LETTERS[places:places + crops])}. " if crops else ""
        said.append(f"{shown}Look at the hands again{': ' + hands if hands else ''}. Fingers of plates or cloth, or the same colour and pattern as the armour, are gauntlets or gloves. "
                    "Say in a field hands beside the others: gloves, gauntlets or bare. If they wear something that is not in the list, its entry goes into layers.")
    return "\n".join(said)


def wordings(x):
    """the words a thing is looked for by, best guess first: what the model said, colour and thing, material and thing, the plain word"""
    return list(dict.fromkeys(w.strip() for w in (*own(x), *coined(x), *general(x)) if w.strip() and w.strip().lower() not in MATTER))


def own(x):
    return x["find"], *x.get("also", ()), x["name"]


def head(x):
    """the words of the name up to where it says with what or on what"""
    name = re.sub(r"^(?:(?:an?|the) )?(?:pair|set)s? of ", "", x["name"].strip())
    return re.split(r" (?:with|of|in|on|at|over|under|around|from|hanging|worn|crossing) ", name)[0].split()


def coined(x):
    """"red hip plate" and "metal hip plate" of "polished red hip plate with rivets" """
    words = head(x)
    thing = [w for w in words[-2:] if w.lower() not in (*COLOURS, *MATTER, "and")]
    if not thing:
        return ()
    colour = next((w for w in words if w.lower() in COLOURS), "")
    matter = stuff({**x, "name": thing[-1]}) if x.get("material") else ""
    return *([" ".join((colour, *thing))] if colour else ()), *([" ".join((matter, *thing))] if matter and matter != thing[-1] else ()), *([" ".join(thing)] if len(thing) > 1 else ())


def general(x):
    """what a search model knows best, and the noun alone: "armour" of "armour with leaves" """
    plates = [ARMOUR[z] for z in ZONES if z in ARMOUR and z in (x.get("covers") or [])][:1] if x["type"] == "armour" else PLAIN.get(x["type"], ())
    return *plates, *head(x)[-1:]


ROLES = {"cuffs": "bracers", "ornament": "pendant"}
NAMED = (("mantle", r"mantle|yoke|shoulder"), ("cape", r"\bcape|cloak"), ("knees", r"knee"), ("thighs", r"thigh|upper leg"), ("shins", r"shin|greave|lower leg|calf"), ("bracers", r"forearm|lower arm|wrist|bracer"),
         ("armband", r"\barms?\b|sleeve"), ("skirt", r"skirt|hip|waist"), ("collar", r"collar|gorget|neck"), ("breastplate", r"chest|breast|torso"))
SEATS = {"shoulders": "mantle", "chest": "breastplate", "neck": "collar", "arms": "armband", "hips": "skirt", "legs": "shins", "hands": "gloves", "feet": "shoes"}


def role(x):
    """One plain word for what a thing is, whatever its name says: later steps go by it."""
    has, name = set(x.get("covers") or []), x["name"].lower()
    if x["type"] == "garment":
        if "chest" in has:
            return "suit" if "legs" in has and "arms" in has and not re.search(r"dress|robe|coat|tunic", name) else "tunic"
        return "cape" if re.search(r"\bcape|cloak", name) else "skirt" if "skirt" in name else "mantle"
    if x["type"] == "legwear":
        return "skirt" if "skirt" in name or "kilt" in name else "trousers"
    if x["type"] == "armour":
        return next((r for r, words in NAMED if re.search(words, name)), None) or next((SEATS[z] for z in ("chest", "shoulders", *SEATS) if z in has), "breastplate")
    return ROLES.get(x["type"], x["type"])


def placed(rows, fresh):
    """New things go in front of what they lie on, or to the end: what follows by rule is not left to that."""
    out = list(rows)
    for x in fresh:
        at = next((i for i, y in enumerate(out) if y["id"] == x.get("over")), len(out))
        out.insert(at, {k: v for k, v in x.items() if k not in ("over", "place")})
    return out


SLEEVED = r"\b(shirt|blouse|cardigan|sweater|jumper|pullover|hoodie|jacket|blazer|coat|overcoat)\b"      # made with sleeves, also where another garment hides them


def reach(x):
    """What a thing covers by the way it is made, also where the answer forgot it."""
    has = set(x.get("covers") or [])
    if x["type"] == "legwear":
        has |= {"belly", "hips", "legs"}
    if x["type"] == "garment" and {"chest", "arms"} <= has or x["type"] == "strap" and {"chest", "back"} <= has:
        has.add("shoulders")                                         # sleeves hang on them, and a strap from chest to back runs over them
    said = f"{x.get('name', '')} {x.get('looks', '')} {x.get('looks_180', '')}".lower()
    if x["type"] == "garment" and {"chest", "back"} <= has and not re.search(r"strapless|corset|bustier|apron|tube top|bandeau|off.the.shoulder", said) and role(x) != "cape":
        has.add("shoulders")                                         # it is held there, also where a jacket hides it
        if re.search(SLEEVED, made := " ".join(head(x)).lower()) and not re.search(r"\b(vest|waistcoat|gilet)\b", made) and not re.search(r"sleeveless|no sleeves|without sleeves|tank", said):
            has.add("arms")
    return x | {"covers": [z for z in ZONES if z in has]}


def settled(rows):
    """What lies round the forearm and the hand comes off before the sleeves, tall boots before the trousers, low shoes after them."""
    out = list(rows)

    def before(x, those):
        """x goes in front of the first of those that come earlier"""
        if at := [i for i, y in enumerate(out) if any(y is z for z in those) and i < out.index(x)]:
            out.remove(x)
            out.insert(min(at), x)
    sleeves = [y for y in rows if y["type"] == "garment" and {"chest", "arms"} <= set(y.get("covers") or [])]
    for kind in ("gloves", "cuffs"):
        for x in [x for x in rows if x["type"] == kind]:
            before(x, [*sleeves, *(y for y in rows if y["type"] == "gloves" and kind == "cuffs")])
    legs = [y for y in rows if y["type"] == "legwear"]
    for x in [x for x in rows if x["type"] in ("boots", "shoes")]:
        if x.get("tall", x["type"] == "boots"):
            before(x, legs)
        elif later := [y for y in legs if out.index(y) > out.index(x)]:
            out.remove(x)
            out.insert(max(out.index(y) for y in later) + 1, x)
    return out


def ordered(rows):
    """Outermost first, as answered, but what always lies on top or always comes last is not left to the answer."""
    rank = {"hairpiece": 7, "ornament": 0, "strap": 0, "belt": 0, "pouch": 0, "hair": 8, "beard": 9}
    first = settled([x for x in rows if x["type"] not in rank])
    small = [x for x in rows if rank.get(x["type"]) == 0]
    out = list(first)
    for x in reversed(small):                                        # before the first thing it lies on, unless it came even earlier
        behind = rows[rows.index(x) + 1:]
        lies = next((i for i, y in enumerate(out) if set(y.get("covers") or []) & set(x.get("covers") or []) and y["type"] not in rank), len(out))
        earlier = next((i for i, y in enumerate(out) if y in behind), len(out))
        out.insert(min(lies, earlier), x)
    out = above(out, [x["id"] for x in rows])
    return out + sorted((x for x in rows if rank.get(x["type"], 0) > 6), key=lambda x: rank[x["type"]])


def stocking(x):
    """goes on inside the shoe, whatever an answer about the pair says"""
    has = x.get("covers") or []
    return x["type"] == "legwear" and ("feet" in has and "hips" not in has or bool(re.search(r"\b(stocking|sock|tights|pantyhose)", f"{x['id']} {x.get('name', '')}".replace("_", " ").lower())))


def above(out, told):
    """The things in the order in which they come off, by what lies on what. The answers about single pairs can run in a circle: then what is always so counts first,
    after it what agrees with the order of the list, and an answer that would close a circle is left out."""
    at = {x["id"]: x for x in out}
    foot = lambda x: x["type"] in ("boots", "shoes")
    always = [(x["id"], y["id"]) for x in out for y in out if x is not y and (
        foot(x) and y.get("inside", stocking(y))
        or x["type"] == "belt" and y["type"] == "legwear"
        or x["type"] == "garment" and role(x) == "cape" and y["type"] in ("garment", "armour") and "chest" in (y.get("covers") or [])      # it hangs round all that closes in front
        or x["type"] == "collar" and y["type"] == "garment" and "chest" in (y.get("covers") or []) and not {"neck", "shoulders"} & set(y["covers"]))]      # a kerchief falls over an apron, which begins at the chest
    seen = [(x["id"], n) for x in out for n in x.get("lies_over") or () if n in at]
    seen.sort(key=lambda p: told.index(p[0]) > told.index(p[1]))
    loose = [(x["id"], y["id"]) for x in out for y in out if foot(x) and not foot(y) and ("feet" in (y.get("covers") or []) or y["type"] == "garment" and "legs" in (y.get("covers") or []))]      # a suit, when nobody said that it hangs over them
    limb = lambda x: x["type"] == "armour" and set(x.get("covers") or ()) and set(x["covers"]) <= LIMBS
    loose += [(x["id"], y["id"]) for x in out for y in out if limb(x) and y["type"] in ("garment", "legwear") and role(y) != "cape" and set(x["covers"]) & set(y.get("covers") or ())]      # a plate sits on the sleeve
    loose += [(x["id"], y["id"]) for x in out for y in out if y["type"] == "gloves" and x is not y and role(x) == "bracers"]
    return [at[n] for n in lined_up(list(at), (*always, *seen, *loose))]


def lined_up(ids, pairs):
    """The ids so that the first of each pair stands before the second. The pairs come surest first, one that would close a circle is left out;
    what must stand before a thing goes in front of it, and nothing else jumps the queue."""
    before, done = {n: set() for n in ids}, []

    def reaches(a, b):                                               # b must already stand before a
        todo, been = [a], set()
        while todo:
            if (n := todo.pop()) not in been:
                been.add(n)
                todo += before[n]
        return b in been

    def put(n):
        if n not in done:
            for m in ids:
                if m in before[n]:
                    put(m)
            done.append(n)
    for a, b in pairs:
        if not reaches(a, b):
            before[b].add(a)
    for n in ids:
        put(n)
    return done


def listed(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def whole(x, view="000"):
    """What comes out there. A thing that is seen in this view gets its material word and nothing else: a name with colour or pattern would be drawn over what the picture shows."""
    if view in x.get("shown", ()):
        return f"There the {stuff(x)} goes on, the same surface as around it."
    looks = (x.get("looks_180") if view == "180" else "") or x["looks"]
    return f"{x['name'][0].upper()}{x['name'][1:]}: seen whole. {looks[0].upper()}{looks[1:].rstrip('.')}."


def stuff(x):
    """the material in one word, without colour or pattern; the noun of the thing where the answer has none"""
    first = re.split(r"[,;/]| and | with ", str(x.get("material") or "").lower().strip())[0]      # "painted metal, half shine" is metal
    words = re.findall(r"[a-z]+", first)
    return words[-1] if words else (*general({**x, "type": ""}), "surface")[0]


def noun(x):
    """the bare word for a thing: "jacket" of "an olive green waxed jacket with brown cuffs"; nothing where the name ends in a colour or a material"""
    word = (head(x) or [""])[-1].lower()
    return word if re.fullmatch(r"[a-z]{3,}", word) and word not in (*COLOURS, *MATTER) else ""


def short(mine, still):
    """How the picture model is told to take things off. A name with colour and material makes it draw the thing again: tried on one jacket, seven drawings with the long name left it on, seven with the short one took it off.
    Where another thing with the same word is still on the figure the full name is needed."""
    said = []
    for y in mine:
        word = noun(y)
        if not word or any(noun(z) == word for z in still):
            return ""
        _, _, trim = y["name"].lower().partition(" with ")
        said += [f"the {word}", *(f"its {m}" for m in y.get("more", ()) if re.fullmatch(r"[a-z]+", m) and m in trim.split())]
    return listed(list(dict.fromkeys(said)))


def natural(grown, rows=()):
    """(layers, what stays on): horns, a shell or a tail come off like things, for the dummy can carry none of them. rows: the things that are worn;
    a part that lies over some of them shows these when it is gone, and not the dummy"""
    out, worn = [], ordered([reach(x) for x in rows])
    for k, (kind, form, more, place) in NATURAL.items():
        for x in (x for x in grown if x["id"].removesuffix("_grown") == k):
            word = noun(x) or k
            off = {"say": x["name"], "short": f"the {word}", "parts": dict(x["parts"]), **({"area": x["area"], "only_area": True} if x.get("area") else {})}
            if place == "head":
                off["under"] = "There the head goes on, the same surface as around it, smooth and closed."
            else:
                said = {"back": "The back and shoulders are", "hips": "The hips and legs are", "feet": "The feet are"}[place]
                off |= {"under": f"{said} plain grey dummy, one smooth closed surface.", "bare": True, "beside": ""}
                if over := [i for i, y in enumerate(worn) if y["id"] in x.get("lies_over", ())]:
                    off = {k: v for k, v in off.items() if k not in ("under", "bare", "beside")}
                    off |= uncovered({"type": "armour", "covers": ["back", "shoulders"] if place == "back" else [place]}, [y for y in worn[over[0]:] if y["type"] not in ("hair", "beard", "hairpiece")])
            out.append({"id": x["id"], "name": x["name"], "role": "natural", "natural": True, **({"lies_over": x["lies_over"]} if x.get("lies_over") else {}), "kind": kind, "form": form, **more, "material": "", "colour": colour(x.get("colour")), "take_off": off})
    ids = {x["id"] for x in out}
    return out, [x for x in grown if x["id"] not in ids]


def before_hair(rows, more):
    """the layers with these among them: under all clothes, over the hair; one that lies over a piece comes off right before it"""
    out, have = list(rows), {x["id"] for x in rows}
    for x in (x for x in more if x["id"] not in have):
        end = next((i for i, y in enumerate(out) if y.get("kind") == "hair"), len(out))
        out.insert(next((i for i, y in enumerate(out) if y["id"] in x.get("lies_over", ())), end), x)
    return out


def layers(rows):
    """rows of character.json, each with take_off, worked out from what every thing covers"""
    rows = [x | {"hangs_on": None} if x["type"] in ("garment", "legwear", "boots", "shoes") else x for x in rows]      # a belt holds a skirt, but it comes off alone
    rows, out = ordered([{**reach(x), "inside": stocking(x)} for x in rows]), []      # told before reach() adds the hips to all legwear
    carried = {x["id"]: [y for y in rows if y.get("hangs_on") == x["id"]] for x in rows}
    alone = [x for x in rows if not x.get("hangs_on")]
    for x in rows:
        kind, form, more = TYPES[x["type"]]
        kind = "hard" if x["type"] == "hat" and (x.get("closed") or "helmet" in x["name"].lower()) else kind
        row = {"id": x["id"], "name": x["name"], "role": role(x), "kind": kind, "form": form, **({} if x.get("half") else more), "material": x.get("material") or "", "colour": colour(x.get("colour"))}
        if x.get("hangs_on"):
            out.append(row | {"with": x["hangs_on"]})
            continue
        mine = [x, *carried[x["id"]]]
        off = {"say": " and ".join(y["name"] for y in mine), "parts": {f"{y['id']}_{i + 1}" if i else y["id"]: w for y in mine for i, w in enumerate((y["find"], *y.get("more", ())))}}
        if x["type"] not in ("hair", "beard", "hairpiece") and (few := short(mine, [z for z in rows[rows.index(x) + 1:] if z not in mine])):
            off["short"] = few
        if less := [n for y in mine for n in y.get("less", ()) if n not in {z["id"] for z in mine}]:
            off["less"] = list(dict.fromkeys(less))
        below = [y for y in alone[alone.index(x) + 1:] if y["type"] not in ("hair", "beard", "hairpiece")]
        off |= {k: x[k] for k in ("half", "area", "only_area") if x.get(k)}
        if x["type"] in ("hair", "beard"):
            off["under"] = BALD if x["type"] == "hair" else SHAVEN
        elif x["type"] == "hairpiece":
            off |= {"under": "There the hair goes on, the same surface as around it.", "flat": True}
        else:
            off |= {"under": HEAD, "bare": True, "beside": ""} if x.get("closed") else uncovered(x, below)
            if x["type"] in ("strap", "ornament") or x["type"] == "belt" and len(mine) == 1:
                off["flat"] = True
        if x["type"] == "hat" and not off["under"]:                  # it covers no garment: the hair goes on under it, or the scalp
            hair = next((y for y in rows if y["type"] == "hair"), None)
            off["under"] = off["under_180"] = f"The {hair['name']} goes on over the whole head up to the crown." if hair else BALD
        out.append(row | {"take_off": off})
    return out


def uncovered(x, below):
    left, said, seen = [z for z in ZONES if z in x["covers"]], {a: [] for a in ANGLES}, []
    if x["type"] == "gloves" and not x.get("dummy"):
        left = [z for z in left if z != "hands"]
        said = {a: [HANDS] for a in ANGLES}
    small, hidden, sleeved = {}, [], set()                                           # views where one garment with sleeves is named: the rest is seen beside it, and more materials in a row turn it pale
    for y in below:
        here = [z for z in left if z in y["covers"]]
        if here and "arms" in y["covers"] and "arms" not in x["covers"] and x["type"] == y["type"] == "garment" and "shoulders" in here:
            here = [*here, "arms"]                                       # the sleeves begin under it, though it is not said to cover the arms: unnamed they are drawn as bare skin
        if here:
            for a in ANGLES:
                if a in sleeved and (a in y.get("shown", ()) or "arms" in y["covers"]):
                    continue
                if "arms" in here and y["type"] == "garment" and noun(y) and a != "000" and "000" in y.get("shown", ()) and a not in y["shown"]:
                    # Hidden in this view: only the finished front knows its colour. Named beside a shirt that lies under it, both were drawn, half and half
                    sleeved.add(a)
                    hidden.append(a)
                    said[a].append(f"The {re.sub(r'^(an?|the) ', '', y['name'])} under it is seen whole{' from behind' if a == '180' else ''}, with long sleeves.")
                elif "arms" in here and y["type"] == "garment" and noun(y) and a in y.get("shown", ()):
                    sleeved.add(a)
                    of = "" if stuff(y) == noun(y) else f"{stuff(y)} "
                    said[a].append(f"The {of}{noun(y)} under it is seen whole, with long sleeves, the same surface as where it is seen now.")
                elif y["type"] in SMALL and a in y.get("shown", ()) and x["type"] not in SMALL:
                    # It covers a strip and no more. "There the leather goes on", said of the belt under a cardigan, drew a leather jacket
                    small.setdefault(a, []).append(f"The {noun(y) or stuff(y)} under it stays, the same as where it is seen now.")
                else:
                    said[a].append(whole(y, a))
                if "feet" in here and x["type"] in ("boots", "shoes"):                                   # around a boot there is nothing the cloth could go on from: without this the model draws boots again
                    said[a].append(f"It ends in two closed feet of the same {stuff(y)}, standing where the {'boots' if x['type'] == 'boots' else 'shoes'} stood. No footwear is left.")
            seen.append(y)
            if y["type"] not in SMALL:                                    # beside a belt the garment under it is seen as well
                left = [z for z in left if z not in here]
    said = {a: t + small.get(a, []) for a, t in said.items()}         # after the garment, which is most of what comes out
    off, beside = {} if x["type"] != "gloves" else {"hand": True} if x.get("dummy") else {"shows": ["hand"]}, {a: " ".join(t) for a, t in said.items()}
    if left:
        bare = f"The {listed(left)} {'are' if len(left) > 1 or left[0][-1] == 's' or left[0] == 'feet' else 'is'} plain grey dummy, one smooth closed surface."
        off |= {"bare": True, "beside": beside["000"]}
        said = {a: [*t, bare] for a, t in said.items()}
        legs = next((y for y in seen if y["type"] == "legwear"), None)
        if legs and x["type"] == "boots":
            off |= {"falls": legs["id"], "beside": f"{legs['name'][0].upper()}{legs['name'][1:]} go on down to the ankles."}
        elif legs and set(x["covers"]) & {"belly", "hips"}:
            off |= {"rises": legs["id"], "beside": f"{legs['name'][0].upper()}{legs['name'][1:]} reach up to the waist."}
        if seen and not legs:
            off |= {f"beside_{a}": beside[a] for a in ANGLES[1:] if beside[a] != beside["000"]}
    under = {a: " ".join(t) for a, t in said.items()}
    if hidden:
        off["from_front"] = hidden
    return off | {"under": under["000"], "under_180": under["180"]} | {f"under_{a}": under[a] for a in ("090", "270") if under[a] != under["000"]}


def colour(said):
    return said.lower() if isinstance(said, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", said) else "#808080"
